"""Optional double-precision PyTorch backend for the four-parameter charge fit.

The CPU interface needs no PyTorch installation. This module uses the same
position and amplitude quadratures, threshold normalization and parameter
bounds as fit_charge. Install a compatible PyTorch build to use this backend.
"""

import math
from functools import lru_cache

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize
from scipy.stats import landau

from ._charge import _LANDAU_MODE, PITCH_MM, _normal_nodes
from .charge_fit import _BOUNDS, _UNITS, _offset_rule
from .electronics import _plane_ids
from .response import _planes


@lru_cache(maxsize=1)
def _spline():
    # A uniform grid in asinh(y) resolves both the sharp left edge and
    # long right tail. Generate the coefficients from SciPy at runtime.
    knots = np.linspace(np.arcsinh(-5.1), np.arcsinh(1e12), 65537)
    values = landau.logpdf(np.sinh(knots))
    spline = CubicSpline(knots, values)
    slope = spline(knots[0], 1) / np.cosh(knots[0])
    return knots[0], knots[1] - knots[0], spline.c, values[0], slope, values[-1]


def _landau_functions(torch, device):
    """Differentiate the interpolated PDF and exact scalar inverse CDF."""
    start, step, table, left, slope, right = _spline()
    coefficients = torch.as_tensor(table, device=device, dtype=torch.float64)

    class LogPDF(torch.autograd.Function):
        @staticmethod
        def forward(ctx, y):
            point = y.clamp(min=-5.1, max=1e12)
            x = torch.asinh(point)
            i = torch.floor((x - start) / step).long().clamp(0, table.shape[1] - 1)
            dx = x - (start + i.to(y.dtype) * step)
            a, b, c, d = (col[i] for col in coefficients)
            value = ((a * dx + b) * dx + c) * dx + d
            deriv = ((3 * a * dx + 2 * b) * dx + c) / torch.sqrt(1 + point.square())
            # Continue below the last numerically resolved density and
            # above the table using the leading Landau tail shapes.
            rate = math.pi / 2
            t = (rate * (-5.1 - y)).clamp(0.0, 20.0)
            low = left - slope / rate * torch.expm1(t)
            low_grad = torch.where(low > -1e6, slope * torch.exp(t), 0.0)
            value = torch.where(y < -5.1, low.clamp(min=-1e6), value)
            deriv = torch.where(y < -5.1, low_grad, deriv)
            upper = y.clamp(min=1e12)
            value = torch.where(y > 1e12, right - 2 * torch.log(upper / 1e12), value)
            deriv = torch.where(y > 1e12, -2 / upper, deriv)
            ctx.save_for_backward(deriv)
            return value

        @staticmethod
        def backward(ctx, gradient):
            return gradient * ctx.saved_tensors[0]

    class LogSurvival(torch.autograd.Function):
        @staticmethod
        def forward(ctx, y):
            x = y.detach().cpu().numpy()
            out = landau.logsf(x)
            deriv = -np.exp(landau.logpdf(x) - out)
            ctx.save_for_backward(torch.as_tensor(deriv, device=device, dtype=y.dtype))
            return torch.as_tensor(out, device=device, dtype=y.dtype)

        @staticmethod
        def backward(ctx, gradient):
            return gradient * ctx.saved_tensors[0]

    class Quantile(torch.autograd.Function):
        @staticmethod
        def forward(ctx, p):
            x = landau.ppf(p.detach().cpu().numpy())
            grad = 1 / landau.pdf(x)
            if not np.isfinite(grad).all():
                raise ValueError("Nonfinite Landau quantile derivative")
            ctx.save_for_backward(torch.as_tensor(grad, device=device, dtype=p.dtype))
            return torch.as_tensor(x, device=device, dtype=p.dtype)

        @staticmethod
        def backward(ctx, gradient):
            return gradient * ctx.saved_tensors[0]

    return LogPDF.apply, LogSurvival.apply, Quantile.apply


def _make_objective(
    adc,
    noise,
    plane,
    reference_noise,
    common_sd_adc,
    offset_adc,
    noise_scale,
    device,
    batch_size,
):
    import torch

    if not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    q = np.asarray(adc, float)
    if q.ndim != 2 or q.shape[1] != 5 or not len(q) or not np.isfinite(q).all():
        raise ValueError("Expected nonempty finite (M, 5) ADC windows")
    ids = _plane_ids(plane, len(q))
    sd = np.broadcast_to(np.asarray(noise, float), q.shape)
    ref = np.broadcast_to(np.asarray(reference_noise, float), (12, 5))
    common = _planes(common_sd_adc, "common_sd_adc")
    scale = _planes(noise_scale, "noise_scale")
    shift = _planes(offset_adc, "offset_adc")
    if (common < 0).any() or any(
        not np.isfinite(x).all() or np.any(x <= 0) for x in (sd, ref, scale)
    ):
        raise ValueError("Positive noise scales and nonnegative common noise are required")
    device = torch.device(device)

    def tensor(x):
        return torch.tensor(x, dtype=torch.float64, device=device)

    def cdf(x):
        return 0.5 * torch.erfc(-x / math.sqrt(2))

    def uniform_nodes(n):
        t, w = leggauss(n)
        return tensor((t + 1) / 2), tensor(w / 2)

    logpdf, logsf, quantile = _landau_functions(torch, device)
    grid, weight = map(tensor, _offset_rule(192))
    selection_grid, selection_weights = map(tensor, _offset_rule(48))
    gaussian, gaussian_weights = map(tensor, _normal_nodes(32))
    shared, shared_weights = map(tensor, _normal_nodes(7))
    amp_nodes, amp_weights = uniform_nodes(32)
    seed_nodes, seed_weights = uniform_nodes(12)
    implants = tensor(np.arange(-5, 6))
    fractions = tensor(np.bincount(ids.astype(int), minlength=12) / len(q))
    offset = tensor(shift)
    reference = tensor(ref)
    local_noise = tensor(ref * scale[:, None])
    common_noise = tensor(common)
    signals = tensor(q - shift[ids, None])
    sigmas = tensor(sd * scale[ids, None])
    inv = 1 / sigmas.square()
    variance = tensor(common[ids] ** 2)
    factor = variance / (1 + variance * inv.sum(-1))
    iq = signals * inv - (factor * (signals * inv).sum(-1))[:, None] * inv
    norm = (signals * iq).sum(-1)
    logdet = 2 * torch.log(sigmas).sum(-1) + torch.log1p(variance * inv.sum(-1))

    def response(x, par):
        lower = ((implants - 0.5) * PITCH_MM - x[:, None]) / (par[0] / 1000)
        upper = ((implants + 0.5) * PITCH_MM - x[:, None]) / (par[0] / 1000)
        c = cdf(upper) - cdf(lower)
        return c[:, 1::2] + par[1] * (c[:, :-1:2] + c[:, 2::2])

    def threshold_term(par, planes):
        # The signal is integrated over position, positive Landau amplitude,
        # common noise, and seed charge above threshold, in that order of axes.
        prob = logsf(_LANDAU_MODE - par[2] / par[3])
        p = -torch.expm1(prob) + torch.exp(prob) * amp_nodes
        amplitude = par[2] + par[3] * (quantile(p) - _LANDAU_MODE)
        r = response(selection_grid, par)
        shift = offset[planes, None] + common_noise[planes, None] * shared
        mu = (
            r[None, :, None, None, :] * amplitude[None, None, :, None, None]
            + shift[:, None, None, :, None]
        )
        sd = local_noise[planes, None, None, None, :]
        ref = reference[planes, None, None, None, :]
        low = cdf((4 * ref[..., 2] - mu[..., 2]) / sd[..., 2])
        tail = (1 - low).clamp(min=1e-15)
        u = low[..., None] + tail[..., None] * seed_nodes
        z = math.sqrt(2) * torch.erfinv((2 * u - 1).clamp(-1 + 1e-14, 1 - 1e-14))
        seed = mu[..., 2, None] + sd[..., 2, None] * z
        accepted = tail[..., None]
        for k, outer in ((1, 0), (3, 4)):
            below = cdf((1.5 * ref[..., k] - mu[..., k]) / sd[..., k])
            lower_seed = cdf((seed - mu[..., k, None]) / sd[..., k, None])
            closed = cdf((1.5 * ref[..., outer] - mu[..., outer]) / sd[..., outer])
            accepted = accepted * (
                below[..., None] + (lower_seed - below[..., None]).clamp(min=0) * closed[..., None]
            )
        selected = (((accepted @ seed_weights) @ shared_weights) @ amp_weights) @ selection_weights
        return torch.log(selected.clamp(min=1e-12)) @ fractions[planes]

    def window_term(par, block):
        r = response(grid, par)
        iv = inv[block]
        precision = iv @ r.square().T - factor[block, None] * (iv @ r.T).square()
        precision = precision.clamp(min=1e-10)
        linear = iq[block] @ r.T
        a = (linear / precision)[..., None] + precision.rsqrt()[..., None] * gaussian
        y = (a.clamp(min=0) - par[2]) / par[3] + _LANDAU_MODE
        density = logpdf(y) - torch.log(par[3]) - logsf(_LANDAU_MODE - par[2] / par[3])
        logs = torch.where(a > 0, density, -1e6)
        integral = torch.logsumexp(logs + torch.log(gaussian_weights), -1)
        loglike = (
            -0.5 * (norm[block, None] - linear.square() / precision)
            - 0.5 * logdet[block, None]
            - 2 * math.log(2 * math.pi)
            - 0.5 * torch.log(precision)
            + integral
        )
        return -torch.logsumexp(loglike + torch.log(weight), -1).sum() / len(q)

    def objective(parameters):
        par = tensor(parameters).requires_grad_(True)
        total = tensor(0.0)
        # Each term has an independent graph. Backpropagate before starting
        # the next block so memory stays bounded as the sample grows.
        for start in range(0, 12, 3):
            loss = threshold_term(par, slice(start, start + 3))
            loss.backward()
            total += loss.detach()
        for start in range(0, len(q), batch_size):
            loss = window_term(par, slice(start, start + batch_size))
            loss.backward()
            total += loss.detach()
        return float(total), par.grad.detach().cpu().numpy()

    return objective


def fit_charge_torch(
    adc,
    noise,
    plane,
    *,
    initial,
    reference_noise,
    common_sd_adc=0.0,
    offset_adc=0.0,
    noise_scale=1.0,
    device="cuda",
    batch_size=128,
):
    """Fit the same four signal parameters as fit_charge with automatic derivatives.

    Pass one initial four-vector per call. ADC windows, noise, plane and the
    reference noise have the same units and ordering as in fit_charge.
    Set device="cpu" to exercise this backend without a CUDA device.
    """
    initial = np.asarray(initial, float)
    if initial.shape != (4,) or not np.all((initial >= _BOUNDS[:, 0]) & (initial <= _BOUNDS[:, 1])):
        raise ValueError("Initial parameters must be inside the four model bounds")
    objective = _make_objective(
        adc,
        noise,
        plane,
        reference_noise,
        common_sd_adc,
        offset_adc,
        noise_scale,
        device,
        batch_size,
    )

    def value_and_grad(x):
        loss, grad = objective(x * _UNITS)
        return loss, grad * _UNITS

    result = minimize(
        value_and_grad,
        initial / _UNITS,
        method="L-BFGS-B",
        jac=True,
        bounds=_BOUNDS / _UNITS[:, None],
        options=dict(ftol=1e-11, gtol=1e-5, maxiter=100, maxls=30),
    )
    if not result.success:
        raise RuntimeError(f"Charge fit did not converge ({result.message})")
    return result.x * _UNITS
