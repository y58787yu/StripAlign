"""Conditional four-parameter likelihood for supplied five-channel windows.

The caller provides a separate sample of selected windows and the electronics
model. The selection probability here normalizes the likelihood analytically
over the local threshold conditions. It does not select or change events.
"""

from functools import lru_cache

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import minimize
from scipy.special import logsumexp, ndtr, ndtri
from scipy.stats import landau

from ._charge import _LANDAU_MODE, PITCH_MM, _fractions, _log_windows, _normal_nodes
from .response import _planes

_BOUNDS = np.array([[1, 40], [0.10, 0.55], [20, 100], [2, 35]], dtype=float)
_UNITS = np.array([10.0, 0.3, 50.0, 8.0])


@lru_cache(maxsize=2)
def _offset_rule(order):
    """Uniform offset in [-2p, 2p] resolved at the implant boundaries."""
    edges = PITCH_MM * np.array([-2.0, -1.5, -0.5, 0.5, 1.5, 2.0])
    mid = (edges[:-1] + edges[1:]) / 2
    half = np.diff(edges) / 2
    x, w = leggauss(order)
    grid = mid[:, None] + half[:, None] * x
    weights = half[:, None] * w / (4 * PITCH_MM)
    return grid.ravel(), weights.ravel()


def _selection(charge, electronics):
    """Probability of an accepted local window for one electronics setting."""
    spread, sharing, mpv, scale = charge
    ref = electronics[:5]
    offset, common, noise_scale = electronics[5:]
    sigma = ref * noise_scale
    grid, w_grid = _offset_rule(48)
    response = _fractions(grid, spread, sharing)
    x, w_amp = leggauss(32)
    p0 = landau.cdf(_LANDAU_MODE - mpv / scale)
    amplitude = mpv + scale * (landau.ppf(p0 + (1 - p0) * (x + 1) / 2) - _LANDAU_MODE)
    if common == 0:
        z, w_noise = np.zeros(1), np.ones(1)
    else:
        z, w_noise = _normal_nodes(7)
    mu = (
        response[:, None, None, :] * amplitude[None, :, None, None]
        + offset
        + common * z[None, None, :, None]
    )
    # Integrate the seed charge conditional on exceeding its threshold.
    lower = ndtr((4 * ref[2] - mu[..., 2]) / sigma[2])
    tail = np.maximum(1 - lower, 1e-15)
    node, w_seed = leggauss(12)
    quantile = lower[..., None] + tail[..., None] * ((node + 1) / 2)
    seed = mu[..., 2, None] + sigma[2] * ndtri(np.clip(quantile, 5e-15, 1 - 5e-15))
    prob = tail[..., None]
    for neighbour, outer in ((1, 0), (3, 4)):
        below = ndtr((1.5 * ref[neighbour] - mu[..., neighbour]) / sigma[neighbour])
        below_seed = ndtr((seed - mu[..., neighbour, None]) / sigma[neighbour])
        closed = ndtr((1.5 * ref[outer] - mu[..., outer]) / sigma[outer])
        prob = prob * (
            below[..., None] + np.maximum(below_seed - below[..., None], 0) * closed[..., None]
        )
    return float(w_grid @ (((prob @ (w_seed / 2)) @ w_noise) @ (w_amp / 2)))


def _objective(charge, q, noise, common, settings, counts):
    """Mean negative log likelihood, including the local selection denominator."""
    grid, w = _offset_rule(192)
    selection = np.array([_selection(charge, row) for row in settings])
    total = counts @ np.log(np.maximum(1e-12, selection))
    mpv, scale = charge[2:]
    # Restore the constants that cancel from the per-hit offset density.
    norm = np.log(scale) + landau.logsf(_LANDAU_MODE - mpv / scale)
    logdet = 2 * np.log(noise).sum(axis=1) + np.log1p(common**2 * (1 / noise**2).sum(axis=1))
    total += len(q) * (norm + 2 * np.log(2 * np.pi)) + 0.5 * logdet.sum()
    log_w = np.log(w)
    for _, log_likelihood in _log_windows(charge, q, noise, common, grid):
        total -= logsumexp(log_likelihood + log_w, axis=1).sum()
    if not np.isfinite(total):
        raise ArithmeticError("Unresolved charge likelihood. Check window and noise units.")
    return float(total / len(q))


def fit_charge(
    adc,
    noise,
    plane,
    *,
    initial,
    reference_noise,
    common_sd_adc=0.0,
    offset_adc=0.0,
    noise_scale=1.0,
):
    """Estimate (spread_um, sharing_per_side, amplitude_mpv_adc, scale_adc).

    Supply M accepted single- and multi-strip windows in ADC units (M, 5),
    positive channel noise broadcastable to that shape and integer plane
    indices (M,). Supply typical noise broadcastable to (12, 5) for the
    local selection integral. Other electronics inputs may be scalars or
    vectors of length 12. No track positions are used.

    This CPU implementation uses bounded L-BFGS-B with numerical gradients.
    For a known response, pass the parameters directly to build_response.
    """
    adc = np.asarray(adc, float)
    plane = np.asarray(plane)
    if adc.ndim != 2 or adc.shape[1] != 5 or not len(adc) or not np.isfinite(adc).all():
        raise ValueError("Expected a nonempty array of finite five-channel windows")
    if (
        plane.shape != (len(adc),)
        or plane.dtype.kind not in "iu"
        or ((plane < 0) | (plane > 11)).any()
    ):
        raise ValueError("Provide one integer plane index in [0, 11] per window")
    ref = np.broadcast_to(np.asarray(reference_noise, float), (12, 5))
    noise = np.broadcast_to(np.asarray(noise, float), adc.shape)
    offset = _planes(offset_adc, "offset_adc")
    common = _planes(common_sd_adc, "common_sd_adc")
    scale = _planes(noise_scale, "noise_scale")
    if np.any(common < 0) or any(
        not np.isfinite(a).all() or np.any(a <= 0) for a in (ref, noise, scale)
    ):
        raise ValueError("Expected positive noise scales and nonnegative common noise")
    initial = np.asarray(initial, float)
    if initial.shape != (4,) or not np.all((initial >= _BOUNDS[:, 0]) & (initial <= _BOUNDS[:, 1])):
        raise ValueError("Initial parameters must be inside the four model bounds")
    settings = np.column_stack((ref, offset, common, scale))
    settings, counts = np.unique(settings[plane], axis=0, return_counts=True)
    args = (adc - offset[plane, None], noise * scale[plane, None], common[plane], settings, counts)
    result = minimize(
        lambda y: _objective(y * _UNITS, *args),
        initial / _UNITS,
        method="L-BFGS-B",
        bounds=_BOUNDS / _UNITS[:, None],
        options=dict(ftol=1e-11, gtol=1e-5, maxiter=100, maxls=30, eps=1e-7),
    )
    if not result.success:
        raise RuntimeError(f"Charge fit did not converge ({result.message})")
    return result.x * _UNITS
