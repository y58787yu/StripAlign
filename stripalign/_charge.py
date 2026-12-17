"""Five-channel charge likelihood and the missing-window single-strip response."""

import numpy as np
from numpy.polynomial.hermite import hermgauss
from numpy.polynomial.legendre import leggauss
from scipy.special import logsumexp, ndtr
from scipy.stats import landau

PITCH_MM = 0.121  # Implant pitch. Readout strips are two implants apart.
GRID_MM = (np.arange(512) + 0.5) * (2 * PITCH_MM / 512) - PITCH_MM
_LANDAU_MODE = -0.42931453626566163  # Mode of scipy.stats.landau at unit scale.


def _fractions(x, spread_um, sharing):
    """Five readout responses in channel order, with floating-strip charge sharing."""
    j = np.arange(-5, 6)
    sigma = spread_um * 1e-3
    upper = ((j + 0.5) * PITCH_MM - x[:, None]) / sigma
    lower = ((j - 0.5) * PITCH_MM - x[:, None]) / sigma
    collected = ndtr(upper) - ndtr(lower)
    return collected[:, 1::2] + sharing * (collected[:, :-1:2] + collected[:, 2::2])


def _normal_nodes(order):
    x, w = hermgauss(order)
    return np.sqrt(2) * x, w / np.sqrt(np.pi)


def _log_windows(charge, q, noise, common_sd, grid):
    """Integrate the unknown positive amplitude on a grid of crossing offsets.

    Inputs are centred five-channel windows, their independent standard
    deviations and the common noise standard deviation for each hit.
    """
    spread, sharing, mpv, scale = charge
    response = _fractions(grid, spread, sharing)
    nodes, weights = _normal_nodes(32)

    for first in range(0, len(q), 64):
        block = slice(first, first + 64)
        # Inverse of diag(noise**2) + common_sd**2 * 11^T.
        inv = 1 / noise[block] ** 2
        common = common_sd[block, None] ** 2
        coef = common / (1 + common * inv.sum(axis=1, keepdims=True))
        iq = q[block] * inv
        iq -= coef * inv * iq.sum(axis=1, keepdims=True)
        alpha = inv @ (response.T**2) - coef * (inv @ response.T) ** 2
        alpha = np.maximum(alpha, 1e-12)
        beta = iq @ response.T
        gamma = (q[block] * iq).sum(axis=1, keepdims=True)

        # Complete the square in amplitude and integrate with Gauss-Hermite
        # quadrature. Return the offset-dependent terms for each window.
        amp = (beta / alpha)[..., None] + nodes / np.sqrt(alpha)[..., None]
        z = (amp - mpv) / scale + _LANDAU_MODE
        log_density = landau.logpdf(z)
        log_density[amp <= 0] = -np.inf
        log_likelihood = -0.5 * (gamma - beta**2 / alpha + np.log(alpha))
        log_likelihood += logsumexp(log_density + np.log(weights), axis=-1)
        yield block, log_likelihood


def adc_mass(charge, q, noise, common_sd):
    """Normalize the offset weights for each individual strip measurement."""
    mass = np.empty((len(q), len(GRID_MM)))
    for block, log_likelihood in _log_windows(charge, q, noise, common_sd, GRID_MM):
        normaliser = logsumexp(log_likelihood, axis=1, keepdims=True)
        if not np.isfinite(normaliser).all():
            raise ValueError(
                "Unresolved amplitude integral. Check ADC units and charge parameters."
            )
        mass[block] = np.exp(log_likelihood - normaliser)
    return mass


def correlated_mass(charge, q, noise, plane, mean, covariance, coupling):
    """Marginalize the amplitude using the measured five-channel noise model.

    Standardizing each channel by its noise leaves a plane-specific covariance.
    For a given response row r, the amplitude-dependent exponent is quadratic
    with precision r C^-1 r^T and linear term r C^-1 q. The omitted signal-only
    term is constant across candidate positions for a given window.
    """
    spread, sharing, mpv, scale = charge
    base = _fractions(GRID_MM, spread, sharing)
    nodes, weights = _normal_nodes(32)
    log_weights = np.log(weights)
    mass = np.empty((len(plane), len(GRID_MM)))
    inverse = np.linalg.inv(covariance)
    for j in np.unique(plane):
        response = base.copy()
        # A stronger central signal changes the expected +1 signal. Do not
        # subtract the observed, noisy seed value from the measured neighbour.
        response[:, 3] += coupling[j] * base[:, 2]
        ids = np.flatnonzero(plane == j)
        for start in range(0, len(ids), 64):
            i = ids[start : start + 64]
            signal = q[i] / noise[i] - mean[j]
            r = response[None, :, :] / noise[i, None, :]
            rc = r @ inverse[j]
            precision = np.maximum(np.einsum("bik,bik->bi", rc, r), 1e-12)
            linear = np.einsum("bik,bk->bi", rc, signal)
            amp = linear[..., None] / precision[..., None] + nodes / np.sqrt(precision[..., None])
            z = (amp - mpv) / scale + _LANDAU_MODE
            logp = landau.logpdf(z)
            logp[amp <= 0] = -np.inf
            scores = 0.5 * (linear**2 / precision - np.log(precision))
            scores += logsumexp(logp + log_weights, axis=-1)
            norm = logsumexp(scores, axis=1, keepdims=True)
            if not np.isfinite(norm).all():
                raise ValueError(
                    "Unresolved ADC amplitude integral. Check amplitude and noise units."
                )
            mass[i] = np.exp(scores - norm)
    return mass


def selection_profile(charge, reference_noise, noise_scale, common_sd, offset):
    """Plane-specific single-strip selection probability for unavailable windows.

    The central strip exceeds four noise units and the two immediate neighbours
    remain below 1.5. Integrate independent noise analytically and use
    quadrature for the positive amplitude and the common noise.
    """
    spread, sharing, mpv, scale = charge
    edges = np.linspace(-PITCH_MM, PITCH_MM, 97)
    x = (edges[:-1] + edges[1:]) / 2
    response = _fractions(x, spread, sharing)

    t, w = leggauss(32)
    p0 = landau.cdf(_LANDAU_MODE - mpv / scale)
    amp = mpv + scale * (landau.ppf(p0 + (1 - p0) * (t + 1) / 2) - _LANDAU_MODE)
    z, weights = _normal_nodes(7)
    shift = offset[:, None] + common_sd[:, None] * z
    prob = np.ones((len(offset), len(x), len(amp), len(z)))
    for k, threshold, direction in ((2, 4.0, 1), (1, 1.5, -1), (3, 1.5, -1)):
        limit = threshold * reference_noise[:, k]
        sd = noise_scale * reference_noise[:, k]
        mean = response[None, :, k, None, None] * amp[None, None, :, None]
        mean = mean + shift[:, None, None, :]
        prob *= ndtr(direction * (mean - limit[:, None, None, None]) / sd[:, None, None, None])

    return edges, (prob @ weights) @ (w / 2)


def fallback_mass(charge, reference_noise, noise_scale, common_sd, offset):
    """Map the single-strip selection profile to the position grid."""
    edges, selection = selection_profile(charge, reference_noise, noise_scale, common_sd, offset)
    indices = np.searchsorted(edges, GRID_MM, side="right") - 1
    return selection[:, indices]
