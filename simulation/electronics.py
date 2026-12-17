"""Floating-strip capacitance, shaping and serial readout.

Units are pF, microseconds and megohms. The output is a signed, unquantized
expectation in ADC counts, without pedestal or random noise. The circuit is
an effective linear model with finite edges and identical bias resistors.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.linalg import eigh, expm

N_IMPLANT, N_CHANNEL, N_CHIP = 767, 384, 6
GAIN_ADC_PER_ELECTRON = 0.0021
BACKPLANE_PF = 3.418696926078508
COUPLING_PF = 508.0
INPUT_PF = 5.0
# Pair capacitance vs. implant separation (1..15 pitches).
MUTUAL_PF = (
    3.1102055146406076,
    0.5305313989456113,
    0.1471681924705548,
    0.04580876679169969,
    0.014759817501285227,
    0.004808043573972567,
    0.0015717677451857267,
    0.0005144045646371114,
    0.0001684156679726658,
    5.514600086474922e-05,
    1.8058328195140873e-05,
    5.915433447047799e-06,
    1.943571265199151e-06,
    6.563273837290013e-07,
    2.756270746613882e-07,
)
BIAS_MOHM = 43.0
INPUT_TAU_US = 0.650
PEAK_US = 6.5
INJECTION_US = 0.080


def chip_gains():
    """Optional 12-plane by six-chip aggregate response map."""
    return np.loadtxt(Path(__file__).parent / "config/relative_gain.csv", delimiter=",")


def _shaped_mode(rate, hold):
    """Convolve exp(-rate*t) with unit-peak CR-RC shaping at the hold time."""
    x = (rate - 1 / PEAK_US) * hold
    phi = np.empty_like(x)
    small = abs(x) < 1e-3
    y = x[small]
    phi[small] = 0.5 - y / 6 + y**2 / 24 - y**3 / 120 + y**4 / 720 - y**5 / 5040
    phi[~small] = (x[~small] + np.expm1(-x[~small])) / x[~small] ** 2
    return np.exp(1 - hold / PEAK_US) / PEAK_US * hold**2 * phi


@lru_cache(maxsize=1)
def shaped_transfer():
    """Readout charge for a unit pulse on each implant before chip gain."""
    n, m = N_IMPLANT, N_CHANNEL
    matrix = np.zeros((n + m, n + m))
    diag = np.full(n, BACKPLANE_PF)
    diag[::2] += COUPLING_PF
    for distance, c in enumerate(MUTUAL_PF, 1):
        k = np.arange(n - distance)
        matrix[k, k + distance] = matrix[k + distance, k] = -c
        diag[:-distance] += c
        diag[distance:] += c
    np.fill_diagonal(matrix[:n, :n], diag)
    ports = np.arange(m)
    matrix[n + ports, n + ports] = COUPLING_PF + INPUT_PF
    matrix[2 * ports, n + ports] = matrix[n + ports, 2 * ports] = -COUPLING_PF

    # Set the amplifier resistance from the central port's driving-point capacitance.
    mid = 2 * (m // 2)
    inverse = np.linalg.inv(matrix[:n, :n])
    ceff = COUPLING_PF + INPUT_PF - COUPLING_PF**2 * inverse[mid, mid]
    conductance = ceff / INPUT_TAU_US
    g = np.r_[np.full(n, 1 / BIAS_MOHM), np.full(m, conductance)]
    rates, modes = eigh(np.diag(g), matrix, driver="gvd")
    if rates.min() <= 0:
        raise ArithmeticError("Nonpositive circuit decay rate")

    # Uniform 80 ns injection and synchronous hold. Average in the mode basis.
    nodes, weights = np.polynomial.legendre.leggauss(8)
    factors = sum(
        0.5 * w * _shaped_mode(rates, PEAK_US - 0.5 * INJECTION_US * (x + 1))
        for x, w in zip(nodes, weights, strict=True)
    )
    transfer = (modes[n:] * (factors * conductance)) @ modes[:n].T
    transfer.setflags(write=False)
    return transfer


@lru_cache(maxsize=1)
def driver():
    """Exact sampled response of a second-order serial driver, reset per chip."""
    omega, damping, dt = 1 / 0.2, 0.7, 1.0
    a = np.array([[0.0, 1.0], [-(omega**2), -2 * damping * omega]])
    ad = expm(a * dt)
    state = np.linalg.solve(a, (ad - np.eye(2)) @ [0.0, omega**2])
    h = np.zeros(64)
    for j in range(len(h)):
        h[j] = state[0]
        state = ad @ state
    row, col = np.indices((64, 64))
    result = np.kron(np.eye(N_CHIP), np.tril(h[row - col]))
    result.setflags(write=False)
    return result


def noiseless_adc(implants, relative_gain=None):
    """Convert (N,12,767) collected electrons to (N,12,384) ADC counts.

    Optional per-chip gains have shape (12,6). Negative samples from the
    causal driver are physical outputs of the model and must be retained.
    """
    q = np.asarray(implants, dtype=float)
    if q.ndim != 3 or q.shape[1:] != (12, N_IMPLANT):
        raise ValueError("Expected (events,12,767) implant charges")
    if not np.isfinite(q).all() or np.min(q, initial=0) < 0:
        raise ValueError("Implant charges must be finite and nonnegative")
    gains = (
        np.ones((12, N_CHIP)) if relative_gain is None else np.asarray(relative_gain, dtype=float)
    )
    if gains.shape != (12, N_CHIP) or not np.isfinite(gains).all() or (gains <= 0).any():
        raise ValueError("Expected positive finite gains with shape (12,6)")
    held = (q @ shaped_transfer().T) * gains.repeat(64, axis=1)
    return (held @ driver().T) * GAIN_ADC_PER_ELECTRON
