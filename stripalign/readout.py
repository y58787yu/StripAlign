"""Digitize a 12-plane telescope and reconstruct connected strip clusters.

ADC arrays have axes (event, plane, readout channel). The common-mode
estimate for cluster membership is distinct from the masked estimate used
to infer a position from the five channels surrounding a single-strip hit.
"""

import json
from importlib.resources import files

import numpy as np
from scipy.linalg import toeplitz

from .electronics import extract_windows, load_response
from .response import build_response


def _frames(values, name):
    a = np.asarray(values)
    if a.ndim != 3 or a.shape[1:] != (12, 384) or not len(a):
        raise ValueError(f"{name} must have shape (N, 12, 384), N > 0")
    return a


def load_readout():
    """Return independent arrays of reference calibration constants in ADC units."""
    p = files(__package__).joinpath("config", "readout.json")
    return {k: np.asarray(v, float) for k, v in json.loads(p.read_text(encoding="utf8")).items()}


def _matrix_root(cov):
    vals, vec = np.linalg.eigh(cov)
    if not np.isfinite(vals).all() or np.min(vals) < -1e-8:
        raise ValueError("Expected a positive semidefinite covariance")
    return vec * np.sqrt(np.maximum(vals, 0.0))[..., None, :]


def fit_background(background_adc, noise_adc):
    """Summarize centred, signal-free frames for parametric digitization.

    Use a separate calibration set. Chip means have a joint 72-dimensional
    covariance. For the within-chip signal, pool normalized autocovariances
    by plane and taper them over eight channels. Fit a finite-variance
    Student distribution to the fourth moment, robust to extreme glitches.
    The function returns aggregate model coefficients only.
    """
    x = _frames(background_adc, "background_adc").astype(float)
    if len(x) < 100 or not np.isfinite(x).all():
        raise ValueError("At least 100 complete background frames are required")
    noise = np.broadcast_to(np.asarray(noise_adc, float), (12, 384)).reshape(12, 6, 64)
    if not np.isfinite(noise).all() or np.any(noise <= 0):
        raise ValueError("Invalid noise model")
    x = x.reshape(len(x), 12, 6, 64)
    common = x.mean(-1)
    cov = np.cov(common.reshape(len(x), 72), rowvar=False)
    v = (x - common[..., None]) / noise
    v -= v.mean(axis=0)
    scale = np.sqrt(np.mean(v * v, axis=(0, 3)))
    if np.any(scale == 0):
        raise ValueError("Degenerate chip noise")
    v /= scale[..., None]
    r = np.ones((12, 9))
    for lag in range(1, 9):
        r[:, lag] = np.mean(v[..., :-lag] * v[..., lag:], axis=(0, 2, 3)) * (1 - lag / 9)
    k = np.mean(np.clip(v, -9, 9) ** 4, axis=(0, 2, 3)) - 3
    dof = 4 + 6 / np.clip(k, 0.03, 4)
    return dict(chip_cov_adc2=cov, channel_scale=scale, lag_correlation=r, tail_dof=dof)


def sample_background(n, calibration, rng):
    """Generate new, centred noise frames. No recorded waveforms are used."""
    if n <= 0:
        raise ValueError("A positive frame count is required")
    cfg = calibration
    cov = np.asarray(cfg["chip_cov_adc2"])
    lag = np.asarray(cfg["lag_correlation"])
    dof = np.asarray(cfg["tail_dof"])
    if cov.shape != (72, 72) or lag.shape != (12, 9) or dof.shape != (12,) or np.any(dof <= 2):
        raise ValueError("Invalid chip covariance, local correlations or degrees of freedom")
    cc = np.stack([toeplitz(np.pad(r, (0, 64 - len(r)))) for r in lag])
    # Subtracting a chip mean removes a small amount of variance. Account
    # for it before drawing the correlated component.
    cov0 = (
        cc - cc.mean(1, keepdims=True) - cc.mean(2, keepdims=True) + cc.mean((1, 2), keepdims=True)
    )
    rms = np.sqrt(cov0.trace(axis1=1, axis2=2) / 64)
    shape = _matrix_root(cc) / rms[:, None, None]
    shared = (rng.standard_normal((n, 72)) @ _matrix_root(cov).T).reshape(n, 12, 6)
    noise = np.asarray(cfg["noise_adc"]).reshape(12, 6, 64)
    scale = noise * np.asarray(cfg["channel_scale"])[..., None]
    frames = np.empty((n, 12, 6, 64))
    for p in range(12):
        # Use a Cholesky factor to keep the tails local in channel order.
        a = rng.standard_t(dof[p], size=(n * 6, 64)) * np.sqrt(1 - 2 / dof[p])
        try:
            factor = np.linalg.cholesky(cc[p]) / rms[p]
        except np.linalg.LinAlgError:
            factor = shape[p]
        y = (a @ factor.T).reshape(n, 6, 64) * scale[p]
        frames[:, p] = y - y.mean(-1, keepdims=True) + shared[:, p, :, None]
    return frames.reshape(n, 12, 384)


def digitize(signal_adc, calibration, *, rng=None, background_adc=None):
    """Combine signal, pedestal and exactly one noise source, then quantize.

    Supply a Generator for the parametric mode or matched centred background
    frames of the same shape for measured-noise replay. Background frames
    already contain common-mode noise. Never filter or smear them again.
    """
    signal = _frames(signal_adc, "signal_adc")
    if (rng is None) == (background_adc is None):
        raise ValueError("Supply either rng or background_adc, exclusively")
    if rng is not None:
        background_adc = sample_background(len(signal), calibration, rng)
    if np.shape(background_adc) != signal.shape:
        raise ValueError("Background and signal shapes must match exactly")
    values = signal + background_adc + calibration["pedestal_adc"]
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite digitizer input")
    return np.clip(np.rint(values), 0, 4095).astype(np.uint16)


def conventional_signals(raw_adc, calibration, valid=True):
    """Apply the original 2-sigma chip common-mode filter before clustering.

    Process one contiguous acquisition at a time. For fewer than 16 accepted
    channels, carry forward the preceding estimate. Leading gaps use the
    first valid estimate. A chip without any estimate remains masked.
    """
    raw = _frames(raw_adc, "raw_adc")
    x = raw - np.asarray(calibration["pedestal_adc"], float)
    ok = np.broadcast_to(valid, raw.shape) & np.isfinite(x)
    sd = np.asarray(calibration["noise_adc"], float)
    if not np.all(np.isfinite(sd) & (sd > 0)):
        raise ValueError("Invalid channel noise")
    ref = ok & (np.abs(x) < 2 * sd)
    shape = (len(x), 12, 6, 64)
    n = ref.reshape(shape).sum(-1)
    mean = np.where(ref, x, 0.0).reshape(shape).sum(-1) / np.maximum(1, n)
    good = n >= 16
    index = np.maximum.accumulate(np.where(good, np.arange(len(x))[:, None, None], -1), axis=0)
    index = np.where(index < 0, good.argmax(axis=0), index)
    common = np.take_along_axis(mean, index, axis=0)
    common[:, ~good.any(0)] = np.nan
    q = x - np.repeat(common, 64, axis=-1) + calibration["cluster_offset_adc"]
    return np.where(ok, q, np.nan)


def find_clusters(q, noise_adc):
    """Return flat candidate columns in (event, plane, left edge) order.

    Seed and neighbour cuts are strict (>4 and >1.5 channel noise). All
    strips in a connected run contribute to the association centroid.
    For the conventional coordinate use the peak and its larger adjacent
    member (a single strip contributes only its centre).
    centroid_mm starts at zero. In u_mm readout 0 is at -46.343 mm. The coordinate increases with strip index.
    """
    q = _frames(q, "q")
    noise = np.broadcast_to(noise_adc, q.shape)
    if np.any(~np.isfinite(noise) | (noise <= 0)):
        raise ValueError("Each channel requires a positive, finite noise scale")
    hot = q > 1.5 * noise
    seeds = q > 4 * noise
    seen = {}
    found = []
    for ev, pl, seed in zip(*np.where(seeds), strict=True):
        if seed <= seen.get((ev, pl), -1):
            continue
        left = right = seed
        while left and hot[ev, pl, left - 1]:
            left -= 1
        while right < 383 and hot[ev, pl, right + 1]:
            right += 1
        seen[ev, pl] = right
        a = q[ev, pl, left : right + 1]
        if np.max(a) > q[ev, pl, seed]:
            seed = left + np.argmax(a)
        total = float(sum(a))
        centre = seed if left == right else sum((left + i) * v for i, v in enumerate(a)) / total
        coordinate = float(seed)
        if left != right:
            second = seed + 1 if seed == left else seed - 1
            if left < seed < right and q[ev, pl, seed + 1] >= q[ev, pl, seed - 1]:
                second = seed + 1
            v = q[ev, pl, second]
            coordinate += (second - seed) * v / (v + q[ev, pl, seed])
        found.append(
            (
                ev,
                pl,
                seed,
                right - left + 1,
                total,
                q[ev, pl, seed] / noise[ev, pl, seed],
                -46.343 + coordinate * 0.242,
                left,
                right,
                centre * 0.242,
            )
        )
    fields = (
        "event",
        "plane",
        "seed",
        "size",
        "charge_adc",
        "seed_sn",
        "u_mm",
        "left",
        "right",
        "centroid_mm",
    )
    a = np.asarray(found, dtype=float).reshape(-1, len(fields))
    return {
        k: (
            a[:, i]
            if k in ("charge_adc", "seed_sn", "u_mm", "centroid_mm")
            else a[:, i].astype(int)
        )
        for i, k in enumerate(fields)
    }


def select_through(candidates, n_events, *, max_std_mm=1.0):
    """Return row indices into a flat cluster table, or a row of -1 if rejected.

    Fit all candidates in each projection. Keep the nearest centroid per
    plane, then apply the spread cut to the conventional positions.
    """
    from .geometry import ZS

    selected = np.full((n_events, 12), -1, int)
    event, plane = candidates["event"], candidates["plane"]
    full, u = candidates["centroid_mm"], candidates["u_mm"]
    if not (np.isfinite(full).all() and np.isfinite(u).all() and max_std_mm > 0):
        raise ValueError("Check positions and maximum track spread")
    parts = np.split(
        np.argsort(event, kind="stable"), np.cumsum(np.bincount(event, minlength=n_events))[:-1]
    )
    for i, rows in enumerate(parts):
        if len(rows) < 12 or len(np.unique(plane[rows])) < 12:
            continue
        best = np.full(12, -1, int)
        for parity in (0, 1):
            ix = rows[plane[rows] % 2 == parity]
            z = ZS[plane[ix]]
            distance = np.abs(full[ix] - np.polyval(np.polyfit(z, full[ix], 1), z))
            for j in range(parity, 12, 2):
                loc = np.flatnonzero(plane[ix] == j)
                best[j] = ix[loc[np.argmin(distance[loc])]]
            x = u[best[parity::2]]
            z = ZS[parity::2]
            if np.std(x - np.polyval(np.polyfit(z, x, 1), z)) > max_std_mm:
                break
        else:
            selected[i] = best
    return selected


def _pilot_fold(ids):
    """Deterministic event split, independent of hit and truth values."""
    x = np.asarray(ids, np.uint64) + np.uint64(117)
    x = (x ^ (x >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> 27)) * np.uint64(0x94D049BB133111EB)
    return ((x ^ (x >> 31)) % 4) == 0


def alignment_split(candidates, event_id, *, training=1000, evaluation=1000):
    """Separate a pilot, through-going fit, partial fit and evaluation sample.

    The first training + evaluation complete tracks are reserved in acquisition
    order. The pilot uses one hash fold within training. Additional partial
    tracks must have at least three unique measurements per view, all
    omission slopes above tan(8 degrees) and residual magnitudes below one
    readout pitch. No event selected for evaluation can enter either fit.
    """
    from .conventional import _fit_omissions
    from .geometry import fit_soft

    ids = np.asarray(event_id)
    if ids.ndim != 1 or ids.dtype.kind not in "iu" or len(np.unique(ids)) != len(ids):
        raise ValueError("Expected one distinct integer ID per trigger")
    selected = select_through(candidates, len(ids))
    full = np.flatnonzero(selected[:, 0] >= 0)
    if min(training, evaluation) < 1 or len(full) < training + evaluation:
        raise ValueError(f"Insufficient full tracks ({len(full)}) for the requested split")
    train, test = full[:training], full[training : training + evaluation]
    pilot = _pilot_fold(ids)
    pilot_rows = train[pilot[train]]
    through = train[~pilot[train]]
    if min(len(through), len(pilot_rows)) < 4:
        raise ValueError("Too few training tracks for the pilot fold")
    bank = np.full_like(selected, -1)
    e, p = candidates["event"], candidates["plane"]
    count = np.zeros_like(selected)
    np.add.at(count, (e, p), 1)
    unique = count == 1
    bank[e, p] = np.arange(len(e))
    bank[~unique] = -1
    ok = (
        (unique[:, ::2].sum(1) >= 3) & (unique[:, 1::2].sum(1) >= 3) & (unique.sum(1) < 12) & ~pilot
    )
    ok[train] = False
    ok[test] = False
    partial = np.flatnonzero(ok)
    if len(partial):
        coords = candidates["u_mm"]
        start = coords[selected[pilot_rows]]
        g = fit_soft(dict(u=start, mask=np.ones_like(start, bool)))["geometry"]
        m = unique[partial]
        x = np.where(m, coords[bank[partial]], 0.0)
        r, _, _, _, tracks = _fit_omissions(x, m, (g["centers_mm"], g["rotations"]))
        slope = np.hypot(tracks[:, :, 0, 1], tracks[:, :, 1, 1])
        valid = (np.abs(r) < 0.242) & (slope > np.tan(np.deg2rad(8)))
        partial = partial[np.all(valid | ~m, axis=1)]
    selected[partial] = bank[partial]
    return dict(
        selected=selected, pilot=pilot_rows, through=through, partial=partial, evaluation=test
    )


def observations(
    raw_adc,
    candidates,
    selected,
    calibration,
    *,
    rows=None,
    wide=None,
    response=None,
    eligible=None,
):
    """Build an aligned input table and five-channel response from chosen clusters.

    selected indexes the full, flat table and has one row per original event.
    Negative entries mark missing hits. rows selects complete events without
    changing these indices. wide and eligible, when supplied, also use the
    original event order.
    """
    raw = _frames(raw_adc, "raw_adc")
    choice = np.asarray(selected)
    if choice.shape != raw.shape[:2] or choice.dtype.kind not in "iu":
        raise ValueError("Expected a cluster index for each event and plane")
    row = np.arange(len(raw)) if rows is None else np.asarray(rows)
    if (
        row.ndim != 1
        or row.dtype.kind not in "iu"
        or not len(row)
        or np.any(row >= len(raw))
        or np.any(row < 0)
        or len(np.unique(row)) != len(row)
    ):
        raise ValueError("Invalid row selection")
    chosen = choice[row]
    mask = chosen >= 0
    if np.any(chosen[mask] >= len(candidates["event"])):
        raise ValueError("Cluster index out of bounds")
    i, p = np.where(mask)
    ix = chosen[mask]
    if not (
        np.array_equal(candidates["event"][ix], row[i])
        and np.array_equal(candidates["plane"][ix], p)
    ):
        raise ValueError("Selected clusters belong to different triggers or planes")
    u = np.zeros(mask.shape)
    u[mask] = candidates["u_mm"][ix]
    seed = np.full(mask.shape, -1, int)
    seed[mask] = candidates["seed"][ix]
    single = np.zeros(mask.shape, bool)
    single[mask] = candidates["size"][ix] == 1
    w = np.zeros(len(row), bool) if wide is None else np.asarray(wide)[row]
    win = extract_windows(
        raw[row],
        seed,
        calibration["pedestal_adc"],
        calibration["window_noise_adc"],
        offset_adc=calibration["window_offset_adc"],
        mask=single,
    )
    # ADC rails invalidate a complete window, not the cluster itself.
    i, p = np.where(win["eligible"])
    channels = seed[i, p, None] + np.arange(-2, 3)
    values = raw[row[i, None], p[:, None], channels]
    win["eligible"][i, p] &= ((values > 0) & (values < 4095)).all(axis=1)
    if eligible is not None:
        win["eligible"] &= np.asarray(eligible, bool)[row]
    if response is None:
        response = load_response("mc")
    return build_response(u, mask, single, w, **win, **response)
