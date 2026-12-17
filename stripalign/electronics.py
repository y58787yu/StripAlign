"""Electronic response of the five readout channels surrounding a seed.

Channels are ordered by increasing readout number. There are six independent
64-channel chips per plane. Offsets, channel noise and signals are in ADC counts.
"""

import json
from importlib.resources import files

import numpy as np
from scipy.ndimage import binary_propagation, maximum_filter1d


def load_response(sample):
    """Load the numerical keyword arguments for build_response('mc' or 'data').

    Use build_response(..., **load_response("mc")) for simulated windows.
    The two presets share the charge law and track response. Their blank
    statistics and neighbour responses are calibrated separately.
    """
    if sample not in ("mc", "data"):
        raise ValueError("Expected 'mc' or 'data'")
    source = files(__package__).joinpath("config", f"response_{sample}.json")
    return {
        k: np.asarray(v, float) for k, v in json.loads(source.read_text(encoding="utf8")).items()
    }


def robust_common_mode(values, noise_adc, visible=None):
    """Estimate one baseline per chip from visible channels only.

    The final dimension is the 64 readout slots. Start at the upper median,
    then average channels within 3.5 and 2.75 noise units, respectively.
    If a clipping pass keeps fewer than 16 channels, retain the previous value.
    """
    x = np.asarray(values, float)
    if x.ndim == 0 or x.shape[-1] != 64:
        raise ValueError("Expected 64 readout channels along the last axis")
    sd = np.broadcast_to(np.asarray(noise_adc, float), x.shape)
    valid = np.isfinite(x) & np.isfinite(sd) & (sd > 0)
    if visible is not None:
        valid &= np.asarray(visible, bool)
    n = valid.sum(-1)
    if np.any(n < 16):
        raise ValueError("A chip needs at least 16 usable background channels")
    ordered = np.where(valid, x, np.inf)
    if n.size and np.all(n == n.flat[0]):
        k = int(n.flat[0]) // 2
        center = np.partition(ordered, k, axis=-1)[..., k]
    else:
        center = np.take_along_axis(np.sort(ordered, axis=-1), (n // 2)[..., None], -1)[..., 0]
    for limit in (3.5, 2.75):
        keep = valid & (np.abs(x - center[..., None]) < limit * sd)
        count = keep.sum(-1)
        avg = np.where(keep, x, 0.0).sum(-1) / np.maximum(count, 1)
        center = np.where(count >= 16, avg, center)
    return center


def _frames(raw_adc):
    raw = np.asarray(raw_adc)
    if raw.ndim != 3 or raw.shape[1:] != (12, 384):
        raise ValueError("Expected raw frames with shape (N, 12, 384)")
    return raw


def _chips(values, shape, event, plane, chip):
    """Gather selected chips without materializing an entire floating-point run."""
    a = np.broadcast_to(np.asarray(values), shape)
    channels = 64 * chip[:, None] + np.arange(64)
    return np.asarray(a[event[:, None], plane[:, None], channels], float)


def _windows(raw, pedestal, offset, noise, event, plane, chip, slots):
    """Read one masked, chip-local window per index tuple."""

    def gather(a):
        return _chips(a, raw.shape, event, plane, chip)

    x = gather(raw) - gather(pedestal) - gather(offset)
    sd = gather(noise)
    show = np.ones_like(x, dtype=bool)
    np.put_along_axis(show, slots, False, axis=1)
    usable = show & np.isfinite(x) & np.isfinite(sd) & (sd > 0)
    ok = usable.sum(1) >= 16
    common = np.full(len(event), np.nan)
    common[ok] = robust_common_mode(x[ok], sd[ok], usable[ok])
    q = np.take_along_axis(x, slots, axis=-1) - common[:, None]
    return q, np.take_along_axis(sd, slots, axis=-1)


def extract_windows(raw_adc, seed, pedestal_adc, noise_adc, *, offset_adc=0.0, mask=None):
    """Return adc, noise and eligible for build_response at fixed cluster seeds.

    raw_adc is (N, 12, 384). Channel constants broadcast to that shape. The
    optional offset_adc here is a *channel* offset added to its pedestal.
    seed is an integer (N, 12) array of zero-based channel numbers. Negative
    indices mark missing hits. Windows crossing a chip boundary, with invalid
    samples, or without enough reference channels are marked ineligible.
    Combine this flag with any upstream hit-quality mask before reconstruction.
    """
    raw = _frames(raw_adc)
    seed = np.asarray(seed)
    if seed.shape != raw.shape[:2] or seed.dtype.kind not in "iu":
        raise ValueError("Expected integer seed indices with shape (N, 12)")
    eligible = (seed >= 0) & (seed < 384) & (seed % 64 >= 2) & (seed % 64 <= 61)
    if mask is not None:
        if np.shape(mask) != seed.shape:
            raise ValueError("Hit mask must have the same shape as seed")
        eligible &= np.asarray(mask, bool)
    signal = np.full((*seed.shape, 5), np.nan)
    noise = np.full_like(signal, np.nan)
    row, plane = np.where(eligible)
    for start in range(0, len(row), 8192):
        block = slice(start, start + 8192)
        i, j = row[block], plane[block]
        s = seed[i, j].astype(int)
        slots = (s % 64)[:, None] + np.arange(-2, 3)
        q, sd = _windows(raw, pedestal_adc, offset_adc, noise_adc, i, j, s // 64, slots)
        signal[i, j], noise[i, j] = q, sd
        eligible[i, j] &= np.all(np.isfinite(q) & np.isfinite(sd) & (sd > 0), axis=1)
    return dict(adc=signal, noise=noise, eligible=eligible)


def cluster_guard(signal_to_noise):
    """Exclude connected clusters and two extra channels on each side from blanks.

    Input is the conventional signal-to-noise ratio after common-mode removal.
    Clusters can span chips, but not planes or events.
    """
    sn = _frames(signal_to_noise)
    rows = sn.reshape(-1, 384)
    connected = binary_propagation(
        rows > 4, mask=rows > 1.5, structure=np.array([[0, 0, 0], [1, 1, 1], [0, 0, 0]])
    )
    return maximum_filter1d(connected, size=5, axis=1).reshape(sn.shape)


def calibrate_channels(
    raw_adc, pedestal_adc, noise_adc, guard, *, offset_adc=0.0, estimate_noise=True
):
    """Estimate channel offsets and noise on separate, guarded background frames.

    guard has the frame shape and is True on channels to exclude. The supplied
    offset and noise are starting values from pedestal calibration. For measured
    frames with independently known channel noise, set estimate_noise=False.
    Calibrate each period on a disjoint sample to avoid self-subtraction.
    """
    raw = _frames(raw_adc)
    guard = np.asarray(guard, bool)
    if not len(raw) or guard.shape != raw.shape:
        raise ValueError("Provide a nonempty frame sample and a matching guard mask")

    def chips(v):
        return np.broadcast_to(np.asarray(v, float), (12, 384)).reshape(72, 64)

    offset = chips(offset_adc)
    sd = chips(noise_adc)
    ped = chips(pedestal_adc)
    if not (np.isfinite(sd).all() and (sd > 0).all() and np.isfinite(offset + ped).all()):
        raise ValueError("Channel calibration requires finite pedestals and positive noise")
    total = np.zeros_like(sd)
    square = np.zeros_like(sd)
    count = np.zeros_like(sd)
    for start in range(0, len(raw), 128):
        block = slice(start, start + 128)
        x = raw[block].reshape(-1, 72, 64) - ped - offset
        x -= robust_common_mode(x, sd)[..., None]
        keep = ~guard[block].reshape(x.shape) & (abs(x) < 4.5 * sd)
        values = np.where(keep, x, 0.0)
        count += keep.sum(0)
        total += values.sum(0)
        square += np.square(values).sum(0)
    # Shrink low-statistics channels towards their pedestal calibration.
    bias = total / (count + 60)
    bias -= bias.mean(axis=-1, keepdims=True)
    if estimate_noise:
        ss = (square - 2 * total * bias + count * bias**2) * (64 / 63)
        sd = np.sqrt((ss + 150 * sd**2) / (count + 150))
    return dict(offset_adc=(offset + bias).reshape(12, 384), noise_adc=sd.reshape(12, 384).copy())


def blank_windows(
    raw_adc, pedestal_adc, noise_adc, guard, *, offset_adc=0.0, sequence=1, frame_index=None
):
    """Choose chip-local blank windows independently of the measured amplitudes.

    One candidate per chip and frame, followed by the cluster guard veto.
    sequence is an integer run index. Supply original frame_index after slicing
    a run. The return value is the positional input to calibrate_blank.
    """
    raw = _frames(raw_adc)
    blocked = np.asarray(guard, bool)
    index = np.arange(len(raw)) if frame_index is None else np.asarray(frame_index)
    if blocked.shape != raw.shape or index.shape != (len(raw),) or index.dtype.kind not in "iu":
        raise ValueError("Invalid frame index or guard mask")
    signal, noise, planes = [], [], []
    for start in range(0, len(raw), 128):
        i, v = np.indices((min(128, len(raw) - start), 72)).reshape(2, -1)
        i += start
        j, chip = v // 6, v % 6
        center = 2 + (17 * index[i].astype(int) + 7 * v + 13 * int(sequence)) % 60
        k = center[:, None] + np.arange(-2, 3)
        use = ~blocked[i[:, None], j[:, None], k + 64 * chip[:, None]].any(1)
        q, sd = _windows(
            raw, pedestal_adc, offset_adc, noise_adc, i[use], j[use], chip[use], k[use]
        )
        signal.append(q)
        noise.append(sd)
        planes.append(j[use])
    if not signal:
        raise ValueError("No background frames")
    return tuple(np.concatenate(a) for a in (signal, noise, planes))


def _plane_ids(plane, n):
    ids = np.asarray(plane)
    if ids.shape != (n,) or ids.dtype.kind not in "iu" or ((ids < 0) | (ids >= 12)).any():
        raise ValueError("Supply one zero-based plane index per window")
    return ids


def calibrate_blank(adc, noise, plane, *, ddof=1):
    """Estimate standardized five-channel means and covariances on each plane.

    Use ddof=0 for population moments and ddof=1 for sample covariances.
    """
    q = np.asarray(adc, float)
    if q.ndim != 2 or q.shape[1] != 5 or ddof not in (0, 1):
        raise ValueError("Expected (M, 5) blank windows and ddof=0 or 1")
    j = _plane_ids(plane, len(q))
    sd = np.broadcast_to(np.asarray(noise, float), q.shape)
    if not np.all(np.isfinite(q) & np.isfinite(sd) & (sd > 0)):
        raise ValueError("Blank signals must be finite and channel noise positive")
    z = q / sd
    mu = np.empty((12, 5))
    cov = np.empty((12, 5, 5))
    for p in range(12):
        values = z[j == p]
        if len(values) <= 5:
            raise ValueError(f"Insufficient blank windows on plane {p}")
        mu[p] = values.mean(axis=0)
        cov[p] = np.cov(values, rowvar=False, ddof=ddof)
    if np.min(np.linalg.eigvalsh(cov)) <= 0.0:
        raise ValueError("The measured covariance must be positive definite")
    return dict(blank_mean=mu, blank_covariance=cov)


def strong_pairs(
    raw_adc,
    signal_to_noise,
    pedestal_adc,
    noise_adc,
    *,
    offset_adc=0.0,
    threshold_noise_adc=None,
    valid_chip=None,
):
    """Collect ten-channel windows around isolated adjacent strong channels.

    signal_to_noise is the original conventional readout. The channel threshold
    noise defaults to noise_adc. Set valid_chip (N, 12, 6) to veto chips with
    unreliable conventional common mode. Four flanking channels on each side
    and both strong channels are hidden during common-mode estimation.
    """
    raw = _frames(raw_adc)
    if np.shape(signal_to_noise) != raw.shape:
        raise ValueError("Expected conventional signal-to-noise ratios for every channel")
    sn = np.asarray(signal_to_noise).reshape(-1, 12, 6, 64)
    valid = np.ones(sn.shape[:-1], bool) if valid_chip is None else np.asarray(valid_chip, bool)
    if valid.shape != sn.shape[:-1]:
        raise ValueError("Expected valid_chip with shape (N, 12, 6)")
    threshold = noise_adc if threshold_noise_adc is None else threshold_noise_adc
    strong = sn > 6
    i, p, chip, c = np.where(strong[..., :-1] & strong[..., 1:] & valid[..., None])
    keep = (c >= 5) & (c <= 57)
    i, p, chip, c = i[keep], p[keep], chip[keep], c[keep]
    slots = c[:, None] + np.arange(-4, 6)
    q, _ = _windows(raw, pedestal_adc, offset_adc, noise_adc, i, p, chip, slots)
    ref = _chips(threshold, raw.shape, i, p, chip)
    center = q[:, 4:6] / np.take_along_axis(ref, slots[:, 4:6], axis=1)
    outside = abs(np.arange(64) - c[:, None] - 0.5) > 4.5
    keep = (center >= 6).all(1) & (center < 50).all(1)
    keep &= ~((sn[i, p, chip] > 4) & outside).any(1)
    return q[keep], p[keep]


def calibrate_coupling(windows, plane, *, pooled=False):
    """Estimate the signed asymmetric response from matched outer channels.

    Divide right-minus-left differences by the average signal in the two
    central channels. Subtract the median second-pair ratio from the median
    first-pair ratio. This is an effective asymmetry, not a separation of all
    electronic and physical sources. With pooled=True all planes share a value.
    """
    q = np.asarray(windows, float)
    if q.ndim != 2 or q.shape[1] != 10 or not len(q) or not np.isfinite(q).all():
        raise ValueError("Provide nonempty finite (M, 10) adjacent-pair windows")
    ids = _plane_ids(plane, len(q))
    average = q[:, 4:6].mean(axis=1)
    if (average <= 0).any():
        raise ValueError("Strong pairs must have positive average central charge")
    ratio = (q[:, 6:8] - q[:, [3, 2]]) / average[:, None]

    def excess(values):
        if not len(values):
            raise ValueError("No strong pairs for a plane. Collect more calibration frames.")
        a, b = np.median(values, axis=0)
        return a - b

    beta = (
        np.full(12, excess(ratio))
        if pooled
        else np.array([excess(ratio[ids == j]) for j in range(12)])
    )
    return dict(neighbour_coupling=beta)
