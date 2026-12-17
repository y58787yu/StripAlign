"""Assembly bounds and the connected interval for an axial correction."""

import numpy as np

from .geometry import HALF_SIZE, HALF_THICKNESS, MARGIN_MM, TAU, ZS, pair_clearance

_I, _J = np.triu_indices(12, 1)
_HALF = np.array([HALF_SIZE, HALF_SIZE, HALF_THICKNESS])
_SHIFT = 0.5 * np.repeat(TAU, 2) * np.tile([-1.0, 1.0], 6)
_TOL = 1e-7
_BOX_TOL = 1e-8


def _heights(geometry):
    normal = geometry["rotations"][..., 2]
    return (normal * geometry["centers_mm"]).sum(axis=-1) / normal[..., 2]


def gaps(geometry):
    """Return six Y-minus-X plane separations on the telescope axis, in mm."""
    h = _heights(geometry)
    return h[..., 1::2] - h[..., ::2]


def _axes(geometry):
    """Separating axes for every pair of oriented sensor boxes."""
    r = geometry["rotations"]
    c = geometry["centers_mm"]
    left, right = r[_I], r[_J]
    a, b = left.swapaxes(1, 2), right.swapaxes(1, 2)
    cross = np.cross(a[:, :, None, :], b[:, None, :, :]).reshape(len(a), 9, 3)
    axes = np.concatenate([a, b, cross], axis=1)
    norm = np.linalg.norm(axes, axis=-1)
    valid = norm > 1e-12
    axes /= np.where(valid, norm, 1.0)[..., None]
    radius = (np.abs(axes @ left) + np.abs(axes @ right)) @ _HALF
    separation = np.einsum("pi,pki->pk", c[_J] - c[_I], axes)
    return axes, valid, radius, separation


def _clearance(geometry):
    c, r = geometry["centers_mm"], geometry["rotations"]
    return np.array([pair_clearance(c[i : i + 2], r[i : i + 2]) for i in range(11)])


def feasible(geometry):
    c, r = geometry["centers_mm"], geometry["rotations"]
    if not np.isfinite(c).all() or not np.isfinite(r).all() or (r[:, 2, 2] < 0.9 - _TOL).any():
        return False
    h = _heights(geometry)
    if (abs(h - ZS) > 18 + _TOL).any() or (np.diff(h) < MARGIN_MM - _TOL).any():
        return False
    if (_clearance(geometry) < -_TOL).any():
        return False
    _, valid, radius, d = _axes(geometry)
    return bool(np.all(np.any(valid & (abs(d) >= radius - _BOX_TOL), axis=1)))


def _face_separated(c, r):
    """Certify separation using either of the two sensor-normal axes per pair.

    These are two of the 15 separating axes checked by _axes. Failure to
    certify here is inconclusive: a transverse or edge axis could still
    separate the boxes.
    """
    normal = r[..., 2]
    axis = normal / np.linalg.norm(normal, axis=-1, keepdims=True)
    # Row i projects every sensor onto the normal of sensor i.
    center = axis @ c.swapaxes(-2, -1)
    axes = r.swapaxes(1, 2).reshape(len(r), 3, 36)
    radius = np.abs((axis @ axes).reshape(len(r), 12, 12, 3)) @ _HALF
    distance = np.abs(center - np.diagonal(center, axis1=1, axis2=2)[:, :, None])
    margin = distance - radius - np.diagonal(radius, axis1=1, axis2=2)[:, :, None]
    return np.all(np.maximum(margin[:, _I, _J], margin[:, _J, _I]) > 0.0, axis=1)


def _footprint_clear(c, r):
    """Certify positive axial clearance across adjacent projected sensors.

    The height difference is affine in (x, y). Its minimum on the common
    footprint is bounded below by its minimum over the entire first sensor.
    This bound needs only two absolute projected half-widths. For uncertain
    pairs, compute the actual clipped polygon as in the scalar check.
    """
    n = r[..., 2]
    nz = n[..., 2]
    height = (c * n).sum(-1) / nz
    slope = -n[..., :2] / nz[..., None]
    grad = np.diff(slope, axis=1)
    center = (grad * c[:, :-1, :2]).sum(-1)
    extent = HALF_SIZE * np.abs(np.einsum("bpi,bpij->bpj", grad, r[:, :-1, :2, :2])).sum(-1)
    half = HALF_THICKNESS / nz
    intercept = np.diff(height, axis=1) - half[:, :-1] - half[:, 1:] - MARGIN_MM
    uncertain = intercept + center - extent <= 0.0
    clear = np.ones(len(c), dtype=bool)
    if not uncertain.any():
        return clear

    # For the converse bound inscribe a square about the telescope axis.
    # A maps local sensor coordinates into XY. The centred footprint contains
    # an axis-aligned square of half-width HALF_SIZE / ||inv(A)||_infinity.
    # Shrink for the offset of its centre, then intersect the two squares.
    a = r[..., :2, :2]
    det = a[..., 0, 0] * a[..., 1, 1] - a[..., 0, 1] * a[..., 1, 0]
    extent_xy = np.abs(a).sum(-2).max(-1)
    radius = HALF_SIZE * det / np.maximum(extent_xy, 1e-12) - np.abs(c[..., :2]).max(-1)
    inner = np.minimum(radius[:, :-1], radius[:, 1:])
    witness = intercept - inner * np.abs(grad).sum(-1)
    # Strictly negative clearance at an interior point proves a violation.
    # A guard band leaves borderline decisions to exact polygon clipping.
    clear[
        np.any(
            (inner > _TOL) & (witness < -2 * _TOL) & (det[:, :-1] > 0.5) & (det[:, 1:] > 0.5),
            axis=1,
        )
    ] = False
    for k, i in zip(*np.where(uncertain & clear[:, None]), strict=True):
        if clear[k]:
            clear[k] = pair_clearance(c[k, i : i + 2], r[k, i : i + 2]) >= -_TOL
    return clear


def feasible_rows(geometry):
    """Indices passing the same mechanical constraints as feasible, in input order."""
    c, r = geometry["centers_mm"], geometry["rotations"]
    ok = np.isfinite(c).all(axis=(1, 2)) & np.isfinite(r).all(axis=(1, 2, 3))
    ok &= (r[..., 2, 2] >= 0.9 - _TOL).all(axis=1)
    ix = np.flatnonzero(ok)
    h = _heights({"centers_mm": c[ix], "rotations": r[ix]})
    ok[ix] &= np.all(abs(h - ZS) <= 18 + _TOL, axis=1)
    ok[ix] &= np.all(np.diff(h, axis=1) >= MARGIN_MM - _TOL, axis=1)
    # Only normal double-precision rigid poses use the screening bounds.
    # Inputs outside the operating range use the unchanged scalar predicate.
    for start in range(0, len(c), 512):
        rows = start + np.flatnonzero(ok[start : start + 512])
        if not len(rows):
            continue
        if c.dtype == r.dtype == np.dtype(float):
            ordinary = (np.abs(c[rows]).max(axis=(1, 2)) < 1e4) & (
                np.abs(r[rows]).max(axis=(1, 2, 3)) <= 1.0 + 1e-12
            )
        else:
            ordinary = np.zeros(len(rows), dtype=bool)
        valid = rows[ordinary]
        ok[valid] &= _footprint_clear(c[valid], r[valid])
        valid = valid[ok[valid]]
        certified = _face_separated(c[valid], r[valid])
        for k in np.concatenate((rows[~ordinary], valid[~certified])):
            ok[k] = feasible({"centers_mm": c[k], "rotations": r[k]})
    return np.flatnonzero(ok)


def trend_interval(geometry):
    """Find the first physical boundary on each side of zero at fixed rotation."""
    if not feasible(geometry):
        raise ValueError("The initial geometry violates an assembly bound.")
    h = _heights(geometry)
    values = np.r_[np.diff(h) - MARGIN_MM, _clearance(geometry), 18 - (h - ZS), 18 + (h - ZS)]
    slopes = np.r_[np.diff(_SHIFT), np.diff(_SHIFT), -_SHIFT, _SHIFT]
    lower, upper = -np.inf, np.inf
    for offset, slope in zip(values, slopes, strict=True):
        if slope > 1e-15:
            lower = max(lower, -(offset + _TOL) / slope)
        elif slope < -1e-15:
            upper = min(upper, -(offset + _TOL) / slope)

    # A box pair overlaps only where all its separating-axis inequalities
    # fail at once. Exclude those open intervals without skipping a collision.
    axes, valid, radius, d = _axes(geometry)
    velocity = (_SHIFT[_J] - _SHIFT[_I])[:, None] * axes[:, :, 2]
    for keep, distances, widths, speeds in zip(valid, d, radius - _BOX_TOL, velocity, strict=True):
        left, right = -np.inf, np.inf
        for a, r, v in zip(distances[keep], widths[keep], speeds[keep], strict=True):
            if r <= 0 or (abs(v) < 1e-15 and abs(a) >= r):
                left, right = 1.0, 0.0
                break
            if abs(v) >= 1e-15:
                lo, hi = sorted(((-r - a) / v, (r - a) / v))
                left, right = max(left, lo), min(right, hi)
        if left >= right:
            continue
        if left >= -1e-12:
            upper = min(upper, max(left, 0.0))
        elif right <= 1e-12:
            lower = max(lower, min(right, 0.0))
        else:
            raise ValueError("The initial geometry lies in a collision interval.")
    return float(lower), float(upper)


def apply_trend(geometry, amplitude, interval):
    """Clip to the feasible component and retain paired-plane midpoints."""

    def moved(b):
        result = {k: geometry[k].copy() for k in ("centers_mm", "rotations", "measured_axis")}
        result["centers_mm"][:, 2] += b * _SHIFT
        return result

    b = float(np.clip(amplitude, *interval))
    result = moved(b)
    if not feasible(result):
        # Protect a floating point endpoint from small clearance errors.
        lo, hi = 0.0, 1.0
        for _ in range(48):
            mid = (lo + hi) / 2
            if feasible(moved(b * mid)):
                lo = mid
            else:
                hi = mid
        b *= lo
        result = moved(b)
    if not feasible(result):
        raise ArithmeticError("The projected correction violates an assembly bound.")
    return result, b
