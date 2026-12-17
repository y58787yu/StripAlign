"""Projected, equal-weight telescope alignment (Section 3).

The track in the other projection locates each hit along its strip. Each
residual excludes its target plane from both track fits. The five observable
increments per plane are two translations and three rotations.
"""

import numpy as np
from scipy.spatial.transform import Rotation

P = 12
PLANES = np.arange(P)
VIEW = PLANES % 2
CROSS = 1 - VIEW
ZREF = 375.0
RMS_TOL_MM = 0.00001  # 0.01 um, three consecutive accepted geometry steps
MAX_UPDATES = 200
CROSS_TOL_MM = 1.0e-9
SLOPE_SCALE_MM = 375.0


def rms(a):
    return float(np.sqrt(np.mean(a * a)))


def axes(geometry):
    centre, rotation = geometry
    return centre, rotation[PLANES, :, VIEW], rotation[PLANES, :, CROSS]


def projected_points(u, geometry, cross_intercept, cross_slope):
    centre, measured, strip = axes(geometry)
    # A hit at local u belongs to the line centre + u*m + v*s.
    # Its global cross coordinate must be on the opposite-view track.
    z0 = centre[:, 2] + u * measured[:, 2]
    cross0 = centre[PLANES, CROSS] + u * measured[PLANES, CROSS]
    denominator = strip[PLANES, CROSS] - cross_slope * strip[:, 2]
    if np.min(abs(denominator)) < 0.5:
        raise ValueError("Degenerate strip to cross-projection mapping")
    v = (cross_intercept + cross_slope * (z0 - ZREF) - cross0) / denominator
    z = z0 + v * strip[:, 2]
    m = centre[PLANES, VIEW] + u * measured[PLANES, VIEW] + v * strip[PLANES, VIEW]
    return z, m, v


def line(z, value, keep):
    n = keep.sum(-1)
    if np.any(n < 2):
        raise ValueError("Fewer than two same-view observations")
    zm = (z * keep).sum(-1) / n
    vm = (value * keep).sum(-1) / n
    dz = z - zm[..., None]
    denom = (dz**2 * keep).sum(-1)
    if np.any(denom <= 0):
        raise ValueError("Measurements need a nonzero longitudinal separation")
    slope = (dz * (value - vm[..., None]) * keep).sum(-1) / denom
    return vm + slope * (ZREF - zm), slope


def _fit_omissions(u, valid, geometry):
    """Parallelize 12 omissions. Axes: event, omitted plane, measured plane."""
    centre, measured, _ = axes(geometry)
    keep = valid[:, None, :] & (~np.eye(P, dtype=bool))[None, :, :]
    obs = u[:, None, :]
    z = np.broadcast_to(centre[:, 2], keep.shape)
    initial_m = np.broadcast_to(centre[PLANES, VIEW] + obs * measured[PLANES, VIEW], keep.shape)

    def solve(z, m):
        return np.stack(
            [np.stack(line(z[..., k::2], m[..., k::2], keep[..., k::2]), axis=-1) for k in (0, 1)],
            axis=-2,
        )

    tracks = solve(z, initial_m)
    for _ in range(30):
        z, m, _ = projected_points(obs, geometry, tracks[:, :, CROSS, 0], tracks[:, :, CROSS, 1])
        updated = solve(z, m)
        change = np.max(abs(updated - tracks) * [1.0, SLOPE_SCALE_MM])
        tracks = updated
        if change < CROSS_TOL_MM:
            break
    else:
        raise RuntimeError("Cross-view prediction failed to stabilize")
    a = tracks[:, PLANES, VIEW, 0]
    t = tracks[:, PLANES, VIEW, 1]
    ca = tracks[:, PLANES, CROSS, 0]
    ct = tracks[:, PLANES, CROSS, 1]
    target_z, target_m, target_v = projected_points(u, geometry, ca, ct)
    residual = target_m - a - t * (target_z - ZREF)
    return residual, target_v, t, ct, tracks


def geometry_step(u, geometry, r, v, t, ct, valid):
    _, measured, strip = axes(geometry)
    m = np.eye(3)[VIEW][None, :, :] - t[:, :, None] * [0.0, 0.0, 1.0]
    c = np.eye(3)[CROSS][None, :, :] - ct[:, :, None] * [0.0, 0.0, 1.0]
    # Differentiating the strip intersection also differentiates its inferred v.
    factor = (m * strip).sum(-1) / (c * strip).sum(-1)
    eff = m - factor[:, :, None] * c
    offset = u[:, :, None] * measured + v[:, :, None] * strip
    full = np.concatenate((eff, np.cross(offset, eff)), axis=-1)
    delta = np.zeros((P, 6))
    for j in PLANES:
        cols = [VIEW[j], 2, 3, 4, 5]
        rows = valid[:, j]
        design = full[rows, j, :][:, cols]
        if len(design) < 5:
            raise ValueError(f"Too few measurements for plane {j}")
        scale = np.sqrt(np.mean(design**2, axis=0))
        if np.any(scale == 0):
            raise ValueError(f"Rank-deficient pose update on plane {j}")
        step, _, rank, _ = np.linalg.lstsq(design / scale, -r[rows, j], rcond=1e-12)
        if rank != 5:
            raise ValueError("Rank-deficient plane update")
        delta[j, cols] = step / scale
    return delta


def move(geometry, delta, factor):
    centre, rot = geometry
    return centre + factor * delta[:, :3], Rotation.from_rotvec(
        factor * delta[:, 3:]
    ).as_matrix() @ rot


def _align(u, nominal, valid):
    g = tuple(x.copy() for x in nominal)
    r, v, t, ct, _ = _fit_omissions(u, valid, g)
    updates = 0
    small = 0
    reason = "iteration_limit"
    for i in range(1, MAX_UPDATES + 1):
        delta = geometry_step(u, g, r, v, t, ct, valid)
        baseline = rms(r[valid])
        for halve in range(18):
            factor = 2.0 ** (-halve)
            trial = move(g, delta, factor)
            nr, nv, nt, nct, _ = _fit_omissions(u, valid, trial)
            if rms(nr[valid]) < baseline:
                break
        else:
            reason = "no_decrease_along_conditional_step"
            break
        g = trial
        r, v, t, ct = nr, nv, nt, nct
        current_rms = rms(r[valid])
        updates = i
        small = small + 1 if baseline - current_rms < RMS_TOL_MM else 0
        if small == 3:
            reason = f"three_consecutive_rms_changes_below_{1000 * RMS_TOL_MM:g}_um"
            break
    return g, updates, reason, r


def centroid(positions_mm, charges):
    """Charge-weighted centroid of a supplied cluster, along the last axis.

    The caller supplies the selected strips of the cluster. Coordinates and
    charges must have the same shape. A one-strip cluster returns its centre.
    """
    x, q = np.asarray(positions_mm, float), np.asarray(charges, float)
    if x.ndim == 0 or x.shape != q.shape or not (np.isfinite(x).all() and np.isfinite(q).all()):
        raise ValueError("Use equal-shaped, finite arrays with a strip axis")
    total = q.sum(-1)
    if np.any(total <= 0):
        raise ValueError("Each cluster needs a positive total charge")
    return np.sum(x * q, axis=-1) / total


def _inputs(u, mask, geometry):
    u = np.asarray(u, dtype=float)
    valid = np.ones_like(u, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    if u.ndim != 2 or not len(u) or u.shape[1] != P or valid.shape != u.shape:
        raise ValueError("Expected a nonempty (N, 12) coordinate array and matching mask")
    if not np.isfinite(u[valid]).all():
        raise ValueError("Active coordinates must be finite")
    if any((valid[:, k::2].sum(axis=1) < 3).any() for k in (0, 1)):
        raise ValueError("At least three hits per projection are required for omission fits")
    if geometry is None:
        from .geometry import nominal

        geometry = nominal()
    centres = np.asarray(geometry["centers_mm"], float)
    rotations = np.asarray(geometry["rotations"], float)
    if (
        centres.shape != (P, 3)
        or rotations.shape != (P, 3, 3)
        or not np.isfinite(centres).all()
        or not np.isfinite(rotations).all()
    ):
        raise ValueError("Expected 12 finite centres and local-to-global rotation matrices")
    if not np.array_equal(geometry.get("measured_axis", VIEW), VIEW):
        raise ValueError("Expected alternating X and Y measurements")
    return np.where(valid, u, 0.0), valid, (centres, rotations)


def projected_residuals(u, geometry, mask=None):
    """Measured minus predicted in the measured projection, in mm. Missing hits give NaN."""
    u, valid, pair = _inputs(u, mask, geometry)
    return np.where(valid, _fit_omissions(u, valid, pair)[0], np.nan)


def fit_projected(u, mask=None, *, initial_geometry=None):
    """Fit a projected reference alignment from local coordinates in mm.

    The optional geometry contains centers_mm (12,3) and rotations (12,3,3).
    The step search uses all valid measurements and equal weights. Returns
    the final geometry, residuals, per-plane RMS in mm, and stopping details.
    """
    u, valid, pair = _inputs(u, mask, initial_geometry)
    (centres, rotations), updates, reason, residual = _align(u, pair, valid)
    residual_mm = np.where(valid, residual, np.nan)
    return dict(
        geometry=dict(centers_mm=centres, rotations=rotations, measured_axis=VIEW.copy()),
        residual_mm=residual_mm,
        plane_rms_mm=np.sqrt(np.nanmean(residual_mm**2, axis=0)),
        diagnostics=dict(stop=reason, iterations=updates, rms_um=1000 * rms(residual[valid])),
    )
