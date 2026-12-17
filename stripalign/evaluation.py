"""Post-reconstruction diagnostics for the twelve-plane telescope.

Only the geometry, hit and angle comparisons use a reference. Fit the detector
before calling these routines. Residual widths use the supplied hit coordinates.
"""

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from scipy.special import ndtr

from .gap import gaps
from .geometry import TAU, bases, predict, trackfit


def rms(values, axis=None):
    """Root mean square over finite entries. Missing observations may be NaN."""
    a = np.asarray(values, float)
    good = ~np.isnan(a)
    count = good.sum(axis=axis)
    if np.isinf(a).any() or np.any(count == 0):
        raise ValueError("Expected finite observations in each RMS calculation")
    return np.sqrt(np.nansum(a**2, axis=axis) / count)


def _coordinates(u, mask):
    u = np.asarray(u, float)
    m = np.asarray(mask)
    if u.ndim != 2 or u.shape[1] != 12 or m.shape != u.shape or not len(u):
        raise ValueError("Expected matching (N, 12) coordinates and mask")
    if not np.all((m == 0) | (m == 1)) or not np.isfinite(u[m.astype(bool)]).all():
        raise ValueError("Expected a Boolean mask and finite active coordinates")
    return u, m.astype(bool)


def residuals(geometry, u, mask):
    """Return fitted-hit and leave-one-plane-out residuals, in micrometres.

    Both matrices are measured minus predicted. Inputs are in mm. A missing
    hit or a fit with fewer than two hits per view has a NaN residual.
    """
    u, mask = _coordinates(u, mask)
    included = np.full_like(u, np.nan)
    omitted = np.full_like(u, np.nan)
    valid = (mask[:, ::2].sum(1) >= 2) & (mask[:, 1::2].sum(1) >= 2)
    if valid.any():
        fit = trackfit(geometry, u[valid], mask[valid])
        delta = 1000 * (u[valid] - predict(geometry, fit))
        included[valid] = np.where(mask[valid], delta, np.nan)
    for plane in range(12):
        keep = mask.copy()
        keep[:, plane] = False
        ok = mask[:, plane] & (keep[:, ::2].sum(1) >= 2) & (keep[:, 1::2].sum(1) >= 2)
        if ok.any():
            fit = trackfit(geometry, u[ok], keep[ok])
            omitted[ok, plane] = 1000 * (u[ok, plane] - predict(geometry, fit)[:, plane])
    return included, omitted


def gaussian_core(residual_um, *, half_window_um=80):
    """Fit a Gaussian integrated in 10 micrometre bins in a symmetric window.

    Pool the residuals first. NaNs denote missing hits. Use half-width 60
    for fitted-hit and 80 for leave-one-plane-out residuals. The area is a
    free parameter of the Poisson histogram likelihood.
    """
    limit = float(half_window_um)
    if not np.isfinite(limit) or limit < 20 or limit % 10:
        raise ValueError("Expected a half-width of at least 20 um in multiples of 10")
    y = np.asarray(residual_um, float)
    if np.isinf(y).any():
        raise ValueError("Infinite residual")
    y = y[~np.isnan(y)]
    edges = np.arange(-limit, limit + 10, 10)
    counts = np.histogram(y[y < limit], edges)[0]
    total = counts.sum()
    if np.count_nonzero(counts) < 3:
        raise ValueError("Too few occupied bins in the fit window")

    def score(par):
        mean, sigma = par[0], np.exp(par[1])
        z = (edges - mean) / sigma
        density = np.exp(-0.5 * z**2) / np.sqrt(2 * np.pi)
        probability = np.diff(ndtr(z))
        # Profile out the area and differentiate in mean and log(sigma).
        derivative = np.stack((-np.diff(density) / sigma, -np.diff(z * density)))
        area = total / probability.sum()
        return (
            np.array([50.0, 1.0])
            * (derivative @ (counts / np.maximum(probability, 1e-240) - area))
            / total
        )

    result = least_squares(
        score,
        [0.0, np.log(min(limit / 1.5, 53.0))],
        bounds=([-5.0, np.log(12.0)], [5.0, np.log(130.0)]),
        xtol=1e-12,
        ftol=1e-12,
        gtol=1e-12,
    )
    mean, sigma = float(result.x[0]), float(np.exp(result.x[1]))
    if not result.success or np.linalg.norm(result.fun) >= 1e-8 or np.any(result.active_mask):
        raise ValueError("No interior Gaussian fit within the telescope response bounds")
    probability = np.diff(ndtr((edges - mean) / sigma))
    area = total / probability.sum()
    return dict(
        mean_um=mean,
        sigma_um=sigma,
        n=len(y),
        fit_count=int(total),
        edges_um=edges,
        counts=counts,
        expected=area * probability,
    )


def _geometry(g):
    c, r = np.asarray(g["centers_mm"], float), np.asarray(g["rotations"], float)
    if c.shape != (12, 3) or r.shape != (12, 3, 3) or not np.isfinite(c).all():
        raise ValueError("Expected twelve plane centres and rotations")
    if not (
        np.allclose(r.transpose(0, 2, 1) @ r, np.eye(3), atol=1e-8)
        and np.allclose(np.linalg.det(r), 1.0, atol=1e-8)
    ):
        raise ValueError("Invalid plane rotation")
    axes = np.arange(12) % 2
    if not np.array_equal(g["measured_axis"], axes):
        raise ValueError("Expected alternating x and y measurements")
    return dict(centers_mm=c, rotations=r, measured_axis=axes)


def geometry_errors(fitted, reference):
    """Register the full telescope once and compare observable plane coordinates.

    One common rotation matches the fitted plane frames to the reference frames.
    One common translation minimizes centre differences perpendicular to the
    fitted strips. No independent plane or station registration is applied.
    """
    a, b = _geometry(fitted), _geometry(reference)
    cross = np.einsum("pij,pkj->ik", b["rotations"], a["rotations"])
    u, _, vt = np.linalg.svd(cross)
    rotation = u @ np.diag([1.0, 1.0, np.linalg.det(u @ vt)]) @ vt
    a["rotations"] = rotation @ a["rotations"]
    a["centers_mm"] = a["centers_mm"] @ rotation.T
    measured, strip, normal = bases(a)
    projectors = np.eye(3) - strip[:, :, None] * strip[:, None, :]
    offset = a["centers_mm"] - b["centers_mm"]
    translation = np.linalg.solve(projectors.sum(0), -np.einsum("pij,pj->i", projectors, offset))
    a["centers_mm"] += translation
    delta = a["centers_mm"] - b["centers_mm"]
    if any(np.any(np.abs(g["rotations"][:, 2, 2]) < 1e-10) for g in (a, b)):
        raise ValueError("A station gap is undefined for planes parallel to the telescope axis")
    gap_error = gaps(a) - gaps(b)
    relative = b["rotations"].transpose(0, 2, 1) @ a["rotations"]
    return dict(
        rotation=rotation,
        translation_mm=translation,
        aligned=a,
        transverse_error_mm=np.sum(delta * measured, axis=1),
        normal_error_mm=np.sum(delta * normal, axis=1),
        orientation_error_mrad=1000 * Rotation.from_matrix(relative).magnitude(),
        gap_error_mm=gap_error,
        mean_gap_error_mm=float(gap_error.mean()),
        trend_error_mm=float(gap_error @ TAU / 6),
    )


def angular_errors(tracks, first_xyz_mm, last_xyz_mm, rotation):
    """Track direction errors in mrad relative to first-to-last true chords.

    Supply the common rotation from geometry_errors. Mark missing endpoints
    with NaNs. Those tracks are excluded only from the direction score.
    """
    t = np.asarray(tracks, float)
    first, last = np.asarray(first_xyz_mm, float), np.asarray(last_xyz_mm, float)
    r = np.asarray(rotation, float)
    if t.ndim != 2 or t.shape[1] != 4 or not np.isfinite(t).all():
        raise ValueError("Expected finite (N, 4) fitted tracks")
    if first.shape != (len(t), 3) or last.shape != first.shape:
        raise ValueError("Expected first and last positions with shape (N, 3)")
    if r.shape != (3, 3) or not np.allclose(r.T @ r, np.eye(3), atol=1e-8) or np.linalg.det(r) <= 0:
        raise ValueError("Expected a proper registration rotation")
    if np.isinf(first).any() or np.isinf(last).any():
        raise ValueError("Infinite endpoint coordinate")
    direction = np.column_stack((t[:, 2:], np.ones(len(t)))) @ r.T
    chord = last - first
    if np.any(np.linalg.norm(chord, axis=1) == 0):
        raise ValueError("Coincident endpoints")
    return 1000 * np.arctan2(
        np.linalg.norm(np.cross(direction, chord), axis=1), np.sum(direction * chord, axis=1)
    )


def hit_metrics(u, truth, single_mask):
    """Single-strip error relative to true local crossings, in micrometres."""
    u, selected = _coordinates(u, single_mask)
    ref, _ = _coordinates(truth, selected)
    error = 1000 * (u[selected] - ref[selected])
    if not len(error):
        raise ValueError("No selected single-strip hits")
    plane = np.nonzero(selected)[1]
    p68 = np.full(12, np.nan)
    for j in np.unique(plane):
        p68[j] = np.percentile(np.abs(error[plane == j]), 68)
    return dict(
        n=len(error),
        rms_um=float(rms(error)),
        bias_um=float(error.mean()),
        p68_um=float(np.percentile(np.abs(error), 68)),
        p68_by_plane_um=p68,
    )
