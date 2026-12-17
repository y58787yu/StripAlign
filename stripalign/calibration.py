"""Fit the track response on separate calibration events, without truth coordinates."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from . import geometry as geo
from ._charge import selection_profile
from .electronics import _plane_ids
from .response import _mask, _planes


def _nominal_rms(u, mask):
    """Two projection RMS values in mm, with missing channels omitted."""
    result = []
    for axis in (0, 1):
        x, z, use = u[:, axis::2], geo.ZS[axis::2], mask[:, axis::2]
        count = use.sum(1)
        dz = z - ((use * z).sum(1) / count)[:, None]
        dx = x - ((use * x).sum(1) / count)[:, None]
        slope = (use * dz * dx).sum(1) / (use * dz**2).sum(1)
        result.append(np.sqrt((use * (dx - slope[:, None] * dz) ** 2).sum(1) / count))
    return np.column_stack(result)


def leave_one_out_calibration(u, mask, single, *, geometry=None, max_rms_mm=1.0):
    """Prepare inputs for fit_core_tail on independent calibration events.

    Pass conventional local coordinates in mm and two Boolean masks, all
    shaped (N, 12). Mark only unique usable clusters. A calibration event
    requires at least four measurements per projection before omission.
    If no geometry is supplied, fit a separate soft-constrained calibration
    geometry. Use the remaining planes for track selection and prediction.
    No cut is applied to the residual on the omitted plane.
    """
    raw, active = geo._coordinates(u, mask)
    one = _mask(single, raw.shape, "single")
    if not np.isfinite(max_rms_mm) or max_rms_mm <= 0:
        raise ValueError("Specify a positive finite projection RMS limit")
    enough = (active.reshape(-1, 6, 2).sum(axis=1) >= 4).all(1)
    raw, active, one = raw[enough], active[enough], one[enough]
    if not len(raw):
        raise ValueError("No track with four valid coordinates per view")
    if geometry is None:
        keep = (_nominal_rms(raw, active) <= max_rms_mm).all(1)
        if not keep.any():
            raise ValueError("No reference track passed the nominal geometry selection")
        geometry = geo.fit_soft(dict(u=raw[keep], mask=active[keep]))["geometry"]

    samples = []
    for p in range(12):
        rows = np.flatnonzero(active[:, p] & one[:, p])
        if not len(rows):
            continue
        mask_other = active[rows].copy()
        mask_other[:, p] = False
        keep = (_nominal_rms(raw[rows], mask_other) <= max_rms_mm).all(1)
        rows, mask_other = rows[keep], mask_other[keep]
        if not len(rows):
            continue
        tracks = geo.trackfit(geometry, raw[rows], mask_other)
        d = geo.predict(geometry, tracks)[:, p] - raw[rows, p]
        j = geo.derivatives(geometry, tracks)[1] * geo.SCALE
        others = j * mask_other[..., None]
        normal = others.swapaxes(1, 2) @ others
        target = j[:, p]
        v = np.linalg.solve(normal, target[..., None])[..., 0]
        variance = geo.SIGMA**2 * (target * v).sum(axis=1)
        samples.append((d, variance, np.full(len(d), p)))
    if not samples:
        raise ValueError("No calibration single-strip hits with valid predictions")
    return dict(
        zip(
            ("d_mm", "prediction_variance_mm2", "plane"),
            (np.concatenate(items) for items in zip(*samples, strict=True)),
            strict=True,
        )
    )


def fit_core_tail(
    d_mm,
    prediction_variance_mm2,
    plane,
    *,
    charge,
    reference_noise,
    common_sd_adc=0.0,
    noise_scale=1.0,
    offset_adc=0.0,
):
    """Fit shared intrinsic widths and tail fraction using independent residuals.

    d_mm is predicted position minus strip centre. The per-hit prediction
    variance is added to both components during calibration. The core is
    convolved with the single-strip selection profile for the specified
    plane. Use the same charge and noise parameters as in the charge fit.
    The return value can be unpacked as keyword arguments to build_response.
    """
    d = np.asarray(d_mm, float)
    variance = np.asarray(prediction_variance_mm2, float)
    if d.ndim != 1 or not len(d) or variance.shape != d.shape:
        raise ValueError("Supply one prediction variance for each residual")
    if not np.all(np.isfinite(d) & np.isfinite(variance) & (variance > 0)):
        raise ValueError("Residuals must be finite with positive prediction variance")
    ids = _plane_ids(plane, len(d))
    ref = np.broadcast_to(np.asarray(reference_noise, float), (12, 5))
    scale = _planes(noise_scale, "noise_scale")
    common = _planes(common_sd_adc, "common_sd_adc")
    offset = _planes(offset_adc, "offset_adc")
    if not np.all(np.isfinite(ref) & (ref > 0)) or (scale <= 0).any() or (common < 0).any():
        raise ValueError("Expected positive reference noise and scale and nonnegative common noise")
    charge = np.asarray(charge, float)
    if (
        charge.shape != (4,)
        or not np.isfinite(charge).all()
        or (charge[[0, 2, 3]] <= 0).any()
        or not 0 <= charge[1] <= 1
    ):
        raise ValueError("Invalid charge parameters")
    edges, selection = selection_profile(charge, ref, scale, common, offset)
    width = np.diff(edges)
    total = selection @ width
    if (total <= 0).any() or not np.isfinite(total).all():
        raise ValueError("Unresolved single-strip selection integral")
    density = selection / total[:, None]
    # Use exact moments of the piecewise constant density for the tail bound.
    mean = density @ (np.diff(edges**2) / 2)
    max_var = np.max(density @ (np.diff(edges**3) / 3) - mean**2)
    grid = (edges[:-1] + edges[1:]) / 2
    logmass = np.log(np.maximum((density * width)[ids], 1e-300))
    squared = (d[:, None] - grid) ** 2
    core_unit = 0.05**2
    tail_unit = 0.25**2

    def objective(x):
        s2, rate, extra = x[0] * core_unit, expit(x[1]), tail_unit * np.exp(x[2])
        vc = variance + s2
        vt = vc + max_var + extra
        z = logmass - squared / (2 * vc[:, None])
        maximum = z.max(1)
        weight = np.exp(z - maximum[:, None])
        norm = weight.sum(1)
        core = maximum + np.log(norm) - 0.5 * np.log(2 * np.pi * vc)
        tail = -0.5 * (d**2 / vt + np.log(2 * np.pi * vt))
        joint = np.logaddexp(np.log1p(-rate) + core, np.log(rate) + tail)
        p = np.exp(np.log1p(-rate) + core - joint)
        gc = 0.5 * ((weight * squared).sum(1) / norm / vc**2 - 1 / vc)
        gt = 0.5 * (d**2 / vt**2 - 1 / vt)
        grad = np.array(
            [
                -core_unit * np.mean(p * gc + (1 - p) * gt),
                np.mean(rate - (1 - p)),
                -extra * np.mean((1 - p) * gt),
            ]
        )
        return -np.mean(joint), grad

    result = minimize(
        objective,
        [1.0, -3.0, 1.0],
        method="L-BFGS-B",
        jac=True,
        bounds=[(0.0, 1600.0), (-12.0, 6.0), (-12.0, 12.0)],
        options=dict(ftol=1e-13, gtol=1e-8, maxiter=250),
    )
    if not result.success:
        raise RuntimeError(f"Core-tail calibration failed ({result.message})")
    if result.x[0] <= 0:
        raise ValueError("The fitted intrinsic core variance is on its zero boundary")
    s2 = result.x[0] * core_unit
    tau2 = s2 + max_var + tail_unit * np.exp(result.x[2])
    return dict(
        core_sigma_mm=float(np.sqrt(s2)),
        tail_sigma_mm=float(np.sqrt(tau2)),
        tail_probability=float(expit(result.x[1])),
        tail_mean_mm=0.0,
    )
