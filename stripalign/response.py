"""Single-strip response for joint alignment and fixed-geometry refinement.

All coordinates and widths are in mm except the first charge parameter (um).
Inputs are supplied in memory. This module neither fits detector constants
nor reads detector files.
"""

import numpy as np

from ._charge import GRID_MM, adc_mass, correlated_mass, fallback_mass


def _planes(values, name):
    values = np.broadcast_to(np.asarray(values, float), (12,))
    if not np.isfinite(values).all():
        raise ValueError(f"{name} must be finite on every plane")
    return values


def _mask(values, shape, name):
    a = np.asarray(values)
    if a.shape != shape or not np.all((a == 0) | (a == 1)):
        raise ValueError(f"{name} must be a Boolean array of shape {shape}")
    return a.astype(bool)


def build_response(
    u,
    mask,
    single,
    wide,
    adc,
    noise,
    *,
    charge,
    core_sigma_mm,
    tail_sigma_mm,
    tail_probability,
    tail_mean_mm=0.0,
    common_sd_adc=0.0,
    offset_adc=0.0,
    noise_scale=1.0,
    eligible=None,
    reference_noise=None,
    blank_mean=None,
    blank_covariance=None,
    neighbour_coupling=0.0,
):
    """Return an observation dictionary and an EventResponse sharing table indices.

    u, mask and single have shape (N, 12). u is the conventional coordinate,
    i.e. strip centre for singles or centroid for larger clusters. wide is a
    Boolean (N,) flag for partial inclined tracks. adc has shape (N, 12, 5)
    and contains signed, baseline-subtracted readings in order -2 through +2.
    Only valid single-strip hits use these readings. noise gives channel
    standard deviations in ADC units, broadcastable to the adc shape.

    charge is (spread_um, sharing_per_side, amplitude_mpv_adc, landau_scale_adc).
    Core/tail parameters, common_sd_adc, offset_adc and noise_scale are scalars
    or length-12 vectors. The offset describes the residual mean per plane.
    All parameters must be supplied from independent calibration.

    Supply blank_mean (12, 5) and blank_covariance (12, 5, 5) for the
    standardized noise measured in blank windows. neighbour_coupling adds
    a fraction of the expected seed signal to the higher-numbered neighbour.
    This model uses the supplied channel noise directly. The offset, scale
    and common noise above then apply only to the selection-based fallback.
    Omitting both blank statistics selects the diagonal-plus-common model.

    An optional (N, 12) eligible mask marks usable ADC windows. Missing
    windows, including any with nonfinite signals or invalid noise, require
    reference_noise, the typical channel noise broadcastable to (12, 5).
    In that case the common single-strip response supplies the hit density.
    """
    u = np.asarray(u, float)
    if u.ndim != 2 or u.shape[1] != 12:
        raise ValueError("u must have shape (N, 12)")
    mask = _mask(mask, u.shape, "mask")
    single = _mask(single, u.shape, "single") & mask
    wide = _mask(wide, (len(u),), "wide")
    if not np.isfinite(u[mask]).all():
        raise ValueError("Every valid hit needs a finite coordinate")

    charge = np.asarray(charge, float)
    if (
        charge.shape != (4,)
        or not np.isfinite(charge).all()
        or np.any(charge[[0, 2, 3]] <= 0)
        or not 0 <= charge[1] <= 1
    ):
        raise ValueError("Expected positive spread, MPV and scale, and sharing in [0, 1]")
    common = _planes(common_sd_adc, "common_sd_adc")
    scale = _planes(noise_scale, "noise_scale")
    offset = _planes(offset_adc, "offset_adc")
    if np.any(common < 0) or np.any(scale <= 0):
        raise ValueError("Common noise must be nonnegative and noise scale positive")
    cfg = dict(
        core_sigma_mm=_planes(core_sigma_mm, "core_sigma_mm"),
        tail_sigma_mm=_planes(tail_sigma_mm, "tail_sigma_mm"),
        tail_probability=_planes(tail_probability, "tail_probability"),
        tail_mean_mm=_planes(tail_mean_mm, "tail_mean_mm"),
    )
    coupling = _planes(neighbour_coupling, "neighbour_coupling")
    if (blank_covariance is None) != (blank_mean is None):
        raise ValueError("Supply blank_mean and blank_covariance together")
    if blank_covariance is None:
        if np.any(coupling != 0):
            raise ValueError("A neighbour coupling requires the calibrated blank window model")
    else:
        mean = np.broadcast_to(np.asarray(blank_mean, float), (12, 5))
        cov = np.broadcast_to(np.asarray(blank_covariance, float), (12, 5, 5))
        if not (np.isfinite(mean).all() and np.isfinite(cov).all()):
            raise ValueError("Nonfinite blank window calibration")
        if not np.allclose(cov, cov.swapaxes(-1, -2), atol=1e-12, rtol=1e-10):
            raise ValueError("Blank covariance must be symmetric")
        if np.min(np.linalg.eigvalsh(cov)) <= 0.0:
            raise ValueError("Blank covariance must be positive definite")

    adc = np.asarray(adc, float)
    if adc.shape != u.shape + (5,):
        raise ValueError("adc must have shape (N, 12, 5)")
    noise = np.broadcast_to(np.asarray(noise, float), adc.shape)
    rows, plane = np.where(single)
    q, sd = adc[rows, plane], noise[rows, plane]
    good = np.all(np.isfinite(q) & np.isfinite(sd) & (sd > 0), axis=1)
    if eligible is not None:
        good &= _mask(eligible, u.shape, "eligible")[rows, plane]

    mass = np.empty((len(rows), len(GRID_MM)))
    if (~good).any():
        if reference_noise is None:
            raise ValueError("Provide reference_noise for incomplete single-strip windows")
        typical = np.broadcast_to(np.asarray(reference_noise, float), (12, 5))
        if not np.isfinite(typical).all() or np.any(typical <= 0):
            raise ValueError("reference_noise must be finite and positive")
        mass[~good] = fallback_mass(charge, typical, scale, common, offset)[plane[~good]]
    if good.any():
        j = plane[good]
        if blank_covariance is None:
            mass[good] = adc_mass(
                charge, q[good] - offset[j, None], sd[good] * scale[j, None], common[j]
            )
        else:
            mass[good] = correlated_mass(charge, q[good], sd[good], j, mean, cov, coupling)

    index = np.full(u.shape, -1, dtype=np.int64)
    index[rows, plane] = np.arange(len(rows))
    o = dict(u=np.where(mask, u, 0.0), mask=mask, single=single, wide=wide, table_index=index)
    return o, EventResponse(GRID_MM, mass, plane, cfg, good)


class EventResponse:
    """Discrete per-hit position masses and their core/tail likelihood.

    Prefer build_response to construct this object. Each row corresponds to
    one single-strip hit and is addressed by observations["table_index"].
    """

    def __init__(self, grid, mass, plane_ids, cfg, adc_eligible=None):
        self.grid = np.array(grid, dtype=float, copy=True)
        self.mass = np.array(mass, dtype=float, order="C", copy=True)
        self.plane_ids = np.asarray(plane_ids, dtype=np.int64)
        if (
            self.grid.ndim != 1
            or not np.isfinite(self.grid).all()
            or self.plane_ids.ndim != 1
            or self.mass.shape != (len(plane_ids), len(grid))
            or np.any((self.plane_ids < 0) | (self.plane_ids >= 12))
        ):
            raise ValueError("Invalid grid, plane indices or mass dimensions")
        total = self.mass.sum(axis=1, keepdims=True)
        if not np.isfinite(total).all() or np.any(self.mass < 0) or np.any(total <= 0):
            raise ValueError("Invalid probability masses")
        self.mass /= total
        self.logmass = np.log(np.maximum(self.mass, 1e-300))
        if adc_eligible is None:
            adc_eligible = np.zeros(len(plane_ids), dtype=bool)
        self.adc_eligible = _mask(adc_eligible, self.plane_ids.shape, "adc_eligible")

        self.cfg = {
            key: _planes(cfg[key], key).copy()
            for key in ("core_sigma_mm", "tail_sigma_mm", "tail_probability", "tail_mean_mm")
        }
        if np.any(self.cfg["core_sigma_mm"] <= 0) or np.any(self.cfg["tail_sigma_mm"] <= 0):
            raise ValueError("Core and tail widths must be positive")
        if np.any((self.cfg["tail_probability"] <= 0) | (self.cfg["tail_probability"] >= 1)):
            raise ValueError("Tail probabilities must lie strictly between 0 and 1")
        self.s2 = self.cfg["core_sigma_mm"][self.plane_ids] ** 2
        self.tau2 = self.cfg["tail_sigma_mm"][self.plane_ids] ** 2
        self.tail_rate = self.cfg["tail_probability"][self.plane_ids]
        self.tail_location = self.cfg["tail_mean_mm"][self.plane_ids]
        self.prior_mean = self.mass @ self.grid
        self.prior_variance = np.maximum(0.0, self.mass @ (self.grid**2) - self.prior_mean**2)
        self.tail_mean = np.where(self.adc_eligible, self.prior_mean, 0.0)
        self.tail_variance = self.prior_variance.copy()

    def _inputs(self, d, ids):
        d = np.atleast_1d(np.asarray(d, float))
        ids = np.atleast_1d(np.asarray(ids))
        if d.ndim != 1 or ids.shape != d.shape or (ids.size and ids.dtype.kind not in "iu"):
            raise ValueError("Expect one integer response index for each displacement")
        if np.any((ids < 0) | (ids >= len(self.mass))):
            raise IndexError("Invalid response table index")
        return d, ids.astype(np.int64, copy=False)

    def _mixture(self, d, ids, extra):
        """Log density, core probability and moments conditional on the core."""
        v = self.s2[ids] + extra
        vt = self.tau2[ids] + extra
        z = self.logmass[ids] - 0.5 * (d[:, None] - self.grid) ** 2 / v[:, None]
        maximum = z.max(axis=1)
        weights = np.exp(z - maximum[:, None])
        total = weights.sum(axis=1)
        mean = (weights * self.grid).sum(axis=1) / total
        var = np.maximum(0.0, (weights * self.grid**2).sum(axis=1) / total - mean**2)
        log_core = np.log(total) + maximum - 0.5 * np.log(2 * np.pi * v)
        log_core += np.log1p(-self.tail_rate[ids])
        log_tail = np.log(self.tail_rate[ids]) - 0.5 * np.log(2 * np.pi * vt)
        log_tail -= 0.5 * (d - self.tail_location[ids]) ** 2 / vt
        log_mix = np.logaddexp(log_core, log_tail)
        return log_mix, np.exp(log_core - log_mix), mean, var

    def evaluate(self, d, ids):
        """Loss and its first two derivatives in d = prediction minus strip centre.

        The common (0.05 mm)^2 scale matches the quadratic multi-strip loss.
        """
        d, ids = self._inputs(d, ids)
        result = np.empty((3, len(d)))
        for start in range(0, len(d), 512):
            block = slice(start, start + 512)
            x, i = d[block], ids[block]
            log_mix, w, mean, var = self._mixture(x, i, 0.0)
            v, vt = self.s2[i], self.tau2[i]
            sc = (x - mean) / v
            st = (x - self.tail_location[i]) / vt
            result[0, block] = -log_mix
            result[1, block] = w * sc + (1 - w) * st
            result[2, block] = (
                w * (1 / v - var / v**2) + (1 - w) / vt - w * (1 - w) * (sc - st) ** 2
            )
        return tuple(0.05**2 * result)

    def posterior(self, d, ids, extra_variance=None):
        """Refine offsets with a leave-one-plane-out prediction and its variance.

        Nonfinite predictions or variances give the ADC-only limit. The
        returned core probability is undefined in this case.
        """
        d, ids = self._inputs(d, ids)
        extra = (
            np.zeros_like(d)
            if extra_variance is None
            else np.broadcast_to(np.asarray(extra_variance, float), d.shape)
        )
        if np.any(extra < 0):
            raise ValueError("Negative prediction variance")
        prior = self.prior_mean[ids]
        out = np.column_stack(
            (prior, self.prior_variance[ids], np.full(len(ids), np.nan), prior, prior)
        )
        good = np.flatnonzero(np.isfinite(d) & np.isfinite(extra))
        for start in range(0, len(good), 512):
            rows = good[start : start + 512]
            i = ids[rows]
            _, w, mean, var = self._mixture(d[rows], i, extra[rows])
            shift = w * mean + (1 - w) * self.tail_mean[i]
            second = w * (var + mean**2) + (1 - w) * (
                self.tail_variance[i] + self.tail_mean[i] ** 2
            )
            out[rows, 0] = shift
            out[rows, 1] = np.maximum(second - shift**2, 0.0)
            out[rows, 2] = w
            out[rows, 3] = mean
        names = ("shift_mm", "variance_mm2", "core_probability", "core_mean_mm", "adc_mean_mm")
        return dict(zip(names, out.T, strict=True))
