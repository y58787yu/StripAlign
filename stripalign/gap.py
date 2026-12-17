"""Section 5. A single station-gap trend correction at fixed mean gap."""

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import ndtri
from scipy.stats import qmc

from . import geometry as geo
from ._gap_bounds import apply_trend, feasible_rows, gaps, trend_interval
from ._gap_profile import PartialProfile
from .inference import EventJoint

__all__ = ["correct_gap", "gaps", "trend_interval"]


class _Gaussian:
    """Normalized density for increments in the common pose chart."""

    def __init__(self, h, q):
        self.precision_factor = np.linalg.cholesky(h).T / geo.SIGMA
        self.factor = solve_triangular(self.precision_factor, np.eye(len(q)))
        self.mean = -np.linalg.solve(h, q)
        self.log_constant = np.log(np.diag(self.precision_factor)).sum() - (
            0.5 * len(q) * np.log(2 * np.pi)
        )

    def logpdf(self, increments):
        z = (increments - self.mean) @ self.precision_factor.T
        return self.log_constant - 0.5 * (z * z).sum(axis=1)


def _observations(obs, law):
    mask = np.asarray(obs["mask"], dtype=bool)
    u = np.asarray(obs["u"], dtype=float)
    if u.ndim != 2 or u.shape[1] != 12 or mask.shape != u.shape:
        raise ValueError("Expected one coordinate and mask flag per event and plane.")
    wide = np.asarray(obs["wide"], dtype=bool)
    if wide.shape != (len(u),):
        raise ValueError("wide must flag the partial inclined tracks, one flag per event.")
    if law is None:
        single = np.zeros_like(mask)
        indices = np.full(mask.shape, -1, dtype=int)
    else:
        single = np.asarray(obs["single"], dtype=bool)
        indices = np.asarray(obs["table_index"])
        if indices.shape != mask.shape or not np.issubdtype(indices.dtype, np.integer):
            raise ValueError("table_index must hold integer indices with the shape of u.")
    return dict(u=np.where(mask, u, 0.0), mask=mask, wide=wide, single=single, table_index=indices)


def _local_model(fit, obs, law, y, tracks):
    """Subtract only the profiled partial-track block. Keep the prior once."""
    joint = EventJoint(fit, obs, law)
    _, h, q, solved, _, _, htt = joint.linear(y, tracks, False)
    if np.linalg.eigvalsh(htt).min() <= 0:
        raise ArithmeticError("Nonpositive track curvature.")

    wide = obs["wide"]
    geometry, basis = fit.geom(y)
    _, score, curvature = joint.terms(geometry, tracks)
    jg, jt = geo.derivatives(geometry, tracks)
    design = np.einsum("npi,piq->npq", jg[wide], basis, optimize=True)
    response = solved[wide]
    weights = curvature[wide]
    coupling = ((jt[wide] * geo.SCALE).swapaxes(1, 2) * weights[:, None, :]) @ design
    dimension = len(y)
    a = design.reshape(-1, dimension)
    h_inc = a.T @ (weights.reshape(-1, 1) * a)
    h_inc -= coupling.reshape(-1, dimension).T @ response[:, :, :-1].reshape(-1, dimension)
    q_inc = a.T @ score[wide].ravel() - np.einsum("ntq,nt->q", coupling, response[:, :, -1])
    h_base = h - 0.5 * (h_inc + h_inc.T)
    q_base = q - q_inc

    # Preserve the local track-gradient term, including at constrained minima.
    offset = tracks[wide] - geo.SCALE * response[:, :, -1]
    slope = -response[:, :, :-1] * geo.SCALE[None, :, None]
    return _Gaussian(h, q), _Gaussian(h_base, q_base), offset, slope


def _candidate_poses(fit, chart, y):
    ref = fit.ctx["geometry"]
    d = np.einsum("piq,bq->bpi", chart, y, optimize=True)
    return dict(
        centers_mm=ref["centers_mm"] + d[..., :3],
        rotations=geo.rotation_exp(d[..., 3:]) @ ref["rotations"],
        measured_axis=ref["measured_axis"],
    )


def _integrate(fit, obs, law, y, tracks, power, seed, batch_size):
    full, retained, offset, slope = _local_model(fit, obs, law, y, tracks)
    chart = (fit.ctx["scales"][:, None] * (fit.ctx["complement"] @ fit.bq)).reshape(12, 6, -1)
    initial = gaps(fit.geom(y)[0])
    profile = PartialProfile(obs, law)
    weights, changes, groups = [], [], []
    for rep in range(4):
        engine = qmc.Sobol(len(y) + 1, scramble=True, seed=seed + rep)
        points = engine.random_base2(power)
        z = ndtri(np.clip(points[:, 1:], 1e-15, 1 - 1e-15))
        choose = points[:, 0] >= 0.8
        increments = np.empty_like(z)
        for mask, proposal in ((~choose, full), (choose, retained)):
            increments[mask] = proposal.mean + z[mask] @ proposal.factor.T
        # Constants independent of pose cancel in the normalized mean. The
        # retained density contains the through-going tracks and pose prior.
        log_base = retained.logpdf(increments)
        log_mixture = np.logaddexp(np.log(0.8) + full.logpdf(increments), np.log(0.2) + log_base)
        log_ratio = log_base - log_mixture
        for start in range(0, len(points), batch_size):
            v = increments[start : start + batch_size]
            batch = _candidate_poses(fit, chart, y + v)
            ix = feasible_rows(batch)
            if not len(ix):
                continue
            g = dict(
                centers_mm=batch["centers_mm"][ix],
                rotations=batch["rotations"][ix],
                measured_axis=batch["measured_axis"],
            )
            warm = offset + np.einsum("ntq,bq->bnt", slope, v[ix], optimize=True)
            loss = profile(g, warm)
            weights.append(log_ratio[start + ix] - loss / geo.SIGMA**2)
            changes.append((gaps(g) - initial) @ geo.TAU / 6.0)
            groups.append(np.full(len(ix), rep))
    if not weights:
        raise ArithmeticError("No feasible candidate geometry.")
    return _summarize(np.concatenate(weights), np.concatenate(changes), np.concatenate(groups))


def _summarize(log_weights, delta, replicate):
    if not np.isfinite(log_weights).all():
        raise ArithmeticError("Nonfinite profile weights.")
    w = np.exp(log_weights - log_weights.max())
    w /= w.sum()
    mean = float(w @ delta)
    # Delta-method standard error for the ratio of pooled integrals. Only
    # independent scrambles enter the sampling variance.
    mass = np.bincount(replicate, weights=w, minlength=4)
    influence = np.bincount(replicate, weights=w * (delta - mean), minlength=4)
    se = float(np.std(4 * influence, ddof=1) / 2)
    ess, peak = float(1.0 / (w @ w)), float(w.max())
    ok = bool((mass > 0).all() and ess >= 512 and se <= 0.1 and peak <= 0.025)
    return dict(
        mean_correction_mm=mean,
        numerical_mcse_mm=se,
        ess=ess,
        max_weight=peak,
        finite_candidates=len(w),
        converged=ok,
    )


def correct_gap(observations, fit_result, law=None, *, power=13, seed=438900, batch_size=128):
    """Apply one feasible trend correction to an existing alignment.

    Supply the original coordinates, masks, and a Boolean vector named wide
    marking the partial inclined tracks. Use the same observations in the
    same order as in the fit. Start from fit_soft or fit_joint before any
    transverse correction. Pass law for a single-strip alignment or omit
    it for constrained least squares. The default uses four independent
    scrambled Sobol sequences of 8192 points each. Smaller powers reduce
    runtime while leaving the precision requirements unchanged.

    Returns geometry, applied_b in mm, and diagnostics. A failed profile,
    invalid curvature or insufficient precision retains the starting pose.
    The integration error measures numerical precision only.
    """
    if not isinstance(power, (int, np.integer)) or not 0 <= power <= 30:
        raise ValueError("power must be a nonnegative Sobol exponent at most 30.")
    if not isinstance(batch_size, (int, np.integer)) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer.")
    obs = _observations(observations, law)
    fit = geo.Fit(obs["u"], obs["mask"])
    g = fit_result["geometry"]
    y = np.asarray(fit_result["y"] if "y" in fit_result else geo.pilot_chart(fit, g), float)
    tracks = np.asarray(
        fit_result["tracks"] if "tracks" in fit_result else geo.trackfit(g, obs["u"], obs["mask"]),
        float,
    )
    if tracks.shape != (len(obs["u"]), 4) or not np.isfinite(tracks).all():
        raise ValueError("Expected four finite fitted track parameters per event.")
    reference = fit.geom(y)[0]
    for key in ("centers_mm", "rotations", "measured_axis"):
        if not np.allclose(reference[key], g[key], rtol=0, atol=2e-8):
            raise ValueError("Alignment chart differs from the input geometry.")
    interval = trend_interval(g)
    diagnostics = dict(candidates=4 * 2**power, interval_mm=interval, converged=False)
    try:
        diagnostics.update(_integrate(fit, obs, law, y, tracks, power, seed, batch_size))
        if diagnostics["converged"]:
            corrected, b = apply_trend(g, diagnostics["mean_correction_mm"], interval)
            return dict(geometry=corrected, applied_b=b, diagnostics=diagnostics)
        diagnostics["reason"] = "Integration precision requirements were not met."
    except (ArithmeticError, np.linalg.LinAlgError) as error:
        diagnostics.update(converged=False, reason=str(error))
    unchanged = {key: g[key].copy() for key in ("centers_mm", "rotations", "measured_axis")}
    return dict(geometry=unchanged, applied_b=0.0, diagnostics=diagnostics)
