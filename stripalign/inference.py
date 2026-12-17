"""Single-strip likelihood, joint pose fit and fixed-geometry inference.

Track parameters are profiled independently at fixed plane poses. Each
leave-one-plane-out fit is initialized without the omitted observation.
"""

import numpy as np
from scipy.optimize import minimize

from . import geometry as base
from .geometry import SCALE, SIGMA, derivatives

WORKING_CURVATURE_FLOOR = 0.002


class TrackProfileError(RuntimeError):
    """Retain the failed rows instead of silently treating them as converged."""

    def __init__(self, message, rows=None, tracks=None):
        super().__init__(message)
        self.rows = None if rows is None else np.asarray(rows, dtype=int)
        self.tracks = tracks


def _arrays(o, law, mask=None):
    u = np.asarray(o["u"], dtype=float)
    original_mask = np.asarray(o["mask"], dtype=bool)
    single = np.asarray(o["single"], dtype=bool)
    indices = np.asarray(
        o["table_index"] if "table_index" in o else np.full(u.shape, -1, dtype=np.int64)
    )
    if u.ndim != 2 or not len(u) or u.shape[1] != 12:
        raise ValueError("Expected (events,12) raw hit coordinates")
    if any(a.shape != u.shape for a in (original_mask, single, indices)):
        raise ValueError("Observation masks/table indices have incompatible shapes")
    if not np.issubdtype(indices.dtype, np.integer) and (
        not np.isfinite(indices).all() or not np.equal(indices, np.floor(indices)).all()
    ):
        raise ValueError("table_index must contain exact integer indices")
    indices = indices.astype(np.int64, copy=False)
    use = original_mask.copy() if mask is None else np.asarray(mask, bool).copy()
    if use.shape != u.shape or np.any(use & ~original_mask):
        raise ValueError("Inference mask must be a subset of the raw valid mask")
    if not np.isfinite(u[use]).all():
        raise ValueError("Nonfinite raw coordinate at an active measurement")
    active_single = single & use
    ids = indices[active_single]
    if len(ids) and law is None:
        raise ValueError("Single-strip measurements require a response model")
    if np.any(ids < 0):
        raise ValueError("Every active single hit needs a response table index")
    if hasattr(law, "plane_ids") and len(ids):
        if ids.max() >= len(law.plane_ids):
            raise ValueError("Response table index outside law arrays")
        planes = np.where(active_single)[1]
        if not np.array_equal(np.asarray(law.plane_ids)[ids], planes):
            raise ValueError("Event-response table index points to the wrong plane")
    return np.where(use, u, 0.0), use, active_single, indices


def _terms(g, tracks, u, mask, single, table_index, law):
    d = np.where(mask, base.predict(g, tracks) - u, 0.0)
    loss = 0.5 * d * d
    score = d.copy()
    curvature = mask.astype(float)
    ij = np.where(single & mask)
    if len(ij[0]):
        loss[ij], score[ij], curvature[ij] = law.evaluate(d[ij], table_index[ij])
    if not all(np.isfinite(a).all() for a in (loss, score, curvature)):
        raise ValueError("Nonfinite event-response loss, score or curvature")
    return loss.sum(1), score, curvature


def _track_system(g, tracks, score, curvature, mask):
    _, jt = base.derivatives(g, tracks)
    scaled = jt * SCALE
    weight = np.where(mask, np.maximum(curvature, WORKING_CURVATURE_FLOOR), 0.0)
    gradient = np.einsum("npi,np->ni", scaled, score)
    hessian = (scaled.swapaxes(1, 2) * weight[:, None, :]) @ scaled
    hessian = 0.5 * (hessian + hessian.swapaxes(1, 2))
    return gradient, hessian


def _identifiable_raw_tracks(g, mask):
    # The scale makes position and slope columns comparable. A deficient
    # system is not inverted with a pseudoinverse and misreported as precise.
    _, jt = base.derivatives(g, np.zeros((len(mask), 4)))
    a = jt * SCALE * mask[:, :, None]
    h = a.swapaxes(1, 2) @ a
    eigen = np.linalg.eigvalsh(h)
    good = (eigen[:, -1] > 0) & (eigen[:, 0] > np.maximum(1e-18, 1e-12 * eigen[:, -1]))
    return good


class EventJoint:
    """Profile track coordinates with a Schur complement at each pose update."""

    def __init__(self, f, o, law):
        u, mask, single, table_index = _arrays(o, law)
        if not np.array_equal(f.mask, mask) or not np.allclose(
            f.u[mask], u[mask], rtol=0, atol=1e-13
        ):
            raise ValueError("Fit observations differ from the event-response observations")
        self.f, self.single, self.law = f, single, law
        self.ij = np.where(single)
        self.table_index = table_index
        self.response_ids = table_index[self.ij]

    def terms(self, g, t):
        d = np.where(self.f.mask, base.predict(g, t) - self.f.u, 0.0)
        loss = 0.5 * d * d
        score = d.copy()
        curvature = self.f.mask.astype(float)
        if len(self.ij[0]):
            loss[self.ij], score[self.ij], curvature[self.ij] = self.law.evaluate(
                d[self.ij], self.response_ids
            )
        return loss, score, curvature

    def cost(self, y, t):
        g, _ = self.f.geom(y)
        loss, _, _ = self.terms(g, t)
        return loss.sum() + 0.5 * SIGMA**2 * np.sum((self.f.prior @ y) ** 2)

    def linear(self, y, t, working):
        f = self.f
        g, b = f.geom(y)
        loss, score, curv = self.terms(g, t)
        jg, jt = derivatives(g, t)
        jt = jt * SCALE
        design = np.einsum("npi,piq->npq", jg, b, optimize=True)
        # A positive working metric safeguards descent across the core/tail transition.
        weights = (
            np.where(f.mask, np.maximum(curv, WORKING_CURVATURE_FLOOR), 0.0) if working else curv
        )
        wt = jt.swapaxes(1, 2) * weights[:, None, :]
        ht = wt @ jt
        coupling = wt @ design
        gt = (jt.swapaxes(1, 2) @ score[:, :, None])[:, :, 0]
        solved = np.linalg.solve(ht, np.concatenate((coupling, gt[:, :, None]), axis=2))
        A = design.reshape(-1, 54)
        H = (
            A.T @ (weights.reshape(-1, 1) * A)
            - coupling.reshape(-1, 54).T @ solved[:, :, :54].reshape(-1, 54)
            + SIGMA**2 * (f.prior.T @ f.prior)
        )
        grad = A.T @ score.ravel() + SIGMA**2 * f.prior.T @ (f.prior @ y)
        pg = grad - np.einsum("ntq,nt->q", coupling, solved[:, :, -1])
        cost = loss.sum() + 0.5 * SIGMA**2 * np.sum((f.prior @ y) ** 2)
        return cost, (H + H.T) / 2, pg, solved, grad, gt, ht

    def run(self, y, t):
        f = self.f
        direct = 0
        constrained = 0
        # Use the full quadratic step only inside the allowed assembly region.
        for it in range(2500):
            cost, H, pg, sol, gg, gt, _ = self.linear(y, t, True)
            dy = -np.linalg.solve(H, pg)
            if f.bounds(y + dy)[0].min() >= -1e-7:
                direct += 1
            else:
                constrained += 1

                def quad(z, y=y, H=H, pg=pg):
                    diff = z - y
                    v = H @ diff
                    return diff @ (pg + 0.5 * v), pg + v

                constraints = dict(
                    type="ineq", fun=lambda z: f.bounds(z)[0], jac=lambda z: f.bounds(z)[1]
                )
                opt = minimize(
                    quad,
                    y,
                    method="SLSQP",
                    jac=True,
                    constraints=constraints,
                    options={"ftol": 1e-12, "maxiter": 120},
                )
                if not opt.success or not np.isfinite(opt.x).all():
                    raise RuntimeError(f"Constrained pose step failed ({opt.message})")
                dy = opt.x - y
            dt = -(sol[:, :, -1] + sol[:, :, :54] @ dy)
            derivative = gg @ dy + np.sum(gt * dt)
            if abs(derivative) < 1e-9 and abs(gt).max() < 2e-5 and f.bounds(y)[0].min() > -1e-7:
                return (
                    y,
                    t,
                    dict(
                        iterations=it,
                        decrement=float(-derivative),
                        track_gradient=float(abs(gt).max()),
                        cost=float(cost),
                        exact_feasible_quadratic_steps=direct,
                        constrained_quadratic_steps=constrained,
                    ),
                )
            for k in range(25):
                alpha = 0.5**k
                new_y = y + alpha * dy
                new_t = t + alpha * dt * SCALE
                # Project back across any curved boundary crossed by this chord.
                for _ in range(6):
                    cv, normal = f.bounds(new_y)
                    violated = cv < -2e-10
                    if not violated.any():
                        break
                    correction = np.linalg.lstsq(
                        normal[violated], -cv[violated] + 2e-10, rcond=1e-11
                    )[0]
                    new_y = new_y + correction
                if (
                    f.bounds(new_y)[0].min() >= -1e-7
                    and self.cost(new_y, new_t) <= cost + 1e-4 * alpha * min(0, derivative) + 1e-13
                ):
                    break
            else:
                raise RuntimeError(f"line search: {it}, {derivative}, {abs(gt).max()}")
            y, t = new_y, new_t
        raise RuntimeError(f"iterations exhausted: {derivative}, {abs(gt).max()}")


def track_profile(
    g,
    o,
    law,
    mask=None,
    *,
    max_iterations=4000,
    gradient_tolerance=2e-5,
    require_all=True,
):
    """Fit raw selected layers at a fixed geometry, with a fresh raw-only start.

    Returns tracks[N,4] and diagnostics, including working_hessian[N,4,4].
    If require_all=False, geometrically underdetermined rows remain NaN and
    identifiable=False. Numerical optimizer failures still raise explicitly.
    """
    if max_iterations < 1 or not np.isfinite(gradient_tolerance) or gradient_tolerance <= 0:
        raise ValueError("Positive profile iteration limit and tolerance required")
    u, use, single, ids = _arrays(o, law, mask)
    identifiable = _identifiable_raw_tracks(g, use)
    bad = np.flatnonzero(~identifiable)
    if require_all and len(bad):
        raise TrackProfileError(f"{len(bad)} raw track systems are underdetermined", bad)
    rows = np.flatnonzero(identifiable)
    answer = np.full((len(u), 4), np.nan)
    systems = np.full((len(u), 4, 4), np.nan)
    final_gradient = np.full(len(u), np.nan)
    iterations = np.zeros(len(u), dtype=int)
    costs = np.full(len(u), np.nan)
    scored_track_evaluations = 0
    if len(rows):
        uu, mm, ss, ii = u[rows], use[rows], single[rows], ids[rows]
        # Crucially, this call sees only the current mask; target coordinates
        # and previously corrected coordinates cannot enter the initial fit.
        t = base.trackfit(g, uu, mm)
        pending = np.arange(len(rows))
        for iteration in range(max_iterations + 1):
            # At fixed geometry each converged track can be held fixed.
            cost, score, curvature = _terms(
                g, t[pending], uu[pending], mm[pending], ss[pending], ii[pending], law
            )
            scored_track_evaluations += len(pending)
            gradient, h = _track_system(g, t[pending], score, curvature, mm[pending])
            norm = np.max(abs(gradient), axis=1)
            active = norm >= gradient_tolerance
            done = pending[~active]
            systems[rows[done]] = h[~active]
            final_gradient[rows[done]] = norm[~active]
            costs[rows[done]] = cost[~active]
            if not active.any():
                break
            if iteration == max_iterations:
                raise TrackProfileError(
                    "Fixed-geometry profile iteration limit reached", rows[pending[active]], t
                )
            pending = pending[active]
            gradient, h, cost = gradient[active], h[active], cost[active]
            step = -np.linalg.solve(h, gradient[:, :, None])[:, :, 0]
            directional = np.sum(gradient * step, axis=1)
            if np.any(directional >= 0):
                raise TrackProfileError("Non-descent profile step", rows[pending], t)
            initial = t[pending].copy()
            alpha = np.ones(len(pending))
            accepted = np.zeros(len(pending), bool)
            for _ in range(30):
                waiting = np.flatnonzero(~accepted)
                chosen = pending[waiting]
                proposed = initial[waiting] + alpha[waiting, None] * step[waiting] * SCALE
                trial = _terms(g, proposed, uu[chosen], mm[chosen], ss[chosen], ii[chosen], law)[0]
                scored_track_evaluations += len(waiting)
                ok = trial <= cost[waiting] + 1e-4 * alpha[waiting] * directional[waiting] + 1e-13
                t[chosen[ok]] = proposed[ok]
                accepted[waiting[ok]] = True
                if accepted.all():
                    break
                alpha[~accepted] *= 0.5
            else:
                raise TrackProfileError(
                    "Fixed-geometry profile line search failed", rows[pending[~accepted]], t
                )
            iterations[rows[pending]] += 1
        answer[rows] = t
    diagnostics = dict(
        identifiable=identifiable,
        converged=identifiable.copy(),
        underdetermined_rows=bad,
        iterations=iterations,
        max_scaled_gradient=final_gradient,
        working_hessian=systems,
        cost=costs,
        initialization="Ordinary straight fit to the currently selected raw coordinates only",
        uses_refined_coordinates=False,
        working_curvature_floor=WORKING_CURVATURE_FLOOR,
        active_row_optimization=True,
        scored_track_evaluations=scored_track_evaluations,
    )
    return answer, diagnostics


def fit_joint(o, law, initial_geometry):
    """Fit the event likelihood from a supplied observable initial geometry.

    Supply the geometry returned by fit_soft as the starting pose. The result
    includes the fitted geometry, its 54 parameters, track states and diagnostics.
    Use this result directly for correct_gap. Apply correct_transverse only
    to each final geometry where the zero-mean-slope assumption holds.
    """
    u, mask, single, _ = _arrays(o, law)
    if not _identifiable_raw_tracks(initial_geometry, mask).all():
        raise TrackProfileError("Global-fit inputs contain an underdetermined track")
    f = base.Fit(u, mask)
    y0 = base.pilot_chart(f, initial_geometry)
    t0, initialization = track_profile(initial_geometry, o, law)
    joint = EventJoint(f, o, law)
    y, t, info = joint.run(y0, t0)
    geometry = f.geom(y)[0]
    if not base.feasibility(geometry)["feasible"] or f.bounds(y)[0].min() < -1e-7:
        raise RuntimeError("Event-ADC fit left the feasible region")
    info.update(
        input_events=len(u),
        input_hits=int(mask.sum()),
        single_hits=int(single.sum()),
        initial_max_track_gradient=float(np.nanmax(initialization["max_scaled_gradient"])),
        objective="Per-hit raw ADC marginal factors for single hits; quadratic multi-strip term and pose prior",
        all_valid_layers_in_joint_fit=True,
        posterior_outputs_fed_back_as_observations=False,
        geometry_parameters=54,
        full_plane_rotations=True,
    )
    return dict(geometry=geometry, y=y, tracks=t, diagnostics=info)


def loo_inference(g, o, law, *, max_iterations=4000, gradient_tolerance=2e-5):
    """Target-excluded predictions and posteriors at a fixed geometry/model.

    predicted_u and prediction_variance_mm2 cover every valid target, including
    multi-strip hits. Posterior variance/probability apply only to single hits;
    multi-strip coordinates remain unchanged. Underdetermined cavity rows use
    law.posterior(..., extra_variance=inf), retaining the ADC-only estimate.
    """
    u, mask, single, ids = _arrays(o, law)
    raw = np.asarray(o["u"], float)
    predicted = np.full(u.shape, np.nan)
    pred_var = np.full(u.shape, np.inf)
    refined = raw.copy()
    posterior_var = np.full(u.shape, np.nan)
    core_probability = np.full(u.shape, np.nan)
    core_mean = np.full(u.shape, np.nan)
    adc_mean = np.full(u.shape, np.nan)
    evaluable = np.zeros(u.shape, bool)
    adc_fallback = np.zeros(u.shape, bool)
    details = []
    for plane in range(12):
        target_rows = np.flatnonzero(mask[:, plane])
        if not len(target_rows):
            continue
        subset = dict(
            u=raw[target_rows],
            mask=mask[target_rows],
            single=np.asarray(o["single"], bool)[target_rows],
            table_index=ids[target_rows],
        )
        omitted = subset["mask"].copy()
        omitted[:, plane] = False
        t, diag = track_profile(
            g,
            subset,
            law,
            mask=omitted,
            max_iterations=max_iterations,
            gradient_tolerance=gradient_tolerance,
            require_all=False,
        )
        good = diag["identifiable"]
        local_rows = np.flatnonzero(good)
        if len(local_rows):
            tg = t[local_rows]
            prediction = base.predict(g, tg)[:, plane]
            _, jt = base.derivatives(g, tg)
            target_jacobian = jt[:, plane, :] * SCALE
            h = diag["working_hessian"][local_rows]
            inverse_times_j = np.linalg.solve(h, target_jacobian[:, :, None])[:, :, 0]
            variance = SIGMA**2 * np.sum(target_jacobian * inverse_times_j, axis=1)
            if not np.isfinite(variance).all() or np.any(variance < -1e-12):
                raise RuntimeError("Invalid target prediction variance")
            variance = np.maximum(variance, 0.0)  # floating-point roundoff only
            rows = target_rows[local_rows]
            predicted[rows, plane] = prediction
            pred_var[rows, plane] = variance
            evaluable[rows, plane] = True
        positions = target_rows[single[target_rows, plane]]
        if len(positions):
            hit_ids = ids[positions, plane]
            d = predicted[positions, plane] - raw[positions, plane]
            # Nonfinite prediction / infinite variance invokes the documented
            # ADC-only limit. No input hit or event is silently removed.
            result = law.posterior(d, hit_ids, extra_variance=pred_var[positions, plane])
            for key in (
                "shift_mm",
                "variance_mm2",
                "core_probability",
                "core_mean_mm",
                "adc_mean_mm",
            ):
                if np.asarray(result[key]).shape != (len(positions),):
                    raise ValueError("Unexpected posterior output shape: " + key)
            shift = np.asarray(result["shift_mm"])
            pv = np.asarray(result["variance_mm2"])
            if not np.isfinite(shift).all() or not np.isfinite(pv).all() or np.any(pv < -1e-12):
                raise ValueError("Nonfinite/negative single-hit posterior output")
            refined[positions, plane] = raw[positions, plane] + shift
            posterior_var[positions, plane] = np.maximum(pv, 0.0)
            core_probability[positions, plane] = result["core_probability"]
            core_mean[positions, plane] = result["core_mean_mm"]
            adc_mean[positions, plane] = result["adc_mean_mm"]
            if hasattr(law, "adc_eligible"):
                adc_fallback[positions, plane] = ~np.asarray(law.adc_eligible, bool)[hit_ids]
        details.append(
            dict(
                plane=plane,
                target_hits=len(target_rows),
                predicted_hits=int(good.sum()),
                underdetermined_hits=int((~good).sum()),
                maximum_iterations=int(diag["iterations"].max()) if len(target_rows) else 0,
                maximum_track_gradient=float(np.nanmax(diag["max_scaled_gradient"]))
                if good.any()
                else None,
            )
        )
    raw_prediction_residual = np.where(evaluable, raw - predicted, np.nan)
    return dict(
        refined_u=refined,
        predicted_u=predicted,
        prediction_variance_mm2=pred_var,
        posterior_variance_mm2=posterior_var,
        core_probability=core_probability,
        core_mean_mm=core_mean,
        adc_mean_mm=adc_mean,
        evaluable=evaluable,
        adc_fallback=adc_fallback,
        cavity_unavailable=mask & ~evaluable,
        raw_prediction_residual_mm=raw_prediction_residual,
        diagnostics=dict(
            planes=details,
            all_original_hits_retained=True,
            uses_previously_corrected_hits=False,
            target_layer_excluded_from_initialization_and_objective=True,
            conditioning="Supplied fixed geometry and frozen response model",
            covariance="SIGMA^2 J_target_scaled inv(H_working) J_target_scaled^T; fixed-geometry local approximation",
            covariance_includes_geometry_uncertainty=False,
            single_posterior_variance_only=True,
            nonpredictable_targets_use_adc_only_posterior=True,
        ),
    )
