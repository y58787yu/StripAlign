"""Nonlinear, fixed-geometry fits of the partial inclined tracks."""

import numpy as np
from scipy.optimize import minimize

from ._profile_response import ProfileResponse
from .geometry import SCALE
from .response import EventResponse

_GRADIENT_TOL = 2e-8
_MAX_ITER = 4000


class PartialProfile:
    """Evaluate the original hit loss at each candidate's refitted tracks."""

    def __init__(self, observations, law):
        wide = observations["wide"]
        self.use = observations["mask"][wide]
        self.u = np.where(self.use, observations["u"][wide], 0.0)
        self.single = self.use & observations["single"][wide]
        self.ids = observations["table_index"][wide]
        self.law = law
        if isinstance(law, EventResponse) and self.single.any():
            self.law = ProfileResponse(law, self.ids[self.single])

    def __call__(self, geometry, warm):
        """Return one scaled loss per candidate, excluding the pose penalty."""
        count = len(geometry["centers_mm"])
        n = len(self.u)
        if not n:
            return np.zeros(count)
        rotations = geometry["rotations"]
        axes = geometry["measured_axis"]
        self.c = geometry["centers_mm"]
        self.e = np.take_along_axis(rotations, axes[None, :, None, None], axis=-1)[..., 0]
        self.n = rotations[..., 2]
        initial = np.zeros((count * n, 4))
        raw, cost = self._solve(initial, False)
        if self.law is not None:
            _, cost = self._solve(raw, True)
        _, warm_cost = self._solve(warm.reshape(-1, 4), self.law is not None)
        best = np.where(warm_cost < cost - 1e-13, warm_cost, cost)
        if not np.isfinite(best).all():
            raise ArithmeticError("Neither start converged for a partial track.")
        return best.reshape(count, n).sum(axis=1)

    def _terms(self, tracks, index, use_response):
        candidate, row = np.divmod(index, len(self.u))
        e, n = self.e[candidate], self.n[candidate]
        point = np.column_stack((tracks[:, :2], np.full(len(tracks), 375.0)))
        direction = np.column_stack((tracks[:, 2:], np.ones(len(tracks))))
        rel = point[:, None, :] - self.c[candidate]
        den = np.einsum("ij,ipj->ip", direction, n)
        if np.any(abs(den) < 1e-12):
            raise ArithmeticError("A candidate track is parallel to a plane.")
        distance = -np.einsum("ipj,ipj->ip", rel, n) / den
        crossing = rel + distance[..., None] * direction[:, None, :]
        prediction = np.einsum("ipj,ipj->ip", crossing, e)
        valid = self.use[row]
        d = np.where(valid, prediction - self.u[row], 0.0)
        loss, score, curvature = 0.5 * d**2, d.copy(), valid.astype(float)
        if use_response:
            select = self.single[row]
            if np.any(select):
                loss[select], score[select], curvature[select] = self.law.evaluate(
                    d[select], self.ids[row][select]
                )
        factor = np.einsum("ij,ipj->ip", direction, e) / den
        a = e[..., :2] - factor[..., None] * n[..., :2]
        jac = np.concatenate((a, distance[..., None] * a), axis=2) * SCALE
        gradient = np.einsum("npi,np->ni", jac, score)
        h = jac.swapaxes(1, 2) @ (curvature[..., None] * jac)
        return loss.sum(axis=1), gradient, 0.5 * (h + h.swapaxes(1, 2))

    def _solve(self, initial, use_response):
        t = initial.copy()
        costs = np.full(len(t), np.inf)
        active = np.arange(len(t))
        tol = _GRADIENT_TOL if use_response else 3e-10
        # Batch the common short solves. Only the search metric is damped,
        # never the hit probability or the pose curvature used for integration.
        for _ in range(24):
            if not len(active):
                break
            value, gradient, h = self._terms(t[active], active, use_response)
            done = np.max(abs(gradient), axis=1) < tol
            costs[active[done]] = value[done]
            active = active[~done]
            if not len(active):
                break
            value, gradient, h = value[~done], gradient[~done], h[~done]
            if use_response:
                eig = np.linalg.eigvalsh(h)
                floor = np.maximum(1e-12, 1e-6 * abs(eig).max(axis=1))
                shift = np.where(eig[:, 0] <= 0, floor - eig[:, 0], 0.0)
                h += shift[:, None, None] * np.eye(4)
            step = -np.linalg.solve(h, gradient[..., None])[..., 0]
            slope = np.sum(gradient * step, axis=1)
            if np.any(slope >= 0):
                raise ArithmeticError("Non-descent direction for a partial track.")
            allowance = 1e-13 + 64 * np.finfo(float).eps * np.maximum(1.0, abs(value))
            waiting = np.arange(len(active))
            for k in range(30):
                alpha = 0.5**k
                rows = active[waiting]
                proposal = t[rows] + alpha * step[waiting] * SCALE
                trial = self._terms(proposal, rows, use_response)[0]
                accept = (
                    trial <= value[waiting] + 1e-4 * alpha * slope[waiting] + allowance[waiting]
                )
                t[rows[accept]] = proposal[accept]
                waiting = waiting[~accept]
                if not len(waiting):
                    break
            if len(waiting):
                active = np.delete(active, waiting)

        # Difficult rows retain the same objective and are checked separately.
        for i in np.flatnonzero(~np.isfinite(costs)):
            t[i], costs[i] = self._polish(i, t[i], use_response)
        return t, costs

    def _polish(self, i, track, use_response):
        index = np.array([i])
        tol = _GRADIENT_TOL if use_response else 2e-6

        def objective(x):
            value, grad, _ = self._terms((x * SCALE)[None], index, use_response)
            return float(value[0]), grad[0]

        x = track / SCALE
        f0, _ = objective(x)
        result = minimize(
            objective,
            x,
            jac=True,
            method="BFGS",
            options={"maxiter": _MAX_ITER - 24, "gtol": _GRADIENT_TOL},
        )
        x = result.x
        cost, gradient = objective(x)
        if np.max(abs(gradient)) > tol:
            budget = _MAX_ITER - 24 - result.nit
            if budget > 0:
                result = minimize(
                    objective,
                    x,
                    jac=True,
                    method="L-BFGS-B",
                    options={"gtol": _GRADIENT_TOL, "ftol": 1e-15, "maxiter": budget, "maxls": 60},
                )
                x = result.x
                cost, gradient = objective(x)
        if np.max(abs(gradient)) <= tol and cost <= f0 + 1e-12:
            return x * SCALE, cost
        return track, np.inf
