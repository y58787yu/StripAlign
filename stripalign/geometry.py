"""Rigid silicon planes and least-squares alignment with soft pose constraints.

The array order is X, Y at each of six stations. Distances are in mm and
rotations in radians. Each rotation maps the local basis to the global frame.
Input coordinates are already reconstructed in the local measurement direction.
"""

import numpy as np
from scipy import linalg
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

ZS = np.array([0.0, 5.0, 100.0, 105.0, 200.0, 205.0, 450.0, 455.0, 600.0, 605.0, 750.0, 755.0])
TAU = (ZS[::2] - ZS[::2].mean()) / ZS[::2].std()
SIGMA = 0.050
POSITION = 18.0 / np.sqrt(3.0)
ROTATION_SIGMA = 0.020
SCALE = np.array([1.0, 1.0, 1.0 / 375.0, 1.0 / 375.0])
HALF_SIZE = 47.5
HALF_THICKNESS = 0.16
MARGIN_MM = 1e-4
_LOCAL_CORNERS = HALF_SIZE * np.array(
    [[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]]
)


def nominal():
    """Return the nominal survey used as the centre of the soft constraints."""
    return dict(
        centers_mm=np.column_stack((np.zeros((12, 2)), ZS)),
        rotations=np.tile(np.eye(3), (12, 1, 1)),
        measured_axis=np.arange(12) % 2,
    )


def geom(g):
    """Copy the three pose arrays without any fit-specific state."""
    return {k: np.array(g[k], copy=True) for k in ("centers_mm", "rotations", "measured_axis")}


def bases(geometry):
    """Return the measured axis, the along-strip axis and the normal."""
    rotations = np.asarray(geometry["rotations"])
    axis = np.asarray(geometry["measured_axis"], dtype=int)
    idx = np.arange(len(axis))
    return rotations[idx, :, axis], rotations[idx, :, 1 - axis], rotations[:, :, 2]


def _skew(vectors):
    v = np.asarray(vectors)
    k = np.zeros(v.shape[:-1] + (3, 3), dtype=np.result_type(v, float))
    x, y, z = np.moveaxis(v, -1, 0)
    k[..., 0, 1], k[..., 0, 2] = -z, y
    k[..., 1, 0], k[..., 1, 2] = z, -x
    k[..., 2, 0], k[..., 2, 1] = -y, x
    return k


def rotation_exp(rotation_vectors):
    """SO(3) exponential, including complex increments for clearance derivatives."""
    w = np.asarray(rotation_vectors)
    theta2 = np.sum(w * w, axis=-1)
    small = np.abs(theta2) < 1e-12
    safe = np.where(small, 1.0, theta2)
    theta = np.sqrt(safe)
    a = np.where(small, 1 - theta2 / 6 + theta2**2 / 120 - theta2**3 / 5040, np.sin(theta) / theta)
    b = np.where(
        small, 0.5 - theta2 / 24 + theta2**2 / 720 - theta2**3 / 40320, (1 - np.cos(theta)) / safe
    )
    k = _skew(w)
    return np.eye(3) + a[..., None, None] * k + b[..., None, None] * (k @ k)


def _left_jacobian(vectors):
    """Convert chart increments into left rotation increments at the current pose."""
    theta2 = np.sum(vectors * vectors, axis=-1)
    small = theta2 < 1e-10
    safe = np.where(small, 1.0, theta2)
    theta = np.sqrt(safe)
    b = np.where(small, 0.5 - theta2 / 24 + theta2**2 / 720, (1 - np.cos(theta)) / safe)
    c = np.where(
        small, 1 / 6 - theta2 / 120 + theta2**2 / 5040, (theta - np.sin(theta)) / (safe * theta)
    )
    k = _skew(vectors)
    return np.eye(3) + b[..., None, None] * k + c[..., None, None] * (k @ k)


def _terms(geometry, tracks, zref):
    t = np.asarray(tracks)
    if t.ndim != 2 or t.shape[1] != 4:
        raise ValueError("Expected (N, 4) tracks with xref, yref, tx, ty")
    c = np.asarray(geometry["centers_mm"])
    e, _, n = bases(geometry)
    p = np.empty((len(t), 3), dtype=np.result_type(t, c, e, float))
    p[:, :2], p[:, 2] = t[:, :2], zref
    d = np.empty_like(p)
    d[:, :2], d[:, 2] = t[:, 2:], 1.0
    relative = p[:, None, :] - c[None, :, :]
    denominator = np.einsum("ni,pi->np", d, n)
    if np.any(np.abs(denominator) < 1e-12):
        raise ValueError("Track parallel to a plane")
    distance = -np.einsum("npi,pi->np", relative, n) / denominator
    h = relative + distance[:, :, None] * d[:, None, :]
    mu = np.einsum("npi,pi->np", h, e)
    return mu, h, distance, d, denominator, e, n


def predict(geometry, tracks, zref=375.0, return_intersections=False):
    """Predict the local measured coordinate and optionally global intersections.

    Each row of tracks holds (x at zref, y at zref, dx/dz, dy/dz).
    """
    mu, h, *_ = _terms(geometry, tracks, zref)
    if return_intersections:
        return mu, h + np.asarray(geometry["centers_mm"])[None, :, :]
    return mu


def derivatives(geometry, tracks, zref=375.0):
    """Per-plane pose and track Jacobians of the predicted coordinates.

    Each pose block holds three translations and three left rotation increments.
    The result shapes are (N, P, 6) and (N, P, 4).
    """
    _, h, distance, d, denominator, e, n = _terms(geometry, tracks, zref)
    factor = np.einsum("ni,pi->np", d, e) / denominator
    a = e[None, :, :] - factor[:, :, None] * n[None, :, :]
    jg = np.concatenate((-a, np.cross(a, h)), axis=2)
    jt = np.concatenate((a[:, :, :2], distance[:, :, None] * a[:, :, :2]), axis=2)
    return jg, jt


def geometry_gauge_basis(geometry, scales):
    """Project away each along-strip shift and the six common rigid motions."""
    c = np.asarray(geometry["centers_mm"])
    _, s, _ = bases(geometry)
    p = len(c)
    physical = np.zeros((6 * p, p + 6))
    origin = c.mean(axis=0)
    for j in range(p):
        start = 6 * j
        physical[start : start + 3, j] = s[j]
        physical[start : start + 3, p : p + 3] = np.eye(3)
        for k, axis in enumerate(np.eye(3)):
            physical[start : start + 3, p + 3 + k] = np.cross(axis, c[j] - origin)
            physical[start + 3 : start + 6, p + 3 + k] = axis
    scaled = physical / scales[:, None]
    singular = linalg.svdvals(scaled)
    if np.count_nonzero(singular > singular[0] * 1e-12) != p + 6:
        raise ValueError("Rank-deficient geometry gauge")
    q, _ = linalg.qr(scaled, mode="full")
    return scaled, q[:, p + 6 :]


def height_terms(g, xy=None):
    """Return plane heights and pose derivatives at the specified transverse points."""
    c = g["centers_mm"]
    n = g["rotations"][:, :, 2]
    nz = n[:, 2]
    if xy is None:
        xy = np.zeros((len(c), 2), dtype=np.result_type(c, n, float))
    h = (np.sum(n * c, axis=1) - np.sum(n[:, :2] * xy, axis=1)) / nz
    v = c - np.column_stack((xy, h))
    grad = np.concatenate((n / nz[:, None], np.cross(n, v) / nz[:, None]), axis=1)
    return h, grad


def _cross2(a, b):
    return a[0] * b[1] - a[1] * b[0]


def _clip_polygon(subject, clip):
    """Intersect two projected sensor footprints, preserving complex increments."""
    polygon = list(subject)
    for a, b in zip(clip, np.roll(clip, -1, axis=0), strict=True):
        previous, polygon = polygon, []
        if not previous:
            break
        s = previous[-1]
        for e in previous:
            ds, de = _cross2(b - a, s - a), _cross2(b - a, e - a)
            if (np.real(ds) >= -1e-12) != (np.real(de) >= -1e-12):
                polygon.append(s + (e - s) * ds / (ds - de))
            if np.real(de) >= -1e-12:
                polygon.append(e)
            s = e
    return np.asarray(polygon)


def pair_clearance(c, r):
    """Smallest axial clearance across the common footprint, less the safety margin."""
    corner = np.einsum("pij,kj->pki", r, _LOCAL_CORNERS) + c[:, None, :]
    polygon = _clip_polygon(corner[0, :, :2], corner[1, :, :2])
    if not len(polygon):
        return np.result_type(c, r).type(1000.0)
    n = r[:, :, 2]
    nz = n[:, 2]
    h = np.sum(n * c, axis=1) / nz
    slope = -n[:, :2] / nz[:, None]
    separation = h[1] - h[0] + polygon @ (slope[1] - slope[0])
    value = separation[int(np.argmin(np.real(separation)))]
    return value - HALF_THICKNESS * (1 / nz[0] + 1 / nz[1]) - MARGIN_MM


def constraints(g, jacobian=True):
    """Ordering, finite clearance and plane normal inequalities, feasible when >= 0."""
    h, dh = height_terms(g)
    n = g["rotations"][:, :, 2]
    values = np.r_[
        np.diff(h) - MARGIN_MM,
        [pair_clearance(g["centers_mm"][j : j + 2], g["rotations"][j : j + 2]) for j in range(11)],
        n[:, 2] - 0.9,
    ]
    if not jacobian:
        return values
    jac = np.zeros((34, 12, 6))
    for j in range(11):
        jac[j, j], jac[j, j + 1] = -dh[j], dh[j + 1]
    # Differentiate the active pair of projected polygon edges by complex step.
    eps = 1e-24
    for j in range(11):
        c = g["centers_mm"][j : j + 2]
        r = g["rotations"][j : j + 2]
        for p in range(2):
            for k in range(6):
                cc, rr = c.astype(complex), r.astype(complex)
                if k < 3:
                    cc[p, k] += 1j * eps
                else:
                    w = np.zeros(3, complex)
                    w[k - 3] = 1j * eps
                    rr[p] = rotation_exp(w) @ rr[p]
                jac[11 + j, j + p, k] = np.imag(pair_clearance(cc, rr)) / eps
    jac[22 + np.arange(12), np.arange(12), 3:] = np.cross(n, [0.0, 0.0, 1.0])
    return values, jac


def _box_pair(g, i, j):
    """Separating-axis check for two oriented silicon volumes."""
    a, b = g["rotations"][[i, j]]
    d = g["centers_mm"][j] - g["centers_mm"][i]
    half = np.array([HALF_SIZE, HALF_SIZE, HALF_THICKNESS])
    axes = [*a.T, *b.T] + [np.cross(x, y) for x in a.T for y in b.T]
    gaps = []
    for axis in axes:
        length = np.linalg.norm(axis)
        if length > 1e-12:
            u = axis / length
            gaps.append(float(abs(d @ u) - half @ abs(a.T @ u) - half @ abs(b.T @ u)))
    return dict(planes=[i, j], separation_mm=max(gaps), overlap=bool(max(gaps) < -1e-8))


def feasibility(g):
    """Check all physical bounds, including the 66 finite-sensor pairs."""
    v = constraints(g, False)
    h, _ = height_terms(g)
    pairs = [_box_pair(g, i, j) for i in range(12) for j in range(i + 1, 12)]
    overlaps = [p for p in pairs if p["overlap"]]
    valid = v.min() >= -1e-7 and np.max(abs(h - ZS)) <= 18 + 1e-7 and not overlaps
    return dict(
        feasible=bool(valid),
        minimum_constraint_mm=float(v[:22].min()),
        minimum_finite_clearance_mm=float(v[11:22].min() + MARGIN_MM),
        minimum_normal_z=float(g["rotations"][:, 2, 2].min()),
        axis_heights_mm=h,
        pair_gaps_mm=h[1::2] - h[::2],
        all_constraints=v,
        overlapping_pairs=overlaps,
    )


def _coordinates(u, mask):
    u = np.asarray(u, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    if u.ndim != 2 or u.shape[1] != 12 or len(u) == 0 or mask.shape != u.shape:
        raise ValueError("u and mask must be non-empty arrays of shape (N, 12)")
    if not np.isfinite(u[mask]).all():
        raise ValueError("Non-finite measurement in the active mask")
    return np.where(mask, u, 0.0), mask


def trackfit(g, u, mask):
    """Fit straight tracks at fixed geometry using the active coordinates.

    Each output row contains x and y in mm at z = 375 mm, followed by
    dx/dz and dy/dz. A forward direction is proportional to (dx/dz, dy/dz, 1).
    """
    u, mask = _coordinates(u, mask)
    t = np.zeros((len(u), 4))
    for _ in range(20):
        r = (predict(g, t) - u) * mask
        _, jt = derivatives(g, t)
        j = jt * SCALE * mask[:, :, None]
        normal = j.swapaxes(1, 2) @ j
        grad = np.einsum("npi,np->ni", j, r)
        if abs(grad).max() < 3e-10:
            break
        step = np.linalg.solve(normal, grad[:, :, None])[:, :, 0]
        t -= step * SCALE
    if not np.isfinite(t).all() or np.max(abs(grad)) > 2e-6:
        raise ValueError("Track fit failed to converge")
    return t


class Fit:
    """Profile straight tracks on a fixed, preconditioned 54-parameter pose chart."""

    def __init__(self, u, mask):
        self.u, self.mask = _coordinates(u, mask)
        if np.any(self.mask.reshape(-1, 6, 2).sum(1) < 2):
            raise ValueError("Each alignment track needs at least two hits in each projection")
        scales = np.tile([1.0, 1.0, 1.0, 0.01, 0.01, 0.01], 12)
        g = nominal()
        _, z = geometry_gauge_basis(g, scales)
        self.ctx = dict(geometry=g, scales=scales, complement=z)
        self.bq = np.eye(54)
        widths = np.tile([POSITION] * 3 + [ROTATION_SIGMA] * 3, 12)
        self.prior = scales[:, None] * z / widths[:, None]
        self.cache = self.cc = None
        # Use the nominal profiled Hessian to scale coordinates throughout the fit.
        h = self.hessian(np.zeros(54))
        self.bq = linalg.solve_triangular(linalg.cholesky(h, lower=True).T, np.eye(54))
        self.prior = self.prior @ self.bq
        self.cache = None

    def geom(self, y):
        """Return the full geometry and its map to current left pose increments."""
        scales, z = self.ctx["scales"], self.ctx["complement"]
        delta = (scales * (z @ (self.bq @ y))).reshape(12, 6)
        g = geom(self.ctx["geometry"])
        g["centers_mm"] += delta[:, :3]
        g["rotations"] = rotation_exp(delta[:, 3:]) @ g["rotations"]
        basis = (scales[:, None] * (z @ self.bq)).reshape(12, 6, 54)
        basis[:, 3:, :] = _left_jacobian(delta[:, 3:]) @ basis[:, 3:, :]
        return g, basis

    def eval(self, y):
        """Profile the tracks and return cost, gradient and derivative blocks."""
        if self.cache is not None and np.array_equal(self.cache[0], y):
            return self.cache[1:]
        g, b = self.geom(y)
        t = trackfit(g, self.u, self.mask)
        r = (predict(g, t) - self.u) * self.mask
        jg, jt = derivatives(g, t)
        d = np.einsum("npi,np->pi", jg, r)
        z = self.prior @ y
        cost = 0.5 * (np.sum(r * r) + SIGMA**2 * (z @ z))
        grad = np.einsum("pi,piq->q", d, b) + SIGMA**2 * self.prior.T @ z
        self.cache = (y.copy(), cost, grad, g, b, jg, jt, t)
        return self.cache[1:]

    def hessian(self, y):
        """Gauss-Newton Hessian after eliminating the per-track increments."""
        _, _, _, b, jg, jt, _ = self.eval(y)
        design = np.einsum("npi,piq->npq", jg, b) * self.mask[:, :, None]
        w = jt * self.mask[:, :, None]
        delta = np.linalg.solve(w.swapaxes(1, 2) @ w, w.swapaxes(1, 2) @ design)
        eff = (design - w @ delta).reshape(-1, 54)
        return eff.T @ eff + SIGMA**2 * self.prior.T @ self.prior

    def bounds(self, y):
        """Return assembly limits and their derivatives in the fit chart."""
        if self.cc is not None and np.array_equal(self.cc[0], y):
            return self.cc[1:]
        g, b = self.geom(y)
        v, j = constraints(g)
        h, jh = height_terms(g)
        jh = np.einsum("pi,piq->pq", jh, b)
        self.cc = (
            y.copy(),
            np.r_[v, 18 - (h - ZS), 18 + (h - ZS)],
            np.vstack([np.einsum("kpi,piq->kq", j, b), -jh, jh]),
        )
        return self.cc[1:]

    def baseline(self):
        """Minimize the profiled soft-constrained objective from nominal poses."""
        c = dict(type="ineq", fun=lambda y: self.bounds(y)[0], jac=lambda y: self.bounds(y)[1])
        x = np.zeros(54)
        for tol in (1e-9, 1e-8):
            result = minimize(
                lambda y: self.eval(y)[:2],
                x,
                method="SLSQP",
                jac=True,
                constraints=c,
                options=dict(maxiter=350, ftol=tol),
            )
            x = result.x
            if result.success and self.bounds(x)[0].min() > -1e-7:
                return x
        raise RuntimeError(f"Constrained pose fit failed ({result.message})")


def pilot_chart(f, g):
    """Project the given geometry into the coordinate system of a Fit."""
    raw = np.column_stack(
        (
            g["centers_mm"] - f.ctx["geometry"]["centers_mm"],
            Rotation.from_matrix(g["rotations"]).as_rotvec(),
        )
    )
    q = f.ctx["complement"].T @ (raw.ravel() / f.ctx["scales"])
    return np.linalg.solve(f.bq, q)


def fit_soft(observations):
    """Fit the constrained least-squares starting geometry of Sections 4 and 5.

    Supply local hit coordinates in mm as observations["u"] with Boolean
    observations["mask"], both shaped (N, 12). Each track needs at least two
    active X and two active Y hits. The returned y belongs to this sample's
    chart. Keep the same coordinate and mask arrays for gap correction.
    """
    fit = Fit(observations["u"], observations["mask"])
    y = fit.baseline()
    cost, _, g, _, _, _, tracks = fit.eval(y)
    if not feasibility(g)["feasible"]:
        raise RuntimeError("Fitted geometry violates assembly limits")
    return dict(
        geometry=g,
        y=y,
        tracks=tracks,
        diagnostics=dict(
            cost=float(cost),
            min_constraint=float(fit.bounds(y)[0].min()),
            input_events=len(tracks),
            input_hits=int(fit.mask.sum()),
        ),
    )


def correct_transverse(observations, geometry):
    """Apply the mean-slope constraint once to a fitted geometry (Section 4).

    Use this only when the selected through-going tracks are expected to
    have zero mean slope in each view. Supply the original alignment sample
    with u and mask shaped (N, 12) and wide shaped (N,). Partial inclined
    tracks do not contribute. For a gap-corrected solution, pass the geometry
    returned by correct_gap. Never use an independent evaluation sample here.

    Return a new geometry and diagnostics. The input is left untouched.
    The reported slope components are dimensionless slopes multiplied by
    1000. The signed displacements are along the local measurement axes.
    """
    u = np.asarray(observations["u"], dtype=float)
    mask = np.asarray(observations["mask"])
    wide = np.asarray(observations["wide"])
    if u.ndim != 2 or u.shape[1] != 12 or mask.shape != u.shape:
        raise ValueError("Expected matching (N, 12) coordinates and hit mask")
    if wide.shape != (len(u),) or not np.all((wide == 0) | (wide == 1)):
        raise ValueError("wide must hold one Boolean flag per alignment track")
    through = ~wide.astype(bool)
    if not through.any():
        raise ValueError("The transverse constraint requires through-going alignment tracks")
    if not np.all((mask[through] == 0) | (mask[through] == 1)):
        raise ValueError("Expected a Boolean hit mask")
    u, mask = _coordinates(u[through], mask[through])
    if np.any(mask.reshape(-1, 6, 2).sum(axis=1) < 2):
        raise ValueError("Each through-going track needs at least two hits per view")

    start = geom(geometry)
    slopes = trackfit(start, u, mask)[:, 2:]
    mean = slopes.mean(axis=0)
    heights, _ = height_terms(start)
    measured, _, _ = bases(start)
    requested = -(heights - heights.mean()) * (measured[:, :2] @ mean)

    # A translation within a tilted plane has a z component. Keep the full
    # measurement axis so the intersection with the telescope axis is fixed.
    result = geom(start)
    for fraction in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625, 0.0):
        applied = fraction * requested
        result["centers_mm"] = start["centers_mm"] + applied[:, None] * measured
        bounds = feasibility(result)
        if bounds["feasible"]:
            break
    else:
        raise ValueError("No feasible transverse step, including the starting pose")
    if not np.allclose(heights, bounds["axis_heights_mm"], rtol=0, atol=1e-9):
        raise ArithmeticError("The transverse translation changed an axial plane height")

    after = trackfit(result, u, mask)[:, 2:].mean(axis=0)
    stderr = (
        slopes.std(axis=0, ddof=1) * 1000 / np.sqrt(len(u)) if len(u) > 1 else np.full(2, np.nan)
    )
    return dict(
        geometry=result,
        diagnostics=dict(
            through=len(u),
            hits=int(mask.sum()),
            before_slope_mrad=mean * 1000,
            after_slope_mrad=after * 1000,
            stderr_mrad=stderr,
            fraction=fraction,
            requested_mm=requested,
            applied_mm=applied,
            feasible=True,
        ),
    )
