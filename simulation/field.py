"""Geometry-based 2-D DC field and carrier-collection working model.

This model assumes a uniformly depleted bulk, zero surface
charge, reflecting carrier boundary in the uncontacted gaps, and fully absorbing
48 um implants.  All implants, including AC-floating strips, have the
same DC bias.  The capacitive network is evaluated separately.

Coordinates: u spans the strip pitch; s is depth from the +local-z collecting
face.  phi=0 on implants, phi=Vbias on the backplane; -Laplace(phi)=2 Vdep/d^2.
The positive collected carrier drifts along E=-grad(phi).  The planar limit is
phi(s)=(Vbias+Vdep)s/d-Vdep(s/d)^2, with d the sensor thickness.

Solve the backward drift-diffusion first-passage equation E.grad(P)+Vthermal Laplace(P)=0.
An exponentially fitted nearest-neighbour generator is nonnegative and preserves
the collection budget. P_k is the probability of absorption on implant k; an
additional absorbing outcome is the backplane. Mobility cancels from this
stationary constant-mobility/Einstein model. No arrival times or pulse waveform
are produced; outgoing implant pairs are input to the signal network.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

KB_OVER_Q_V_PER_K = 8.617333262145e-5


@dataclass(frozen=True)
class FieldConfig:
    implant_pitch_um: float = 121.0
    implant_width_um: float = 48.0
    thickness_um: float = 320.0
    bias_voltage_v: float = 80.0
    depletion_voltage_v: float = 50.0
    temperature_k: float = 300.0
    n_periods: int = 3
    target_du_um: float = 0.5
    target_ds_um: float = 1.0
    readout_pitch_mm: float = 0.242
    n_readout: int = 384
    collection_face: str = "+z"

    def validate(self):
        p = (
            self.implant_pitch_um,
            self.implant_width_um,
            self.thickness_um,
            self.temperature_k,
            self.target_du_um,
            self.target_ds_um,
        )
        if not np.isfinite(p).all() or min(p) <= 0:
            raise ValueError("Invalid dimensions or temperature")
        if not 0 < self.depletion_voltage_v < self.bias_voltage_v:
            raise ValueError("This model assumes full depletion and overbias")
        if self.implant_width_um > self.implant_pitch_um:
            raise ValueError("Implant width exceeds pitch")
        if self.n_periods < 3 or self.n_periods % 2 != 1:
            raise ValueError("Use an odd periodic domain of at least three implants")
        if self.collection_face != "+z" or self.n_readout != 384:
            raise ValueError("Expected +z collecting face and 384 readout channels")
        if abs(1000 * self.readout_pitch_mm / 2 - self.implant_pitch_um) > 1e-10:
            raise ValueError("Readout/implant pitch mismatch")
        return self


def bernoulli(x):
    """B(x)=x/(exp(x)-1), avoiding both overflow and 0/0."""
    x = np.asarray(x, float)
    result = np.empty_like(x)
    small = np.abs(x) < 1e-5
    high, low = x > 50, x < -50
    middle = ~(small | high | low)
    result[small] = 1 - x[small] / 2 + x[small] ** 2 / 12 - x[small] ** 4 / 720
    result[high] = x[high] * np.exp(-x[high])
    result[low] = -x[low]
    result[middle] = x[middle] / np.expm1(x[middle])
    return result


def exponential_weight(t, x):
    """Exact 1-D harmonic interpolation for locally linear phi/thermal voltage.

    Avoid linear interpolation of the thin backplane absorption boundary layer.
    The returned interpolation weights remain between zero and one.
    """
    t, x = np.broadcast_arrays(np.asarray(t, float), np.asarray(x, float))
    result = np.empty_like(t)
    small = np.abs(x) < 1e-6
    high = x > 40
    rest = ~(small | high)
    result[small] = t[small]
    result[high] = (
        np.exp((t[high] - 1) * x[high]) * (-np.expm1(-t[high] * x[high])) / (-np.expm1(-x[high]))
    )
    result[rest] = np.expm1(t[rest] * x[rest]) / np.expm1(x[rest])
    return np.clip(result, 0, 1)


def make_grid(config):
    c = config.validate()
    # Integer cells per pitch preserve identical implant discretization.
    per = int(np.ceil(c.implant_pitch_um / c.target_du_um))
    nx, nz = c.n_periods * per, int(np.ceil(c.thickness_um / c.target_ds_um))
    du, ds = c.implant_pitch_um / per, c.thickness_um / nz
    edge = (np.arange(nx + 1) - nx / 2) * du
    u, s = (edge[:-1] + edge[1:]) / 2, (np.arange(nz) + 0.5) * ds
    offsets = np.arange(c.n_periods) - c.n_periods // 2
    contact = np.zeros((nx, c.n_periods))
    for k, offset in enumerate(offsets):
        left = offset * c.implant_pitch_um - c.implant_width_um / 2
        right = offset * c.implant_pitch_um + c.implant_width_um / 2
        contact[:, k] = (
            np.maximum(0, np.minimum(edge[1:], right) - np.maximum(edge[:-1], left)) / du
        )
    return u, s, du, ds, offsets, contact


def solve(config: FieldConfig = FieldConfig()) -> Field2D:
    """Solve periodic electrostatics, then backward carrier transport in the same grid."""
    u, s, du, ds, offsets, contact = make_grid(config)
    nx, nz = len(u), len(s)
    ids = np.arange(nx * nz).reshape(nz, nx)
    # Undirected periodic horizontal and interior vertical faces, once each.
    ia = np.r_[ids.ravel(), ids[:-1].ravel()]
    ib = np.r_[np.roll(ids, -1, axis=1).ravel(), ids[1:].ravel()]
    g = np.r_[np.full(nx * nz, ds / du), np.full(nx * (nz - 1), du / ds)]
    diagonal = np.bincount(np.r_[ia, ib], weights=np.r_[g, g], minlength=nx * nz)
    top, bottom = ids[0], ids[-1]
    gt, gb = 2 * du / ds * contact.sum(axis=1), 2 * du / ds
    diagonal[top] += gt
    diagonal[bottom] += gb
    matrix = coo_matrix(
        (
            np.r_[diagonal, -g, -g],
            (np.r_[ids.ravel(), ia, ib], np.r_[ids.ravel(), ib, ia]),
        ),
        shape=(nx * nz,) * 2,
    ).tocsc()
    rho_over_eps = 2 * config.depletion_voltage_v / config.thickness_um**2
    rhs = np.full(nx * nz, rho_over_eps * du * ds)
    rhs[bottom] += gb * config.bias_voltage_v
    potential = splu(matrix).solve(rhs)
    poisson_error = float(np.max(np.abs(matrix @ potential - rhs)))
    vt = KB_OVER_Q_V_PER_K * config.temperature_k
    volume = du * ds
    # Generator rates: downhill potentials are preferred for positive carriers.
    dp = (potential[ib] - potential[ia]) / vt
    rab = vt * g / volume * bernoulli(dp)
    rba = vt * g / volume * bernoulli(-dp)
    rate_diag = np.bincount(np.r_[ia, ib], weights=np.r_[rab, rba], minlength=nx * nz)
    rt = vt * (2 * du / ds) / volume * contact * bernoulli(-potential[top] / vt)[:, None]
    rb = vt * gb / volume * bernoulli((config.bias_voltage_v - potential[bottom]) / vt)
    rate_diag[top] += rt.sum(axis=1)
    rate_diag[bottom] += rb
    generator = coo_matrix(
        (
            np.r_[rate_diag, -rab, -rba],
            (np.r_[ids.ravel(), ia, ib], np.r_[ids.ravel(), ib, ia]),
        ),
        shape=matrix.shape,
    ).tocsc()
    absorption = np.zeros((nx * nz, config.n_periods + 1))
    absorption[top, : config.n_periods] = rt
    absorption[bottom, -1] = rb
    probabilities = splu(generator).solve(absorption)
    probability_error = float(np.max(np.abs(generator @ probabilities - absorption)))
    budget_error = float(np.max(np.abs(probabilities.sum(axis=1) - 1)))
    if probabilities.min() < -1e-9 or probabilities.max() > 1 + 1e-9 or budget_error > 1e-8:
        raise RuntimeError("Nonphysical first-passage solution or failed charge budget")
    # Only floating-point excursions are clipped; never normalize tails away.
    probabilities = np.clip(probabilities, 0, 1)
    phi = potential.reshape(nz, nx)

    arrays = {
        "u_um": u,
        "depth_um": s,
        "potential_v": phi,
        "collection_probability": probabilities.reshape(nz, nx, -1),
        "implant_offsets": offsets,
        "top_contact_fraction": contact,
    }
    if max(poisson_error, probability_error) > 1e-7:
        raise RuntimeError("Inaccurate 2-D electrostatic or absorption solution")
    return Field2D(config, arrays)


class Field2D:
    def __init__(self, config, arrays):
        self.config, self.arrays = config, arrays
        u, s = arrays["u_um"], arrays["depth_um"]
        period = config.n_periods * config.implant_pitch_um
        self.extended_u = np.r_[u[-1] - period, u, u[0] + period]
        self.extended_s = np.r_[0, s, config.thickness_um]
        p = arrays["collection_probability"]
        top = p[0].copy()
        top_phi = arrays["potential_v"][0].copy()
        contacted = arrays["top_contact_fraction"].sum(axis=1) > 1 - 1e-10
        top[contacted] = 0
        top[contacted, np.argmax(arrays["top_contact_fraction"][contacted], axis=1)] = 1
        top_phi[contacted] = 0
        back = np.zeros_like(top)
        back[:, -1] = 1
        self.p = np.concatenate([top[None], p, back[None]], axis=0)
        self.p = np.concatenate([self.p[:, -1:], self.p, self.p[:, :1]], axis=1)
        self.phi = np.vstack(
            [top_phi, arrays["potential_v"], np.full(len(u), config.bias_voltage_v)]
        )
        self.phi = np.column_stack([self.phi[:, -1], self.phi, self.phi[:, 0]])

    def interpolate_probabilities(self, x, depth):
        """Positive exponentially fitted interpolation, exact for linear 1-D phi."""
        x, depth = np.broadcast_arrays(np.asarray(x, float), np.asarray(depth, float))
        ix = np.clip(
            np.searchsorted(self.extended_u, x, side="right") - 1,
            0,
            len(self.extended_u) - 2,
        )
        iz = np.clip(
            np.searchsorted(self.extended_s, depth, side="right") - 1,
            0,
            len(self.extended_s) - 2,
        )
        tx = (x - self.extended_u[ix]) / (self.extended_u[ix + 1] - self.extended_u[ix])
        tz = (depth - self.extended_s[iz]) / (self.extended_s[iz + 1] - self.extended_s[iz])
        vt = KB_OVER_Q_V_PER_K * self.config.temperature_k
        left_w = exponential_weight(tz, (self.phi[iz + 1, ix] - self.phi[iz, ix]) / vt)
        right_w = exponential_weight(tz, (self.phi[iz + 1, ix + 1] - self.phi[iz, ix + 1]) / vt)
        left = (1 - left_w[..., None]) * self.p[iz, ix] + left_w[..., None] * self.p[iz + 1, ix]
        right = (1 - right_w[..., None]) * self.p[iz, ix + 1] + right_w[..., None] * self.p[
            iz + 1, ix + 1
        ]
        phi_left = (1 - tz) * self.phi[iz, ix] + tz * self.phi[iz + 1, ix]
        phi_right = (1 - tz) * self.phi[iz, ix + 1] + tz * self.phi[iz + 1, ix + 1]
        wx = exponential_weight(tx, (phi_right - phi_left) / vt)
        return (1 - wx[..., None]) * left + wx[..., None] * right

    def probabilities(self, u_mm, local_z_mm):
        """Return base implant indices and probabilities of offsets + backplane.

        u and z are Geant4 centred sensor-local coordinates, in mm.
        Returned implant offsets are relative to the nearest physical implant,
        not a forced collection cell. The entire collection distribution comes
        from the first-passage solution and can cross into neighbouring implants.
        """
        u_mm, z_mm = np.broadcast_arrays(np.asarray(u_mm, float), np.asarray(local_z_mm, float))
        c = self.config
        first = -191.5 * c.readout_pitch_mm
        if not np.isfinite(u_mm).all() or not np.isfinite(z_mm).all():
            raise ValueError("Nonfinite deposited position")
        depth = c.thickness_um / 2 - 1000 * z_mm
        if np.any(depth < -0.01) or np.any(depth > c.thickness_um + 0.01):
            raise ValueError("Deposition outside configured sensor thickness")
        depth = np.clip(depth, 0, c.thickness_um)
        pitch = c.implant_pitch_um
        base = np.floor((u_mm - first) * 1000 / pitch + 0.5).astype(np.int64)
        x = (u_mm - first) * 1000 - base * pitch
        return base, self.interpolate_probabilities(x, depth)

    def collect_points(self, implant_charge, u_mm, local_z_mm, pairs):
        """Accumulate nonnegative deposited pairs into a 767-element implant vector.

        Returns [input_pairs,implant_pairs,backplane_pairs,edge_lost_pairs].
        No per-carrier resampling, hit displacement, or edge renormalization.
        """
        if np.asarray(implant_charge).shape != (767,):
            raise ValueError("The signal network expects 767 implant charges")
        u, z, pairs = np.broadcast_arrays(
            np.asarray(u_mm, float),
            np.asarray(local_z_mm, float),
            np.asarray(pairs, float),
        )
        if not np.isfinite(pairs).all() or np.any(pairs < 0):
            raise ValueError("Invalid deposited pair count")
        base, p = self.probabilities(u, z)
        nodes = base[..., None] + self.arrays["implant_offsets"]
        amounts = p[..., :-1] * pairs[..., None]
        inside = (nodes >= 0) & (nodes < 767)
        np.add.at(implant_charge, nodes[inside], amounts[inside])
        budget = np.array(
            [
                pairs.sum(),
                amounts[inside].sum(),
                (p[..., -1] * pairs).sum(),
                amounts[~inside].sum(),
            ]
        )
        if abs(budget[0] - budget[1:].sum()) > 1e-8 * max(1, budget[0]):
            raise RuntimeError("Collection lost charge accounting")
        return budget
