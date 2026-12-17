"""Reusable scalar likelihoods for partial tracks at many candidate poses."""

import numpy as np


class ProfileResponse:
    """Quintic Hermite representation of the single-strip loss.

    Only the offset varies when one measured hit is used in many track fits.
    Tabulate that response with 1 um spacing, matching its value and first
    two derivatives at every knot. Outside the grid use direct integration.
    """

    def __init__(self, law, indices):
        self.law = law
        rows = np.unique(indices)
        self.index = np.full(len(law.mass), -1, dtype=int)
        self.index[rows] = np.arange(len(rows))
        # Very narrow responses require finer sampling. Evaluate them directly.
        self.step = 0.001
        self.radius = 0.95
        self.direct = np.any(law.s2[rows] < (10 * self.step) ** 2)
        if self.direct:
            return
        offset = np.arange(-950, 951, dtype=float) * self.step
        self.coeff = np.empty((len(rows), len(offset) - 1, 6))
        for start in range(0, len(rows), 16):
            group = rows[start : start + 16]
            values = law.evaluate(np.tile(offset, len(group)), np.repeat(group, len(offset)))
            y, dy, ddy = (a.reshape(len(group), -1) for a in values)
            a0 = y[:, :-1]
            a1 = dy[:, :-1] * self.step
            a2 = ddy[:, :-1] * (0.5 * self.step**2)
            a = np.diff(y) - a1 - a2
            b = np.diff(dy) * self.step - 2 * a2
            c = np.diff(ddy) * self.step**2
            self.coeff[start : start + len(group)] = np.stack(
                (a0, a1, a2, 10 * a - 4 * b + c / 2, -15 * a + 7 * b - c, 6 * a - 3 * b + c / 2),
                axis=-1,
            )

    def evaluate(self, d, ids):
        if self.direct or len(d) < 4:
            return self.law.evaluate(d, ids)
        outside = np.abs(d) >= self.radius
        q = np.where(outside, 0.0, d)
        cell = np.clip(np.floor(q / self.step).astype(int), -950, 949)
        x = (q - cell * self.step) / self.step
        row = self.index[ids]
        if np.any(row < 0):
            raise IndexError("Hit outside the partial-track sample")
        a0, a1, a2, a3, a4, a5 = self.coeff[row, cell + 950].T
        value = ((((a5 * x + a4) * x + a3) * x + a2) * x + a1) * x + a0
        score = (((5 * a5 * x + 4 * a4) * x + 3 * a3) * x * x + 2 * a2 * x + a1) / self.step
        curvature = (((20 * a5 * x + 12 * a4) * x + 6 * a3) * x + 2 * a2) / self.step**2
        if outside.any():
            value[outside], score[outside], curvature[outside] = self.law.evaluate(
                d[outside], ids[outside]
            )
        return value, score, curvature
