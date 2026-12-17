"""Equivalence of batched physical constraints and the scalar geometry check."""

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from stripalign import _gap_bounds as bounds
from stripalign.geometry import HALF_THICKNESS, MARGIN_MM, nominal


def poses(n):
    g = nominal()
    return {k: np.repeat(g[k][None], n, axis=0) for k in ("centers_mm", "rotations")}


class ConstraintTest(unittest.TestCase):
    def assert_same(self, batch):
        expected = [
            i
            for i in range(len(batch["centers_mm"]))
            if bounds.feasible({k: v[i] for k, v in batch.items()})
        ]
        actual = bounds.feasible_rows(batch)
        np.testing.assert_array_equal(actual, expected)
        return actual

    def test_random_rotations(self):
        rng = np.random.default_rng(193)
        g = poses(160)
        c = g["centers_mm"]
        c += rng.normal(0, [2.0, 2.0, 1.5], c.shape)
        g["rotations"] = (
            Rotation.from_rotvec(rng.normal(0, 0.018, (len(c) * 12, 3)))
            .as_matrix()
            .reshape(len(c), 12, 3, 3)
        )
        accepted = self.assert_same(g)
        self.assertGreater(len(accepted), 0)
        self.assertLess(len(accepted), len(c))

    def test_boundary_and_invalid_rows(self):
        g = poses(12)
        c = g["centers_mm"]
        r = g["rotations"]
        eps = 1e-9
        limit = 2 * HALF_THICKNESS + MARGIN_MM - bounds._TOL
        c[:3, 1, 2] = limit + np.array([-eps, eps, 0.0])
        # Coincident heights at a projected edge with a nearly parallel pair.
        r[2, 1] = Rotation.from_rotvec([1e-11, 0.0, 0.0]).as_matrix()
        # Disjoint transverse footprints require a non-axial separating axis.
        c[3, 1] = [110.0, 0.0, 0.05]
        c[4, 1] = [94.99, 0.0, 0.05]
        c[5:7, 0, 2] = -18 - bounds._TOL + np.array([-eps, eps])
        r[7, 0, 1, 0] = np.nan
        c[8, 0, 0] = np.inf
        c[9, 1, 2] = -0.1
        r[10, 1] = Rotation.from_rotvec([0.0, np.pi, 0.0]).as_matrix()
        actual = self.assert_same(g)
        self.assertNotIn(0, actual)
        self.assertIn(1, actual)
        self.assertIn(3, actual)
        self.assertNotIn(4, actual)
        self.assertNotIn(5, actual)
        self.assertIn(6, actual)
        self.assertIn(11, actual)

    def test_batch_boundaries(self):
        self.assert_same(poses(0))
        g = poses(1025)
        g["centers_mm"][1:, 1, 2] = -1.0
        g["centers_mm"][[511, 512, 1024], 1, 2] = 5.0
        np.testing.assert_array_equal(self.assert_same(g), [0, 511, 512, 1024])
        self.assert_same({k: v[:3].astype(np.float32) for k, v in g.items()})
