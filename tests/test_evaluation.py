"""Validation of the residual, registration and MC error conventions."""

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from stripalign.evaluation import (
    angular_errors,
    gaussian_core,
    geometry_errors,
    hit_metrics,
    residuals,
    rms,
)
from stripalign.geometry import TAU, bases, nominal, predict


class ResidualTests(unittest.TestCase):
    def test_nominal_ols_and_omission(self):
        geometry = nominal()
        z = geometry["centers_mm"][::2, 2]
        u = np.zeros((1, 12))
        u[0, 4] = 0.01
        inc, loo = residuals(geometry, u, np.ones_like(u, bool))
        expected = 1000 * (u[0, ::2] - np.polyval(np.polyfit(z, u[0, ::2], 1), z))
        np.testing.assert_allclose(inc[0, ::2], expected, atol=1e-10)
        self.assertAlmostEqual(loo[0, 4], 10.0)
        self.assertTrue(np.all(loo[0, 1::2] == 0))

    def test_underdetermined_omission(self):
        u = np.zeros((2, 12))
        u[0, 4::2] = np.nan
        u[1, 2::2] = np.nan
        inc, loo = residuals(nominal(), u, np.isfinite(u))
        self.assertTrue(np.isnan(loo[0, ::2]).all())
        self.assertTrue(np.isfinite(loo[0, 1::2]).all())
        self.assertTrue(np.isnan(inc[1]).all())
        self.assertTrue(np.isnan(loo[1]).all())

    def test_core_excludes_tails(self):
        y = np.random.default_rng(123).normal(0.0, 45.0, 40000)
        x = np.r_[y, np.full(500, 800.0), np.nan]
        fit = gaussian_core(x)
        self.assertLess(abs(fit["sigma_um"] - 45.0), 2.0)
        self.assertEqual(fit["sigma_um"], gaussian_core(y)["sigma_um"])
        self.assertAlmostEqual(fit["expected"].sum(), fit["fit_count"])
        self.assertGreater(rms(x), 75.0)
        with self.assertRaises(ValueError):
            gaussian_core([0.0, 1.0, 2.0])


class ReferenceTests(unittest.TestCase):
    def test_common_pose_and_strip_gauge(self):
        reference = nominal()
        fitted = nominal()
        rot = Rotation.from_rotvec([0.03, -0.01, 0.017]).as_matrix()
        fitted["rotations"] = rot @ fitted["rotations"]
        fitted["centers_mm"] = fitted["centers_mm"] @ rot.T + [5.0, -3.0, 8.0]
        fitted["centers_mm"] += bases(fitted)[1] * np.arange(12)[:, None]
        original = fitted["centers_mm"].copy()
        scores = geometry_errors(fitted, reference)
        np.testing.assert_allclose(scores["rotation"], rot.T, atol=1e-12)
        for key in (
            "transverse_error_mm",
            "normal_error_mm",
            "orientation_error_mrad",
            "gap_error_mm",
        ):
            np.testing.assert_allclose(scores[key], 0.0, atol=1e-10)
        np.testing.assert_array_equal(fitted["centers_mm"], original)

    def test_axis_gap_trend(self):
        fitted = nominal()
        fitted["centers_mm"][1::2, 2] += 0.3 - 0.7 * TAU
        scores = geometry_errors(fitted, nominal())
        self.assertAlmostEqual(scores["trend_error_mm"], -0.7)
        self.assertAlmostEqual(scores["mean_gap_error_mm"], 0.3)
        self.assertAlmostEqual(rms(scores["gap_error_mm"]), np.hypot(0.3, 0.7))

    def test_direction_with_registration(self):
        g = nominal()
        t = np.array([[0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]])
        _, xyz = predict(g, t, return_intersections=True)
        xyz[1, -1] = np.nan
        r = Rotation.from_rotvec([0.005, 0.0, 0.0]).as_matrix()
        error = angular_errors(t, xyz[:, 0], xyz[:, -1], r)
        self.assertTrue(np.isnan(error[1]))
        self.assertAlmostEqual(rms(error), 5.0)

    def test_single_strip_pooling(self):
        hit = np.zeros((2, 12))
        hit[:, 0] = [0.012, -0.018]
        hit[0, 1] = 0.023
        hit[1, 1] = 2.5
        single = np.zeros_like(hit, bool)
        single[:, 0] = True
        single[0, 1] = True
        metrics = hit_metrics(hit, np.zeros_like(hit), single)
        self.assertEqual(metrics["n"], 3)
        self.assertAlmostEqual(metrics["bias_um"], (12 - 18 + 23) / 3)
        self.assertAlmostEqual(metrics["p68_um"], np.percentile([12.0, 18.0, 23.0], 68))
        self.assertTrue(np.isnan(metrics["p68_by_plane_um"][2]))
