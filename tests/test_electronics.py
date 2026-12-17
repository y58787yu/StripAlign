"""Deterministic checks of the public electronic response on synthetic input."""

import unittest

import numpy as np

from stripalign import build_response, nominal
from stripalign.calibration import fit_core_tail, leave_one_out_calibration
from stripalign.electronics import (
    blank_windows,
    calibrate_blank,
    calibrate_channels,
    calibrate_coupling,
    cluster_guard,
    extract_windows,
    load_response,
    robust_common_mode,
    strong_pairs,
)


def one_hit(readings, **params):
    mask = np.zeros((1, 12), bool)
    mask[0, 0] = True
    adc = np.zeros((1, 12, 5))
    adc[0, 0] = readings
    return build_response(np.zeros_like(mask, float), mask, mask, [False], adc, 4.0, **params)[1]


class ElectronicsTest(unittest.TestCase):
    def test_masked_common_mode(self):
        rng = np.random.default_rng(8)
        x = rng.normal(size=(5, 64))
        mask = np.abs(np.arange(64) - 14) > 2
        before = robust_common_mode(x, 1.0, mask)
        x[:, ~mask] += 500
        np.testing.assert_array_equal(robust_common_mode(x, 1.0, mask), before)
        with self.assertRaises(ValueError):
            robust_common_mode(x, 1.0, np.zeros(64, bool))

    def test_window_boundaries(self):
        raw = np.full((1, 12, 384), 110.0)
        raw[0, 0, 30:35] += [-1, 1, 48, 2, 0]
        seed = np.full((1, 12), -1)
        seed[0, :5] = [32, 63, 64, 125, 383]
        w = extract_windows(raw, seed, 100, 3.0, offset_adc=2.5)
        np.testing.assert_array_equal(np.flatnonzero(w["eligible"]), [0, 3])
        np.testing.assert_allclose(w["adc"][0, 0], [-1, 1, 48, 2, 0])
        self.assertTrue(np.isnan(w["adc"][0, 1]).all())
        # A chip with no valid reference channels must not influence this hit.
        raw[0, 0, 64:128] += 20
        rerun = extract_windows(raw, seed, 100, 3.0, offset_adc=2.5)
        np.testing.assert_array_equal(w["adc"], rerun["adc"])

    def test_calibration_windows(self):
        raw = np.random.default_rng(7).normal(size=(24, 12, 384))
        raw[:, 1, 62:66] = [2.0, 14.0, 2.0, 2.0]
        veto = cluster_guard(raw)
        self.assertTrue(veto[:, 1, 60:68].all())
        channel = calibrate_channels(raw, 0, 1, veto)
        self.assertTrue(np.all(channel["noise_adc"] > 0))
        offsets = channel["offset_adc"].reshape(-1, 64)
        np.testing.assert_allclose(offsets.sum(axis=1), 0, atol=1e-12)
        blank = blank_windows(raw, 0, guard=veto, **channel)
        stats = calibrate_blank(*blank)
        self.assertEqual(stats["blank_mean"].shape, (12, 5))
        self.assertTrue((np.linalg.eigvalsh(stats["blank_covariance"]) > 0).all())

    def test_doublet_sign_and_outer_control(self):
        raw = np.zeros((3, 12, 384))
        raw[:, :, 20:22] = [8, 12]
        raw[:, :, 22:24] = [-2, 1]
        raw[0, 0, 14] = 6
        pairs, planes = strong_pairs(raw, raw, 0, 1)
        self.assertEqual(len(pairs), 35)
        for pooled in (False, True):
            result = calibrate_coupling(pairs, planes, pooled=pooled)
            np.testing.assert_allclose(result["neighbour_coupling"], -0.3)

    def test_full_covariance_limit(self):
        cfg = load_response("mc")
        for key in ("blank_mean", "blank_covariance", "neighbour_coupling"):
            cfg.pop(key)
        cfg.update(offset_adc=0.0, common_sd_adc=1.0, noise_scale=1.0)
        q = [-1, 3, 45, 5, 2]
        old = one_hit(q, **cfg)
        full = one_hit(q, **cfg, blank_mean=np.zeros(5), blank_covariance=np.eye(5) + 1 / 16)
        np.testing.assert_allclose(old.mass, full.mass, rtol=0, atol=1e-13)
        cfg.update(blank_covariance=np.eye(5), blank_mean=np.zeros(5))
        no_coupling = one_hit(q, **cfg)
        coupled = one_hit(q, **cfg, neighbour_coupling=-0.06)
        self.assertGreater(coupled.prior_mean[0], no_coupling.prior_mean[0])
        with self.assertRaises(ValueError):
            one_hit(q, **dict(cfg, blank_covariance=np.zeros((5, 5))))

    def test_window_fallback_and_tail(self):
        for sample in ("mc", "data"):
            cfg = load_response(sample)
            law = one_hit([0, np.nan, 45, 5, 0], **cfg)
            self.assertFalse(law.adc_eligible[0])
            self.assertAlmostEqual(law.mass.sum(), 1)
            self.assertEqual(law.tail_mean[0], 0)
            good = one_hit([0, 1, 45, 4, 0], **cfg)
            self.assertTrue(good.adc_eligible[0])
            self.assertAlmostEqual(good.tail_mean[0], good.prior_mean[0])
            no_track = good.posterior([np.nan], [0])
            self.assertAlmostEqual(no_track["shift_mm"][0], good.prior_mean[0])
        with self.assertRaises(ValueError):
            load_response("other")

    def test_excluded_plane_calibration(self):
        u = np.zeros((2, 12))
        u[0, 2] = 3.5
        mask = np.ones_like(u, bool)
        mask[:, -1] = False
        single = np.zeros_like(mask)
        single[:, 2] = True
        rows = leave_one_out_calibration(u, mask, single, geometry=nominal())
        # A large target residual cannot fail a cut on the other planes.
        np.testing.assert_allclose(rows["d_mm"], [-3.5, 0])
        self.assertTrue((rows["prediction_variance_mm2"] > 0).all())

    def test_core_tail_fit(self):
        rng = np.random.default_rng(81)
        n = 1200
        v = np.full(n, 0.02**2)
        broad = rng.random(n) < 0.09
        d = rng.uniform(-0.06, 0.06, n) + rng.normal(size=n) * np.where(broad, 0.42, 0.1)
        model = fit_core_tail(d, v, np.arange(n) % 12, charge=[12, 0.32, 48, 7], reference_noise=3)
        self.assertTrue(0 < model["core_sigma_mm"] < model["tail_sigma_mm"])
        self.assertTrue(0 < model["tail_probability"] < 1)


if __name__ == "__main__":
    unittest.main()
