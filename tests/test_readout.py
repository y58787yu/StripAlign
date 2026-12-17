"""Front-end tests use only synthesized ADC arrays."""

import unittest

import numpy as np

from stripalign.readout import (
    alignment_split,
    conventional_signals,
    digitize,
    find_clusters,
    fit_background,
    load_readout,
    observations,
    sample_background,
    select_through,
)


class FrontEnd(unittest.TestCase):
    def setUp(self):
        self.cfg = load_readout()
        self.rng = np.random.default_rng(87)

    def test_two_exclusive_noise_sources(self):
        x = np.zeros((3, 12, 384))
        with self.assertRaises(ValueError):
            digitize(x, self.cfg)
        with self.assertRaises(ValueError):
            digitize(x, self.cfg, rng=self.rng, background_adc=x)
        with self.assertRaises(ValueError):
            digitize(x, self.cfg, background_adc=x[:1])
        x[:, 1, 0] = 1e5
        background = self.rng.standard_normal(x.shape)
        actual = digitize(x, self.cfg, background_adc=background)
        expected = np.clip(np.rint(x + background + self.cfg["pedestal_adc"]), 0, 4095)
        np.testing.assert_array_equal(actual, expected)

    def test_noise_generator_repeats_only_with_seed(self):
        q = sample_background(128, self.cfg, self.rng)
        self.assertFalse(np.array_equal(q[0], q[1]))
        np.testing.assert_array_equal(
            q, sample_background(128, self.cfg, np.random.default_rng(87))
        )
        coef = fit_background(q, self.cfg["noise_adc"])
        self.assertEqual(coef["chip_cov_adc2"].shape, (72, 72))
        d = sample_background(128, {**self.cfg, **coef}, self.rng)
        self.assertLess(abs(d.std() / q.std() - 1), 0.08)

    def test_seed_connectivity_and_centroid(self):
        a = np.zeros((1, 12, 384))
        a[0, 1, 6:9] = [3, 8, 3]
        a[0, 1, 10:12] = [1.5, 4]
        a[0, 4, 63:65] = [6, 8]
        a[0, 6, 383] = 8
        c = find_clusters(a, 1)
        np.testing.assert_array_equal(c["seed"], [7, 64, 383])
        np.testing.assert_array_equal(c["size"], [3, 2, 1])
        self.assertAlmostEqual(c["centroid_mm"][0], 7 * 0.242)
        self.assertAlmostEqual(c["u_mm"][0], (7 + 3 / 11 - 191.5) * 0.242)
        self.assertAlmostEqual(c["u_mm"][-1], 46.343)

    def test_common_mode_fill_and_chip_mask(self):
        raw = np.zeros((4, 12, 384))
        raw[:, 0, :64] = np.array([10.0, 0.3, 7.0, -0.8])[:, None]
        raw[:, 2, :64] = 7.0
        cal = dict(pedestal_adc=0.0, noise_adc=1.0, cluster_offset_adc=0.0)
        q = conventional_signals(raw, cal)
        np.testing.assert_allclose(q[:, 0, 0], [9.7, 0, 6.7, 0], atol=1e-12)
        self.assertTrue(np.isnan(q[:, 2, :64]).all())

    def test_saturation_falls_back_without_dropping_hit(self):
        raw = np.full((1, 12, 384), 100)
        raw[:, :, 190] = 4095
        candidates = find_clusters(raw - 100, 3.0)
        choice = select_through(candidates, 1)
        obs, response = observations(raw, candidates, choice, self.cfg)
        self.assertTrue(obs["mask"].all() and obs["single"].all())
        self.assertFalse(response.adc_eligible.any())

    def test_no_candidates(self):
        c = find_clusters(np.zeros((1, 12, 384)), 1)
        self.assertTrue((select_through(c, 1) == -1).all())

    def test_event_identity_and_split(self):
        raw = np.full((48, 12, 384), 100.0)
        raw[:, :, 190:192] = [40 + 100, 25 + 100]
        c = find_clusters(raw - 100, 3.0)
        split = alignment_split(c, np.arange(len(raw)), training=32, evaluation=12)
        self.assertFalse(
            np.intersect1d(split["evaluation"], np.r_[split["pilot"], split["through"]]).size
        )
        self.assertFalse(np.intersect1d(split["through"], split["pilot"]).size)
        chosen = split["selected"]
        wrong = chosen.copy()
        wrong[0] = wrong[1]
        with self.assertRaises(ValueError):
            observations(raw, c, wrong, self.cfg)
        obs, _ = observations(raw, c, chosen, self.cfg, rows=split["evaluation"])
        self.assertTrue(obs["mask"].all())
        self.assertFalse(obs["single"].any())


if __name__ == "__main__":
    unittest.main()
