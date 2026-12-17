"""Invariants of the joint fit, leave-one-plane-out estimates and longitudinal correction."""

import unittest

import numpy as np

from stripalign import (
    align,
    build_response,
    correct_gap,
    correct_transverse,
    fit_soft,
    gaps,
    load_response,
    loo_inference,
    nominal,
    reconstruct,
)
from stripalign._profile_response import ProfileResponse
from stripalign.geometry import TAU, feasibility, predict


def sample(n=40):
    rng = np.random.default_rng(294)
    t = rng.uniform(-1, 1, (n, 4)) * [15.0, 15.0, 0.04, 0.04]
    u = predict(nominal(), t) + rng.normal(0, 0.04, (n, 12))
    return dict(u=u, mask=np.ones_like(u, bool), wide=np.zeros(n, bool))


def single_case():
    obs = sample(6)
    single = np.zeros_like(obs["mask"])
    single[:, 4] = True
    q = np.zeros((*single.shape, 5))
    q[:, 4, :] = [0.2, 0.7, 52.0, 2.0, -0.3]
    return build_response(**obs, single=single, adc=q, noise=3.0, **load_response("mc"))


class Reconstruction(unittest.TestCase):
    def test_omitted_reading_cannot_change_its_track(self):
        obs, law = single_case()
        g = nominal()
        first = loo_inference(g, obs, law)
        new = obs["u"].copy()
        new[:, 4] += 0.05
        second = loo_inference(g, {**obs, "u": new}, law)
        np.testing.assert_allclose(
            first["predicted_u"][:, 4], second["predicted_u"][:, 4], atol=1.0e-12
        )
        self.assertTrue(np.any(abs(first["refined_u"][:, 4] - second["refined_u"][:, 4]) > 0.001))
        np.testing.assert_array_equal(first["refined_u"][~obs["single"]], obs["u"][~obs["single"]])

    def test_response_interpolation_and_extrapolation(self):
        obs, law = single_case()
        i = obs["table_index"][:, 4]
        f = ProfileResponse(law, i)
        d = np.array([-0.9501, -0.20351, 0.01821, 0.10253, 0.9499, 1.1])
        for a, b, tol in zip(
            law.evaluate(d, i), f.evaluate(d, i), (1.0e-10, 1.0e-8, 1.0e-5), strict=True
        ):
            np.testing.assert_allclose(a, b, atol=tol, rtol=1.0e-7)

    def test_refusal_to_apply_unreliable_step(self):
        o = sample()
        fit = fit_soft(o)
        result = correct_gap(o, fit, power=4)
        self.assertFalse(result["diagnostics"]["converged"])
        self.assertEqual(result["applied_b"], 0)
        np.testing.assert_array_equal(
            result["geometry"]["centers_mm"], fit["geometry"]["centers_mm"]
        )

    def test_transverse_motion_preserves_axis_intersections(self):
        o = sample()
        g = nominal()
        result = correct_transverse(o, g)
        np.testing.assert_allclose(gaps(result["geometry"]), gaps(g), atol=1.0e-10)
        np.testing.assert_array_equal(g["centers_mm"], nominal()["centers_mm"])

    def test_alignment_flow(self):
        o = sample(84)
        u = o["u"].copy()
        single = np.zeros_like(u, bool)
        single[:, 2] = True
        u[:, 2] = np.round(u[:, 2] / 0.242) * 0.242
        adc = np.zeros((*u.shape, 5))
        adc[:, 2, 2] = 48
        obs, law = build_response(u, o["mask"], single, o["wide"], adc, 3.0, **load_response("mc"))
        sol = align(obs, law, power=11, batch_size=256)
        g = sol["geometries"]
        self.assertTrue(all(feasibility(v)["feasible"] for v in g.values()))
        delta = gaps(g["combined"]) - gaps(g["single_strip"])
        np.testing.assert_allclose(delta, sol["applied_b_mm"] * TAU, atol=1.0e-9)
        self.assertAlmostEqual(delta.mean(), 0.0, places=9)
        test, response = single_case()
        out = reconstruct(g, test, response)
        self.assertEqual(set(out), set(g))
        np.testing.assert_array_equal(out["conventional"]["u_mm"], test["u"])
        for row in out.values():
            self.assertTrue(np.isfinite(row["loo_um"]).all())


if __name__ == "__main__":
    unittest.main()
