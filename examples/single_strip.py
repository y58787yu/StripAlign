"""Refine one strip hit using synthetic ADC signals and eleven other planes."""

import numpy as np

from stripalign import build_response, load_response, loo_inference, nominal


def example():
    # A seed at +121 um, with projected measurements from a vertical track
    # 30 um to its right. The other eleven hits are multi-strip centroids.
    u = np.zeros((1, 12))
    u[0, ::2] = 0.151
    u[0, 4] = 0.121
    mask = np.ones_like(u, dtype=bool)
    single = np.zeros_like(mask)
    single[0, 4] = True
    adc = np.zeros((1, 12, 5))
    adc[0, 4] = (0.3, -0.8, 48.0, 3.5, -0.1)
    obs, law = build_response(u, mask, single, [False], adc, 3.0, **load_response("mc"))
    result = loo_inference(nominal(), obs, law)
    print("Local coordinates in micrometres")
    for name, value in (
        ("Seed centre", u[0, 4]),
        ("ADC-only mean", u[0, 4] + result["adc_mean_mm"][0, 4]),
        ("Track prediction", result["predicted_u"][0, 4]),
        ("Refined coordinate", result["refined_u"][0, 4]),
    ):
        print(f"{name:<24} {1000 * value:8.3f}")


if __name__ == "__main__":
    example()
