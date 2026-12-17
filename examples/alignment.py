"""Small, deterministic alignment exercise. No detector files are required."""

import numpy as np

from stripalign import align, build_response, load_response, nominal, reconstruct
from stripalign.evaluation import geometry_errors, rms
from stripalign.geometry import predict


def tracks(rng, n, partial=0):
    pose = nominal()
    # Position spread and slopes are illustrative, in mm and mm/mm.
    t = rng.uniform(-1, 1, (n, 4)) * [18, 18, 0.042, 0.042]
    if partial:
        t[:partial, 2] = rng.choice([-1, 1], size=partial) * 0.18
    u = predict(pose, t)
    mask = np.abs(u) < 45
    wide = np.arange(n) < partial
    seed = 0.242 * (np.floor(u / 0.242) + 0.5)
    off = (u - seed) / 0.121
    single = (np.abs(off) < 0.63) & mask
    measured = np.where(single, seed, u + rng.normal(0, 0.032, u.shape))
    # Toy subthreshold amplitudes for a control-flow test. For detector
    # studies use the separate transport and digitization example.
    adc = rng.normal(0, 1.0, (*u.shape, 5))
    adc[..., 2] += 48
    adc[..., 1] += np.maximum(0, -off) * 3
    adc[..., 3] += np.maximum(0, off) * 3
    return build_response(measured, mask, single, wide, adc, 3.0, **load_response("mc"))


def example():
    rng = np.random.default_rng(2483)
    train, law = tracks(rng, 128, partial=4)
    test, response = tracks(rng, 40)
    solution = align(train, law, power=11, batch_size=256)
    g = solution["geometries"]
    step = solution["diagnostics"]["longitudinal"]
    print("Longitudinal integration:", step.get("reason", "converged"))
    print(f"Applied coefficient: {solution['applied_b_mm']:.4f} mm")
    estimates = reconstruct(g, test, response)
    for name, reco in estimates.items():
        error = geometry_errors(g[name], nominal())
        print(
            f"{name}: gap error RMS {rms(error['gap_error_mm']):.3f} mm, "
            f"leave-one-plane-out RMS {rms(reco['loo_um']):.2f} um"
        )


if __name__ == "__main__":
    example()
