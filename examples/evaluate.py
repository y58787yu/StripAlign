"""Evaluate fixed-geometry residuals and compare a synthetic telescope to truth."""

import numpy as np

from stripalign import nominal, trackfit
from stripalign.evaluation import (
    angular_errors,
    gaussian_core,
    geometry_errors,
    hit_metrics,
    residuals,
    rms,
)
from stripalign.geometry import predict


def main():
    rng = np.random.default_rng(42)
    reference, fitted = nominal(), nominal()
    fitted["centers_mm"][1::2, 2] += np.linspace(-0.15, 0.15, 6)
    tracks = rng.normal(size=(2000, 4)) * [5.0, 5.0, 0.02, 0.02]
    true_u, points = predict(reference, tracks, return_intersections=True)
    u = true_u + rng.normal(0.0, 0.050, true_u.shape)
    mask = np.ones_like(u, bool)
    included, loo = residuals(fitted, u, mask)
    for label, values, width in [("Fitted hit", included, 60), ("Omitted plane", loo, 80)]:
        result = gaussian_core(values, half_window_um=width)
        print(f"{label}: core width {result['sigma_um']:.2f} um, RMS {rms(values):.2f} um")

    comparison = geometry_errors(fitted, reference)
    angles = angular_errors(
        trackfit(fitted, u, mask),
        points[:, 0],
        points[:, -1],
        comparison["rotation"],
    )
    print(f"Station gap error RMS: {rms(comparison['gap_error_mm']):.3f} mm")
    print(f"Direction error RMS: {rms(angles):.3f} mrad")
    singles = rng.random(u.shape) < 0.45
    hits = hit_metrics(u, true_u, singles)
    print(f"Absolute hit error, 68th percentile: {hits['p68_um']:.2f} um")


if __name__ == "__main__":
    main()
