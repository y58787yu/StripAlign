# Reconstruction and alignment evaluation

Run `python examples/evaluate.py` for a synthetic example. The example adds
Gaussian hit noise to straight tracks to illustrate the scoring API. Use
reconstructed hits and an independent evaluation sample for simulation studies.

## Residual distributions

For each reconstruction, fix its detector geometry and supply that method's
reconstructed hit coordinates in mm. For single-strip correction, the input
coordinates have already been refined with the target hit left out of its own
track prediction. The following straight-line refits evaluate those positions
without another update.

```python
from stripalign.evaluation import residuals, gaussian_core, rms

included, omitted = residuals(geometry, u, mask)
fitted = gaussian_core(included, half_window_um=60)
withheld = gaussian_core(omitted, half_window_um=80)
```

Both arrays have shape (events, 12) in µm. Each residual equals the measured
local coordinate minus the prediction. The first fit includes the hit. The
second excludes its plane. Inactive hits and unidentifiable omissions are NaN.
An omitted-plane residual for a refined coordinate tests internal consistency.
Other refined coordinates may depend on the original measurement on that plane.

Pool the residuals over planes, events and configurations **before** fitting.
Each 10 µm bin within the half-open interval [−half-width, half-width) contributes
a Poisson term whose expectation integrates the Gaussian over that bin.
The normalization is free. The telescope fit restricts the mean to ±5 µm
and the width to 12–130 µm. It rejects solutions at a bound. Use
`result["sigma_um"]` for the fitted core width. Table 2 uses only the omitted
plane core width. The RMS over all finite residuals includes the tails.
The two statistics measure different aspects of the distribution.

For empty-target data use the same through-going events for each comparison.
Partial inclined tracks may contribute to the preceding alignment. To measure
repeatability, compare independent geometries with `geometry_errors`. Agreement
between the two fits does not measure absolute accuracy.

## Simulation truth

Freeze reconstruction before using MC truth. Keep the hit selection and event
order identical between methods.

* `geometry_errors(fitted, reference)` registers all twelve planes together.
  It matches the full orientation matrices with one common rotation. It then
  fits one common translation using the components perpendicular to each fitted
  strip. The returned `rotation` maps directions into the reference frame.
* `transverse_error_mm` and `normal_error_mm` project the registered centre
  differences onto each fitted measurement axis and normal. Per-plane
  `orientation_error_mrad` gives the relative three-dimensional rotation angle.
  `gap_error_mm` compares the paired plane separations on the telescope axis.
  `trend_error_mm` projects those six differences onto nominal station heights
  normalized to zero mean and unit RMS.
* `hit_metrics(u, truth, single_mask)` evaluates local coordinates in mm on
  selected single-strip hits. It returns the pooled RMS, signed mean and
  68th percentile of the absolute error in µm. `p68_by_plane_um` gives the
  corresponding twelve per-plane percentiles.
* `angular_errors(tracks, first_xyz_mm, last_xyz_mm, rotation)` compares each
  registered track direction with the chord between the first and last
  simulated crossings. Supply NaN for a missing endpoint. Such a track
  remains eligible for the other metrics.

For station-wise errors, stack the signed errors across configurations. Given
an array of shape (configurations, 12), `rms(errors.reshape(-1, 6, 2), axis=(0, 2))`
pools the two measured directions per station. For a (configurations, 6) gap
error array use `rms(errors, axis=0)`. The overall gap error pools all stations
and configurations. Pool the signed trend errors across configurations in the
same way. The weight of each single-strip hit in the position metrics is one,
so configurations with more selected hits contribute more observations.

