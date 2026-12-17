# Five-channel electronic response

A single-strip cluster identifies a seed strip. Its two neighbours on either
side can carry useful charge even when they fall below the clustering threshold.
StripAlign estimates a probability distribution for the crossing position from
these five amplitudes before introducing a track prediction.

## Reconstruct one set of frames

The code below expects conventional clustering to have supplied the seed indices,
hit coordinates and hit-quality masks. All plane and channel indices start at
zero. A positive strip offset points towards increasing readout number.

| Input | Shape | Units or meaning |
|---|---|---|
| `raw` | `(N, 12, 384)` | Raw ADC counts |
| `pedestal`, `noise`, `offset` | broadcastable to the raw frame | Channel pedestal, standard deviation, residual channel baseline, all in ADC counts |
| `seed` | `(N, 12)` | Integer channel in each plane, negative if missing |
| `u` | `(N, 12)` | Conventional measurement coordinate in mm |
| `mask`, `single` | `(N, 12)` | Valid measurements and single-strip flags |
| `wide` | `(N,)` | Flags for partial inclined tracks |

```python
from stripalign import build_response
from stripalign.electronics import extract_windows, load_response

settings = load_response("mc")
windows = extract_windows(raw, seed, pedestal, noise, offset_adc=offset, mask=mask)
# Optionally apply detector-specific quality flags before using these windows.
# windows["eligible"] &= quality_flags
observations, response = build_response(u, mask, single, wide, **windows, **settings)
```

The `"mc"` and `"data"` presets contain aggregate parameters for the telescope
studied here. They share the charge and track calibrations. They differ in the
blank-window statistics and the asymmetric neighbour response. The two presets
require channel pedestals and noise scales appropriate to the input frames.
Use your own calibration for another readout. The presets contain no event or
pedestal frames.

## What enters the likelihood

1. Preserve the conventional clusters. The model uses signed ADC readings in
   channel order −2, −1, 0, +1, +2. A channel across a chip boundary does not
   belong to the same 64-channel common-mode group.
2. Subtract the pedestal and channel offset. Hide all five channels when
   estimating the local common mode. Start at the upper median of the usable
   slots, then average samples within 3.5 and 2.75 channel noise units in two
   successive passes. Keep the previous estimate if a pass leaves fewer than
   16 references.
3. Divide each residual signal by its measured channel noise. Subtract the
   plane's five-component blank mean and use its full 5 × 5 covariance.
4. Model the transverse charge distribution by a Gaussian. Integrate over the
   implant collection regions and transfer a fraction of each floating strip's
   charge to each adjacent readout strip. Add the calibrated signed multiple of
   the expected central signal to the expected signal on channel +1. This is an
   effective response determined from data. The measurement alone cannot identify
   a unique microscopic source of the asymmetry.
5. Integrate over the unknown positive amplitude using the mode-centred Landau
   density and 32-point Gauss–Hermite quadrature. Normalize the resulting masses
   over 512 candidate offsets in the 0.242 mm cell.

If a usable window is unavailable, the plane's single-strip selection profile
provides the position distribution. The broad tail then retains the strip centre.
For a valid window the broad tail uses the ADC-only mean. When no track prediction
exists the position estimate uses the mean of the available distribution.
Multi-strip clusters retain their conventional coordinates.

The two `offset_adc` arguments operate at different stages. The argument to
`extract_windows` is a channel offset in the raw frame. The argument to
`build_response` is a residual plane-level mean used by the charge-selection
model. With the full blank covariance enabled, only the fallback uses that
plane-level offset. Omitting both blank statistics and using zero coupling
selects the diagonal-plus-common noise model.

## Calibrate on separate samples

Keep charge and track calibration events separate from alignment and evaluation.
Estimate electronic corrections from independently reserved background frames and
strong pairs. Build the conventional clusters just once. Use the same thresholds
for calibration and analysis.

### Charge and track model

The charge fit accepts selected five-channel windows from single- and multi-strip
clusters. Use the conventional pedestal and common-mode treatment for these
windows. Obtain typical per-plane noise from the median of accepted channel
noise values at each of the five slots. The local selection integral includes
the four-noise-unit seed threshold and 1.5-noise-unit neighbour threshold.
The four parameters are the effective transverse width in µm, floating-strip
transfer fraction per side, most probable signal amplitude in ADC counts, and
Landau scale in ADC counts.

For the track response, use the independent calibration sample with original
hit coordinates, masking ambiguous clusters. Here that sample contains events
with clusters on ten or eleven planes. Retain at least four valid coordinates
per projection before omission. The default calibration uses an independent
alignment of this sample. Its track quality selection requires a nominal
straight-line RMS no larger than 1 mm in each view. For each single-strip
measurement the tested plane is omitted before applying this track selection.
The single-strip selection profile enters the narrow component, and the
prediction variance enters both components.

```python
from stripalign import fit_charge
from stripalign.calibration import leave_one_out_calibration, fit_core_tail

selection = dict(
    reference_noise=typical_noise,
    common_sd_adc=common_sd,
    offset_adc=plane_offset,
    noise_scale=independent_scale,
)
charge = fit_charge(adc_cal, noise_cal, plane_cal, initial=initial, **selection)
tags = leave_one_out_calibration(u_cal, mask_cal, single_cal)
track = fit_core_tail(**tags, charge=charge, **selection)
```

### Optional accelerated charge calibration

The default `fit_charge` minimizes the selected-window negative log likelihood
using SciPy and numerical derivatives. On large calibration samples, use
the optional double-precision PyTorch implementation. Install a PyTorch build
appropriate for your CUDA device, then replace only the charge-fit call.

```python
from stripalign.charge_torch import fit_charge_torch

charge = fit_charge_torch(
    adc_cal,
    noise_cal,
    plane_cal,
    initial=initial,
    **selection,
    device="cuda",
    batch_size=128,
)
```

The accelerated implementation uses the same parameter bounds and quadrature
orders. It differentiates a cubic interpolant of the SciPy Landau log density
and computes the selection normalization with the Landau quantile. The
optimizer receives automatic derivatives for each block. Reduce `batch_size`
on devices with limited memory. Use `device="cpu"` to check the PyTorch path
without CUDA. The optional test compares the objective and its gradient with
the direct SciPy implementation on synthetic windows.

### Channel, blank and strong-pair calibration

Use guarded blank samples to estimate residual offsets. Exclude conventional
clusters and two extra channels on each side. If a common-mode estimate was
copied from an excluded event or another calibration fold, veto the affected
plane before estimating offsets. Use disjoint portions of a run for estimating
channel corrections and collecting calibration windows. Apply this procedure in
both directions when data permit.

```python
from stripalign.electronics import (
    blank_windows,
    calibrate_blank,
    calibrate_channels,
    calibrate_coupling,
    cluster_guard,
    strong_pairs,
)

channel = calibrate_channels(
    raw_a,
    pedestal,
    pedestal_noise,
    cluster_guard(sn_a),
    offset_adc=pedestal_offset,
    estimate_noise=True,
)
blank = blank_windows(raw_b, pedestal, guard=cluster_guard(sn_b), **channel)
pairs = strong_pairs(
    raw_b, sn_b, pedestal, threshold_noise_adc=threshold_noise, valid_chip=valid_chip, **channel
)
background = calibrate_blank(*blank, ddof=0)
asymmetry = calibrate_coupling(*pairs, pooled=True)
settings = dict(charge=charge, **selection, **track, **background, **asymmetry)
```

Here `sn_a` and `sn_b` are the conventionally corrected signal-to-noise ratios.
`valid_chip` has shape `(N, 12, 6)`. For multiple runs or folds concatenate the
corresponding window arrays before estimating the moments and medians. The
calibration uses the following conventions.

- `calibrate_channels` shrinks the guarded offsets and optional variances towards
  their pedestal estimates using 60 and 150 equivalent samples. It removes the
  chip average from the offset update. With independently measured pedestal
  widths set `estimate_noise=False`.
- `blank_windows` proposes one five-channel window per chip and frame using a
  deterministic rotating index. The cluster guard vetoes occupied windows.
  Use `sequence` for the run index and `frame_index` to preserve the original
  frame ordering when selecting a subset.
- `strong_pairs` finds adjacent channels above six noise units, hides the pair
  and four flanks on either side for common-mode subtraction, and checks that
  both amplitudes are in [6, 50) noise units. Another seed outside this window
  vetoes the pair. Divide each right-minus-left flank difference by the mean
  of the two strong signals. The coupling is the median first-flank ratio
  minus the median second-flank ratio.
- The MC preset uses population covariances and one coupling across the
  telescope. For the data preset, the independently measured channel widths
  are retained, with sample covariance (`ddof=1`) and plane-specific coupling
  (`pooled=False`).

For the calibration of a new detector, inspect the residual means,
covariances and asymmetries on held-out windows. A small residual asymmetry
does not establish a hit resolution without a separate position reference.
