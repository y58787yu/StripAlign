# Detector constants and input boundaries

The presets in `stripalign/config` contain numerical summaries of detector response. They are sufficient to run the examples without event files. They have no file offsets, trigger IDs, time stamps or real ADC windows. The reference geometry and mechanical bounds are specified in `geometry.py`. The simulation uses a separate charge-transport model.

## Readout and noise

`load_readout()` loads the following calibration arrays from `readout.json`. The first dimension of a per-channel array is the plane, followed by the readout channel. The 72 chips follow plane order, six per plane.

| Key | Dimensions | Use |
|---|---|---|
| `pedestal_adc` | 12 × 384 | Constant baseline added by the digitizer |
| `noise_adc` | 12 × 384 | Channel noise used for clustering |
| `cluster_offset_adc` | 12 × 384 | Additive residual offset after conventional common-mode subtraction |
| `window_offset_adc` | 12 × 384 | Residual pedestal subtracted **before** estimating the masked-window common mode |
| `window_noise_adc` | 12 × 384 | Noise scale of the fitted ADC window |
| `chip_cov_adc2` | 72 × 72 | Covariance of simultaneous chip means, in squared ADC counts |
| `channel_scale` | 12 × 6 | Within-chip fluctuation scale relative to channel noise |
| `lag_correlation` | 12 × 9 | Tapered within-chip correlations at lags 0 to 8 |
| `tail_dof` | 12 | Student noise degrees of freedom |

The two offset arrays serve different stages. The seed and neighbour cut decisions use the conventional signal only. For the conventional coordinate a single strip gives the strip centre. For a larger cluster the peak and the stronger adjacent member determine its charge-weighted position. Association uses the full cluster centroid. Five-channel inference uses the original ADC values and excludes the window from the common-mode estimate. Windows crossing a chip boundary or touching the ADC rails use the common single-strip response.

`fit_background` estimates a parametric background model from centred signal-free frames. The supplied coefficients use a calibration subset separate from the reserved evaluation background. New samples have correlated chip means, within-chip fluctuations and heavy tails. This model does not preserve the exact fluctuation sequence or all correlations between successive acquisitions. The five-channel covariance used for position inference is estimated **after** preprocessing, so adding it again to the generated frames would count noise twice.

```python
import numpy as np
from stripalign import load_readout, digitize

cfg = load_readout()
generated = digitize(noiseless_adc, cfg, rng=np.random.default_rng(1188))
# With your own independent, centred and shape-matched background:
measured = digitize(noiseless_adc, cfg, background_adc=background)
```

These are alternative inputs to the same digitizer. Both produce 12-bit ADC readings. Call `conventional_signals` on complete, contiguous runs so the fallback when fewer than 16 chip channels pass the common-mode cut cannot transfer values between files.

## Reconstruction

`load_response("mc")` and `load_response("data")` select independent electronics calibrations. They share a charge response fitted to a separate empty-target sample and core/tail parameters estimated from leave-one-plane-out residuals. The four charge parameters represent the transverse spread in µm, charge transfer per side, most probable amplitude and Landau scale in ADC units. See [electronics](electronics.md) for a calibration procedure using your own samples.

`blank_mean` and `blank_covariance` describe the five-channel response in channel-noise units per plane. The asymmetric induction coefficient is calibrated from pairs of strong signals. The measured preset contains one value per plane. The simulated preset uses a common coefficient estimated from separate development simulations. The response also provides scale and offset terms for the common density used when five-channel measurements are incomplete.

The chip gains in `simulation/config/relative_gain.csv` are dimensionless aggregates. The optional example flux table is synthetic.

## What can be reproduced

With the reference presets, the supplied programs generate new events, reconstruct trajectories, estimate detector geometry, score the results and plot comparisons. Exact experimental histograms and event-by-event simulated readout with measured backgrounds require inputs held by the experiment. No matching events or intermediate hit caches are bundled.
