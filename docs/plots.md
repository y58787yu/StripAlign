# Optional result figures

Install Matplotlib (3.6 or newer) alongside StripAlign. From a source
checkout, run `python examples/plot_results.py --output figures` for two
illustrative PDFs generated from synthetic inputs. Without `--output` the
example constructs the figures in memory. The generated arrays demonstrate
the interfaces and the uncertainty calculations.

The functions in [plot_results.py](../examples/plot_results.py) return
Matplotlib figures. Supply a dictionary keyed by short legend labels, in
plotting order. For each method use the same configuration and event order.

### MC panels

`plot_mc(results)` accepts two methods. Each value is a dictionary with
the following arrays. Here C is the number of simulated configurations and
N is the number of evaluation events per configuration.

| Key | Units and shape |
| --- | --- |
| `included_um` | Fitted-hit residuals in µm, pooled over planes and events |
| `loo_um` | Leave-one-plane-out residuals in µm, pooled over planes and events |
| `transverse_mm` | Signed errors in the measured coordinates of the planes, (C, 12) in mm |
| `single_error_um` | Signed single-strip errors, (C, N, 12) in µm, with NaN for all other hits |

The Gaussian curves show the expected counts integrated over a moving
10 µm bin in each [fit window](evaluation.md). Station RMS values include
both measurement axes. Absolute hit errors are pooled by plane before
taking the 68th percentile. The percentile error bars are one standard
error from omitting one complete configuration at a time.

### Station gaps

`plot_gaps(errors_mm)` accepts one to three methods, each with a signed
(C, 6) array of station gap errors in mm. The gap and transverse position
panels both resample whole configurations, using the same draws across
methods. Error bars give one bootstrap standard error.
