# StripAlign

StripAlign reconstructs cosmic-ray muon tracks in a telescope with six pairs of silicon microstrip planes. It uses the signals below threshold on neighbouring strips to estimate the position of a single-strip hit. The same charge response constrains the sensor alignment. A separate longitudinal correction refines the relative positions of the two planes in each station.

The package covers the hit reconstruction and detector alignment methods of Sections 3–5 and the associated empty-target simulation. It contains the Python reconstruction package, a C++ Geant4 application, silicon charge transport and electronics models, calibration constants, tests and executable examples.

## Start with one hit

Use Python 3.10 or newer. From the source directory, with a virtual environment activated, run

```sh
python -m pip install .
python examples/single_strip.py
```

The example keeps the other eleven measurements fixed. It prints the seed centre, ADC-only estimate, track prediction and final coordinate in micrometres. The prediction omits the plane being refined.

| Next step | Command |
|---|---|
| Fit a synthetic telescope and evaluate independent tracks | `python examples/alignment.py` |
| Compare RMS, Gaussian core width and errors relative to truth | `python examples/evaluate.py` |
| Draw example figures | `python -m pip install ".[plots]"`, then `python examples/plot_results.py --output results` |
| Run the test suite | `python -m pip install ".[test,plots]"`, then `python -m pytest -q` |

The small Python examples are deterministic demonstrations. For a physics simulation follow the [Geant4 instructions](simulation/README.md) and the [end-to-end guide](docs/workflow.md). Optional tests require the Geant4 executable or PyTorch. The default installation requires only NumPy and SciPy. A compatible PyTorch installation enables an optional double-precision charge fit with automatic differentiation.

## Reconstruction

1. Subtract the channel pedestal and chip common mode. Form connected clusters with seed and neighbour thresholds of 4 and 1.5 times the channel noise.
2. For each single-strip hit, exclude its five channels from the local common-mode estimate. Account for the electronic covariance and asymmetric neighbour response. Integrate over the unknown positive signal amplitude to infer a position density within the readout cell.
3. Starting from a constrained least-squares geometry, jointly fit the plane poses and track parameters. Keep the original observations fixed. Use the likelihood for single-strip hits and least-squares terms for multi-strip hits.
4. Evaluate plausible geometries within the assembly limits. Refit partial inclined tracks at each candidate and average the change in the linear variation of station gaps with height. Apply the bounded change at fixed mean gap. When the acceptance is symmetric about the vertical, use the through-going tracks for a transverse adjustment.
5. At each fixed geometry, refine single-strip positions using leave-one-plane-out predictions.

See [electronics and calibration](docs/electronics.md), [readout and alignment](docs/workflow.md), [evaluation](docs/evaluation.md) and [plotting](docs/plots.md) for array definitions and conventions. The identifiers `correct_gap` and `wide` refer to the longitudinal correction and the partial inclined track flag, respectively.

## Data and reproducibility

The [reference calibrations](docs/calibrations.md) contain numerical summaries. No experimental trigger records, ADC frames, event selections or per-event estimates are distributed. The examples generate their inputs locally.

The study used measured pedestal fluctuations in the detector simulation. The public simulation draws new background fluctuations from a fitted noise model. To use a measured background, supply your own centred frames to `digitize`. Both modes use the same downstream reconstruction. Exact reproduction of measured distributions and specific event-level results requires the corresponding experimental inputs. The example muon spectrum is synthetic. A converter accepts user-supplied BESS flux tables.

The alignment uses nominal geometry and detector observations. The empty-target simulation stores true crossings separately for evaluation.

## Scope

The reference geometry has twelve planes in alternating X/Y order, 384 readout channels per plane and six chips per plane. Lengths are in mm unless the argument or result includes a unit suffix. Do not apply these calibration constants to a different detector without measuring its response.

The source archive includes simulation, documentation, examples and tests. The Python wheel contains the reconstruction library and calibration presets only.
