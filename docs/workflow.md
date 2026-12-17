# From simulated signals to telescope alignment

## A local run with no experimental event files

Install StripAlign and [build the Geant4 application](../simulation/README.md). Run these commands at the source root. For Visual Studio, use the executable under `build/transport/Release/` with its `.exe` extension.

```sh
python -m simulation.run --executable build/transport/alignment_truth --out runs/empty0 --events 8000 --case 0 --seed 911803 --use-chip-gains
python examples/analyse_run.py runs/empty0 --train 190 --test 130
```

These are small 10 GeV/c single-momentum exercises. The number of primaries is larger than the number of triggered events. Increase the primary count if a run has too few accepted tracks. Always use a new transport output directory. The scripts report a failed precision check and retain the starting geometry when the longitudinal estimate is insufficiently resolved. To keep large matrix operations from oversubscribing a laptop, consider setting `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1` and `OMP_NUM_THREADS=1`.

Add a second independent simulation to exercise pooling and figure generation.

```sh
python -m simulation.run --executable build/transport/alignment_truth --out runs/empty1 --events 8000 --case 1 --seed 911804 --use-chip-gains
python examples/benchmark.py runs/empty0 runs/empty1 --train 190 --test 130 --plots results
```

Plotting requires `python -m pip install ".[plots]"`. A small run may contain no accepted partial inclined tracks. The separate `examples/alignment.py` example supplies four such tracks. Results on one or two short runs are functional checks. They cannot establish ensemble performance.

## Study settings

* Use 100 independent telescope configurations numbered 0 through 99 with the corresponding default transport and collection seeds. Supply the BESS spectrum and enable chip gains. Use 60,000 primaries per configuration. Keep each run in its own folder.
* The default split reserves the first 1,000 accepted complete tracks for alignment and the next 1,000 for evaluation. A deterministic quarter of the alignment pool provides the pilot geometry for identifying partial tracks. It is excluded from the final fit. Pilot size fluctuates between runs.
* A through-going trigger needs a cluster on every plane. Each projection first fits all candidate centroids and retains the nearest candidate per plane. The conventional coordinates must then have a residual standard deviation at most 1 mm in both projections. Each partial track must have unique measurements on at least three planes per projection. It must pass a one-pitch residual window and an 8 degree minimum angle under all leave-one-plane-out fits. Other ambiguous planes contribute no measurement.
* Fit the conventional geometry first. Then fit all track states and plane poses jointly using the calibrated probabilities. The longitudinal correction starts from this joint fit. Its default numerical integration uses four independently scrambled Sobol sequences with 8,192 points each. Infeasible poses receive zero weight. The partial-track term replaces its local quadratic approximation once per candidate.
* The estimated slope change is bounded by the physically allowed step interval. If the effective sample size falls below 512, the integration error exceeds 0.1 mm, the maximum normalized weight exceeds 0.025 or a scramble has no mass, the starting pose is retained. These are numerical checks. They provide no bound on the error relative to a true detector pose.
* Apply the transverse adjustment once to the single-strip geometry and independently once to the combined geometry. For an asymmetric angular acceptance call `align(..., vertical_symmetry=False)`. Freeze geometry before refining each single-strip hit. The target plane is absent from its own track prediction.

[Residual fitting, alignment errors and direction scores](evaluation.md) are evaluated on the independent tracks. In a batch study invoke `examples/benchmark.py` with a list of run directories. No selection depends on a truth coordinate or a truth-derived track direction.

## Supplying another detector sample

The low-level interfaces accept NumPy arrays. All distances are in mm unless stated otherwise. Columns alternate X and Y within each station. Supply one observation per track and plane. A missing plane has a false mask. `wide` identifies partial inclined tracks. The single-strip mask identifies conventional strip-centre readings. Each active track needs at least two measurements in each view to define a straight line.

```python
from stripalign import align, reconstruct
from stripalign.readout import observations

train, train_response = observations(
    raw_adc,
    clusters,
    selected,
    readout_calibration,
    rows=train_rows,
    wide=partial_tracks,
    response=response_calibration,
)
solution = align(train, train_response)
evaluation, evaluation_response = observations(
    raw_adc,
    clusters,
    selected,
    readout_calibration,
    rows=evaluation_rows,
    response=response_calibration,
)
hits = reconstruct(solution["geometries"], evaluation, evaluation_response)
```

Here `raw_adc` has shape (N, 12, 384). Construct `clusters` with `find_clusters`. Set the (N, 12) array `selected` to the chosen row indices in the cluster table, or -1 where a measurement is absent. Keep the calibration, fitting and evaluation roles separate when studying simulated accuracy. For a measured telescope without known positions, evaluate internal consistency and repeatability and avoid interpreting these as absolute resolution.
