"""Run the public digitizer, selection, alignment and scoring on a Geant4 run."""

import argparse
import json
from pathlib import Path

import numpy as np

from stripalign import trackfit
from stripalign.electronics import load_response
from stripalign.evaluation import angular_errors, gaussian_core, geometry_errors, hit_metrics, rms
from stripalign.pipeline import empty_target
from stripalign.readout import digitize, load_readout


def empty_scores(folder, result):
    # Read crossing labels only after alignment, hit selection and refinement.
    rows = result["split"]["evaluation"]
    with np.load(folder / "truth.npz", allow_pickle=False) as truth:
        np.testing.assert_array_equal(truth["event_id"][rows], result["event_id"])
        actual = truth["true_measured_u_mm"][rows]
        xyz = truth["true_world_xyz_mm"][rows]
        valid = truth["truth_valid"][rows]
        single = result["single"] & valid
        output = {}
        for method, geo in result["geometries"].items():
            reco = result["predictions"][method]
            errors = geometry_errors(geo, truth)
            hits = hit_metrics(reco["u_mm"], actual, single)
            tracks = trackfit(geo, reco["u_mm"], result["mask"])
            angles = angular_errors(tracks, xyz[:, 0], xyz[:, -1], errors["rotation"])
            output[method] = dict(
                gap_rms_mm=float(rms(errors["gap_error_mm"])),
                orientation_rms_mrad=float(rms(errors["orientation_error_mrad"])),
                transverse_rms_mm=float(rms(errors["transverse_error_mm"])),
                direction_rms_mrad=float(rms(angles[np.isfinite(angles)])),
                single_rms_um=hits["rms_um"],
            )
            for key, limit in [("fitted", 60), ("loo", 80)]:
                residual = reco[key + "_um"][result["mask"]]
                output[method][key + "_rms_um"] = float(rms(residual))
                try:
                    fit = gaussian_core(residual, half_window_um=limit)
                except ValueError as err:
                    output[method][key + "_fit_status"] = str(err)
                else:
                    output[method][key + "_sigma_um"] = float(fit["sigma_um"])
    return output


def analyse(folder, seed, train, test, power):
    metadata = json.loads((folder / "run.json").read_text(encoding="utf8"))
    if metadata.get("setup") != "empty":
        raise ValueError("Expected a simulated empty telescope run")
    readout = load_readout()
    response = load_response("mc")
    with np.load(folder / "signal.npz", allow_pickle=False) as obs:
        raw = digitize(obs["signal_adc"], readout, rng=np.random.default_rng(seed))
        ids = obs["event_id"]
    result = empty_target(
        raw,
        ids,
        readout=readout,
        response=response,
        training=train,
        evaluation=test,
        power=power,
        batch_size=256,
    )
    step = result["diagnostics"]["longitudinal"]
    return dict(
        through=len(result["split"]["through"]),
        partial=len(result["split"]["partial"]),
        evaluation=len(result["event_id"]),
        applied_b_mm=result["applied_b_mm"],
        precision_ok=bool(step["converged"]),
        status=step.get("reason", "ok"),
        scores=empty_scores(folder, result),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--noise-seed", type=int, default=1188)
    parser.add_argument("--train", type=int, default=1000)
    parser.add_argument("--test", type=int, default=1000)
    parser.add_argument(
        "--power", type=int, default=13, help="Log2 points per randomized Sobol replicate"
    )
    args = parser.parse_args()
    print(
        json.dumps(
            analyse(args.folder, args.noise_seed, args.train, args.test, args.power),
            indent=2,
            allow_nan=False,
        )
    )
