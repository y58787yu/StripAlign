"""Compare three alignment methods on independent empty-target simulations."""

import argparse
import json
from pathlib import Path

import numpy as np

from stripalign import empty_target, load_response, trackfit
from stripalign.evaluation import angular_errors, gaussian_core, geometry_errors, rms
from stripalign.readout import digitize, load_readout

LABELS = (
    "Conventional correction",
    "Single-strip correction",
    "Single-strip + z-position correction",
)


def measure(folder, config, response, noise_seed, train, test, power):
    """Use only the transport signal until the final scoring step."""
    with np.load(folder / "signal.npz", allow_pickle=False) as sim:
        raw = digitize(sim["signal_adc"], config, rng=np.random.default_rng(noise_seed))
        analysis = empty_target(
            raw,
            sim["event_id"],
            readout=config,
            response=response,
            training=train,
            evaluation=test,
            power=power,
            batch_size=256,
        )
    scores = {}
    rows = analysis["split"]["evaluation"]
    with np.load(folder / "truth.npz", allow_pickle=False) as truth:
        np.testing.assert_array_equal(analysis["event_id"], truth["event_id"][rows])
        valid = truth["truth_valid"][rows]
        measured = truth["true_measured_u_mm"][rows]
        xyz = truth["true_world_xyz_mm"][rows]
        for label, key in zip(LABELS, ("conventional", "single_strip", "combined"), strict=True):
            pose = analysis["geometries"][key]
            reco = analysis["predictions"][key]
            diff = geometry_errors(pose, truth)
            tracks = trackfit(pose, reco["u_mm"], analysis["mask"])
            scores[label] = dict(
                included_um=reco["fitted_um"],
                loo_um=reco["loo_um"],
                single_error_um=np.where(
                    analysis["single"] & valid, 1000 * (reco["u_mm"] - measured), np.nan
                ),
                transverse_mm=diff["transverse_error_mm"],
                gaps_mm=diff["gap_error_mm"],
                trend_mm=diff["trend_error_mm"],
                orientation_mrad=diff["orientation_error_mrad"],
                angles_mrad=angular_errors(tracks, xyz[:, 0], xyz[:, -1], diff["rotation"]),
            )
    return scores, dict(
        through=len(analysis["split"]["through"]),
        partial=len(analysis["split"]["partial"]),
        applied_mm=analysis["applied_b_mm"],
        precision_ok=bool(analysis["diagnostics"]["longitudinal"]["converged"]),
    )


def combine(runs):
    """Pool *residuals* before fitting their core, including all geometries."""
    data = {}
    scores = {}
    for name in LABELS:
        arrays = {k: np.stack([case[name][k] for case in runs]) for k in runs[0][name]}
        data[name] = arrays
        score = {}
        for k in (
            "single_error_um",
            "transverse_mm",
            "gaps_mm",
            "trend_mm",
            "orientation_mrad",
            "angles_mrad",
        ):
            x = arrays[k]
            score["rms_" + k] = float(rms(x[np.isfinite(x)]))
        for k, lim in (("included_um", 60), ("loo_um", 80)):
            score["sigma_" + k] = float(
                gaussian_core(arrays[k].ravel(), half_window_um=lim)["sigma_um"]
            )
        scores[name] = score
    return scores, data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "runs", type=Path, nargs="+", help="Distinct simulation.run folders, one per configuration"
    )
    parser.add_argument("--train", type=int, default=1000)
    parser.add_argument("--test", type=int, default=1000)
    parser.add_argument("--power", type=int, default=13)
    parser.add_argument("--noise-seed", type=int, default=1188)
    parser.add_argument("--plots", type=Path, help="New output folder for the two MC figures")
    args = parser.parse_args()
    info = [json.loads((folder / "run.json").read_text(encoding="utf8")) for folder in args.runs]
    if (
        any(d.get("setup") != "empty" for d in info)
        or len({d["case"] for d in info}) != len(info)
        or len({d["seed"] for d in info}) != len(info)
    ):
        parser.error("Use empty-target runs with distinct configurations and transport seeds")
    if args.plots and (len(info) < 2 or args.plots.exists()):
        parser.error("Plots require multiple configurations and a new output directory")
    cfg, resp = load_readout(), load_response("mc")
    runs, summary = [], []
    for folder, d in zip(args.runs, info, strict=True):
        case, diag = measure(
            folder,
            cfg,
            resp,
            args.noise_seed + int(d["case"] or 0),
            args.train,
            args.test,
            args.power,
        )
        runs.append(case)
        summary.append({"case": d["case"], **diag})
    scores, arrays = combine(runs)
    print(json.dumps({"configurations": summary, "pooled": scores}, indent=2, allow_nan=False))
    if args.plots:
        from plot_results import plot_gaps, plot_mc

        args.plots.mkdir(parents=True)
        plot_mc({name: arrays[name] for name in LABELS[:2]}).savefig(args.plots / "hits.pdf")
        plot_gaps({name: a["gaps_mm"] for name, a in arrays.items()}).savefig(
            args.plots / "gaps.pdf"
        )


if __name__ == "__main__":
    main()
