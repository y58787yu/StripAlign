"""Simulate a triggered telescope run and write noiseless ADC expectations."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

from .collection import _rows, collect, triggers
from .electronics import chip_gains, noiseless_adc
from .geometry import geometry, read_geometry, write_geometry
from .spectrum import REFERENCES, digest, validate


def truth_labels(folder, event_id):
    """Read primary midplane crossings only for scoring, after signal construction."""
    poses = read_geometry(Path(folder) / "geometry_truth.csv")
    size = (len(event_id), 12)
    index = {int(v): k for k, v in enumerate(event_id)}
    valid = np.zeros(size, dtype=bool)
    u = np.full(size, np.nan)
    world = np.full((*size, 3), np.nan)
    for row in _rows(folder, "crossings.csv"):
        event = int(row["event_id"])
        if event not in index:
            continue
        k, j = index[event], int(row["plane"])
        if not 0 <= j < 12 or valid[k, j]:
            raise ValueError("Duplicate or invalid crossing")
        u[k, j] = float(row["local_x_mm"])
        world[k, j] = [float(row[f"world_{a}_mm"]) for a in "xyz"]
        valid[k, j] = True
    if not np.isfinite(world[valid]).all() or not np.isfinite(u[valid]).all():
        raise ValueError("Nonfinite true crossing")
    axis = poses["rotations"][np.arange(12), :, poses["measured_axis"]]
    projections = np.sum((world - poses["centers_mm"]) * axis[None], axis=2)
    np.testing.assert_allclose(projections[valid], u[valid], atol=1e-8, rtol=0)
    return dict(
        **poses,
        event_id=event_id,
        truth_valid=valid,
        true_measured_u_mm=u,
        true_world_xyz_mm=world,
    )


def seeds(case, seed=None, collection_seed=None):
    """Use separate random streams for particle transport and pair production."""
    if seed is None:
        seed = 1729 if case is None else 50261001 + 1000 * int(case)
    if collection_seed is None:
        collection_seed = seed + 100000
    if not 0 < seed < 2**31 or collection_seed <= 0:
        raise ValueError("Use positive seeds, with a signed 32-bit transport seed")
    return seed, collection_seed


def convert(
    folder,
    out,
    collection_seed,
    *,
    use_chip_gains=False,
    save_implants=False,
    field=None,
):
    """Convert transport CSV files to separated readout and scoring archives."""
    folder, out = Path(folder), Path(out)
    ids, weights, starts = triggers(folder)
    charge = collect(folder, ids, starts, collection_seed, field)
    adc = noiseless_adc(charge, relative_gain=chip_gains() if use_chip_gains else None)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "signal.npz").open("xb") as f:
        np.savez_compressed(f, event_id=ids, sampling_weight=weights, signal_adc=adc)
    if save_implants:
        with (out / "implants.npy").open("xb") as f:
            np.save(f, charge, allow_pickle=False)
    # Scoring labels never determine readout, triggering or event selection.
    labels = truth_labels(folder, ids)
    with (out / "truth.npz").open("xb") as f:
        np.savez_compressed(f, **labels)
    return len(ids)


def run(
    executable,
    out,
    *,
    events=1000,
    case=None,
    spectrum=None,
    seed=None,
    collection_seed=None,
    focus_deg=10.0,
    use_chip_gains=False,
    save_implants=False,
):
    """Run Geant4, then collect charge. No readout noise, cuts or reconstruction."""
    exe = Path(executable).resolve(strict=True)
    out = Path(out).resolve()
    if not 0 < events < 2**31 or not 0 < focus_deg < 20:
        raise ValueError("Expected a positive event count and focus angle in (0,20)")
    generated, reference = geometry(case)
    seed, collection_seed = seeds(case, seed, collection_seed)
    transport = out / "transport"
    args = [
        str(exe),
        "--geometry",
        "planes.csv",
        "--out",
        "transport",
        "--events",
        str(events),
        "--seed",
        str(seed),
        "--absorber-mm",
        "450",
        "--angular-sampling",
        "mixture",
        "--focus-angle-deg",
        str(focus_deg),
        "--focus-probability",
        "0.9",
        "--theta-max-deg",
        "20",
    ]
    if spectrum is not None:
        values = validate(np.loadtxt(spectrum, delimiter=","))
        fingerprint = digest(values)
        source = next((k for k, v in REFERENCES.items() if v == fingerprint), "custom")
        args.extend(
            [
                "--source-mode",
                "cosmic",
                "--particle",
                "mixed",
                "--spectrum",
                "spectrum.csv",
            ]
        )
    else:
        source = "10 GeV/c negative muons"
        fingerprint = None
        args.extend(["--source-mode", "mono", "--particle", "mu-", "--momentum-gev", "10"])
    out.mkdir(exist_ok=False, parents=True)
    if spectrum is not None:
        np.savetxt(out / "spectrum.csv", values, fmt="%.17g", delimiter=",")
    write_geometry(out / "planes.csv", generated)
    np.savez(out / "reference.npz", **reference)
    subprocess.run(args, cwd=out, check=True)
    report = json.loads((transport / "transport_summary.json").read_text(encoding="utf8"))
    if report["events_completed"] != events:
        raise ValueError("Incomplete transport run")
    if report["active_silicon_planes"] != 12 or report["lower_Pb_mm"] != 450:
        raise ValueError("Expected twelve silicon planes and a 450 mm downstream absorber")
    poses = read_geometry(transport / "geometry_truth.csv")
    for key in ("centers_mm", "rotations", "measured_axis"):
        if not np.allclose(poses[key], generated[key], rtol=0, atol=1e-12):
            raise ValueError(f"Transport geometry differs from input for {key}")
    n = convert(
        transport,
        out,
        collection_seed,
        use_chip_gains=use_chip_gains,
        save_implants=save_implants,
    )
    if n != report["trigger_events"]:
        raise ValueError("Inconsistent trigger counts")
    metadata = {
        "setup": "empty",
        "primaries": events,
        "triggers": n,
        "case": case,
        "seed": seed,
        "collection_seed": collection_seed,
        "source": source,
        "spectrum_sha256": fingerprint,
        "focus_deg": focus_deg,
        "relative_gain": "plane_chip" if use_chip_gains else "unit",
        "geant4": report["geant4_version"],
        "physics_list": report["physics_list"],
    }
    (out / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf8")
    return metadata


def argument_parser():
    """CLI for the fixed six-station telescope."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--executable", required=True, type=Path, help="Path to alignment_truth")
    parser.add_argument("--out", required=True, type=Path, help="New output directory")
    parser.add_argument("--events", default=1000, type=int, help="Number of generated primaries")
    parser.add_argument(
        "--case", type=int, help="Random geometry 0 to 99. Omit for nominal geometry."
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument("--collection-seed", type=int)
    parser.add_argument("--focus-deg", type=float, default=10.0)
    parser.add_argument(
        "--spectrum",
        type=Path,
        help="Prepared four-column CSV. Omit for 10 GeV/c muons.",
    )
    parser.add_argument(
        "--use-chip-gains",
        action="store_true",
        help="Use the optional aggregate gain map.",
    )
    parser.add_argument("--save-implants", action="store_true")
    return parser


if __name__ == "__main__":
    print(json.dumps(run(**vars(argument_parser().parse_args())), indent=2))
