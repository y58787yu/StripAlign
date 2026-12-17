"""Convert triggered Geant4 energy deposits to implant charge without reading truth."""

import csv
import gzip
from pathlib import Path

import numpy as np

from .field import solve

PAIR_ENERGY_EV = 3.6
FANO_FACTOR = 0.115
INTEGRATION_NS = 6500.0
MAX_SEGMENT_MM = 0.002


def _rows(folder, name):
    path = Path(folder) / name
    if path.exists():
        with path.open("rt", newline="", encoding="utf-8-sig") as stream:
            yield from csv.DictReader(stream)
    else:
        with gzip.open(str(path) + ".gz", "rt", newline="", encoding="utf-8-sig") as stream:
            yield from csv.DictReader(stream)


def triggers(folder):
    """Return IDs, sampling weights and readout gate starts in transport order."""
    records = [
        (
            int(r["event_id"]),
            float(r["sampling_weight"]),
            float(r["trigger_window_start_ns"]),
        )
        for r in _rows(folder, "events.csv")
        if int(r["trigger_coincidence"]) == 1
    ]
    if not records:
        raise ValueError("No trigger coincidences. Increase the number of primaries.")
    ids, weights, starts = map(np.asarray, zip(*records, strict=True))
    if (
        np.any(np.diff(ids) <= 0)
        or not np.isfinite([weights, starts]).all()
        or (weights <= 0).any()
        or (starts < 0).any()
    ):
        raise ValueError("Invalid trigger records")
    return ids, weights, starts


def step_points(row, start_ns, rng):
    """Uniformly split a clipped step into segments, sampling Fano fluctuations once per step."""
    energy = float(row["edep_mev"])
    t0, t1 = float(row["pre_time_ns"]), float(row["post_time_ns"])
    if t1 < t0 or energy < 0 or not np.isfinite([energy, t0, t1]).all():
        raise ValueError("Invalid Geant4 energy or time interval")
    end_ns = start_ns + INTEGRATION_NS
    if t0 >= end_ns or t1 < start_ns or (t1 == start_ns and t1 > t0) or energy == 0:
        return None
    pre = np.array([float(row[f"pre_local_{axis}_mm"]) for axis in "xyz"])
    post = np.array([float(row[f"post_local_{axis}_mm"]) for axis in "xyz"])
    if t0 < start_ns or t1 > end_ns:
        a = (max(start_ns, t0) - t0) / (t1 - t0)
        b = (min(end_ns, t1) - t0) / (t1 - t0)
        pre, post = pre + a * (post - pre), pre + b * (post - pre)
        energy *= b - a
    n = max(1, int(np.ceil(np.linalg.norm(post - pre) / MAX_SEGMENT_MM)))
    xyz = pre + ((np.arange(n) + 0.5) / n)[:, None] * (post - pre)
    expected = energy * 1e6 / PAIR_ENERGY_EV
    carriers = max(0.0, rng.normal(expected, np.sqrt(FANO_FACTOR * expected)))
    return np.column_stack((xyz[:, 0], xyz[:, 2], np.full(n, carriers / n)))


def collect(folder, event_id, gate_start_ns, seed, field=None):
    """Return an array of shape (events,12,767) in collected electron-equivalent units."""
    if field is None:
        field = solve()
    ids = np.asarray(event_id)
    starts = np.asarray(gate_start_ns, dtype=float)
    if (
        ids.ndim != 1
        or ids.shape != starts.shape
        or (np.diff(ids) <= 0).any()
        or not np.isfinite(starts).all()
    ):
        raise ValueError("Require one ordered ID and gate time per trigger")
    charges = np.zeros((len(ids), 12, 767))
    lookup = {int(event): j for j, event in enumerate(ids)}
    rng = np.random.default_rng(seed)
    current = -1
    points = [[] for _ in range(12)]

    def flush(index):
        for plane, stack in enumerate(points):
            if stack:
                us, zs, pairs = np.concatenate(stack).T
                budget = field.collect_points(charges[index, plane], us, zs, pairs)
                if abs(budget[0] - budget[1:].sum()) > 1e-6:
                    raise ArithmeticError("Charge collection budget failed")
                stack.clear()

    for row in _rows(folder, "steps.csv"):
        event = int(row["event_id"])
        if event not in lookup:
            continue
        index = lookup[event]
        if index < current:
            raise ValueError("Steps must be ordered by event")
        if index != current:
            if current >= 0:
                flush(current)
            current = index
        plane = int(row["plane"])
        if not 0 <= plane < 12:
            raise ValueError("Unexpected plane number")
        part = step_points(row, starts[index], rng)
        if part is not None:
            points[plane].append(part)
    if current >= 0:
        flush(current)
    return charges
