"""Simulated station poses and the common nominal alignment reference."""

import csv
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

X_Z_MM = np.array([0.0, 100.0, 200.0, 450.0, 600.0, 750.0])
AXIS = np.arange(12) % 2
QUARTER_TURN = Rotation.from_euler("z", np.pi / 2).as_matrix()


def nominal():
    """Nominal sensor poses, ordered X1, Y1, ..., X6, Y6."""
    centers = np.zeros((12, 3))
    centers[:, 2] = np.repeat(X_Z_MM, 2) + 5.0 * AXIS
    return {
        "centers_mm": centers,
        "rotations": np.tile(np.eye(3), (12, 1, 1)),
        "measured_axis": AXIS.copy(),
    }


def geometry(case=None):
    """Return the transport poses and a nominal reference independent of the case."""
    if case is None:
        return nominal(), nominal()
    if not isinstance(case, (int, np.integer)) or not 0 <= case < 100:
        raise ValueError("Case index must be an integer from 0 to 99")
    seed = 202721040001 + 100 * int(case)
    rng = np.random.default_rng(seed)
    for _ in range(100):
        scale = rng.uniform(0.94, 1.0)
        shear = rng.uniform(-0.012, 0.012, 2)
        station = X_Z_MM * scale + rng.uniform(-3, 3, 6)
        gaps = rng.uniform(3, 10, 6)
        centers = rng.normal(0, 0.25, (12, 3))
        centers[::2, 2] = station + rng.normal(0, 0.3, 6)
        centers[1::2, 2] = station + gaps + rng.normal(0, 0.3, 6)
        centers[:, :2] += (centers[:, 2] - centers[:, 2].mean())[:, None] * shear

        angles = rng.uniform(-1, 1, (6, 3)) * np.array([0.014, 0.011, 0.006])
        angles = np.repeat(angles, 2, axis=0) + rng.normal(0, 0.001, (12, 3))
        rotations = Rotation.from_euler("xyz", angles).as_matrix()
        # Conservative bounds on the heights of the tilted plate surfaces.
        half_z = 47.5 * np.abs(rotations[:, 2, :2]).sum(1) + 0.16 * np.abs(rotations[:, 2, 2])
        normal = rotations[:, :, 2]
        heights = np.sum(normal * centers, axis=1) / normal[:, 2]
        slopes = -normal[:, :2] / normal[:, 2, None]
        clearance = np.diff(heights) - 80.0 * np.abs(np.diff(slopes, axis=0)).sum(1) - 0.33
        if (
            (centers[:, 2] - half_z).min() > -17.5
            and (centers[:, 2] + half_z).max() < 770.0
            and clearance.min() > 0
        ):
            break
    else:
        raise RuntimeError("No non-overlapping geometry found")

    truth = {
        "centers_mm": centers,
        "rotations": rotations,
        "measured_axis": AXIS.copy(),
    }
    return truth, nominal()


def write_geometry(path, pose):
    """Rotate the sensor basis so physical u is always local x in Geant4."""
    rot = pose["rotations"].copy()
    rot[1::2] = rot[1::2] @ QUARTER_TURN
    angles = Rotation.from_matrix(rot).as_euler("xyz")
    with Path(path).open("x", newline="", encoding="utf8") as output:
        writer = csv.writer(output)
        writer.writerow(["plane", "x_mm", "y_mm", "z_mm", "angle_rad", "rx_rad", "ry_rad"])
        for i, (rx, ry, rz) in enumerate(angles):
            writer.writerow([i, *pose["centers_mm"][i], rz, rx, ry])


def read_geometry(path):
    """Read the generated rotation matrices in the StripAlign basis."""
    with Path(path).open(newline="", encoding="utf8") as f:
        records = sorted(csv.DictReader(f), key=lambda row: int(row["plane"]))
    if [int(row["plane"]) for row in records] != list(range(12)):
        raise ValueError("Expected 12 ordered sensor records")
    r = np.array(
        [[[float(row[f"r{i}{j}"]) for j in range(3)] for i in range(3)] for row in records]
    )
    r[1::2] = r[1::2] @ QUARTER_TURN.T
    return {
        "centers_mm": np.array([[float(row[axis + "_mm"]) for axis in "xyz"] for row in records]),
        "rotations": r,
        "measured_axis": AXIS.copy(),
    }
