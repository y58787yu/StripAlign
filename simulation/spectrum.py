"""Prepare muon spectra from user-supplied momentum intervals and signed fluxes."""

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np

# BESS Table 1 digest of the four prepared columns in a platform-independent text format.
REFERENCES = {
    "bess": "31441a7dd7ef956a21de4bbd0e7d38aa99701e915d460a19d27a44d4025624af",
}


def digest(values):
    canonical = "".join(",".join(format(x, ".12g") for x in row) + "\n" for row in values)
    return hashlib.sha256(canonical.encode("ascii")).hexdigest()


def validate(rows):
    values = np.atleast_2d(np.asarray(rows, dtype=float))
    if values.shape[1] != 4 or not values.size or not np.isfinite(values).all():
        raise ValueError("Expected four finite columns")
    lo, hi, flux, prob = values.T
    if (lo <= 0).any() or (hi <= lo).any() or (lo[1:] < hi[:-1]).any():
        raise ValueError("Momentum bins must be positive, ordered and disjoint")
    if (flux < 0).any() or not np.any(flux > 0) or (prob < 0).any() or (prob > 1).any():
        raise ValueError("Invalid flux or positive-muon probability")
    return values


def prepare(source, reference=None):
    """Build the transport input. Fluxes are differential in momentum and share the same units."""
    with Path(source).open(encoding="utf-8-sig", newline="") as f:
        csv_rows = csv.DictReader(line for line in f if not line.lstrip().startswith("#"))
        columns = ["lo_GeV_c", "hi_GeV_c", "positive_flux", "negative_flux"]
        if csv_rows.fieldnames != columns:
            raise ValueError(f"CSV header must be {','.join(columns)}")
        rows = []
        for row in csv_rows:
            lo, hi, plus, minus = (float(row[k]) for k in columns)
            if plus < 0 or minus < 0 or plus + minus <= 0:
                raise ValueError("Each interval needs nonnegative fluxes and a positive sum")
            rows.append([lo, hi, plus + minus, plus / (plus + minus)])
    values = validate(rows)
    if reference is not None and reference not in REFERENCES:
        raise ValueError("Unknown reference spectrum")
    if reference and digest(values) != REFERENCES[reference]:
        raise ValueError(
            f"Values differ from {reference}. Check momentum edges, units and charge signs."
        )
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--verify", choices=REFERENCES)
    args = parser.parse_args()
    values = prepare(args.input, args.verify)
    with args.output.open("x", newline="", encoding="ascii") as f:
        np.savetxt(
            f,
            values,
            fmt="%.17g",
            delimiter=",",
            header="lo_GeV_c,hi_GeV_c,differential_flux,positive_fraction",
        )
    print(f"{len(values)} intervals, SHA-256 {digest(values)}")


if __name__ == "__main__":
    main()
