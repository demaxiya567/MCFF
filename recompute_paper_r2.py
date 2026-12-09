"""Recompute the headline few-shot R2 from the released Source Data.

Needs three files from the Source Data folder of the paper:

    library_true_curves.csv   catalyst_id, family, temperature_C, nox_conversion_pct
    predictions_t4.csv        catalyst_id, trial, method, temperature_C, predicted_conversion
    splits_100x10.csv         catalyst_id, trial, role

Usage:

    python recompute_paper_r2.py <dir-with-the-three-csv> [--method MCFF]
                                 [--grid publication|canonical]

Prints the per-trial pooled R2, then mean and sample SD, matching the reported
0.850 +/- 0.034 (0.8516 +/- 0.0313 unrounded). Trial-level R2 is pooled over all
held-out curves of the trial on the publication grid, so the number is not the
same as averaging curve-level R2 from evaluate_prediction.

--grid canonical scores the same trials on CANONICAL_T_GRID (21 points, 25 degC),
the dense domain the shape metrics use, for comparison.
"""

import argparse
import csv
import os
import sys

import numpy as np

from evaluator import Evaluator


def read_curves(path):
    curves = {}
    with open(path, encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            cid = row["catalyst_id"]
            curves.setdefault(cid, {})[float(row["temperature_C"])] = float(
                row["nox_conversion_pct"]
            )
    return {c: np.array([[t, v] for t, v in sorted(d.items())]) for c, d in curves.items()}


def read_predictions(path, method):
    preds = {}
    with open(path, encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            if row["method"] != method:
                continue
            cid = row["catalyst_id"]
            trial = int(row["trial"])
            preds.setdefault((cid, trial), {})[float(row["temperature_C"])] = float(
                row["predicted_conversion"]
            )
    return {
        k: np.array([[t, v] for t, v in sorted(d.items())]) for k, d in preds.items()
    }


def read_splits(path):
    splits = {}
    with open(path, encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            splits.setdefault(int(row["trial"]), {})[row["catalyst_id"]] = row["role"]
    return splits


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("src", help="directory holding the three CSV files")
    ap.add_argument("--method", default="MCFF")
    ap.add_argument(
        "--grid",
        default="publication",
        choices=("publication", "canonical"),
        help="resampling grid for scoring (default: publication)",
    )
    args = ap.parse_args(argv)

    truth = read_curves(os.path.join(args.src, "library_true_curves.csv"))
    preds = read_predictions(os.path.join(args.src, "predictions_t4.csv"), args.method)
    splits = read_splits(os.path.join(args.src, "splits_100x10.csv"))

    trials = []
    for trial in sorted(splits):
        pairs = []
        for cid, role in splits[trial].items():
            if role != "test":
                continue
            y_true = truth.get(cid)
            y_pred = preds.get((cid, trial))
            if y_true is None or y_pred is None:
                continue
            pairs.append((y_true, y_pred))
        trials.append(pairs)

    ev = Evaluator()
    if args.grid == "canonical":
        ev.PUBLICATION_T_GRID = Evaluator.CANONICAL_T_GRID
    out = ev.evaluate_trials(trials)
    per_trial = out["per_trial"]
    print("method: %s  grid: %s" % (args.method, args.grid))
    print("per-trial pooled R2: " + " ".join("%.4f" % v for v in per_trial))
    print("mean %.4f  sd %.4f  (n=%d trials)" % (out["mean"], out["sd"], per_trial.size))
    return 0


if __name__ == "__main__":
    sys.exit(main())
