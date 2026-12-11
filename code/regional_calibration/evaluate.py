"""Evaluate regional calibration on the fixed hybrid's original MRI test subjects."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "segmentation"))
from run_model import MODS, collect, load_case, patches, probabilities, Model, write_rows
from cpu_baseline import calibration
import numpy as np
from threadpoolctl import threadpool_limits

REGIONS = {"WT": (1, 2, 3), "TC": (1, 3), "ET": (3,)}
SEED = 20261211


def read_rows(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def predict_regions(model, image, indices):
    """Use the same patch size, softmax and batch size as primary inference."""
    result = {region: np.empty(len(indices), dtype=np.float32) for region in REGIONS}
    for start in range(0, len(indices), 2048):
        part = slice(start, start + 2048)
        logits, _ = model.forward(patches(image, indices[part]))
        prob = probabilities(logits)
        result["WT"][part] = 1.0 - prob[:, 0]
        result["TC"][part] = prob[:, 1] + prob[:, 3]
        result["ET"][part] = prob[:, 3]
    return result


def regional_summary(subject_scores, region, bootstrap_samples):
    rows = [row for row in subject_scores if row["region"] == region]
    out = {
        "region": region,
        "n_subjects": len(rows),
        "n_foreground_voxels": sum(row["n_foreground_voxels"] for row in rows),
        "n_positive_voxels": sum(row["n_positive_voxels"] for row in rows),
    }
    for metric in ("prevalence", "brier", "ece10"):
        values = np.array([r[metric] for r in rows])
        lo, hi = np.percentile(values[bootstrap_samples].mean(axis=1), [2.5, 97.5])
        out[f"mean_subject_{metric}"] = float(values.mean())
        out[f"{metric}_lower95"] = float(lo)
        out[f"{metric}_upper95"] = float(hi)
    return out


def evaluate(data, model_dir, output):
    protocol = json.loads((model_dir / "protocol.json").read_text())
    if protocol["name"] != "hybrid" or protocol["model_seed"] != SEED:
        raise ValueError("Use the primary unbottlenecked hybrid, seed 20261211.")
    split = read_rows(model_dir / "split.csv")
    test = [r for r in split if r["split"] == "test"]
    train = {r["subject"] for r in split if r["split"] == "train"}
    test_ids = {r["subject"] for r in test}
    if len(test_ids) != 8 or len(test) != 8 or len(train) != 16 or train & test_ids:
        raise ValueError("The expected 16/8 subject split could not be verified.")
    archived = {r["subject"]: r for r in read_rows(model_dir / "heldout_calibration.csv")}
    if set(archived) != test_ids:
        raise ValueError("Subject IDs in the archived calibration table differ.")
    visits = collect(data, MODS)
    model = Model("hybrid", len(MODS), protocol["width"], SEED)
    weights_path = model_dir / "weights.npz"
    with np.load(weights_path, allow_pickle=False) as weights:
        if set(weights.files) != set(model.p):
            raise ValueError("Unexpected tensors in hybrid weights.")
        for key, value in model.p.items():
            value[:] = weights[key]

    scores, bins = [], []
    max_error = {"brier": 0.0, "ece10": 0.0}
    for row in test:
        subject = row["subject"]
        visit, paths = visits[subject]
        if visit != row["visit"]:
            raise ValueError(f"Expected {row['visit']}, got {visit}.")
        image, brain, mask = load_case(paths)
        support = np.flatnonzero(brain)
        labels = mask.ravel()[support]
        for region, prob in predict_regions(model, image, support).items():
            positive = np.isin(labels, REGIONS[region])
            if not np.all(np.isfinite(prob)) or np.any(prob < 0) or np.any(prob > 1):
                raise ValueError(f"Invalid probabilities for {subject}/{region}.")
            metrics, reliability = calibration(positive, prob)
            score = {"subject": subject, "region": region,
                     "n_foreground_voxels": len(labels),
                     "n_positive_voxels": int(positive.sum()), "prevalence": float(positive.mean()),
                     "brier": metrics["wt_brier"], "ece10": metrics["wt_ece_10"]}
            scores.append(score)
            for band in reliability:
                bins.append({"subject": subject, "region": region, **band})
            if region == "WT":
                saved = archived[subject]
                if any(score[key] != int(saved[key]) for key in ("n_foreground_voxels", "n_positive_voxels")):
                    raise ValueError(f"Archived WT counts disagree for {subject}.")
                for key, old_key in (("brier", "wt_brier"), ("ece10", "wt_ece_10")):
                    err = abs(score[key] - float(saved[old_key]))
                    max_error[key] = max(max_error[key], err)
                    if err > 1e-5:
                        raise ValueError(f"Archived WT {key} differs by {err} for {subject}.")

    bootstrap = np.random.default_rng(SEED).integers(0, len(test), size=(10000, len(test)))
    summary = [regional_summary(scores, region, bootstrap) for region in REGIONS]
    output.mkdir(exist_ok=False, parents=True)
    write_rows(output / "subject_scores.csv", scores)
    write_rows(output / "reliability_bins.csv", bins)
    write_rows(output / "region_summary.csv", summary)
    details = {
        "model": "fixed unbottlenecked local hybrid",
        "model_seed": SEED,
        "model_weights_sha256": hashlib.sha256(weights_path.read_bytes()).hexdigest(),
        "subjects": len(test),
        "labels_by_region": REGIONS,
        "probabilities": {"WT": "1 - p0", "TC": "p1 + p3", "ET": "p3"},
        "population": "Union of nonzero MRI supports on origin-aligned stride-two grid.",
        "aggregation": "Equal weight for each test subject. Within each subject, equal weight per supported voxel.",
        "brier": "Mean squared error of regional probability against binary regional mask.",
        "ece10": "Ten equal-width probability bins, closed on left; final bin includes 1. Sum of bin frequency times absolute difference of mean probability and observed region frequency. Empty bins contribute zero.",
        "interval": "Exploratory unadjusted 95% percentile intervals, resampling eight subjects with replacement 10000 times. One shared index array across metrics and regions.",
        "bootstrap_seed": SEED,
        "archived_WT_max_absolute_difference": max_error,
        "analysis": "Descriptive post-review analysis of existing test set; no recalibration or refitting."
    }
    (output / "protocol.json").write_text(json.dumps(details, indent=2) + "\n")
    for row in summary:
        print(row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="Root containing 24 selected visit directories")
    parser.add_argument("--model-dir", type=Path, default=ROOT / "segmentation/results/hybrid")
    parser.add_argument("--out", required=True, type=Path, help="New directory for outputs")
    args = parser.parse_args()
    with threadpool_limits(1):
        evaluate(args.data, args.model_dir, args.out)
