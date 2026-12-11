"""Fit a fixed Extra Trees comparator to the same local patches as the neural models."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import sklearn
from sklearn.ensemble import ExtraTreesClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "segmentation"))
from run_model import MODS, SEED, calibration, collect, load_case, partition, patches, region_scores, training_cases, write_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="Directory containing the selected NIfTI case folders")
    parser.add_argument("--cases", type=Path, default=ROOT / "reproduce/selected_cases.txt")
    parser.add_argument("--out", required=True, type=Path, help="A fresh output directory")
    args = parser.parse_args()
    requested = args.cases.read_text().splitlines()
    visits = {sid: entry for sid, entry in collect(args.data, MODS).items() if entry[0] in requested}
    if len(visits) != 24 or len(requested) != 24 or {v[0] for v in visits.values()} != set(requested):
        raise ValueError("The comparison requires all 24 visits listed for the pilot.")
    train, test = partition(visits)
    args.out.mkdir(exist_ok=False, parents=True)
    sample, labels = training_cases(visits, train)
    matrix = sample.reshape(len(labels), -1)
    forest = ExtraTreesClassifier(n_estimators=64, criterion="gini", min_samples_leaf=2, max_features="sqrt",
                                  bootstrap=False, n_jobs=1, random_state=SEED)
    forest.fit(matrix, labels)
    rows = []
    calibration_rows = []
    for subject in test:
        visit, paths = visits[subject]
        image, support, mask = load_case(paths)
        segmentation = np.zeros(mask.shape, dtype=np.uint8)
        indices = np.flatnonzero(support)
        tumor_probability = np.empty(len(indices), dtype=np.float32)
        for start in range(0, len(indices), 8192):
            chunk = indices[start:start + 8192]
            inputs = patches(image, chunk).reshape(len(chunk), -1)
            probabilities = forest.predict_proba(inputs)
            segmentation.ravel()[chunk] = forest.classes_[probabilities.argmax(axis=1)]
            tumor_probability[start:start + len(chunk)] = 1 - probabilities[:, 0]
        calibration_scores, _ = calibration(mask.ravel()[indices], tumor_probability)
        calibration_rows.append({"subject": subject, "visit": visit, **calibration_scores})
        scores, _ = region_scores(mask, segmentation)
        rows.extend({"subject": subject, "visit": visit, "region": region, **values} for region, values in scores.items())
    write_rows(args.out / "heldout_regions.csv", rows)
    write_rows(args.out / "heldout_calibration.csv", calibration_rows)
    write_rows(args.out / "split.csv", [
        {"subject": subject, "visit": visits[subject][0], "split": group}
        for group, subjects in [("train", train), ("test", test)] for subject in subjects
    ])
    summary = {
        "model": "Extra Trees on the neural patch sample",
        "train_subjects": len(train), "test_subjects": len(test), "training_examples": len(labels),
        "feature_count": matrix.shape[1], "class_counts": np.bincount(labels, minlength=4).tolist(),
        "training_patch_tensor_sha256": hashlib.sha256(np.ascontiguousarray(sample).tobytes()).hexdigest(),
        "training_targets_sha256": hashlib.sha256(np.ascontiguousarray(labels).tobytes()).hexdigest(),
        "scikit_learn": sklearn.__version__, "params": forest.get_params(),
        "method": "Common preprocessing, axial patches, sampling, split and regional scoring from segmentation/run_model.py. One forest fit without hyperparameter tuning.",
        "mean_subject_wt_brier": float(np.mean([row["wt_brier"] for row in calibration_rows])),
        "mean_subject_wt_ece10": float(np.mean([row["wt_ece_10"] for row in calibration_rows])),
        "regional_macro_dice": {
            region: float(np.mean([r["dice"] for r in rows if r["region"] == region and r["dice"] is not None]))
            for region in ("WT", "TC", "ET")
        },
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary["regional_macro_dice"]))


if __name__ == "__main__":
    main()
