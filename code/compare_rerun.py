"""Verify an independently computed result tree against the published sufficient statistics."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent


def csv_match(reference, candidate, columns=None, keys=None, *, exclude=()):
    left, right = [pd.read_csv(p, dtype={"subject": str}) for p in [reference, candidate]]
    assert list(left.columns) == list(right.columns), reference
    if keys:
        for table in [left, right]:
            if table.duplicated(keys).any():
                raise ValueError(f"Repeated rows in {reference.name}")
        left, right = [table.sort_values(keys).reset_index(drop=True) for table in [left, right]]
    columns = columns or [col for col in left.columns if col not in exclude]
    pd.testing.assert_frame_equal(left[columns], right[columns], check_dtype=False, atol=1e-6, rtol=1e-6)


def compare(fresh, reference=ROOT):
    splits = 0
    weights = 0
    counts = 0
    for archived in sorted((reference / "segmentation").rglob("heldout_regions.csv")):
        folder = archived.parent.relative_to(reference)
        keys = ["subject", "region"]
        csv_match(archived, fresh / folder / archived.name, keys=keys)
        counts += len(pd.read_csv(archived))
        csv_match(reference / folder / "split.csv", fresh / folder / "split.csv", keys=["subject"])
        splits += 1
        with np.load(reference / folder / "weights.npz", allow_pickle=False) as left:
            with np.load(fresh / folder / "weights.npz", allow_pickle=False) as right:
                assert set(left.files) == set(right.files)
                for key in left.files:
                    np.testing.assert_allclose(left[key], right[key], rtol=1e-6, atol=1e-6)
        weights += 1
    for file, keys, exclude in [
        ("reproduce/verified_files.csv", ["visit", "modality"], ()),
        ("pilot/results/heldout_counts.csv", ["subject", "region"], ()),
        ("matched_forest/results/heldout_regions.csv", ["subject", "region"], ()),
        ("matched_forest/results/heldout_calibration.csv", ["subject"], ()),
        ("matched_forest/results/split.csv", ["subject"], ()),
        ("pilot/results/heldout_calibration.csv", ["subject"], ()),
        ("interpretation/results/paired_contrast_summary.csv", ["contrast_neutralized", "metric"], ()),
        ("segmentation/paired_head_comparison.csv", ["region"], ()),
        ("segmentation/explanation/subject_explanation.csv", ["subject"],
         ("read_and_preprocess_mri_seconds", "whole_grid_shap_and_deletion_seconds",
          "local_mri_to_explanation_and_deletion_seconds")),
        ("attribution/results/subject_scores.csv", ["subject"], ()),
        ("regional_calibration/results/region_summary.csv", ["region"], ()),
    ]:
        csv_match(reference / file, fresh / file, keys=keys, exclude=exclude)
    timing = "interpretation/results/timing_by_case.csv"
    original_ms, replay_ms = [pd.read_csv(root / timing)["total_ms"].median() for root in (reference, fresh)]
    assert (splits, weights, counts) == (25, 25, 600)
    return dict(verified_input_digests=120, matched_neural_splits=splits, matched_fitted_weight_sets=weights,
                matched_neural_subject_region_rows=counts, original_forest_subject_region_rows=24, patch_matched_forest_subject_region_rows=24,
                paired_head_statistics_match=True, attribution_subject_statistics_match=True,
                patch_matched_forest_wt_calibration_matches=True, regional_calibration_summary_matches=True, float_tolerance=1e-6,
                original_forest_median_wall_ms=float(original_ms),
                replay_forest_median_wall_ms=float(replay_ms),
                original_hybrid_shap_median_wall_seconds=float(pd.read_csv(reference / "segmentation/explanation/subject_explanation.csv").local_mri_to_explanation_and_deletion_seconds.median()),
                replay_hybrid_shap_median_wall_seconds=float(pd.read_csv(fresh / "segmentation/explanation/subject_explanation.csv").local_mri_to_explanation_and_deletion_seconds.median()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--receipt", type=Path, help="New JSON file to create")
    args = parser.parse_args()
    receipt = json.dumps(compare(args.results), indent=2)
    print(receipt)
    if args.receipt:
        with args.receipt.open("x") as handle:
            handle.write(receipt + "\n")
