"""Summarize voxel retention and observed whole-tumor error from archived reliability bins."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


SOURCE = Path(__file__).resolve().parent / "results"
THRESHOLDS = (5, 8, 9)
SEED = 20261212


def read_counts(source):
    """Recover integer counts and check each subject against original foreground totals."""
    bins = pd.read_csv(source / "reliability_bins.csv", dtype={"subject": str})
    scores = pd.read_csv(source / "subject_scores.csv", dtype={"subject": str})
    bins = bins.loc[bins.region == "WT"].copy()
    truth = scores[scores.region == "WT"].set_index("subject").sort_index()
    if len(truth) != 8 or not truth.index.is_unique or set(bins.subject) != set(truth.index):
        raise ValueError("Expected the eight original subjects with matching WT summaries")
    if bins.duplicated(["subject", "bin"]).any() or (bins.n_voxels < 0).any():
        raise ValueError("Duplicated bins or negative counts")
    counts = bins.event_fraction.fillna(0) * bins.n_voxels
    if bins.loc[bins.n_voxels > 0, "event_fraction"].isna().any() or not np.allclose(
        counts, np.rint(counts), rtol=0, atol=1e-8
    ):
        raise ValueError("Cannot recover integer event counts")
    bins["positive"] = np.rint(counts).astype(int)
    if ((bins.positive < 0) | (bins.positive > bins.n_voxels)).any():
        raise ValueError("Invalid event count in a reliability bin")
    totals = bins.groupby("subject")[["n_voxels", "positive"]].sum()
    if not np.array_equal(totals.to_numpy(), truth[["n_foreground_voxels", "n_positive_voxels"]].to_numpy()):
        raise ValueError("Reconstructed counts disagree with the calibration archive")
    return bins


def calculate(source, out):
    bins = read_counts(source)
    by_subject = []
    for subject, group in bins.groupby("subject"):
        group = group.sort_values("bin")
        if not np.array_equal(group.bin, np.arange(10)) or not (
            np.allclose(group.lower, group.bin / 10) and np.allclose(group.upper, (group.bin + 1) / 10)
        ):
            raise ValueError(f"Invalid bin boundaries for {subject}")
        total = int(group.n_voxels.sum())
        total_positive = int(group.positive.sum())
        for threshold in THRESHOLDS:
            negative = group[group.bin < 10 - threshold]
            positive = group[group.bin >= threshold]
            retained = int(negative.n_voxels.sum() + positive.n_voxels.sum())
            retained_positive = int(negative.positive.sum() + positive.positive.sum())
            errors = int(negative.positive.sum() + (positive.n_voxels - positive.positive).sum())
            if min(total, retained, total_positive) <= 0:
                raise ValueError(f"Undefined subject-specific rates for {subject}")
            by_subject.append(dict(subject=subject, threshold=threshold / 10,
                                   foreground=total, retained=retained, errors=errors,
                                   reference_positive=total_positive, retained_reference_positive=retained_positive,
                                   coverage=retained / total, error_among_retained=errors / retained,
                                   positive_coverage=retained_positive / total_positive))
    subjects = pd.DataFrame(by_subject)
    draws = np.random.default_rng(SEED).integers(8, size=(10000, 8))
    summary = []
    for threshold, group in subjects.groupby("threshold"):
        row = {"threshold": threshold, "subjects": len(group), "bootstrap_seed": SEED}
        for metric in ["coverage", "error_among_retained", "positive_coverage"]:
            values = group.sort_values("subject")[metric].to_numpy()
            row[metric] = float(values.mean())
            row[metric + "_lo95"], row[metric + "_hi95"] = np.percentile(values[draws].mean(axis=1), [2.5, 97.5])
        summary.append(row)
    out.mkdir(parents=True, exist_ok=False)
    subjects.to_csv(out / "subject_counts.csv", index=False)
    pd.DataFrame(summary).to_csv(out / "summary.csv", index=False)
    protocol = dict(model="Fixed primary unbottlenecked hybrid, seed 20261211",
                    population="Working-grid MRI foreground on the original eight test subjects.",
                    prediction="Binary whole-tumor event, based on 1 minus background probability.",
                    retention="On the ten archived probability bins [j/10,(j+1)/10), with 1 included in the last, retain negative bins j < 10 - 10*t and positive bins j >= 10*t. Middle bins are set aside.",
                    thresholds=[x / 10 for x in THRESHOLDS],
                    error="Fraction of retained voxels at which the binary prediction disagrees with the reference mask.",
                    positive_coverage="Fraction of all reference-positive voxels that remain eligible after deferral, irrespective of prediction.",
                    interval="Mean of eight subject rates; unadjusted 95% percentile interval from 10000 subject bootstrap draws, shared across metrics and thresholds.",
                    bootstrap_seed=SEED,
                    scope="Descriptive, post-review thresholds. No fitting, threshold optimization or patient-level triage assessment.")
    (out / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE, help="Original calibration CSV directory")
    parser.add_argument("--out", type=Path, required=True, help="Fresh directory for tables and protocol")
    arguments = parser.parse_args()
    calculate(arguments.source, arguments.out)
