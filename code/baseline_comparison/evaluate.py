"""Exploratory subject-paired comparison of the matched-patch forest and local hybrid."""
import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REGIONS = ("WT", "TC", "ET")
KEYS = ["subject", "visit", "region"]
SEEDS = (20261211, 1, 2, 3, 4)


def read_overlap(path):
    data = pd.read_csv(path, dtype={"subject": str}).set_index(KEYS).sort_index()
    if not data.index.is_unique:
        raise ValueError(f"Duplicated subject/visit/region in {path}")
    denominator = data.reference_voxels + data.predicted_voxels
    dice = 2 * data.intersection_voxels / denominator
    if not np.isfinite(dice).all() or not np.allclose(dice, data.dice, rtol=1e-12, atol=1e-12):
        raise ValueError(f"Inconsistent Dice or empty region in {path}")
    return data.assign(dice=dice)


def evaluate(root, out, bootstrap_seed):
    forest = read_overlap(root / "matched_forest/results/heldout_regions.csv")
    hybrid = []
    for seed in SEEDS:
        directory = "results" if seed == SEEDS[0] else f"sensitivity/seed_{seed}"
        record = read_overlap(root / "segmentation" / directory / "hybrid/heldout_regions.csv")
        if not record.reference_voxels.equals(forest.reference_voxels):
            raise ValueError(f"Reference counts or subject identities differ for seed {seed}")
        hybrid.append(record.dice)
    long = forest[["dice"]].rename(columns={"dice": "forest_dice"}).copy()
    long["five_seed_mean_hybrid_dice"] = pd.concat(hybrid, axis=1).mean(axis=1)
    long["delta"] = long.forest_dice - long.five_seed_mean_hybrid_dice
    differences = long.delta.unstack("region").loc[:, list(REGIONS)].to_numpy()
    if differences.shape != (8, 3) or not np.isfinite(differences).all():
        raise ValueError("Expected complete regional results on the original eight held-out subjects")
    n = differences.shape[0]
    rng = np.random.default_rng(bootstrap_seed)
    draws = rng.integers(n, size=(10000, n))
    low, high = np.quantile(differences[draws].mean(axis=1), [.025, .975], axis=0)
    means = differences.mean(axis=0)
    signs = np.array(list(itertools.product((-1, 1), repeat=n)))[:, :, None]
    null_means = (signs * differences).mean(axis=1)
    p = np.mean(np.abs(null_means) >= np.abs(means) - 1e-14, axis=0)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1., np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    summary = pd.DataFrame(dict(region=REGIONS, subjects=n, hybrid_seeds=len(SEEDS),
                                mean_forest_minus_hybrid_dice=means, ci95_low=low,
                                ci95_high=high, signflip_p=p, holm_p=adjusted,
                                subjects_favoring_forest=(differences > 0).sum(axis=0),
                                bootstrap_seed=bootstrap_seed))
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / "summary.csv", index=False)
    long.to_csv(out / "paired_subjects.csv")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="Existing study code and result tree")
    parser.add_argument("--out", type=Path, required=True, help="Directory for two comparison tables")
    parser.add_argument("--bootstrap-seed", type=int, default=20261212)
    args = parser.parse_args()
    print(evaluate(args.root, args.out, args.bootstrap_seed).to_string(index=False))
