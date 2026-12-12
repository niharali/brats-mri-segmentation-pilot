"""Evaluate fixed MRI segmentation weights under a controlled change in spatial smoothing."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from explanation_audit.evaluate import hash_file, read_model, read_rows
from run_model import MODS, collect, load_case, patches, probabilities, region_scores, write_rows

SIGMAS = (0., 1., 2.)
REGIONS = ("WT", "TC", "ET")
COUNTS = ("reference_voxels", "predicted_voxels", "intersection_voxels")
SEED = 20261212


def perturb(image, support, sigma):
    if sigma == 0:
        return image
    # Normalize by available support so zeros outside the brain do not darken its boundary.
    mask = support.astype(np.float32)
    denominator = gaussian_filter(mask, sigma, mode="constant", cval=0)
    result = np.zeros_like(image)
    for channel in range(image.shape[-1]):
        numerator = gaussian_filter(image[..., channel] * mask, sigma, mode="constant", cval=0)
        result[..., channel][support] = numerator[support] / denominator[support]
    return result


def predict(model, image, support):
    indices = np.flatnonzero(support)
    labels = np.zeros(image.shape[:3], dtype=np.uint8)
    for start in range(0, len(indices), 2048):
        ix = indices[start:start + 2048]
        labels.ravel()[ix] = probabilities(model.forward(patches(image, ix))[0]).argmax(axis=1)
    return labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output folder.")
    directory = ROOT / "segmentation/results/hybrid"
    model = read_model(directory)
    known = {r["file_name"]: r["sha256"] for r in read_rows(ROOT / "reproduce/verified_files.csv")}
    reference = {(r["subject"], r["region"]): r for r in read_rows(directory / "heldout_regions.csv")}
    split = [r for r in read_rows(directory / "split.csv") if r["split"] == "test"]
    visits = collect(args.data, MODS)
    rows = []
    for row in split:
        subject = row["subject"]
        visit, paths = visits[subject]
        if row["visit"] != visit or any(hash_file(p) != known[p.name] for p in paths.values()):
            raise ValueError(f"Input identity differs for {subject}.")
        image, support, mask = load_case(paths)
        for sigma in SIGMAS:
            pred = predict(model, perturb(image, support, sigma), support)
            scores, _ = region_scores(mask, pred)
            for region, fields in scores.items():
                ref = reference[subject, region]
                if sigma == 0 and (any(fields[k] != int(ref[k]) for k in COUNTS) or
                                   abs(fields["dice"] - float(ref["dice"])) > 1e-12):
                    raise ValueError(f"Identity replay differs for {subject} / {region}.")
                rows.append(dict(subject=subject, region=region, sigma_grid_voxels=sigma, sigma_mm=2*sigma,
                                 **fields, dice_change_from_identity=fields["dice"] - float(ref["dice"])))
    draws = np.random.default_rng(SEED).integers(0, len(split), size=(10000, len(split)))
    summary = []
    for sigma in SIGMAS:
        for region in REGIONS:
            subset = [r for r in rows if r["sigma_grid_voxels"] == sigma and r["region"] == region]
            dice = np.array([r["dice"] for r in subset])
            delta = np.array([r["dice_change_from_identity"] for r in subset])
            lower, upper = np.percentile(delta[draws].mean(axis=1), [2.5, 97.5])
            summary.append(dict(region=region, subjects=len(subset), sigma_grid_voxels=sigma, sigma_mm=2*sigma,
                                mean_dice=dice.mean(), mean_paired_change=delta.mean(), change_ci95_low=lower,
                                change_ci95_high=upper, subjects_with_lower_dice=int((delta < 0).sum())))
    args.out.mkdir(parents=True)
    write_rows(args.out / "by_subject.csv", rows)
    write_rows(args.out / "summary.csv", summary)
    spec = dict(subjects=len(split), input_hashes_checked=5 * len(split), archived_identity_counts_reproduced=len(reference),
                model="fixed unbottlenecked CNN-attention hybrid", optimization_seed=20261211,
                model_sha256=hash_file(directory / "weights.npz"), sigma_in_2mm_voxels=SIGMAS,
                sigma_in_mm=[2*v for v in SIGMAS], brain_support="unchanged union of nonzero input contrast supports",
                operation="Within-support isotropic Gaussian blur of each standardized contrast, constant zero padding, "
                          "support-normalized convolution, truncate=4 sigma (SciPy default), unchanged working grid and reference masks",
                inference="Frozen weights and preprocessing. No training, tuning or adaptation; labels used for scoring only.",
                intervals="Unadjusted percentile intervals paired across eight subjects, 10000 draws", seed=SEED,
                scope="Simulated spatial blur of the original eight internal test MRIs; no external patients or sites.")
    (args.out / "protocol.json").write_text(json.dumps(spec, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
