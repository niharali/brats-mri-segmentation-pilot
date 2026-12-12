"""Insertion and mask localization for the frozen primary hybrid on its original test cases."""
import argparse
import csv
import hashlib
import json
import math
import sys
from itertools import product
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "attribution"))
from run_attribution import (
    Model, MODS, N_SAMPLES, SEED, collect, load_case, patches,
    ranks_from_local_derivatives, wt, write_rows,
)

N_TOKENS = 9
CODES = np.arange(2**N_TOKENS)
BITS = 1 << np.arange(N_TOKENS)
MASKS = (CODES[:, None] & BITS) != 0
SIZES = MASKS.sum(axis=1)
CURVE_AXIS = np.arange(N_TOKENS + 1) / N_TOKENS
BOOTSTRAP_SEED = 20261212


def read_rows(path):
    with path.open(newline="") as source:
        return list(csv.DictReader(source))


def read_model(directory):
    spec = json.loads((directory / "protocol.json").read_text())
    if spec["name"] != "hybrid" or spec["modalities"] != MODS:
        raise ValueError("Expected the unbottlenecked four-contrast hybrid.")
    model = Model("hybrid", len(MODS), spec["width"], spec["model_seed"])
    with np.load(directory / "weights.npz", allow_pickle=False) as weights:
        if set(weights.files) != set(model.p):
            raise ValueError("Checkpoint incompatible with the archived architecture.")
        for name in weights:
            model.p[name][...] = weights[name]
    return model


def coalition_scores(model, tiles):
    """WT probability for every subset of spatial tokens; omitted channels have value zero."""
    scores = np.empty((len(tiles), len(CODES)), dtype=float)
    # Batching avoids holding the network activations of 512 coalitions at once.
    for start in range(0, len(CODES), 16):
        masks = MASKS[start:start + 16]
        inputs = tiles[:, None, :, :] * masks[None, :, :, None]
        scores[:, start:start + len(masks)] = wt(
            model, inputs.reshape(-1, N_TOKENS, len(MODS))
        ).reshape(len(tiles), len(masks))
    return scores


def shapley(scores):
    contributions = np.empty((len(scores), N_TOKENS))
    for token in range(N_TOKENS):
        absent = CODES[~MASKS[:, token]]
        weights = np.array([1 / (N_TOKENS * math.comb(N_TOKENS - 1, k))
                            for k in SIZES[absent]])
        contributions[:, token] = (scores[:, absent | BITS[token]] - scores[:, absent]) @ weights
    if not np.allclose(contributions.sum(axis=1), scores[:, -1] - scores[:, 0], atol=1e-10):
        raise ValueError("Spatial Shapley efficiency check failed.")
    return contributions


def ranked_curves(scores, ranks):
    codes = np.column_stack((np.zeros(len(scores), dtype=int), np.bitwise_or.accumulate(BITS[ranks], axis=1)))
    rows = np.arange(len(scores))[:, None]
    return scores[rows, codes], scores[rows, CODES[-1] ^ codes]


def reference_curves(scores, center_first=False):
    """Exact uniform-order or center-first mean across all admissible permutations."""
    insert, delete = [], []
    for n in range(N_TOKENS + 1):
        ins, rem = SIZES == n, SIZES == N_TOKENS - n
        if center_first and n:
            ins &= MASKS[:, 4]
            rem &= ~MASKS[:, 4]
        insert.append(scores[:, ins].mean(axis=1))
        delete.append(scores[:, rem].mean(axis=1))
    return np.column_stack(insert), np.column_stack(delete)


def area(curves):
    return np.trapezoid(curves, x=CURVE_AXIS, axis=1).mean()


def localization(scores, lesion):
    """Positive saliency-mass ratio vs occupancy on mixed lesion/nonlesion neighborhoods."""
    mixed = (lesion.sum(axis=1) > 0) & (lesion.sum(axis=1) < N_TOKENS)
    positive = np.maximum(scores, 0)
    mass = positive.sum(axis=1)
    valid = mixed & (mass > 0)
    if not np.any(valid):
        raise ValueError("No mixed patches with a defined positive mass ratio.")
    inside = (positive[valid] * lesion[valid]).sum(1) / mass[valid]
    return int(valid.sum()), float(inside.mean()), float(lesion[valid].mean())


def hash_file(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def interval(differences, draws):
    d = np.asarray(differences)
    lower, upper = np.quantile(d[draws].mean(axis=1), [.025, .975])
    mean = d.mean()
    signs = np.asarray(list(product((-1, 1), repeat=len(d))))
    p = np.mean(np.abs((signs * d).mean(axis=1)) >= abs(mean) - 1e-12)
    leave_one_out = (d.sum() - d) / (len(d) - 1)
    return dict(mean=float(mean), ci95_percentile=[float(lower), float(upper)],
                p_exact_sign_flip=float(p), positive_subjects=int((d > 0).sum()),
                leave_one_subject_out_range=[float(leave_one_out.min()), float(leave_one_out.max())])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Output directory must be new.")
    directory = ROOT / "segmentation/results/hybrid"
    known = {row["file_name"]: row["sha256"] for row in read_rows(ROOT / "reproduce/verified_files.csv")}
    old = {row["subject"]: row for row in read_rows(ROOT / "attribution/results/subject_scores.csv")}
    split = [r for r in read_rows(directory / "split.csv") if r["split"] == "test"]
    if len(split) != 8 or set(old) != {r["subject"] for r in split}:
        raise ValueError("Unrecognized subject partition.")
    model = read_model(directory)
    random_model = Model("hybrid", len(MODS), 12, SEED)
    visits = collect(args.data, MODS)
    rows, curves = [], []
    for row in split:
        subject = row["subject"]
        visit, paths = visits[subject]
        if visit != row["visit"] or any(hash_file(p) != known[p.name] for p in paths.values()):
            raise ValueError(f"Input identity check failed for {subject}.")
        image, foreground, mask = load_case(paths)
        indices = np.flatnonzero(foreground)
        eligible = np.concatenate([
            ix[wt(model, patches(image, ix)) >= 0.5] for ix in np.array_split(indices, range(2048, len(indices), 2048))
        ])
        if len(eligible) != int(old[subject]["eligible_predicted_positive"]):
            raise ValueError(f"Eligible patch count differs for {subject}.")
        rng = np.random.default_rng(SEED + int(subject))
        chosen = np.sort(rng.choice(eligible, size=N_SAMPLES, replace=False))
        tiles = patches(image, chosen)
        lesion = patches(mask[..., None], chosen)[:, :, 0] > 0
        grad_rank, grad = ranks_from_local_derivatives(model, tiles)
        random_rank, random_grad = ranks_from_local_derivatives(random_model, tiles)
        coalitions = coalition_scores(model, tiles)
        phi = shapley(coalitions)
        scores_by_method = {
            "trained_gradient": ranked_curves(coalitions, grad_rank),
            "random_weight_gradient": ranked_curves(coalitions, random_rank),
            "exact_spatial_shapley": ranked_curves(coalitions, np.argsort(-phi, axis=1, kind="stable")),
            "uniform_random_order": reference_curves(coalitions),
            "center_first": reference_curves(coalitions, center_first=True),
        }
        item = {"subject": subject, "n_selected": len(chosen), "n_eligible": len(eligible),
                "n_mixed": int(((lesion.sum(1) > 0) & (lesion.sum(1) < N_TOKENS)).sum())}
        for name, (ins, dele) in scores_by_method.items():
            item[name + "_insertion_auc"] = area(ins)
            item[name + "_deletion_auc"] = area(dele)
            for k in range(N_TOKENS + 1):
                curves.append(dict(subject=subject, ranking=name, modified_tokens=k,
                                   insertion_probability=ins[:, k].mean(), deletion_probability=dele[:, k].mean()))
        if abs(item["trained_gradient_deletion_auc"] - float(old[subject]["trained_derivative_auc"])) > 1e-6:
            raise ValueError(f"Original trained-order deletion result differs for {subject}.")
        for name, values in (("trained_gradient", grad), ("exact_spatial_shapley", phi),
                             ("random_weight_gradient", random_grad)):
            nv, fraction, occupancy = localization(values, lesion)
            item.update({name + "_localization_n": nv, name + "_positive_mass_inside": fraction,
                         name + "_reference_occupancy": occupancy})
        rows.append(item)
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(0, len(rows), (10000, len(rows)))
    comparisons = {
        "gradient_insertion_minus_uniform_order": interval(
            [r["trained_gradient_insertion_auc"] - r["uniform_random_order_insertion_auc"] for r in rows], draws),
        "gradient_positive_mass_minus_occupancy": interval(
            [r["trained_gradient_positive_mass_inside"] - r["trained_gradient_reference_occupancy"] for r in rows], draws),
    }
    # Holm adjustment for the two exploratory gradient contrasts only.
    ordered = sorted(comparisons.values(), key=lambda x: x["p_exact_sign_flip"])
    running = 0.
    for rank, result in enumerate(ordered):
        running = max(running, min(1., (len(ordered) - rank) * result["p_exact_sign_flip"]))
        result["p_holm_two_contrasts"] = running
    means = {key: float(np.mean([r[key] for r in rows])) for key in rows[0]
             if key.endswith(("_auc", "_inside", "_occupancy"))}
    summary = dict(evaluation="Frozen primary hybrid, original eight internal test subjects, no refit",
                   participants=len(rows), checked_input_sha256_count=5 * len(rows),
                   checkpoint_sha256=hash_file(directory / "weights.npz"),
                   analysis_seed=SEED, selected_predicted_positive=sum(r["n_selected"] for r in rows),
                   mixed_neighborhoods=sum(r["n_mixed"] for r in rows),
                   gradient_defined_localization=sum(r["trained_gradient_localization_n"] for r in rows),
                   all_512_spatial_coalitions_per_patch=True, summary_unit="equally weighted subject",
                   controlling_hypothesis_family=list(comparisons), bootstrap_seed=BOOTSTRAP_SEED,
                   bootstrap_replicates=len(draws), contrasts=comparisons,
                   equal_subject_means=means)
    args.out.mkdir(parents=True)
    write_rows(args.out / "subject_scores.csv", rows)
    write_rows(args.out / "curves.csv", curves)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
