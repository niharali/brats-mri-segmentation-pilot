"""Compare two frozen matched heads on common real MRI patches and grouped perturbations."""
import argparse
import csv
import hashlib
import json
from math import factorial
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SEED = 20261212
N_PATCHES = 256
KIND = ("hybrid_classical", "hybrid_vqc")
MASKS = ((np.arange(16)[:, None] >> np.arange(4)) & 1).astype("f")


def read_csv(p):
    with p.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(p, rows):
    with p.open("w", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def grouped_attributions(values):
    """Exact background-replacement Shapley values across four input groups."""
    ndata = values.shape[1]
    phi = np.zeros((4, ndata))
    for j in range(4):
        for s in range(16):
            if not (s & (1 << j)):
                k = s.bit_count()
                weight = factorial(k) * factorial(3 - k) / factorial(4)
                phi[j] += weight * (values[s | (1 << j)] - values[s])
    return phi


def surrogate_errors(values):
    """Weighted least-squares linear mask surrogate. Score every mask out of fit once."""
    design = np.column_stack([np.ones(16), MASKS])
    distance = 1. - MASKS.sum(axis=1) / 4.
    weight = np.exp(-(distance / .5) ** 2).astype("d")
    errors = []
    for j in range(16):
        keep = np.arange(16) != j
        weighted_x = design[keep] * np.sqrt(weight[keep, None])
        weighted_y = values[keep] * np.sqrt(weight[keep, None])
        coefficients = np.linalg.lstsq(weighted_x, weighted_y, rcond=None)[0]
        errors.append(np.abs(design[j] @ coefficients - values[j]))
    return np.average(errors, axis=0, weights=weight)


def gradient_crosscheck(networks, model, data, probabilities):
    """Check d(P[WT])/d(encoded gate angle), applying the readout/softmax chain rule."""
    logits, (_, _, bottleneck, _, cache) = model.forward(data)
    p = probabilities(logits)
    centered = p.copy()
    centered[:, 0] -= 1
    upstream = (p[:, :1] * centered) @ model.p["out"].T
    reverse, _ = networks.circuit_back(upstream, cache)
    angle = np.pi * bottleneck
    error = np.empty_like(reverse)
    for j in range(4):
        shift = np.zeros_like(angle)
        shift[:, j] = np.pi / 2
        plus = networks.circuit(angle + shift, model.p["theta"])[0]
        minus = networks.circuit(angle - shift, model.p["theta"])[0]
        ref = (upstream * (plus - minus) * .5).sum(axis=1)
        error[:, j] = np.abs(ref - reverse[:, j])
    return float(error.max())


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--code", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=HERE / "results")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    sys.path.insert(0, str(args.code / "segmentation"))
    import networks
    from run_model import MODS, WIDTH, collect, load_case, patches, probabilities

    model_dir = args.code / "segmentation/results"
    archive = read_csv(args.code / "reproduce/verified_files.csv")
    input_hashes = {(v["visit"], v["modality"]): v["sha256"] for v in archive}
    models = {}
    for kind in KIND:
        model = networks.Model(kind, len(MODS), WIDTH, SEED)
        with np.load(model_dir / kind / "weights.npz", allow_pickle=False) as fit:
            if set(fit) != set(model.p):
                raise ValueError("Unexpected checkpoint schema")
            for key in model.p:
                model.p[key][...] = fit[key]
        models[kind] = model
    heldout = [r for r in read_csv(model_dir / "hybrid_vqc/split.csv") if r["split"] == "test"]
    control_holdout = [r for r in read_csv(model_dir / "hybrid_classical/split.csv") if r["split"] == "test"]
    if len(heldout) != 8 or heldout != control_holdout:
        raise ValueError("Mismatched archived folds")
    visits = collect(args.data, MODS)
    summary, modality = [], []
    n_tumor = 0
    for record in heldout:
        subject, visit = record["subject"], record["visit"]
        name, paths = visits[subject]
        if visit != name or any(digest(paths[m]) != input_hashes[visit, m] for m in [*MODS, "seg"]):
            raise ValueError("MRI inputs differ from the archived cohort")
        image, support, labels = load_case(paths)
        indices = np.random.default_rng(SEED + int(subject)).choice(np.flatnonzero(support), N_PATCHES, replace=False)
        x = patches(image, indices)
        tumor = int((labels.ravel()[indices] != 0).sum())
        n_tumor += tumor
        for kind, model in models.items():
            # The same standardized zero replaces a modality at all nine positions.
            values = np.stack([1. - probabilities(model.forward(x * mask)[0])[:, 0] for mask in MASKS]).astype("d")
            phi = grouped_attributions(values)
            efficiency_error = np.max(np.abs(phi.sum(0) - (values[15] - values[0])))
            removal = values[15] - values[15 - 2 ** np.arange(4)]
            first = removal[phi.argmax(0), np.arange(N_PATCHES)]
            error = surrogate_errors(values)
            row = dict(subject=subject, model=kind, patches=N_PATCHES, reference_wt_positive= tumor,
                       mean_wt_probability=float(values[15].mean()),
                       mean_loo_weighted_absolute_probability_error=float(error.mean()),
                       mean_wt_drop_shapley_top=float(first.mean()),
                       mean_wt_drop_uniform_single_modality=float(removal.mean()),
                       maximum_shapley_efficiency_residual=float(efficiency_error),
                       maximum_probability_angle_gradient_difference=(
                           gradient_crosscheck(networks, model, x, probabilities) if kind == "hybrid_vqc" else None))
            summary.append(row)
            for j, mod in enumerate(MODS):
                modality.append(dict(subject=subject, model=kind, contrast=mod,
                                     mean_signed_shapley=float(phi[j].mean()),
                                     mean_absolute_shapley=float(np.abs(phi[j]).mean())))
    write_csv(args.out / "matched_head_subjects.csv", summary)
    write_csv(args.out / "matched_head_contrasts.csv", modality)
    by_model = {}
    for kind in KIND:
        rows = [r for r in summary if r["model"] == kind]
        by_model[kind] = {k: float(np.mean([r[k] for r in rows])) for k in (
            "mean_loo_weighted_absolute_probability_error", "mean_wt_drop_shapley_top",
            "mean_wt_drop_uniform_single_modality", "mean_wt_probability")}
        by_model[kind]["max_shapley_efficiency_residual"] = max(r["maximum_shapley_efficiency_residual"] for r in rows)
    gmax = max(r["maximum_probability_angle_gradient_difference"] for r in summary if r["model"] == "hybrid_vqc")
    report = dict(subjects=len(heldout), input_files_verified=5 * len(heldout), unique_patches=N_PATCHES*len(heldout),
                  patches_per_subject=N_PATCHES, unique_patch_centers_inside_reference_WT=n_tumor,
                  software_sampling_seed=SEED, model_optimization_seed=20261211, by_model=by_model,
                  matched_circuit_probability_angle_gradients_checked=N_PATCHES*len(heldout)*4,
                  maximum_circuit_probability_gradient_difference=gmax, exact_shapley_masks=16,
                  checkpoint_sha256={k:digest(model_dir/k/"weights.npz") for k in KIND},
                  population="Uniform MRI-supported stride-two centers, identical samples for both frozen models. Labels used solely to count sampled tumor centers after selection.",
                  surrogate="Four binary contrast indicators and intercept fitted to 15 masks using weighted least squares. Leave out each mask once; aggregate held-mask absolute WT probability errors with weights exp(-((1 - included_fraction)/0.5)^2).",
                  gradient="Probability gradient taken with respect to the four encoded angles before their input RY gates. Analytic reverse mode compared with shifts of each gate by +/- pi/2 applied to Pauli-Z expectations, then classical linear-readout/softmax chain rule.",
                  scope="Post-hoc algorithmic explanation metrics in eight original test subjects. No reader outcomes, quantum hardware, or acceleration measurement.")
    if gmax > 1e-5 or any(v["max_shapley_efficiency_residual"] > 1e-8 for v in by_model.values()):
        raise RuntimeError("Internal consistency check failed")
    (args.out / "matched_head_summary.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
