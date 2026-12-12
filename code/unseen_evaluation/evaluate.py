"""Score five primary-seed neural fits and the reproduced patch forest on unused MRI subjects."""
import argparse
import csv
import gzip
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "segmentation"))
from run_model import MODS, SEED, Model, collect, load_case, patches, probabilities, region_scores, training_cases, write_rows
from sklearn.ensemble import ExtraTreesClassifier
from threadpoolctl import threadpool_limits
import numpy as np

N_EXTRA = 16
PREFIX = "sajit-frozen-extension-20261212:"
MODELS = ("cnn", "transformer", "hybrid", "hybrid_classical", "hybrid_vqc")
REGIONS = ("WT", "TC", "ET")
BOOT_SEED = 20261212


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def select_extra():
    original = set((ROOT / "reproduce/selected_cases.txt").read_text().splitlines())
    pilot_subjects = {v.rsplit("-", 1)[0] for v in original}
    inventory = read_csv(ROOT / "cohort/drive_cohort_inventory.csv")
    eligible = [r["visit_key"] for r in inventory if r["visit_suffix"] == "000"
                and r["archived_input_audit"] == "complete_at_audit" and r["subject_key"] not in pilot_subjects]
    ordered = sorted(eligible, key=lambda v: hashlib.sha256((PREFIX + v).encode("ascii")).digest())
    if len(set(ordered)) != len(ordered) or len(ordered) < N_EXTRA:
        raise ValueError("Incomplete or duplicated sampling frame")
    return ordered[:N_EXTRA], len(ordered)


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def input_fingerprint(visit, modality, path):
    digest = file_sha256(path)
    expanded = digest
    if path.suffix.lower() == ".gz":
        with gzip.open(path, "rb") as stream:
            expanded = hashlib.file_digest(stream, "sha256").hexdigest()
    return dict(visit=visit, modality=modality, file_name=path.name, size_bytes=path.stat().st_size,
                sha256=digest, expanded_sha256=expanded)


def load_neural():
    models, digests = {}, {}
    for name in MODELS:
        folder = ROOT / "segmentation/results" / name
        spec = json.loads((folder / "protocol.json").read_text())
        if spec["name"] != name or spec["model_seed"] != SEED:
            raise ValueError("Primary checkpoint metadata mismatch")
        model = Model(name, len(MODS), spec["width"], SEED)
        with np.load(folder / "weights.npz", allow_pickle=False) as archive:
            if set(model.p) != set(archive.files):
                raise ValueError("Checkpoint tensor names differ")
            for key, array in model.p.items():
                if array.shape != archive[key].shape:
                    raise ValueError("Checkpoint tensor dimensions differ")
                array[:] = archive[key]
        models[name] = model
        digests[name] = file_sha256(folder / "weights.npz")
    return models, digests


def load_forest(train_data):
    archived = json.loads((ROOT / "matched_forest/results/summary.json").read_text())
    visits = collect(train_data, MODS)
    split = read_csv(ROOT / "segmentation/results/hybrid/split.csv")
    train = [r["subject"] for r in split if r["split"] == "train"]
    if len(train) != 16 or not set(train).issubset(visits):
        raise ValueError("Supply all sixteen original training participants")
    x, y = training_cases(visits, train)
    measured = [hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest() for a in (x, y)]
    expected = [archived["training_patch_tensor_sha256"], archived["training_targets_sha256"]]
    if measured != expected:
        raise ValueError("Training patches or labels differ from archived matched-patch forest")
    forest = ExtraTreesClassifier(**archived["params"]).fit(x.reshape(len(y), -1), y)
    return forest, {"training_patch_sha256": measured[0], "training_target_sha256": measured[1],
                    "training_centers": len(y), "training_participants": len(train)}


def summaries(rows):
    by_region = {}
    rng = np.random.default_rng(BOOT_SEED)
    for region in REGIONS:
        for name in (*MODELS, "patch_forest"):
            records = [r for r in rows if r["model"] == name and r["region"] == region and r["dice"] is not None]
            scores = np.array([r["dice"] for r in records])
            if not len(scores):
                raise ValueError("No defined Dice in this region")
            sampled = rng.choice(scores, size=(10000, len(scores)), replace=True).mean(axis=1)
            lo, hi = np.percentile(sampled, [2.5,97.5])
            by_region[name, region] = dict(model=name, region=region, n_subjects=len(scores),
                                          mean_dice=float(scores.mean()), ci95_low=float(lo), ci95_high=float(hi))
    return list(by_region.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Authorized supplemental or full BraTS directory")
    parser.add_argument("--training-data", type=Path, required=True, help="Source containing original 16 training cases for the patch forest")
    parser.add_argument("--out", type=Path, required=True, help="Fresh output directory")
    args = parser.parse_args()
    if args.out.exists():
        raise ValueError("Choose a fresh output directory")
    selected, n_eligible = select_extra()
    cases = collect(args.data, MODS)
    by_visit = {v: paths for v, paths in cases.values()}
    if not set(selected).issubset(by_visit):
        raise ValueError("Missing a supplemental case; no case may be silently replaced")
    models, weight_hash = load_neural()
    forest, provenance = load_forest(args.training_data)
    rows, digests = [], []
    for visit in selected:
        paths = by_visit[visit]
        for mod in (*MODS, "seg"):
            digests.append(input_fingerprint(visit, mod, paths[mod]))
        image, brain, mask = load_case(paths)
        indices = np.flatnonzero(brain)
        pred = {name: np.zeros(mask.shape, dtype="u1") for name in (*MODELS, "patch_forest")}
        for start in range(0, len(indices), 2048):
            idx = indices[start:start+2048]
            input_batch = patches(image, idx)
            for name, model in models.items():
                pred[name].ravel()[idx] = probabilities(model.forward(input_batch)[0]).argmax(axis=1)
            pred["patch_forest"].ravel()[idx] = forest.predict(input_batch.reshape(len(idx), -1))
        for name, output in pred.items():
            scores, _ = region_scores(mask, output)
            for region, counts in scores.items():
                rows.append(dict(visit=visit, model=name, region=region, **counts))
        print(visit, flush=True)
    original_hashes = {r["sha256"] for r in read_csv(ROOT / "reproduce/verified_files.csv")}
    new_hashes = [r["expanded_sha256"] for r in digests]
    if original_hashes.intersection(new_hashes) or len(set(new_hashes)) != len(new_hashes):
        raise ValueError("Duplicate input container detected; inspect before reporting results")
    args.out.mkdir(parents=True)
    write_rows(args.out/"subject_regions.csv", rows)
    write_rows(args.out/"model_region_summary.csv", summaries(rows))
    write_rows(args.out/"input_sha256.csv", digests)
    (args.out/"supplemental_visits.txt").write_text("\n".join(selected)+"\n")
    (args.out/"protocol.json").write_text(json.dumps(dict(
        original_pilot=24, supplemental_n=N_EXTRA, excluded_original_subjects=24, eligible_first_visits=n_eligible,
        selection="First sixteen by ascending SHA-256 of prefix plus eligible first-visit identifier; exclude all original subjects",
        duplicate_container_hashes_with_original_24=0, duplicate_container_hashes_within_supplement=0,
        prefix=PREFIX, neural_seed=SEED, checkpoint_sha256=weight_hash, patch_forest=provenance,
        scoring="Complete stride-two grid; Dice per participant on WT={1,2,3}, TC={1,3}, ET={3}. Both empty yields undefined; n_subjects counts valid cases.",
        interval="Exploratory 95% percentile bootstrap, 10000 participant resamples per model and region, no multiplicity adjustment",
        bootstrap_seed=BOOT_SEED, interpretation="Internal supplementary same-source holdout; one fixed neural seed; does not document cross-source transfer."
    ), indent=2)+"\n")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
