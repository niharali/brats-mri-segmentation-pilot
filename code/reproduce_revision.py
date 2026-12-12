"""Replay the reviewer analyses into a new directory. MRI-dependent stages use verified local inputs."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
CONTRASTS = {"t1c", "t1n", "t2w", "t2f", "seg"}


def records(path):
    with path.open(newline="") as source:
        return list(csv.DictReader(source))


def verify_group(directory, visits, manifest):
    expected = {(r["visit"], r["modality"]): r["sha256"] for r in records(manifest) if r["visit"] in visits}
    if set(expected) != {(visit, kind) for visit in visits for kind in CONTRASTS}:
        raise ValueError("The bundled image digest manifest is incomplete for this group.")
    for (visit, kind), digest in expected.items():
        # These published SHA-256 digests identify the uncompressed NIfTI containers.
        path = directory / visit / f"{visit}-{kind}.nii"
        if not path.is_file():
            raise ValueError(f"Missing uncompressed source volume {path}")
        with path.open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != digest:
                raise ValueError(f"Source digest differs for {visit}/{kind}.")
    return len(expected)


def stages(output, train, test, extension):
    def stage(name, reason, program, *args):
        return name, reason, [sys.executable, str(ROOT / program), *map(str, args)]

    no_train = None if train else "requires the 16 original training visits"
    no_test = None if test else "requires the eight original test visits"
    no_extension = None if extension else "requires the 16 supplemental visits"
    yield stage("forest_comparison", None, "baseline_comparison/evaluate.py", "--out", output / "baseline_comparison/results")
    yield stage("selective_error", None, "regional_calibration/selective_error.py", "--out", output / "regional_calibration/selective_results")
    yield stage("circuit_derivatives", None, "circuit_audit/verify_circuit.py", "--out", output / "circuit_audit/results")
    yield stage("empty_external_intake", None, "external_validation/evaluate.py", "--cases",
                ROOT / "external_validation/cases_template.csv", "--out", output / "external_validation/intake_status.json")
    yield stage("volumetric_derivatives", None, "volumetric_baseline/check_gradients.py")

    yield stage("explanation", no_test, "explanation_audit/evaluate.py", "--data", test, "--out", output / "explanation_audit/results")
    yield stage("head_explanations", no_test, "circuit_audit/explain_heads.py", "--data", test, "--out", output / "circuit_audit/results")
    yield stage("blur", no_test, "domain_shift/evaluate.py", "--data", test, "--out", output / "domain_shift/results")
    yield stage("blur_plot", no_test, "domain_shift/plot.py", "--summary", output / "domain_shift/results/summary.csv",
                "--out", output / "domain_shift/results/paired_dice.png")
    yield stage("loopback", no_test, "local_service/benchmark.py", "--data", test, "--out", output / "local_service/results")
    yield stage("supplemental", no_extension or no_train, "unseen_evaluation/evaluate.py", "--data", extension,
                "--training-data", train, "--out", output / "unseen_evaluation/results")
    stride = (output / "unseen_evaluation/results/subject_regions.csv" if train else
              ROOT / "unseen_evaluation/results/subject_regions.csv")
    yield stage("native_grid", no_extension, "unseen_evaluation/native_grid.py", "--data", extension,
                "--stride-two-results", stride, "--out", output / "unseen_evaluation/native_results")
    yield stage("volumetric_baseline", no_train or no_test or no_extension, "volumetric_baseline/run.py",
                "--train", train, "--original-test", test, "--extension", extension, "--out", output / "volumetric_baseline/results")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="New directory outside the code and scan trees")
    parser.add_argument("--pilot-data", type=Path, help="Directory containing all 24 original visits")
    parser.add_argument("--train-data", type=Path, help="Directory containing the 16 original training visits (overrides --pilot-data for training)")
    parser.add_argument("--test-data", type=Path, help="Directory containing the eight original test visits (overrides --pilot-data for testing)")
    parser.add_argument("--extension-data", type=Path, help="Directory containing the fixed 16 supplemental visits")
    args = parser.parse_args()
    out = args.out.resolve()
    groups = {"train": args.train_data or args.pilot_data, "test": args.test_data or args.pilot_data, "extension": args.extension_data}
    groups = {key: path.resolve() if path else None for key, path in groups.items()}
    for name, path in groups.items():
        if path and not path.is_dir():
            parser.error(f"{name} source is not a directory: {path}")
    if out.exists() or any(out.is_relative_to(path) for path in (ROOT, *groups.values()) if path):
        parser.error("Choose a fresh output path outside the study code and all supplied scan directories.")
    out.mkdir(parents=True)
    logs = out / "logs"
    logs.mkdir()
    (out / "external_validation").mkdir()
    receipt = {"status": "running", "verified_files": {}, "stages": {},
               "external_validation": "separate independent-cohort workflow",
               "reader_study": "separate private prospective study workflow"}

    def save():
        temporary = out / "revision_run.json.tmp"
        temporary.write_text(json.dumps(receipt, indent=2) + "\n")
        temporary.replace(out / "revision_run.json")

    env = dict(os.environ, MPLBACKEND="Agg", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    try:
        save()
        split = records(ROOT / "segmentation/results/hybrid/split.csv")
        visits = {g: {r["visit"] for r in split if r["split"] == g} for g in ("train", "test")}
        visits["extension"] = set((ROOT / "unseen_evaluation/results/supplemental_visits.txt").read_text().splitlines())
        if [len(visits[g]) for g in groups] != [16, 8, 16] or len(set.union(*visits.values())) != 40:
            raise ValueError("Expected 40 distinct visits across the three archived lists.")
        for group, source in groups.items():
            if source:
                manifest = ROOT / ("unseen_evaluation/results/input_sha256.csv" if group == "extension" else "reproduce/verified_files.csv")
                receipt["verified_files"][group] = verify_group(source, visits[group], manifest)
                save()
        for name, reason, command in stages(out, *groups.values()):
            result = receipt["stages"][name] = {}
            if reason:
                result.update(status="skipped", reason=reason)
                print(f"Skipped {name}: {reason}", flush=True)
            else:
                print(f"Running {name}", flush=True)
                log = logs / f"{name}.txt"
                result.update(status="running", log=str(log.relative_to(out)))
                save()
                with log.open("w") as handle:
                    process = subprocess.run(command, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT)
                if process.returncode:
                    result.update(status="failed", returncode=process.returncode)
                    raise RuntimeError(f"{name} failed. See {log}")
                result["status"] = "completed"
            save()
    except (OSError, ValueError, RuntimeError, KeyboardInterrupt) as error:
        receipt.update(status="incomplete", reason=str(error) or "interrupted")
        save()
        raise SystemExit(receipt["reason"])
    receipt["status"] = "completed_selected_stages"
    save()
    print(f"Run receipt: {out / 'revision_run.json'}")


if __name__ == "__main__":
    main()
