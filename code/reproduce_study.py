"""Rebuild the fixed MRI pilot in a fresh directory and keep the archived records intact."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
SEEDS = (20261211, 1, 2, 3, 4)
MODELS = ("cnn", "transformer", "hybrid", "hybrid_classical", "hybrid_vqc")
MODULES = ("pilot", "segmentation", "interpretation", "attribution", "regional_calibration", "matched_forest", "reproduce")


def read_digests(path):
    with path.open(newline="") as handle:
        return {(row["visit"], row["modality"]): row["sha256"] for row in csv.DictReader(handle)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Directory above BraTS-GLI visit folders")
    parser.add_argument("--out", type=Path, required=True, help="New directory for this execution")
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=1, help="Concurrent neural fits")
    parser.add_argument("--copy", action="store_true", help="Copy the 120 selected files instead of using symlinks")
    args = parser.parse_args()
    output, source = args.out.resolve(), args.data.resolve()
    if output == source or output.is_relative_to(source) or output.is_relative_to(ROOT):
        parser.error("Choose a fresh output directory outside the source MRI and study package")
    if not source.is_dir():
        parser.error("MRI source directory does not exist")
    output.mkdir(parents=True, exist_ok=False)
    for module in MODULES:
        (output / module).mkdir()
        for script in (ROOT / module).glob("*.py"):
            shutil.copy2(script, output / module)
    cases = output / "reproduce/selected_cases.txt"
    shutil.copy2(ROOT / "reproduce/selected_cases.txt", cases)
    data = output / "selected"
    env = dict(os.environ, MPLBACKEND="Agg", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

    def run(program, *arguments):
        cmd = [sys.executable, str(output / program), *map(str, arguments)]
        subprocess.run(cmd, check=True, cwd=output, env=env)

    run("reproduce/prepare_pilot_inputs.py", "--data", source, "--dest", data, *(["--copy"] if args.copy else []))
    digests = output / "reproduce/verified_files.csv"
    run("reproduce/verify_volumes.py", "--data", data, "--cases", cases, "--out", digests)
    if read_digests(digests) != read_digests(ROOT / "reproduce/verified_files.csv"):
        raise ValueError("One or more container hashes differ from the recorded pilot. Check source version and compression.")

    forest = output / "pilot/results"
    checkpoint = output / "forest.joblib"
    run("pilot/cpu_baseline.py", "--data", data, "--out", forest, "--modalities", "t1c", "t1n", "t2f", "t2w",
        "--save-model", checkpoint)
    run("interpretation/time_cpu_baseline.py", "--data", data, "--pilot-results", forest,
        "--trusted-local-model", checkpoint, "--out", output / "interpretation/results")
    run("matched_forest/evaluate.py", "--data", data, "--cases", cases, "--out", output / "matched_forest/results")
    run("segmentation/verify_derivatives.py")

    def fit(pair):
        seed, model = pair
        group = "results" if seed == SEEDS[0] else f"sensitivity/seed_{seed}"
        run("segmentation/run_model.py", "--data", data, "--cases", cases, "--model", model, "--seed", seed,
            "--out", output / "segmentation" / group / model)

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(fit, [(seed, model) for seed in SEEDS for model in MODELS]))
    run("segmentation/summarize.py")
    run("reproduce/compare_pilot.py", "--study", output, "--out", output / "reproduce/comparison")
    hybrid = output / "segmentation/results/hybrid"
    run("regional_calibration/evaluate.py", "--data", data, "--model-dir", hybrid,
        "--out", output / "regional_calibration/results")
    run("attribution/run_attribution.py", "--data", data, "--model", hybrid, "--out", output / "attribution/results")
    run("attribution/plot_deletion.py")
    run("interpretation/contrast_reliance.py", "--data", data, "--pilot-results", forest,
        "--trusted-local-model", checkpoint, "--output", output / "interpretation/results")
    run("segmentation/explain_neural.py", "--data", data, "--cases", cases, "--weights", hybrid / "weights.npz",
        "--out", output / "segmentation/explanation")
    run("segmentation/make_figures.py", "--data", data, "--cases", cases, "--weights", hybrid / "weights.npz",
        "--out", output / "segmentation/figures")
    print(f"Results and figures saved in {output}")


if __name__ == "__main__":
    main()
