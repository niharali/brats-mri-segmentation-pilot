"""Plot the paired change in Dice after applying Gaussian blur to the held-out MRIs."""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot(source, output):
    with source.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    regions = [("WT", "Whole tumor", "#205493", "o"),
               ("TC", "Tumor core", "#B45D1F", "s"),
               ("ET", "Enhancing tumor", "#30765B", "^")]
    fig, ax = plt.subplots(figsize=(7.1, 4.1), layout="constrained")
    for region, name, color, marker in regions:
        data = sorted((row for row in rows if row["region"] == region),
                      key=lambda row: float(row["sigma_mm"]))
        if [float(row["sigma_mm"]) for row in data] != [0, 2, 4]:
            raise ValueError("Expected identity, 2 mm and 4 mm per region.")
        x = np.array([float(row["sigma_mm"]) for row in data])
        y = np.array([float(row["mean_paired_change"]) for row in data])
        lower = np.array([float(row["change_ci95_low"]) for row in data])
        upper = np.array([float(row["change_ci95_high"]) for row in data])
        offset = {"WT": -0.065, "TC": 0., "ET": 0.065}[region]
        error_x = x + offset * (x > 0)
        ax.plot(x, y, color=color, linewidth=1.5, alpha=0.75)
        ax.errorbar(error_x, y, yerr=np.vstack((y - lower, upper - y)),
                    fmt=marker, markersize=6, color=color, capsize=4, label=name)
    ax.axhline(0, color="#484848", linewidth=0.8)
    ax.grid(axis="y", alpha=0.22)
    ax.set(xlabel="Gaussian blur standard deviation (mm)", ylabel="Mean paired change in Dice",
           xticks=[0, 2, 4], xlim=(-0.25, 4.25), ylim=(-0.325, 0.04))
    ax.legend(frameon=False, loc="lower left")
    ax.spines[["right", "top"]].set_visible(False)
    fig.savefig(output, dpi=250)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path,
                        default=Path(__file__).parent / "results/summary.csv")
    parser.add_argument("--out", required=True, type=Path)
    arguments = parser.parse_args()
    plot(arguments.summary, arguments.out)
