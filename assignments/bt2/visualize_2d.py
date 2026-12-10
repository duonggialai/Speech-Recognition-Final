"""Plot two fixed MFCC coordinates of training files and BT2 references."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


LABELS = ("a", "e", "i", "o", "u")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="advanced_kmeans_v1")
    parser.add_argument("--coefficient-x", type=int, default=1)
    parser.add_argument("--coefficient-y", type=int, default=2)
    args = parser.parse_args()
    if not (0 <= args.coefficient_x < 13 and 0 <= args.coefficient_y < 13):
        parser.error("MFCC coefficient indices must be in 0..12")
    if args.coefficient_x == args.coefficient_y:
        parser.error("choose two distinct MFCC coefficients")
    root = Path(__file__).resolve().parents[2]
    run = root / "assignments" / "bt2" / "results" / args.run_id
    source = run / "advanced_train_features.csv"
    with source.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 140 or {row["label"] for row in rows} != set(LABELS):
        raise ValueError("expected 140 train files and five vowel labels")
    prototypes = np.load(run / "baseline_k1" / "prototypes.npy")
    centroids = np.load(run / "k_2" / "centroids.npy")
    if prototypes.shape != (5, 13) or centroids.shape != (5, 2, 13):
        raise ValueError("unexpected prototype or K=2 centroid shape")

    x_key, y_key = f"mean_c{args.coefficient_x}", f"mean_c{args.coefficient_y}"
    destination = root / "assignments" / "bt2" / "docs" / "assets"
    stem = f"train_2d_{args.run_id}_mfcc{args.coefficient_x}_{args.coefficient_y}"
    with (destination / f"{stem}.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("kind", "sample_id", "label", "cluster", x_key, y_key))
        for row in rows:
            writer.writerow(("train_file", row["sample_id"], row["label"], "", row[x_key], row[y_key]))
        for index, label in enumerate(LABELS):
            writer.writerow(("baseline_prototype", "", label, "", float(prototypes[index, args.coefficient_x]), float(prototypes[index, args.coefficient_y])))
            for cluster in range(2):
                writer.writerow(("k2_centroid", "", label, cluster + 1,
                                 float(centroids[index, cluster, args.coefficient_x]),
                                 float(centroids[index, cluster, args.coefficient_y])))

    figure, axes = plt.subplots(1, 2, figsize=(15, 6), sharex=True, sharey=True)
    colors = plt.get_cmap("tab10")
    for index, label in enumerate(LABELS):
        selected = [(float(row[x_key]), float(row[y_key])) for row in rows if row["label"] == label]
        xy = np.asarray(selected)
        for axis in axes:
            axis.scatter(xy[:, 0], xy[:, 1], s=28, alpha=0.5, color=colors(index), label=f"/{label}/ train")
        axes[0].scatter(prototypes[index, args.coefficient_x], prototypes[index, args.coefficient_y],
                        s=210, marker="X", color=colors(index), edgecolor="black", linewidth=0.8)
        axes[1].scatter(centroids[index, :, args.coefficient_x], centroids[index, :, args.coefficient_y],
                        s=210, marker="X", color=colors(index), edgecolor="black", linewidth=0.8)
    axes[0].set_title("Baseline: one prototype per vowel")
    axes[1].set_title("Advanced: K=2 centroids per vowel")
    for axis in axes:
        axis.set_xlabel(f"MFCC C{args.coefficient_x}")
        axis.grid(alpha=0.2)
    axes[0].set_ylabel(f"MFCC C{args.coefficient_y}")
    axes[1].legend(ncol=2, fontsize=8, loc="best")
    figure.suptitle("BT2 train vectors and references in two MFCC dimensions")
    figure.text(0.5, 0.01, "X = prototype or centroid; 2D view only. Recognition uses all 13 MFCC coefficients.", ha="center", fontsize=9)
    figure.tight_layout(rect=(0, 0.03, 1, 0.97))
    figure.savefig(destination / f"{stem}.png", dpi=180)
    plt.close(figure)
    print(f"Saved {stem}.png and .csv ({len(rows)} training files)")


if __name__ == "__main__":
    main()
