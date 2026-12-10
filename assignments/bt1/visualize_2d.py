"""Plot two fixed FFT coordinates of training files and fitted prototypes."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml

from pipeline import LABELS, _endpoint_config, _framing_config, extract_file_vector
from speechlab.data.manifest import load_vowel_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="log_l2_v1")
    parser.add_argument("--n-fft", type=int, default=512)
    parser.add_argument("--bin-x", type=int, default=16)
    parser.add_argument("--bin-y", type=int, default=48)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    run = root / "assignments" / "bt1" / "results" / args.run_id
    config = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
    if not (0 <= args.bin_x < args.n_fft // 2 and 0 <= args.bin_y < args.n_fft // 2):
        parser.error("choose two bins from the non-duplicated first half of FFT")
    if args.bin_x == args.bin_y:
        parser.error("choose two distinct FFT bins")
    result = run / f"fft_{args.n_fft}"
    prototypes = np.load(result / "prototypes.npy")
    if prototypes.shape != (5, args.n_fft):
        raise ValueError(f"unexpected prototype shape: {prototypes.shape}")
    features = config["features"]
    rows = load_vowel_manifest(
        root,
        config["data"]["vowels"]["split_manifest"],
        expected_files_by_split=config["data"]["vowels"]["expected_files_by_split"],
        expected_speakers_by_split=config["data"]["vowels"]["expected_speakers_by_split"],
    )
    points = []
    for row in rows:
        if row.split != "train":
            continue
        vector = extract_file_vector(
            root, row, args.n_fft,
            target_sample_rate=int(config["audio"]["target_sample_rate"]),
            endpoint_config=_endpoint_config(config),
            framing_config=_framing_config(config),
            pre_emphasis=float(features.get("pre_emphasis", 0.0)),
            magnitude_transform=str(features.get("magnitude_transform", "linear")),
            frequency_smoothing_bins=int(features.get("frequency_smoothing_bins", 1)),
            normalization=str(features.get("normalization", "none")),
        ).vector
        points.append((row.sample_id, row.label, float(vector[args.bin_x]), float(vector[args.bin_y])))
    if len(points) != 140:
        raise ValueError(f"expected 140 train vectors, got {len(points)}")

    destination = root / "assignments" / "bt1" / "docs" / "assets"
    stem = f"train_2d_{args.run_id}_fft{args.n_fft}_bins{args.bin_x}_{args.bin_y}"
    with (destination / f"{stem}.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("kind", "sample_id", "label", f"bin_{args.bin_x}", f"bin_{args.bin_y}"))
        for sample_id, label, x, y in points:
            writer.writerow(("train_file", sample_id, label, x, y))
        for index, label in enumerate(LABELS):
            writer.writerow(("prototype", "", label, float(prototypes[index, args.bin_x]), float(prototypes[index, args.bin_y])))

    figure, axis = plt.subplots(figsize=(9, 7))
    colors = plt.get_cmap("tab10")
    for index, label in enumerate(LABELS):
        selected = [(x, y) for _, vowel, x, y in points if vowel == label]
        axis.scatter(*np.asarray(selected).T, s=30, alpha=0.55, color=colors(index), label=f"/{label}/ train")
        axis.scatter(prototypes[index, args.bin_x], prototypes[index, args.bin_y],
                     s=230, marker="X", color=colors(index), edgecolor="black", linewidth=0.8)
    axis.set(xlabel=f"FFT bin {args.bin_x} ({args.bin_x * 16000 / args.n_fft:.0f} Hz)",
             ylabel=f"FFT bin {args.bin_y} ({args.bin_y * 16000 / args.n_fft:.0f} Hz)",
             title=f"BT1 train vectors and prototypes: {args.run_id}, FFT{args.n_fft}")
    axis.grid(alpha=0.2)
    axis.legend(ncol=2, fontsize=9)
    figure.text(0.5, 0.01, "X = prototype; 2D view only. Recognition uses the full FFT vector.", ha="center", fontsize=9)
    figure.tight_layout(rect=(0, 0.03, 1, 1))
    figure.savefig(destination / f"{stem}.png", dpi=180)
    plt.close(figure)
    print(f"Saved {stem}.png and .csv ({len(points)} training files)")


if __name__ == "__main__":
    main()
