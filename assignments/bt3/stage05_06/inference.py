"""Test-independent inference from a saved five-class BT3 model bundle."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np

from assignments.bt3.stage02.pipeline import mel_bank, process


def predict_file(bundle: dict, path: Path, source_sha256: str = "") -> tuple[dict, dict]:
    """No label, training manifest, scaler fitting or model fitting is used here."""
    cfg = bundle["feature_config"]
    ep, variants = process(path, source_sha256, cfg, mel_bank(cfg))
    feature = variants[bundle["selected"]["pipeline"]["region"]]
    d = bundle["selected"]["dimensions"]
    x = feature[f"D{d}"].astype(np.float64)
    if x.ndim != 2 or x.shape[1] != d or not np.isfinite(x).all():
        raise ValueError("invalid inference feature")
    labels = bundle["labels"]
    models = bundle["models"]
    scores = {label: float(models[label].score(x)) for label in labels}
    if not np.isfinite(list(scores.values())).all():
        raise ValueError("nonfinite Forward score")
    predicted = max(labels, key=lambda label: scores[label])
    result = {"predicted_label": predicted, "T": len(x),
              **{f"score_{label}": scores[label] for label in labels},
              "full_start": ep["full_start"], "full_end": ep["full_end"]}
    return result, {"x": x, "feature": feature, "endpoint": ep}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True, help="One WAV; no train directory required")
    args = parser.parse_args()
    bundle = joblib.load(args.bundle)
    result, _ = predict_file(bundle, args.input)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
