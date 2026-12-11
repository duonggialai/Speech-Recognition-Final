"""Evaluate the saved BT4 model and export a report for the supplied WAVs."""

import argparse
import csv
from dataclasses import asdict
from datetime import datetime
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import random
import sys
from time import perf_counter
from urllib.parse import quote

import matplotlib
from threadpoolctl import threadpool_limits

import bt4


BT4_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL = BT4_DIR / "results_bt4/ste_ma_endpoint_20261209/model_bt4.npz"
DEFAULT_OUTPUT = BT4_DIR / "results_bt4/test_runs"
SEED = 42


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_report(output, run, metrics, mistakes, examples):
    cfg = run["features"]
    accuracy = f"{metrics['accuracy']:.2%}".replace(".", ",")
    result = (f"**{metrics['correct']}/{metrics['total']} WAV đúng "
              f"({accuracy})**, "
              f"{metrics['wrong']} nhận dạng sai, {metrics['errors']} lỗi xử lý.")
    title = "Kết quả kiểm thử BT4" if run["selected_model"] else "Kết quả chạy thử BT4"
    lines = [f"# {title}", "", result, "",
             "## 1. Dữ liệu và cấu hình", "",
             f"Tập WAV `{Path(run['test_dir']).name}` · Model `{Path(run['model']).name}` · {run['created_at']}", "",
             f"Cắt biên bằng STE và dò MA trong {cfg['ma_refine_ms']} ms, sau đó trích MFCC39 "
             f"trên khung {cfg['frame_ms']} ms, bước {cfg['hop_ms']} ms.",
             f"So điểm Forward của {run['words']} mô hình từ "
             f"({run['states']} state, {run['mixes']} Gaussian đường chéo mỗi state). "
             "Nhãn dự đoán là từ có điểm cao nhất. Nhãn thật được tra từ mã từ trong tên WAV.", ""]
    if run["speaker_code_overlap"]:
        codes = ", ".join(run["speaker_code_overlap"])
        lines += [f"Mã người nói trùng với train: **{codes}**. Đối chiếu với GV xem mã có "
                  "được đánh lại giữa hai bộ hay trỏ đến cùng người nói.", ""]
    lines += ["## 2. Kết quả kiểm thử", "", "| Chỉ số | Kết quả |", "| --- | ---: |",
              f"| Tổng số WAV | {metrics['total']} |", f"| Xử lý thành công | {metrics['processed']} |",
              f"| Đúng | {metrics['correct']} |", f"| Nhận dạng sai | {metrics['wrong']} |",
              f"| Lỗi xử lý | {metrics['errors']} |", f"| Accuracy | {accuracy} |", "",
              "Accuracy lấy số đúng chia toàn bộ WAV tìm thấy, kể cả WAV lỗi.", "",
              "## 3. Ma trận nhầm lẫn và giải thích", "",
              "![Ma trận nhầm lẫn](confusion_test.png)", "",
              "Hàng là nhãn thật, cột là nhãn dự đoán. WAV lỗi được ghi trong CSV và nằm ngoài ma trận.", ""]
    if mistakes:
        lines += ["Các cặp bị nhầm nhiều nhất trong lần chạy này:", ""]
        lines += [f"- **{true} → {pred}** ({count} WAV)." for (true, pred), count in mistakes.most_common(3)]
        lines += ["", "Ở các mẫu nhầm, mô hình của từ dự đoán đứng đầu bảng xếp hạng theo điểm Forward. "
                  "Cần nghe lại WAV tương ứng để xác định nguyên nhân âm học."]
    elif metrics["processed"]:
        lines += ["Các WAV xử lý thành công đều được nhận dạng đúng."]
    else:
        lines += ["Chưa có WAV nào xử lý thành công. Xem cột `error` trong bảng dự đoán để kiểm tra dữ liệu."]
    lines += ["", "## 4. Chuỗi trạng thái Viterbi", "",
              f"Chọn ngẫu nhiên tối đa 5 WAV đã có dự đoán, seed **{run['seed']}**. "
              "Hình đọc từ trên xuống gồm waveform và vùng giữ lại, MFCC39, rồi state theo thời gian. "
              "Viterbi tìm đường state tối ưu bên trong mô hình có điểm Forward cao nhất.", ""]
    for index, row in enumerate(examples, 1):
        wav = Path(row["path"])
        figure = f"viterbi_{index:02d}_{wav.stem}.png"
        outcome = "đúng" if row["correct"] else "sai"
        lines += [f"- `{wav.name}` · thật **{row['true_label']}**, dự đoán **{row['pred_label']}** ({outcome})."]
        if (output / figure).is_file():
            lines += [f"\n  ![Đường trạng thái Viterbi của mẫu {index}]({quote(figure)})\n"]
        else:
            lines += ["  Chưa vẽ được đường trạng thái. Xem lỗi trong `viterbi_paths.csv`."]
    lines += ["", "## Tệp kết quả", "",
              "[Dự đoán từng WAV](predictions.csv) · [Chỉ số](metrics.json) · "
              "[Ma trận số đếm](confusion_matrix.csv) · [Cấu hình lần chạy](run.json)"]
    if examples:
        lines += ["", "[Chuỗi state từng frame](viterbi_paths.csv)"]
    (output / "BAO_CAO_TEST_BT4.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result.replace("**", "")


def evaluate(test_dir, model, output_root):
    import bt4_plots as plots

    started = perf_counter()
    if not test_dir.is_dir():
        raise ValueError(f"Cần đường dẫn tới thư mục WAV đã giải nén: {test_dir}")
    cfg, bundle = bt4.load_bundle(model)
    with model.with_name("manifest_train.csv").open(encoding="utf-8-sig", newline="") as stream:
        manifest = list(csv.DictReader(stream))
    train_hashes = {row["sha256"] for row in manifest}
    train_speakers = {row["speaker"] for row in manifest}
    if not train_hashes or "" in train_hashes:
        raise ValueError("manifest_train.csv thiếu mã SHA-256 của tập train.")

    errors = {}
    records = bt4.scan(test_dir, bundle["labels"], scan_errors=errors)
    hashes, overlaps = {}, []
    for record in records:
        try:
            hashes[record] = sha256(record.path)
        except OSError as exc:
            errors.setdefault(record, f"Không đọc được WAV: {exc}")
            continue
        if hashes[record] in train_hashes:
            overlaps.append(record.path.relative_to(test_dir).as_posix())
    if overlaps:
        raise ValueError(f"Có {len(overlaps)} WAV trùng nội dung train: {', '.join(overlaps[:5])}.")

    valid = [r for r in records if r not in errors]
    with threadpool_limits(limits=1):
        features, read_errors = bt4.extract(valid, cfg, strict=False)
        predictions = bt4.predict(records, features, bundle, {**errors, **read_errors})

    rows_by_path = {row["path"]: row for row in predictions}
    processed = [r for r in records if not rows_by_path[r.path.as_posix()]["error"]]
    samples = random.Random(SEED).sample(processed, min(5, len(processed)))
    correct = sum(row["correct"] for row in predictions)
    metrics = {"correct": correct, "total": len(records), "processed": len(processed),
               "wrong": len(processed) - correct, "errors": len(records) - len(processed),
               "accuracy": correct / len(records)}
    now = datetime.now().astimezone()
    output = output_root / now.strftime("test_%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True, exist_ok=False)
    bt4.write_csv(output / "predictions.csv", predictions)
    bt4.write_csv(output / "manifest_test.csv", [
        {"path": r.path.relative_to(test_dir).as_posix(), "speaker": r.speaker, "true_id": r.word,
         "sha256": hashes.get(r, ""), "error": rows_by_path[r.path.as_posix()]["error"]} for r in records
    ])
    write_json(output / "metrics.json", metrics)
    labels = bundle["labels"]
    matrix, mistakes = plots.confusion(predictions, labels)
    bt4.write_csv(output / "confusion_matrix.csv", [
        dict(true_id=word, true_label=labels[word], **dict(zip(labels, counts, strict=True)))
        for word, counts in zip(labels, matrix, strict=True)
    ])
    plots.publish(plots.confusion_figure(matrix, mistakes, labels, "Kiểm thử BT4"),
                  output, "confusion_test", show=False)
    with threadpool_limits(limits=1):
        plots.show_viterbi(samples, predictions, cfg, bundle, output, "Kiểm thử BT4", show=False)

    first_model = next(iter(bundle["models"].values()))
    run = {"created_at": now.isoformat(timespec="seconds"), "test_dir": str(test_dir),
           "model": str(model), "model_sha256": sha256(model), "selected_model": model == DEFAULT_MODEL,
           "seed": SEED, "words": len(labels),
           "states": first_model.n_components, "mixes": first_model.n_mix, "features": asdict(cfg),
           "speaker_code_overlap": sorted(train_speakers & {r.speaker for r in records}),
           "viterbi_samples": [r.path.relative_to(test_dir).as_posix() for r in samples],
           "python": platform.python_version(), "platform": platform.platform(),
           "libraries": {name: version(name) for name in ("numpy", "scipy", "hmmlearn", "matplotlib")},
           "seconds": round(perf_counter() - started, 3)}
    write_json(output / "run.json", run)
    summary = write_report(output, run, metrics, mistakes, [rows_by_path[r.path.as_posix()] for r in samples])
    print(summary)
    if run["speaker_code_overlap"]:
        print("Mã người nói trùng train, cần đối chiếu với GV:", ", ".join(run["speaker_code_overlap"]))
    print(f"Báo cáo: {output / 'BAO_CAO_TEST_BT4.md'}")
    return output, metrics


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("test_dir", type=Path, help="Thư mục chứa WAV đã giải nén")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT, help="Nơi lưu các lần chạy")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Bundle và manifest đi kèm")
    args = parser.parse_args()
    matplotlib.use("Agg")
    try:
        _, metrics = evaluate(args.test_dir.resolve(), args.model.resolve(), args.output_dir.resolve())
        return int(not metrics["processed"])
    except (OSError, ValueError) as exc:
        parser.exit(2, f"BT4: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
