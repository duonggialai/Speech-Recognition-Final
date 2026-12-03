# BT1 - FFT và prototype trung bình

Phạm vi riêng của thành viên BT1. Mọi code, test, lệnh chạy và ghi chép BT1 phải nằm trong thư mục này.

## Trạng thái

- Scaffold: hoàn thành.
- Baseline BT1: đã triển khai và chạy đủ FFT 512/1024/2048.
- Dataset: dùng chung manifest 28 speaker/140 WAV train và 14 speaker/70 WAV test.
- Baseline run kiểm chứng: `20261203_223614`, accuracy 56/70 = 80%, không có file lỗi.

## Cấu trúc

```text
bt1/
├── config.yaml
├── pipeline.py
├── run.py
├── tests/
└── docs/
    ├── WORKLOG.md
    ├── ERRORS.md
    └── DECISIONS.md
```

Chạy đầy đủ ba kích thước FFT:

```powershell
.\.venv\Scripts\python.exe assignments\bt1\run.py
```

Chạy một kích thước để debug:

```powershell
.\.venv\Scripts\python.exe assignments\bt1\run.py --n-fft 512
```

Chạy test BT1:

```powershell
.\.venv\Scripts\python.exe -m pytest assignments\bt1\tests -q
```

Mỗi run được lưu tại `results/bt1/<run_id>/` với config, environment, manifest, prediction, 5 khoảng cách cho mỗi file, metrics, prototype và confusion matrix. File test lỗi vẫn nằm trong prediction và được tính là sai.

Kết quả baseline đã chọn lọc nằm trong `docs/BASELINE_RESULTS.md` và `docs/assets/`.
