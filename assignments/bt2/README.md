# BT2 - Baseline MFCC

Phạm vi riêng của thành viên BT2. Mọi code, test, kết quả chọn lọc và nhật ký BT2 nằm trong thư mục này.

## Trạng thái

- Baseline MFCC mean prototype: hoàn thành.
- Phần nâng cao K-means K=2,3,4,5: chưa bắt đầu.
- Đặc trưng: MFCC 13 chiều, gồm C0.
- Dataset: 28 speaker/140 file train và 14 speaker/70 file test.
- Baseline: 56/70 = 80.00%, failed=0.
- Cải tiến: chưa thực hiện.

## Pipeline baseline

```text
WAV -> endpoint -> 1/3 giữa -> MFCC (M,13)
    -> trung bình frame -> vector file (13,)
    -> trung bình 28 file/nhãn -> 5 prototype
    -> Euclidean nhỏ nhất -> prediction
```

## Cấu trúc

```text
bt2/
├── config.yaml
├── pipeline.py
├── run.py
├── tests/
└── docs/
```

Chạy baseline:

```powershell
.\.venv\Scripts\python.exe assignments\bt2\run.py --run-id baseline_v1
```

Chạy test:

```powershell
.\.venv\Scripts\python.exe -m pytest assignments\bt2\tests -q
```

Output nằm tại `results/bt2/<run_id>/`. Mỗi prediction chứa năm khoảng cách tới prototype `/a,e,i,o,u/`. File test lỗi vẫn được ghi lại và tính là sai.

Kết quả nằm trong `docs/BASELINE_RESULTS.md` và `docs/assets/`.
