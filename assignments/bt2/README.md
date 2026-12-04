# BT2 - MFCC và K-means

Phạm vi riêng của thành viên BT2. Mọi code, test, kết quả chọn lọc và nhật ký BT2 nằm trong thư mục này.

## Trạng thái

- Baseline MFCC mean prototype: hoàn thành.
- Phần nâng cao K-means K=2,3,4,5: hoàn thành.
- Đặc trưng: MFCC 13 chiều, gồm C0.
- Dataset: 28 speaker/140 file train và 14 speaker/70 file test.
- Baseline: 56/70 = 80.00%, failed=0.
- K-means tốt nhất trong bốn giá trị đề bài: K=2, 65/70 = 92.86%, failed=0.

## Pipeline baseline

```text
WAV -> endpoint -> 1/3 giữa -> MFCC (M,13)
    -> trung bình frame -> vector file (13,)
    -> trung bình 28 file/nhãn -> 5 prototype
    -> Euclidean nhỏ nhất -> prediction
```

## Pipeline nâng cao

```text
140 WAV train -> endpoint -> 1/3 giữa -> toàn bộ frame MFCC 13 chiều
    -> gom frame riêng theo /a,e,i,o,u/
    -> chạy K-means riêng từng nhãn với K=2,3,4,5
    -> tạo 5*K centroid

70 WAV test -> vector MFCC trung bình mỗi file
    -> tính đủ 5*K khoảng cách Euclidean
    -> centroid gần nhất quyết định nhãn
    -> prediction + Đúng/Sai + metric + confusion matrix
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

Chạy đầy đủ phần nâng cao:

```powershell
.\.venv\Scripts\python.exe assignments\bt2\run.py --mode advanced --run-id advanced_kmeans_v1
```

Chạy test:

```powershell
.\.venv\Scripts\python.exe -m pytest assignments\bt2\tests -q
```

Output nằm tại `results/bt2/<run_id>/`. Run nâng cao gồm:

- `baseline_k1/`: mốc đối chứng một prototype/nguyên âm.
- `k_2/` đến `k_5/`: prediction, đủ 5*K khoảng cách, centroid, metric và confusion matrix.
- `accuracy_by_k.csv/png`: bảng và đồ thị accuracy theo K.
- `best_predictions.csv`: 70 dự đoán của K tốt nhất với cột `Đúng/Sai`.
- `best_prediction_tables/`: năm ảnh bảng dự đoán theo nguyên âm.
- `best_confusion_matrix.csv/png`: ma trận K tốt nhất có highlight.
- `best_k_summary.json`: K tốt nhất, metric và nội dung highlight.

File test lỗi vẫn được ghi lại và tính là sai.

Kết quả nằm trong `docs/BASELINE_RESULTS.md`, `docs/ADVANCED_RESULTS.md` và `docs/assets/`.
