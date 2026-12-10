# BT2-B - Kết quả nâng cao K-means

Nguồn: run thật `assignments/bt2/results/advanced_kmeans_v1` ngày 04/12/2026.

## Cấu hình cố định

- Dataset: 140 file/28 speaker train, 70 file/14 speaker test.
- Tiền xử lý: endpoint năng lượng, lấy 1/3 giữa đoạn nguyên âm.
- MFCC: 13 chiều gồm C0, frame 25 ms, hop 10 ms, Hamming, N_FFT=512, 40 Mel filters.
- Huấn luyện: K-means riêng từng nguyên âm trên tất cả frame train ổn định.
- K: 2, 3, 4, 5; `n_init=20`; seed gốc 42; thuật toán Lloyd.
- Nhận dạng: vector trung bình của file test so với toàn bộ 5*K centroid bằng khoảng cách Euclidean.
- File test lỗi vẫn được tính sai; run này có failed=0.

## Accuracy theo K

| N_MFCC | K | Tổng centroid | Đúng | Accuracy | Failed |
|---:|---:|---:|---:|---:|---:|
| 13 | 2 | 10 | 65/70 | **92.86%** | 0 |
| 13 | 3 | 15 | 61/70 | 87.14% | 0 |
| 13 | 4 | 20 | 63/70 | 90.00% | 0 |
| 13 | 5 | 25 | 61/70 | 87.14% | 0 |

K=2 có accuracy quan sát cao nhất trong bốn K cố định và được dùng cho ma trận nhầm lẫn bắt buộc.

## Kết quả K=2 theo nguyên âm

| Nhãn thật | Đúng | Accuracy | Các lỗi |
|---|---:|---:|---|
| /a/ | 12/14 | 85.71% | 1 → /e/, 1 → /o/ |
| /e/ | 13/14 | 92.86% | 1 → /o/ |
| /i/ | 13/14 | 92.86% | 1 → /u/ |
| /o/ | 13/14 | 92.86% | 1 → /a/ |
| /u/ | 14/14 | 100.00% | Không |

- Nhận dạng đúng nhiều nhất: `/u/`, 14/14.
- Nguyên âm có tổng số lỗi nhiều nhất: `/a/`, 2 lỗi.
- Tổng cộng: 65 đúng, 5 sai, accuracy 92.86%.

## Năm file bị nhận dạng sai ở K=2

| File | Nhãn thật | Dự đoán |
|---|---|---|
| `34MQP/o.wav` | /o/ | /a/ |
| `35MMQ/a.wav` | /a/ | /e/ |
| `35MMQ/i.wav` | /i/ | /u/ |
| `39MTS/a.wav` | /a/ | /o/ |
| `42FQT/e.wav` | /e/ | /o/ |

## Đầu ra kiểm chứng

- `accuracy_by_k.csv/png`: số liệu và đồ thị bốn K.
- `k_2/` đến `k_5/`: mỗi K có 70 prediction, centroid, metric, confusion matrix và đủ 5*K khoảng cách.
- `best_predictions.csv`: 70 dòng, gồm nhãn thật, dự đoán và `Đúng/Sai`.
- `best_prediction_tables/`: năm hình bảng dự đoán, mỗi hình 14 file theo nguyên âm thật.
- `best_confusion_matrix.png`: highlight xanh `/u/` đúng nhiều nhất và đỏ hàng `/a/` có nhiều lỗi nhất.
- `best_centroids.csv/npy/png`: 10 centroid của K=2.

## Lệnh tái lập

```powershell
.\.venv\Scripts\python.exe assignments\bt2\run.py --project-root . --mode advanced --run-id advanced_kmeans_v1_moi
```
