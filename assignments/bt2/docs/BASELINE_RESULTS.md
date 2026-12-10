# BT2-A - Kết quả baseline MFCC K=1

Nguồn: phần `baseline_k1/` trong run thật `assignments/bt2/results/baseline_v1` ngày 04/12/2026.

## Cấu hình

- Dataset: 140 file/28 speaker train, 70 file/14 speaker test.
- Tiền xử lý: endpoint năng lượng, lấy 1/3 giữa.
- Frame: 25 ms, hop 10 ms, Hamming, `center=false`.
- MFCC: 13 chiều gồm C0, N_FFT=512, 40 Mel filters, 0-8000 Hz.
- Mô hình: trung bình frame theo file, sau đó trung bình đồng trọng số 28 file theo nhãn.
- Quyết định: khoảng cách Euclidean nhỏ nhất tới 5 prototype.
- Không dùng normalization hoặc cải tiến.

## Kết quả tổng thể

| Expected | Success | Failed | Correct | Accuracy |
|---:|---:|---:|---:|---:|
| 70 | 70 | 0 | 56 | 80.00% |

## Theo nguyên âm

| Nhãn | Đúng | Accuracy | Nhầm nhiều nhất |
|---|---:|---:|---|
| /a/ | 13/14 | 92.86% | `/o/`: 1 |
| /e/ | 12/14 | 85.71% | `/i/`: 1 và `/o/`: 1 |
| /i/ | 11/14 | 78.57% | `/u/`: 2 |
| /o/ | 8/14 | 57.14% | `/a/`: 5 |
| /u/ | 12/14 | 85.71% | `/o/`: 2 |

Lớp yếu nhất là `/o/`; 5/14 mẫu `/o/` bị nhận dạng thành `/a/`. Đây là mốc đối chứng cho K-means K=2..5 ở giai đoạn tiếp theo.

## Tái lập

Một run tái lập tạm thời cho cùng 56/70; SHA-256 của `prototypes.npy` và `predictions.csv` trùng hoàn toàn. Run tạm đã được xóa sau hậu kiểm để cây kết quả chỉ giữ một baseline chính thức.

```powershell
.\.venv\Scripts\python.exe assignments\bt2\run.py --project-root . --run-id baseline_v1
```
