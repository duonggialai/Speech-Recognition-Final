# BT1 Baseline Results

Nguồn: lần chạy thật `assignments/bt1/results/baseline_v1` ngày 03/12/2026. Baseline không dùng normalization, pre-emphasis hoặc tuning trên test.

## Dataset và pipeline

- Train: 28 speaker, 140 WAV, 28 file cho mỗi nguyên âm.
- Test: 14 speaker, 70 WAV, 14 file cho mỗi nguyên âm.
- Endpoint: short-time energy baseline Stage 1.
- Stable region: 1/3 giữa đoạn tiếng nói.
- Frame/hop/window: 25 ms / 10 ms / Hamming.
- Feature: full magnitude FFT 512/1024/2048.
- Model: trung bình frame theo file, sau đó trung bình 28 file theo nhãn.
- Decision: khoảng cách Euclidean nhỏ nhất tới 5 prototype.

## Kết quả

| N_FFT | Correct | Expected | Failed | Accuracy |
|---:|---:|---:|---:|---:|
| 512 | 56 | 70 | 0 | 80.00% |
| 1024 | 56 | 70 | 0 | 80.00% |
| 2048 | 56 | 70 | 0 | 80.00% |

Ba cấu hình bằng nhau; quy tắc tie-break chọn FFT512 vì đơn giản hơn.

## Chi tiết FFT512

| Nhãn thật | Đúng | Tổng | Accuracy | Nhầm nhiều nhất |
|---|---:|---:|---:|---|
| /a/ | 12 | 14 | 85.71% | 1 sang /i/, 1 sang /o/ |
| /e/ | 12 | 14 | 85.71% | 2 sang /o/ |
| /i/ | 13 | 14 | 92.86% | 1 sang /u/ |
| /o/ | 10 | 14 | 71.43% | 2 sang /a/, 2 sang /e/ |
| /u/ | 9 | 14 | 64.29% | 5 sang /i/ |

- Nhận dạng tốt nhất: `/i/`, 13/14.
- Nhận dạng thấp nhất: `/u/`, 9/14.
- Lỗi nổi bật nhất: `/u/ -> /i/`, 5 file.
- Không có file endpoint/feature/prediction thất bại.
- Lần chạy lại FFT512 cho prediction và prototype có SHA-256 trùng baseline, xác nhận pipeline tái lập được.

## Hình chọn lọc

- `assets/accuracy_by_fft.png`
- `assets/best_confusion_matrix.png`
- `assets/prototypes_fft512.png`

Full FFT của tín hiệu thực có tính đối xứng; hai nửa của đồ thị prototype phản chiếu nhau là kết quả kỳ vọng, không phải lỗi pipeline.
