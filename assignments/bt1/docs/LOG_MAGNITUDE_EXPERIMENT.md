# BT1 - Thử nghiệm log magnitude

## Mục tiêu

Thử `log1p(|FFT|)` độc lập với L2 để biết riêng phép nén biên độ có cải thiện baseline hay không. Cấu hình đối chứng dùng FFT512, `magnitude_transform=log1p` và `normalization=none`.

## Quy trình và kết quả

Chỉ 28 speaker train được chia thành 5 fold theo `speaker_id`; không dùng 14 speaker test để chọn phương án.

| Cấu hình | Mean | Std | Min | Max |
|---|---:|---:|---:|---:|
| linear + none | 69.07% | 5.82% | 63.33% | 76.67% |
| log1p + none | 81.87% | 12.96% | 64.00% | 96.67% |
| linear + L2 | 86.53% | 6.71% | 76.67% | 93.33% |

`log1p` đơn lẻ tăng 12.80 điểm phần trăm so với baseline validation, nhưng vẫn thấp hơn L2 4.67 điểm và có độ lệch chuẩn lớn hơn. Do đó cấu hình này không được chạy trên test chính thức.

## Tái lập

```powershell
.\.venv\Scripts\python.exe assignments\bt1\validation.py --project-root . --n-fft 512 --magnitude-transform log1p --normalization none --run-id validation_log_none_512
```

Bằng chứng đầy đủ nằm trong `assignments/bt1/results/validation_log_none_512/`.

## Kết hợp log1p với L2

Sau thí nghiệm đơn lẻ, cấu hình `log1p + L2` được đánh giá bằng cùng 5 fold trước khi chạy test:

| Cấu hình | Mean | Std | Min | Max |
|---|---:|---:|---:|---:|
| linear + L2 | 86.53% | 6.71% | 76.67% | 93.33% |
| log1p + L2 | **92.00%** | **4.69%** | **86.67%** | 96.67% |

Vì cấu hình kết hợp thắng validation, nó được huấn luyện lại bằng đủ 28 speaker train rồi đánh giá trên 14 speaker test:

| N_FFT | L2 | log1p + L2 | Thay đổi |
|---:|---:|---:|---:|
| 512 | 61/70 (87.14%) | **63/70 (90.00%)** | +2 file |
| 1024 | 61/70 (87.14%) | **63/70 (90.00%)** | +2 file |
| 2048 | 61/70 (87.14%) | **63/70 (90.00%)** | +2 file |

Không có file train hoặc test bị lỗi. Với FFT512, `/u/` tăng từ 12 lên 14 mẫu đúng và `/o/` tăng từ 12 lên 13; `/e/` giảm từ 13 xuống 12; `/a/` và `/i/` giữ nguyên lần lượt 13 và 11 mẫu đúng.

Lệnh tái lập cấu hình kết hợp:

```powershell
.\.venv\Scripts\python.exe assignments\bt1\validation.py --project-root . --n-fft 512 --magnitude-transform log1p --normalization l2 --run-id validation_log_l2_512
.\.venv\Scripts\python.exe assignments\bt1\run.py --project-root . --magnitude-transform log1p --normalization l2 --run-id log_l2_v1
```

Bằng chứng nằm trong `assignments/bt1/results/validation_log_l2_512/` và `assignments/bt1/results/log_l2_v1/`.
