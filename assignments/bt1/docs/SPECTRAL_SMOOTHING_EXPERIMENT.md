# BT1 - Thử nghiệm frequency smoothing

## Mục tiêu

Làm mượt `log1p` magnitude theo trục tần số để giảm nhạy với vị trí harmonic của từng speaker, trong khi vẫn giữ nguyên vector full FFT `N_FFT` chiều. Moving average vòng được áp dụng cho từng frame sau `log1p` và trước trung bình thời gian.

## Thiết kế validation

- Dữ liệu: chỉ 28 speaker train.
- Split: cùng 5-fold GroupKFold theo `speaker_id`, seed 42.
- FFT: 512.
- Giữ cố định: pre-emphasis 0, `log1p + L2`.
- So sánh: 1 bin (không smoothing), 3 bin và 5 bin.

| Smooth bins | Bề rộng xấp xỉ ở FFT512 | Mean | Std | Min | Max |
|---:|---:|---:|---:|---:|---:|
| 1 | 31 Hz | **92.00%** | 4.69% | 86.67% | 96.67% |
| 3 | 94 Hz | **92.00%** | 4.69% | 86.67% | 96.67% |
| 5 | 156 Hz | **92.00%** | **3.30%** | **88.00%** | 96.67% |

Ba cấu hình đều đúng 129/140 prediction validation và có cùng kết quả theo nhãn: `/a/` 25, `/e/` 24, `/i/` 26, `/o/` 26, `/u/` 28. Smoothing 5 bin chỉ hoán đổi kết quả của hai mẫu `/i/` giữa các fold, nên std thấp hơn nhưng không tăng số mẫu đúng.

Theo tie-break đã khai báo, 5 bin được đưa vào test vì mean bằng nhau và std thấp hơn.

## Kết quả test smoothing 5 bin

| N_FFT | Không smoothing | Smoothing 5 bin | Thay đổi |
|---:|---:|---:|---:|
| 512 | 63/70 (90.00%) | 62/70 (88.57%) | -1 file |
| 1024 | 63/70 (90.00%) | 63/70 (90.00%) | Không đổi |
| 2048 | 63/70 (90.00%) | 63/70 (90.00%) | Không đổi |

Ở FFT512, `test/35MMQ/e` đổi từ dự đoán đúng `/e/` thành `/u/`; không mẫu `/i/` nào được sửa. Ở FFT1024/2048, toàn bộ prediction giống cấu hình không smoothing vì cùng 5 bin tương ứng với bề rộng Hz nhỏ hơn.

## Kết luận

Smoothing cố định 3/5 bin không tăng accuracy và không giải quyết nhầm `/i/ -> /u/`. Cấu hình chính vẫn là `log1p + L2`, smoothing 1 bin. Tùy chọn smoothing được giữ để tái lập thí nghiệm, mặc định bằng 1.

## Lệnh tái lập

```powershell
.\.venv\Scripts\python.exe assignments\bt1\validation.py --n-fft 512 --magnitude-transform log1p --frequency-smoothing-bins 1 --normalization l2 --run-id validation_smoothing_1_log_l2_512
.\.venv\Scripts\python.exe assignments\bt1\validation.py --n-fft 512 --magnitude-transform log1p --frequency-smoothing-bins 3 --normalization l2 --run-id validation_smoothing_3_log_l2_512
.\.venv\Scripts\python.exe assignments\bt1\validation.py --n-fft 512 --magnitude-transform log1p --frequency-smoothing-bins 5 --normalization l2 --run-id validation_smoothing_5_log_l2_512
.\.venv\Scripts\python.exe assignments\bt1\run.py --magnitude-transform log1p --frequency-smoothing-bins 5 --normalization l2 --run-id smoothing5_log_l2_v1
```
