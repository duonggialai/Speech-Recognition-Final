# BT1 - Thử nghiệm pre-emphasis

## Mục tiêu

Kiểm tra liệu bộ lọc `y[n] = x[n] - alpha*x[n-1]` có giảm ảnh hưởng tần số thấp và cải thiện phân biệt `/i/` với `/u/` hay không. Pre-emphasis được áp dụng sau endpoint và sau khi chọn 1/3 giữa, nên biên tiếng nói không thay đổi.

## Thiết kế

- Dữ liệu lựa chọn: chỉ 28 speaker train.
- Split: cùng 5-fold GroupKFold theo `speaker_id`, seed 42.
- FFT: 512.
- Cấu hình giữ cố định: `log1p + L2`.
- So sánh: `alpha = 0`, `0.95`, `0.97`.
- Mốc đối chứng: `alpha=0` đạt 92.00% validation.

## Kết quả validation

| Alpha | Mean | Std | Min | Max |
|---:|---:|---:|---:|---:|
| 0.00 | **92.00%** | 4.69% | 86.67% | 96.67% |
| 0.95 | 87.73% | **4.18%** | 83.33% | 93.33% |
| 0.97 | 87.73% | **4.18%** | 83.33% | 93.33% |

Hai hệ số `0.95` và `0.97` tạo cùng prediction trên 140 mẫu validation.

## Theo nguyên âm trên toàn bộ prediction validation

| Alpha | /a/ | /e/ | /i/ | /o/ | /u/ |
|---:|---:|---:|---:|---:|---:|
| 0.00 | 25/28 | 24/28 | 26/28 | 26/28 | 28/28 |
| 0.95 | 23/28 | 20/28 | 26/28 | 27/28 | 27/28 |
| 0.97 | 23/28 | 20/28 | 26/28 | 27/28 | 27/28 |

Pre-emphasis không cải thiện `/i/`, chỉ tăng `/o/` một mẫu nhưng làm giảm `/a/`, `/e/` và `/u/`. Do đó không chạy hai cấu hình này trên 70 file test và tiếp tục giữ `log1p + L2`, không pre-emphasis, làm candidate tốt nhất.

## Lệnh tái lập

```powershell
.\.venv\Scripts\python.exe assignments\bt1\validation.py --project-root . --n-fft 512 --pre-emphasis 0 --magnitude-transform log1p --normalization l2 --run-id validation_preemphasis_000_log_l2_512
.\.venv\Scripts\python.exe assignments\bt1\validation.py --project-root . --n-fft 512 --pre-emphasis 0.95 --magnitude-transform log1p --normalization l2 --run-id validation_preemphasis_095_log_l2_512
.\.venv\Scripts\python.exe assignments\bt1\validation.py --project-root . --n-fft 512 --pre-emphasis 0.97 --magnitude-transform log1p --normalization l2 --run-id validation_preemphasis_097_log_l2_512
```

Bằng chứng prediction của `alpha=0` nằm trong `validation_log_l2_512/`; `alpha=0.95` nằm trong `validation_preemphasis_095_log_l2_512/`. Run `alpha=0.97` cho cùng dự đoán như `0.95`, nên chỉ giữ một bản kết quả. Các số liệu của cả ba cấu hình vẫn được ghi trong bảng trên.
