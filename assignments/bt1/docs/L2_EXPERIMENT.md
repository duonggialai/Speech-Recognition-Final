# BT1 L2 Normalization Experiment

Mục tiêu: kiểm tra giả thuyết khác biệt loudness giữa người nói làm Euclidean trên magnitude FFT thô kém ổn định. L2 được áp dụng cho vector từng file và chuẩn hóa lại prototype sau trung bình lớp.

## Quy trình lựa chọn không dùng test

- Dữ liệu lựa chọn: chỉ 28 speaker train.
- Split: 5-fold GroupKFold theo `speaker_id`.
- FFT: 512 để so sánh normalization với chi phí thấp nhất.
- Mọi fold tạo prototype chỉ từ speaker train-fold.

| Normalization | Mean accuracy | Std | Min | Max |
|---|---:|---:|---:|---:|
| none | 69.07% | 5.82% | 63.33% | 76.67% |
| l2 | 86.53% | 6.71% | 76.67% | 93.33% |

L2 tăng mean validation 17.47 điểm phần trăm nên được chọn trước khi chạy test chính thức.

## Kết quả test sau khi khóa lựa chọn

| N_FFT | Baseline | L2 | Chênh lệch |
|---:|---:|---:|---:|
| 512 | 56/70 (80.00%) | 61/70 (87.14%) | +5 file, +7.14 điểm % |
| 1024 | 56/70 (80.00%) | 61/70 (87.14%) | +5 file, +7.14 điểm % |
| 2048 | 56/70 (80.00%) | 61/70 (87.14%) | +5 file, +7.14 điểm % |

Không có file xử lý thất bại ở baseline hoặc L2.

## Thay đổi theo nguyên âm, FFT512

| Nhãn | Baseline | L2 | Thay đổi |
|---|---:|---:|---:|
| /a/ | 12/14 | 13/14 | +1 |
| /e/ | 12/14 | 13/14 | +1 |
| /i/ | 13/14 | 11/14 | -2 |
| /o/ | 10/14 | 12/14 | +2 |
| /u/ | 9/14 | 12/14 | +3 |

L2 cải thiện mạnh `/u/` và `/o/`, nhưng làm tăng nhầm lẫn `/i/ -> /u/`. Tổng số đúng vẫn tăng từ 56 lên 61.

## Kết luận

L2 là candidate hợp lệ vì cải thiện cả validation train-only và test sau khi lựa chọn. Nó vẫn giữ nguyên số chiều FFT, hai tầng trung bình, 5 prototype và quyết định Euclidean. Cấu hình mặc định chưa được đổi để baseline tiếp tục tái lập bằng lệnh cũ.

## Lệnh tái lập

```powershell
.\.venv\Scripts\python.exe assignments\bt1\validation.py --n-fft 512
.\.venv\Scripts\python.exe assignments\bt1\run.py --normalization l2
```

Mọi output của hai lệnh đều nằm dưới `results/bt1/<run_id>/`; không tạo output BT1 ngang hàng với thư mục `results/bt1`.
