# BT1 - các run đã giữ lại

Mỗi thư mục con là một run có kết quả dự đoán riêng hoặc là bằng chứng validation cần thiết. Lệnh `run.py` và `validation.py` mặc định ghi vào thư mục này, mỗi lần chạy bằng một `run_id` mới.

| Run | Loại | Kết quả |
|---|---|---|
| `baseline_v1` | Test FFT tuyến tính | 56/70 = 80,00% ở cả ba N_FFT |
| `l2_v1` | Test FFT + L2 | 61/70 = 87,14% ở cả ba N_FFT |
| `log_l2_v1` | Test FFT + log1p + L2 | 63/70 = 90,00% ở cả ba N_FFT |
| `smoothing5_log_l2_v1` | Test thêm smoothing 5 bin | 62/70 ở FFT512; 63/70 ở FFT1024/2048 |
| `validation_l2_comparison_512` | Train-only validation | So sánh không chuẩn hóa và L2 |
| `validation_log_none_512` | Train-only validation | log1p không L2 |
| `validation_log_l2_512` | Train-only validation | log1p + L2, đối chứng chính |
| `validation_preemphasis_095_log_l2_512` | Train-only validation | pre-emphasis 0,95 |
| `validation_smoothing_5_log_l2_512` | Train-only validation | smoothing 5 bin; dự đoán khác đối chứng |

Các run cũ sau không được chuyển vì kết quả dự đoán trùng bản đã giữ: `reproducibility_512` trùng `baseline_v1/fft_512`; `validation_preemphasis_000_log_l2_512` và `validation_smoothing_1_log_l2_512` trùng `validation_log_l2_512`; `validation_preemphasis_097_log_l2_512` trùng `validation_preemphasis_095_log_l2_512`; `validation_smoothing_3_log_l2_512` trùng `validation_log_l2_512`. So sánh trùng dựa trên từng cặp `sample_id`, nhãn dự đoán, Đúng/Sai và trạng thái, không chỉ dựa trên accuracy. Cấu hình và kết luận của các thử nghiệm bị lược vẫn được ghi trong `../docs/`.

Hai run có cùng accuracy vẫn được giữ nếu dự đoán từng file khác nhau. Vì vậy `smoothing5_log_l2_v1` vẫn có giá trị đối chiếu với `log_l2_v1`.

Hình trình bày được tạo lại bằng `python assignments/bt1/plot_results.py`. Mỗi run có thư mục `slide_figures/`; hai hình tổng hợp `version_comparison.png` và `validation_comparison.png` nằm ngay tại đây. `baseline_v1/slide_figures/segmentation_example.png` minh họa phân đoạn STE dùng chung trước bước trích FFT.
