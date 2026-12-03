# BT1 Worklog

## 03/12/2026 - Khởi tạo phạm vi BT1

- Mục tiêu: gom toàn bộ phần riêng BT1 vào `assignments/bt1/`.
- Trạng thái: scaffold sẵn sàng, thuật toán chưa triển khai.
- Dataset: dùng chung split chính thức 140 train/70 test.
- Việc tiếp theo: viết test baseline và triển khai FFT 512 cho một file train.

## 03/12/2026 - Triển khai và chạy baseline BT1

- Commit trước khi chạy: `ff04d19` trên `main`; branch `feature/bt1-duong` được rebase trước khi sửa.
- Mục tiêu: hoàn thành đúng đề với full FFT 512/1024/2048, trung bình hai tầng và Euclidean; chưa tối ưu.
- Thay đổi: triển khai `pipeline.py`, CLI `run.py`, 6 test BT1, xuất config/environment/manifest/prediction/metrics/prototype/confusion matrix và log.
- Lệnh test BT1: `.\.venv\Scripts\python.exe -m pytest assignments\bt1\tests -q`.
- Kết quả test BT1: `6 passed in 5.32s`.
- Lệnh test toàn dự án: `.\.venv\Scripts\python.exe -m pytest -q`.
- Kết quả toàn dự án trước full run: `23 passed in 16.67s`.
- Lệnh thực nghiệm: `.\.venv\Scripts\python.exe assignments\bt1\run.py --project-root .`.
- Run ID ban đầu `20261203_223614`, sau đó chuẩn hóa tên thư mục thành `baseline_v1` để quản lý phiên bản rõ ràng.
- Dataset: 140 train, 70 test; mọi nhãn có 28 train và 14 test.
- Kết quả: FFT512 = 80%, FFT1024 = 80%, FFT2048 = 80%; mỗi cấu hình đúng 56/70 và failed=0.
- Tie-break đã khai báo trước: khi accuracy bằng nhau, chọn mô hình đơn giản hơn; do đó confusion matrix báo cáo dùng FFT512.
- File sai nhiều nhất theo nhãn thật: `/u/` có 5/14 mẫu bị nhầm thành `/i/`.
- Vấn đề phát hiện: branch BT1 ban đầu chưa có layout mới; một lệnh PowerShell hậu kiểm có lỗi cú pháp. Cả hai được ghi trong `ERRORS.md`.
- Kiểm tra tái lập: chạy lại FFT512 với run ID `reproducibility_512`; `predictions.csv` và `prototypes.npy` có SHA-256 trùng hoàn toàn với baseline.
- Việc tiếp theo: review code/kết quả, commit baseline và chỉ thử cải tiến khi có giả thuyết cùng đối chứng rõ ràng.

## 03/12/2026 - Thử nghiệm L2 normalization

- Commit xuất phát: `c455ffc` đã push trên `feature/bt1-duong`.
- Giả thuyết: chuẩn hóa độ dài vector FFT giúp giảm ảnh hưởng loudness giữa người nói.
- Thay đổi: thêm `l2_normalize`, tùy chọn CLI `--normalization l2` và `validation.py`; cấu hình mặc định vẫn là `none`.
- Test sau thay đổi: `25 passed in 7.94s`.
- Validation: FFT512, 5-fold GroupKFold theo speaker trên 28 người train, không dùng 14 người test để chọn.
- Baseline validation: mean 69.07%, std 5.82%, min 63.33%, max 76.67%.
- L2 validation: mean 86.53%, std 6.71%, min 76.67%, max 93.33%.
- Quyết định validation: L2 thắng rõ, đủ điều kiện chạy test chính thức.
- Test run: `l2_v1`, đủ FFT512/1024/2048.
- Test result: cả ba FFT đạt 61/70 = 87.14%, failed=0; tăng 5 file đúng và 7.14 điểm phần trăm so với baseline.
- Trade-off theo nhãn: `/a/` +1, `/e/` +1, `/o/` +2, `/u/` +3, nhưng `/i/` -2.
- Lỗi `/u/ -> /i/` giảm từ 5 xuống 2; lỗi `/i/ -> /u/` tăng từ 1 lên 3.
- Việc tiếp theo: quyết định có đặt L2 làm cấu hình mặc định hay giữ như candidate; không thử thêm biến đổi trên test.

## 03/12/2026 - Chuẩn hóa cây kết quả BT1

- Mục tiêu: mọi baseline, validation và cải tiến BT1 nằm duy nhất dưới `results/bt1/`.
- Đổi `results/bt1/20261203_223614` thành `results/bt1/baseline_v1`.
- Chuyển `results/bt1_validation/l2_comparison_512` thành `results/bt1/validation_l2_comparison_512`.
- Xóa thư mục rỗng `results/bt1_validation`.
- Đổi output mặc định của `validation.py` thành `results/bt1`.
- Kết quả: không còn folder BT1 nằm ngoài `results/bt1/`.

## 03/12/2026 - Thử nghiệm log1p magnitude không dùng L2

- Giả thuyết: `log1p(|FFT|)` nén các đỉnh phổ lớn, giúp khoảng cách Euclidean chú ý hơn đến hình dạng phổ.
- Thay đổi: thêm `magnitude_transform: linear|log1p` vào pipeline, CLI và validation; mặc định vẫn là `linear`.
- Đối chứng E2: `log1p + normalization=none`, FFT512, cùng 5-fold GroupKFold theo speaker trên 28 người train.
- Lệnh: `.\.venv\Scripts\python.exe assignments\bt1\validation.py --project-root . --n-fft 512 --magnitude-transform log1p --normalization none --run-id validation_log_none_512`.
- Test sau thay đổi: `28 passed in 12.66s`.
- Validation E2: mean 81.87%, std 12.96%, min 64.00%, max 96.67%.
- So sánh: cao hơn baseline `linear + none` 69.07%, nhưng thấp hơn `linear + l2` 86.53% và biến thiên lớn hơn.
- Quyết định: không chạy E2 trên 70 file test vì không thắng candidate đã chọn bằng validation; chưa thử kết hợp `log1p + l2`.
- Kết quả lưu tại `results/bt1/validation_log_none_512/`.

## 03/12/2026 - Kết hợp log1p magnitude với L2

- Cấu hình: `magnitude_transform=log1p`, `normalization=l2`, FFT512 trên cùng 5-fold GroupKFold train-only.
- Validation: mean 92.00%, std 4.69%, min 86.67%, max 96.67%; cao hơn `linear + L2` 5.47 điểm phần trăm.
- Vì thắng validation, cấu hình được fit lại bằng đủ 28 speaker train và chạy test chính thức với FFT512/1024/2048.
- Test run `log_l2_v1`: cả ba FFT đạt 63/70 = 90.00%, failed=0; tăng 2 file đúng so với `l2_v1`.
- Theo nhãn ở FFT512: `/a/` 13, `/e/` 12, `/i/` 11, `/o/` 13, `/u/` 14 mẫu đúng.
- Kết quả lưu tại `results/bt1/validation_log_l2_512/` và `results/bt1/log_l2_v1/`.
- Cấu hình mặc định vẫn là baseline `linear + none`; candidate tốt nhất phải được gọi rõ bằng hai tùy chọn CLI.

## Mẫu ghi lần làm việc tiếp theo

- Thời gian:
- Commit trước khi chạy:
- Mục tiêu:
- Lệnh đã chạy:
- Kết quả:
- Vấn đề phát hiện:
- Thay đổi thực hiện:
- Việc tiếp theo:
