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
- Run ID: `20261203_223614`.
- Dataset: 140 train, 70 test; mọi nhãn có 28 train và 14 test.
- Kết quả: FFT512 = 80%, FFT1024 = 80%, FFT2048 = 80%; mỗi cấu hình đúng 56/70 và failed=0.
- Tie-break đã khai báo trước: khi accuracy bằng nhau, chọn mô hình đơn giản hơn; do đó confusion matrix báo cáo dùng FFT512.
- File sai nhiều nhất theo nhãn thật: `/u/` có 5/14 mẫu bị nhầm thành `/i/`.
- Vấn đề phát hiện: branch BT1 ban đầu chưa có layout mới; một lệnh PowerShell hậu kiểm có lỗi cú pháp. Cả hai được ghi trong `ERRORS.md`.
- Kiểm tra tái lập: chạy lại FFT512 với run ID `reproducibility_512`; `predictions.csv` và `prototypes.npy` có SHA-256 trùng hoàn toàn với baseline.
- Việc tiếp theo: review code/kết quả, commit baseline và chỉ thử cải tiến khi có giả thuyết cùng đối chứng rõ ràng.

## Mẫu ghi lần làm việc tiếp theo

- Thời gian:
- Commit trước khi chạy:
- Mục tiêu:
- Lệnh đã chạy:
- Kết quả:
- Vấn đề phát hiện:
- Thay đổi thực hiện:
- Việc tiếp theo:
