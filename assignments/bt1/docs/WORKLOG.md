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

## 04/12/2026 - Thử nghiệm pre-emphasis

- Giả thuyết: pre-emphasis giảm ảnh hưởng phổ thấp và làm nổi vùng formant cao, có thể giảm nhầm `/i/ -> /u/`.
- Thay đổi: thêm hàm `pre_emphasize`, cấu hình/CLI `--pre-emphasis`; mặc định `0.0` để giữ nguyên mọi run cũ.
- Vị trí áp dụng: sau endpoint và lấy 1/3 giữa, trước framing/Hamming/FFT; do đó endpoint không thay đổi.
- Test sau triển khai: `30 passed in 11.55s`.
- Validation cùng FFT512, `log1p + L2`: alpha 0.95 và 0.97 đều đạt mean 87.73%, std 4.18%, min 83.33%, max 93.33%.
- Mốc không pre-emphasis: mean 92.00%, std 4.69%.
- Chạy lại alpha 0 bằng code mới tái lập đúng 92.00%, xác nhận backward compatibility.
- Theo lớp: `/i/` giữ nguyên 26/28; `/o/` tăng 1 nhưng `/a/` giảm 2, `/e/` giảm 4 và `/u/` giảm 1.
- Quyết định: pre-emphasis không thắng validation, không chạy test chính thức; candidate tốt nhất vẫn là `log1p + L2`, alpha 0.
- Kết quả: ba run `validation_preemphasis_000/095/097_log_l2_512` dưới `results/bt1/`.

## 04/12/2026 - Thử nghiệm frequency smoothing

- Giả thuyết: moving average theo tần số làm giảm nhạy với vị trí harmonic và giúp mô tả bao phổ `/i/` tốt hơn.
- Thay đổi: thêm `smooth_frequency_bins` và CLI/config `--frequency-smoothing-bins`; mặc định 1 giữ nguyên pipeline cũ.
- Validation FFT512, pre-emphasis 0, `log1p + L2`: 1/3/5 bin đều đạt mean 92.00%; 5 bin có std thấp hơn 3.30% so với 4.69%.
- Tổng prediction validation và kết quả từng nhãn không đổi; 5 bin chỉ hoán đổi hai mẫu `/i/` giữa các fold.
- Theo tie-break, 5 bin được chạy test đủ FFT512/1024/2048.
- Test: FFT512 62/70 = 88.57%; FFT1024 và 2048 cùng 63/70 = 90.00%; failed=0.
- Smoothing không sửa mẫu `/i/`; ở FFT512 làm `test/35MMQ/e` đổi từ đúng `/e/` thành `/u/`.
- Quyết định: smoothing cố định 3/5 bin không tạo cải thiện accuracy; giữ candidate đơn giản `log1p + L2`, smoothing 1.
- Kết quả nằm trong `results/bt1/validation_smoothing_1/3/5_log_l2_512/` và `results/bt1/smoothing5_log_l2_v1/`.

## Mẫu ghi lần làm việc tiếp theo

## 09/12/2026 - Minh họa không gian FFT hai chiều

- Lệnh: `.\.venv\Scripts\python.exe assignments\bt1\visualize_2d.py`.
- Dùng config run `log_l2_v1`, tái trích 140 vector file train; vẽ FFT bin 16 (500 Hz) và 48 (1500 Hz), cùng năm prototype FFT512.
- Xuất PNG và CSV tọa độ trong `docs/assets/`; không thay đổi model, prediction hay accuracy.
- Hai chiều được cố định trước và chỉ minh họa phép chiếu của vector 512 chiều.

- Thời gian:
- Commit trước khi chạy:
- Mục tiêu:
- Lệnh đã chạy:
- Kết quả:
- Vấn đề phát hiện:
- Thay đổi thực hiện:
- Việc tiếp theo:

## 10/12/2026 - Chuyển nơi lưu các run BT1

- Kết quả run BT1 được đưa từ `results/bt1/` vào `assignments/bt1/results/`; cấu hình mặc định của `run.py`, `validation.py` và script minh họa 2D đã đổi theo đường dẫn mới.
- Chỉ giữ các run có dự đoán riêng hoặc bằng chứng validation cần thiết. Các cặp trùng được so theo từng `sample_id`, dự đoán, Đúng/Sai và trạng thái; danh sách nằm ở `../results/README.md`.
- Các dòng cũ của nhật ký giữ nguyên để thể hiện đường dẫn tại thời điểm từng thí nghiệm được chạy.

## 10/12/2026 - Hình kết quả cho từng phiên bản BT1

- Lệnh: `.\.venv\Scripts\python.exe assignments\bt1\plot_results.py`.
- Từ CSV/JSON của 4 run test, tạo hình gồm năm vector FFT, accuracy theo N_FFT, confusion matrix và bảng đúng/sai của 14 người test.
- Từ 5 run validation giữ lại, tạo biểu đồ từng fold và một hình so sánh chung; các hình này ghi rõ là train-only validation.
- Thêm hình waveform và vùng 1/3 giữa từ một prediction baseline đã lưu. Không huấn luyện hay thay đổi prediction.
