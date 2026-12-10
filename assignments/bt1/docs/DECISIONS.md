# BT1 Decision Log

## BT1-D001 - Baseline bám đúng đề trước khi cải tiến

- Quyết định: dùng endpoint/framing Stage 1, vùng 1/3 giữa, Hamming, full magnitude FFT 512/1024/2048, trung bình hai tầng và Euclidean.
- Lý do: tạo baseline tái lập đúng yêu cầu trước khi thử cải tiến.
- Normalization: chưa dùng.
- Trạng thái: ACCEPTED.

## BT1-D002 - Chính sách lỗi train/test

- Quyết định: nếu bất kỳ file train nào lỗi thì dừng cấu hình và xuất `train_failures.csv`; file test lỗi vẫn tạo prediction với `status=error` và tính là sai.
- Lý do: không âm thầm giảm dữ liệu train hoặc tăng accuracy bằng cách bỏ file test.
- Bằng chứng: baseline có train 140/140, test 70/70 và failed=0.
- Trạng thái: ACCEPTED.

## BT1-D003 - Tie-break khi ba FFT có cùng accuracy

- Quyết định: ưu tiên `N_FFT` nhỏ hơn khi accuracy bằng nhau.
- Lý do: chọn cấu hình đơn giản hơn, đồng thời khai báo quy tắc trước khi diễn giải kết quả.
- Bằng chứng: run `baseline_v1` cho 80% ở cả 512/1024/2048; FFT512 được chọn để xuất confusion matrix tốt nhất.
- Trạng thái: ACCEPTED.

## BT1-D004 - Lưu full FFT và giải thích tính đối xứng

- Quyết định: prototype giữ đủ `N_FFT` phần tử và đồ thị dùng toàn bộ trục 0-16 kHz.
- Lý do: bám số chiều trong đề; phổ của tín hiệu thực đối xứng quanh Nyquist nên hình có hai nửa phản chiếu.
- Phương án chưa dùng: rFFT một phía.
- Trạng thái: ACCEPTED.

## Mẫu quyết định tiếp theo

- Mã quyết định:
- Bối cảnh:
- Các phương án:
- Quyết định:
- Lý do:
- Bằng chứng/run liên quan:
- Trạng thái:

## BT1-D005 - L2 được chọn bằng train-only validation

- Giả thuyết: loại bỏ scale tổng của vector phổ sẽ giảm ảnh hưởng âm lượng người nói.
- So sánh: `none` và `l2` với cùng FFT512, cùng 5 fold speaker trên 28 người train.
- Validation mean: 69.07% (`none`) so với 86.53% (`l2`).
- Test sau khi khóa lựa chọn: 80.00% lên 87.14%.
- Trade-off: tổng thể tăng 5 file đúng nhưng `/i/` giảm 2 file; `/u/` tăng 3 file.
- Cấu hình mặc định: chưa đổi, vẫn `none` để bảo toàn baseline và yêu cầu người dùng quyết định chính thức.
- Trạng thái: VALIDATED_CANDIDATE.

## BT1-D006 - Không đưa log1p đơn lẻ vào test chính thức

- Giả thuyết: nén phổ bằng `log1p` có thể giảm ảnh hưởng của các bin biên độ rất lớn mà không cần L2.
- So sánh train-only: `linear + none` 69.07%, `log1p + none` 81.87%, `linear + l2` 86.53% mean accuracy.
- Quyết định: giữ kết quả `log1p + none` ở mức validation và không chạy trên test vì chưa vượt `linear + l2`.
- Lý do: test không được dùng để lựa chọn hoặc tiếp tục tối ưu cấu hình.
- Bằng chứng: `assignments/bt1/results/validation_log_none_512/`.
- Trạng thái: REJECTED_AS_FINAL_CANDIDATE.

## BT1-D007 - Chọn log1p kết hợp L2 bằng validation

- So sánh train-only: `linear + L2` đạt 86.53%, `log1p + L2` đạt 92.00% mean accuracy.
- Quyết định: chọn cấu hình kết hợp, fit lại trên đủ 28 speaker train rồi chạy test.
- Test: 63/70 = 90.00% cho cả FFT512/1024/2048, tăng 2 file đúng so với L2 đơn lẻ.
- Tie-break: ba FFT bằng nhau nên tiếp tục chọn FFT512 theo BT1-D003.
- Cấu hình mặc định: vẫn giữ baseline để các kết quả cũ tái lập; candidate dùng CLI `--magnitude-transform log1p --normalization l2`.
- Trạng thái: VALIDATED_CANDIDATE.

## BT1-D008 - Không chọn pre-emphasis 0.95/0.97

- Giả thuyết: nhấn tương đối vùng tần số cao có thể cải thiện phân biệt `/i/–/u/`.
- So sánh train-only: alpha 0 đạt 92.00%; alpha 0.95 và 0.97 cùng đạt 87.73% mean accuracy.
- Phân tích lớp: `/i/` không đổi 26/28, trong khi `/a/`, `/e/` và `/u/` giảm.
- Quyết định: giữ khả năng cấu hình pre-emphasis để tái lập thí nghiệm nhưng mặc định bằng 0; không chạy các candidate thua validation trên test.
- Bằng chứng: `docs/PREEMPHASIS_EXPERIMENT.md` và hai run validation tương ứng.
- Trạng thái: REJECTED_AS_FINAL_CANDIDATE.

## BT1-D009 - Không chọn smoothing cố định 3/5 bin

- Giả thuyết: làm mượt harmonic sẽ giúp phân biệt `/i/–/u/`.
- Validation: 1/3/5 bin cùng mean 92.00%; 5 bin giảm std từ 4.69% xuống 3.30% nhưng không tăng tổng số mẫu đúng hoặc recall `/i/`.
- Test của 5 bin theo tie-break: FFT512 giảm một mẫu; FFT1024/2048 không đổi prediction và vẫn 90.00%.
- Quyết định: không xem smoothing cố định theo số bin là cải tiến accuracy; giữ mặc định 1 bin và candidate hiện tại `log1p + L2`.
- Bằng chứng: `docs/SPECTRAL_SMOOTHING_EXPERIMENT.md`.
- Trạng thái: REJECTED_AS_FINAL_CANDIDATE.
