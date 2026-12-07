# Nhật ký phát hiện BT3

Các mục giữ ID ổn định để những Stage sau có thể bổ sung hoặc bác bỏ. Run chính: `results/bt3/stage02/stage02_delivery_20261207/`; config: `assignments/bt3/stage02/config.yaml`, thuật toán `bt3-stage02-v1`.

## BT3-S02-01 — 07/12/2026 — Mép file ngắn chứa tiếng nói

- **Trạng thái:** đã kiểm chứng đối với lỗi kỹ thuật Stage 02; chất lượng endpoint chưa có nhãn thủ công.
- **Phạm vi:** 140 WAV train, trọng tâm `train/04MHB/i` (0,495 s).
- **Quan sát:** run đầu `pilot_20261207` xử lý 139/140. Với file trên, RMS mép trung vị 0,00782, nhân 4 thành ngưỡng 0,03128, gần RMS cực đại 0,03175; không có vùng đủ 8 frame liên tiếp. Mép 10% đầu/cuối không thuần nhiễu trong trường hợp này.
- **Thử nghiệm/quyết định:** giới hạn thành phần `4×noise` ở `0,5×quantile90(RMS)` cho mọi file. Run `stage02_delivery_20261207` đạt 140/140. Không thay ngưỡng riêng cho file này.
- **Bằng chứng:** `pilot_20261207/run.log`; `stage02_delivery_20261207/train_sequences.csv`; [hình endpoint](assets/stage02_endpoint_04MHB_i.png).
- **Giải thích khác/giới hạn:** 140/140 có chuỗi không chứng minh biên đúng với nhãn con người. Cần đánh giá thủ công tập mẫu đại diện hoặc so sánh train-fold ở Stage sau.
- **Câu đưa vào báo cáo:** “Giới hạn ảnh hưởng ước lượng nhiễu ở mép đã xử lý trường hợp nguyên âm bắt đầu gần đầu WAV mà vẫn giữ một quy tắc chung.”
- **Phù hợp slide:** cao.

## BT3-S02-02 — 07/12/2026 — Vùng giữa có ít frame hơn rõ rệt

- **Trạng thái:** quan sát định lượng.
- **Phạm vi:** 140 WAV train × 2 vùng, không dùng test.
- **Số liệu:** full_speech trung vị 40 frame (min 22, max 58); stable_third trung vị 11 (min 5, max 17). Stable_third có 35/140 chuỗi T<9, full_speech có 0. Cả hai có 0 chuỗi T<5.
- **Bằng chứng:** `stage02_delivery_20261207/summary.csv`, `region_sequences.csv`, [hình phân bố](assets/stage02_overview.png).
- **Ý nghĩa/giới hạn:** số frame ảnh hưởng lượng dữ liệu theo trạng thái và độ tin cậy delta ở biên; T<9 chỉ là cờ chẩn đoán, không phải điều kiện hợp lệ bắt buộc của HMM. Chưa biết vùng nào cho recognition tốt hơn.
- **Kiểm chứng tiếp:** pilot validation theo speaker ở Stage sau, theo dõi state/mixture occupancy và lỗi số học.
- **Câu đưa vào báo cáo:** “Vùng 1/3 giữa rút chuỗi xuống trung vị 11 frame, nên cần theo dõi chuỗi ngắn khi tăng số trạng thái và mixture.”
- **Phù hợp slide:** cao.

## BT3-S02-03 — 07/12/2026 — Vùng phát âm chiếm phần nhỏ của WAV

- **Trạng thái:** quan sát theo endpoint hiện tại, chưa có nhãn biên thủ công.
- **Phạm vi:** 140 WAV train; `train/27MCM/i` có tỷ lệ thấp nhất trong run.
- **Số liệu:** tỷ lệ độ dài vùng phát âm chưa padding / WAV có trung vị 0,2683, min 0,122, max 0,770. `train/27MCM/i` có tỷ lệ 0,122. Đây là tỷ lệ của thuật toán, không phải ground truth.
- **Bằng chứng:** `stage02_delivery_20261207/summary.json`, `train_sequences.csv`, [hình tổng quan](assets/stage02_overview.png).
- **Giải thích khác/giới hạn:** file dài có thể chứa nhiều khoảng lặng; một số vùng có thể bị cắt thiếu. Cần xem waveform cùng RMS và kiểm tra biên độc lập trước khi kết luận.
- **Kiểm chứng tiếp:** lập tập đánh giá biên thủ công nhỏ từ train, ưu tiên tỷ lệ cực thấp/cao và cờ Stage 01.
- **Câu đưa vào báo cáo:** “Theo endpoint hiện tại, vùng phát âm chưa padding chiếm trung vị khoảng 27% thời lượng WAV.”
- **Phù hợp slide:** trung bình.

## BT3-S02-04 — 07/12/2026 — Hai run cho cùng bảng kết quả

- **Trạng thái:** đã kiểm chứng về tính tái lập số liệu trong cùng môi trường.
- **Phạm vi:** 140 WAV train, run `stage02_final_20261207` và `stage02_repeat_20261207`.
- **Số liệu:** `summary.json`, `train_sequences.csv`, `region_sequences.csv`, `cache_index.csv`, `sample_selection.csv` khớp byte từng file; mỗi run 140/140 thành công và 28 hình. Run delivery chỉ bổ sung `summary.csv` và sửa nhãn colorbar.
- **Bằng chứng:** hai thư mục run trong `results/bt3/stage02/`; lệnh so byte được ghi trong báo cáo Stage 02.
- **Giới hạn:** chưa kiểm tra tái lập xuyên hệ điều hành/phiên bản thư viện; PNG có thể khác metadata/rendering dù bảng số giống.
- **Kiểm chứng tiếp:** chạy lại với môi trường khóa khi tích hợp.
- **Câu đưa vào báo cáo:** “Các bảng chính tái lập byte-for-byte khi chạy lại cùng config và seed trên máy hiện tại.”
- **Phù hợp slide:** thấp.

## BT3-S03-01 — 07/12/2026 — Cap ngưỡng cần thêm kiểm tra tương phản

- **Trạng thái:** đã kiểm chứng kỹ thuật trên tín hiệu tổng hợp; chất lượng biên WAV thật vẫn chưa có nhãn thủ công.
- **Phạm vi:** tín hiệu im lặng, biên độ tĩnh và white noise tổng hợp; 140 WAV train thật, không dùng test. Tập train có tỷ lệ RMS phân vị 90/10 thấp nhất 3,24 tại `train/27MCM/u`.
- **Số liệu/quyết định:** endpoint v1 có thể nhận nền tĩnh vì cap `0,5×P90` luôn dưới RMS nền. Bổ sung điều kiện `P90/P10 >= 2,5` chung, tạo `bt3-stage02-v2` và cache mới. Run `stage02_v2_20261207` vẫn đạt 140/140 train. Test synthetic white noise/constant được từ chối.
- **Bằng chứng:** `assignments/bt3/stage02/pipeline.py`, `stage02/tests/test_pipeline.py`, `results/bt3/stage02/stage02_v2_20261207/summary.json`; run v1 ở `stage02_delivery_20261207/` vẫn giữ nguyên.
- **Giới hạn/giải thích khác:** ngưỡng 2,5 là guard kỹ thuật ban đầu trên train, chưa chứng minh tối ưu cho noise thực tế hay endpoint accuracy.
- **Kiểm chứng tiếp:** gán biên thủ công cho một tập train đại diện, kiểm tra đặc biệt `27MCM/u` và tỷ lệ speech/raw cực trị.
- **Câu báo cáo:** “Một kiểm tra độ tương phản RMS được thêm vào để tránh nhận nền tĩnh là tiếng nói sau khi giới hạn ngưỡng nhiễu mép.” **Slide:** trung bình.

Hai hình cực trị sinh thêm ở Stage 03: `stage03_final_20261207/figures/endpoint_lowest_ratio.png` cho `train/27MCM/i` (0,122), `endpoint_highest_ratio.png` cho `train/04MHB/u` (0,770). Hình tỷ lệ cao cho thấy phần nền/đuôi năng lượng thấp được giữ tới khoảng 0,40 s; cần kiểm tra biên thủ công, không tự kết luận mọi vùng được giữ là nguyên âm.

## BT3-S03-02 — 07/12/2026 — Baseline một fold fit được nhưng nhầm /a/, /e/

- **Trạng thái:** quan sát trên fold 0 cố định, chưa phải hiệu năng CV/test.
- **Phạm vi:** 21 speaker/105 WAV fit và 7 speaker/35 WAV validation của `fold_manifest.csv`, full_speech D13/S3/M1, seed 42.
- **Số liệu:** 29/35 đúng (82,86%). Recall /a/, /e/ đều 4/7; /i/, /o/, /u/ đều 7/7. Các lỗi gồm /a/→/e/ 2, /a/→/i/ 1 và /e/→/i/ 3.
- **Bằng chứng:** `results/bt3/stage03/stage03_final_20261207/metrics.json`, `predictions.csv`, `confusion_matrix.csv`; [hình ma trận](assets/stage03_confusion_fold0.png).
- **Giải thích khác/giới hạn:** 35 file của một fold nhỏ, preprocessing chưa được so vùng, model chưa được chọn; không suy ra test accuracy hay lợi thế GMM-HMM so BT1/BT2.
- **Kiểm chứng tiếp:** Stage 04 pilot train-only giữa hai vùng và normalization theo fold speaker.
- **Câu báo cáo:** “Baseline 13/3/1 trên fold 0 đạt 29/35 validation, với sáu lỗi tập trung ở /a/ và /e/.” **Slide:** cao nếu ghi rõ một fold.

## BT3-S03-03 — 07/12/2026 — EM giảm nhẹ ở /a/ dù model hợp lệ

- **Trạng thái:** đã kiểm chứng từ history/log của hmmlearn; nguyên nhân cụ thể chưa xác định.
- **Phạm vi:** lớp /a/ train fold 0, cả D13/S3/M1 và D39/S5/M3; 21 chuỗi mỗi model.
- **Số liệu:** baseline dừng sau 11 iteration với delta cuối khoảng −0,0222; smoke lớn sau 68 iteration với delta cuối khoảng −0,0104. Các lớp còn lại dừng theo tolerance, không chạm 100 vòng. Covariance vẫn dương hữu hạn, topology hợp lệ.
- **Bằng chứng:** `stage03_final_20261207/em_history.csv`, `diagnostics.csv`, `run.log`; [đường EM baseline](assets/stage03_em_baseline.png), [đường EM lớn](assets/stage03_em_large.png).
- **Giải thích khác/giới hạn:** có prior covariance và tính số hữu hạn; không nên gán giảm này thành lỗi dữ liệu hoặc chứng minh model kém. History là likelihood E-step trước cập nhật; final train score được ghi riêng.
- **Kiểm chứng tiếp:** ở Stage sau xem độ nhạy initialization/prior trên train folds, giữ nguyên cảnh báo cho mọi tổ hợp.
- **Câu báo cáo:** “History EM không được làm mượt: lớp /a/ có giảm likelihood nhỏ ở vòng cuối và được gắn trạng thái riêng.” **Slide:** cao.

## BT3-S03-04 — 07/12/2026 — Smoke 39/5/3 fit được nhưng chưa là ứng viên thắng

- **Trạng thái:** đã kiểm chứng kỹ thuật, không phải so sánh mô hình.
- **Phạm vi:** năm lớp train fold 0, full_speech D39/S5/M3.
- **Số liệu:** 5/5 fit thành công, 32–68 vòng; variance nhỏ nhất giữa các lớp khoảng 0,00250, mixture occupancy tối thiểu khoảng 21 frame kỳ vọng. Tổng thời gian fit năm lớp khoảng 11 s trong run đầu và cao hơn ở run cuối do tải máy thay đổi.
- **Bằng chứng:** `stage03_final_20261207/fit_status.csv`, `diagnostics.csv`, `timing.csv`, `em_history.csv`.
- **Giới hạn:** chưa dự đoán validation bằng cấu hình lớn, chưa so accuracy và không được chọn dựa trên train likelihood khác số chiều.
- **Kiểm chứng tiếp:** Stage 04/05 theo protocol train-only đã khóa; theo dõi occupancy và variance ở mọi fold.
- **Câu báo cáo:** “Cấu hình 39/5/3 chạy được trên fold 0, xác nhận API nhiều mixture trước grid.” **Slide:** trung bình.
