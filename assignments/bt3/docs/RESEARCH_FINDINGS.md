# Nhật ký phát hiện BT3

Các mục giữ ID ổn định để những Stage sau có thể bổ sung hoặc bác bỏ. Stage 02 run v1 `stage02_delivery_20261207` là lịch sử; feature hiện dùng từ Stage 03 là `bt3-stage02-v2` trong `results/bt3/stage02/stage02_v2_20261207/`. Stage 04 dùng GMM-HMM covariance **neutral ML** theo source hmmlearn 0.3.3, khác prior Stage 03; pilot ở `results/bt3/stage04/pilot_20261208/`. Mọi số Stage 04 là validation OOF trên 140 WAV train, chưa là test.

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
- **Bổ sung precision:** /i/ recall 7/7 nhưng precision chỉ 7/11 ≈ 63,64% vì bốn file /a/, /e/ bị nhận thành /i/; vẫn chỉ là fold 0.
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

## BT3-S04-01 — 08/12/2026 — Prior Stage 03 đổi công thức covariance

- **Trạng thái:** đã kiểm chứng source local và đối chứng nhỏ; chưa giải thích hết đường hội tụ ở cấu hình lớn.
- **Phạm vi:** GMMHMM diag hmmlearn 0.3.3; 21 WAV fit/lớp của fold 0, full_speech D13/S3/M1 và D39/S5/M3; không dùng validation accuracy/test để chọn prior.
- **Số liệu:** `_do_mstep` dùng `(S+2β)/(N+1+2(α+1))` khi `means_weight=0`. Prior Stage03 `(α=0, β=0,01)` thành `(S+0,02)/(N+3)`; neutral `(−1,5,0)` thành `S/N`. Trong 20 fit audit, cả 10 neutral không có delta raw âm; `/a/` Stage03 giảm −0,02224 (small) và −0,01041 (large). Neutral `/u/` large chạm 100 vòng với covariance và occupancy dương, không phải divergence.
- **Bằng chứng:** `results/bt3/stage04/prior_audit_20261208/prior_audit.csv`, `prior_history.csv`; [hình EM `/a/`](assets/stage04_prior_audit_a.png); source `.venv/Lib/site-packages/hmmlearn/hmm.py`.
- **Giới hạn/giải thích khác:** raw likelihood có thể giảm với prior vì mục tiêu M-step khác; local optimum của hai chính sách khác nhau. `min_covar` không floor sau M-step. Không suy chính sách nào cho accuracy tốt hơn từ audit này.
- **Câu báo cáo:** “Đối chiếu source GMMHMM cho thấy prior covariance Stage03 thay cả tử và mẫu của cập nhật; Stage04 dùng cập nhật neutral ML đã kiểm tra trên train.” **Slide:** cao.

## BT3-S04-02 — 08/12/2026 — Seed không đổi khởi tạo hiện tại

- **Trạng thái:** đã kiểm chứng qua code và hai cặp fit thật.
- **Phạm vi:** `/a/` fit fold 0, full_speech 13/3/1 và 39/5/3, neutral ML, seed 42 so 2026.
- **Số liệu:** tham số start/transition/weight/mean/covariance và toàn bộ EM history khớp chính xác trong mỗi cặp. Khởi tạo theo thời gian/C0 không gọi RNG; `init_params=''` giữ tham số gán trước.
- **Bằng chứng:** `results/bt3/stage04/pilot_20261208/init_seed_check.json`; `stage03/model.py`, `stage04/verify.py`. `prior_audit_20261208/init_audit.csv` ghi fingerprint init không phụ thuộc seed theo code.
- **Giới hạn:** kiểm chứng thực nghiệm trên hai spec và một lớp; quy tắc code áp dụng chung khi không thay init. Không nhân hai lượt seed hình thức trong ngân sách grid.
- **Câu báo cáo:** “Seed 42 và 2026 cho cùng tham số/hội tụ vì khởi tạo hiện tại là deterministic; pilot dùng một khởi tạo thật.” **Slide:** trung bình.

## BT3-S04-03 — 08/12/2026 — Full speech thắng pilot ở bốn anchor

- **Trạng thái:** quan sát OOF train-only; chưa là test hoặc khẳng định mọi D/S/M.
- **Phạm vi:** 28 speaker/140 WAV, bốn fold speaker cố định × bốn anchor D13/39, S3, M1/2; 320 fit, 2.240 prediction.
- **Số liệu:** P0 full_speech không scaler đúng 125/128/130/127 trên 140, trung bình 91,07%; P1 stable_third 122/118/119/119, trung bình 85,36%. P1 sửa 5/4/4/4 file P0 làm sai nhưng làm sai thêm 8/14/15/12 file theo bốn anchor. Tất cả 16 ô hoàn chỉnh, không fit/prediction lỗi, không warning. P0 được khuyến nghị theo tiêu chí khóa trước pilot.
- **Bằng chứng:** `pilot_summary.csv`, `pilot_fold_metrics.csv`, `paired_errors.csv`, `confusion_matrices.csv` ở run `pilot_20261208`; [heatmap](assets/stage04_pilot_heatmap.png), [fold](assets/stage04_fold_scores.png), [confusion](assets/stage04_oof_confusions_anchor0.png), [paired](assets/stage04_paired_errors.png).
- **Giới hạn/giải thích khác:** stable_third có trung vị 11 frame so với full 40 từ Stage02; mối quan hệ với accuracy chưa chứng minh nhân quả. Bốn anchor lặp cùng 140 WAV, không phải 560 mẫu độc lập; OOF đã dùng để chọn pipeline.
- **Câu báo cáo:** “Trên bốn cấu hình neo và bốn fold train theo speaker, vùng full_speech đứng trên stable_third ở cả bốn anchor.” **Slide:** cao.

## BT3-S04-04 — 08/12/2026 — StandardScaler không đổi nhãn trong pilot

- **Trạng thái:** giả thuyết chuẩn hóa cải thiện accuracy **bị bác bỏ trong pilot này**; không kết luận vô ích ở mọi cấu hình.
- **Phạm vi:** P0 so P2 và P1 so P3 trên đúng 140 OOF file × bốn anchor; 32 scaler fit từ frame của 105 file fit-fold, chung năm lớp.
- **Số liệu:** P0/P2 trùng 560/560 nhãn; P1/P3 trùng 560/560 nhãn, mọi accuracy và confusion tương ứng trùng. Các scaler được kiểm tra mean/variance theo fit fold; 11.200 score model sau nạp lại khớp prediction CSV. Phương sai và score tuyệt đối đổi đơn vị sau scale nên không so trực tiếp.
- **Bằng chứng:** `pilot_predictions.csv`, `pipeline_ranking.csv`, `verification.json`, 64 checkpoint `jobs/` ở run `pilot_20261208`; [heatmap](assets/stage04_pilot_heatmap.png).
- **Giới hạn/giải thích khác:** kết quả phù hợp tính bất biến của biến đổi affine chung khi khởi tạo/covariance được chuyển đơn vị tương ứng, nhưng chỉ kiểm chứng trên bốn anchor. Không suy scale luôn vô ích khi có regularization hoặc init khác.
- **Câu báo cáo:** “Chuẩn hóa toàn cục theo fit-fold không đổi một nhãn nào trong pilot; theo tie-break, dùng pipeline không scaler đơn giản hơn.” **Slide:** cao.
