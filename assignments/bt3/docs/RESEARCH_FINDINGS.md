# Nhật ký phát hiện BT3

Các mục giữ ID ổn định để những Stage sau có thể bổ sung hoặc bác bỏ. Stage 02 run v1 `stage02_delivery_20261207` là lịch sử; feature hiện dùng là `bt3-stage02-v2` trong `results/bt3/stage02/stage02_v2_20261207/`. Stage 04 chọn P0 full_speech không scaler và covariance **neutral ML**; Stage05–06 ở `results/bt3/stage05_06/final_20261208/` đã khóa D26/S5/M1 bằng train CV, retrain trên 140 train rồi đánh giá 70 test. Mỗi mục dưới đây ghi rõ nguồn train/CV hay test; không dùng phát hiện test để chọn lại model.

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

## BT3-S05-01 — 08/12/2026 — D26/S5/M1 đứng đầu grid train CV

- **Trạng thái:** quan sát OOF train-only đã kiểm chứng; không là test hoặc khẳng định cải thiện chắc chắn trước hàng thứ hai.
- **Phạm vi:** P0 full_speech, feature v2, neutral covariance, 27 D/S/M × bốn fold speaker trên cùng 140 WAV train; một khởi tạo deterministic.
- **Số liệu:** D26/S5/M1 đúng **133/140**, fold 31/34/34/34, std `ddof=0` 0,037115, 264 tham số; hai hàng tiếp theo D26/S4/M3 và D39/S4/M2 cùng **131/140**. So top hai theo file: hàng thắng đúng riêng 4, runner đúng riêng 2, cùng sai 5. Tất cả 27 candidate hoàn chỉnh/eligible, 0 warning/failure.
- **Bằng chứng:** `results/bt3/stage05_06/final_20261208/cv/grid_summary.csv`, `grid_fold_metrics.csv`, `grid_ranking.csv`, `top_two_paired.csv`, `MODEL_SELECTION_LOCK.json`; [heatmap](assets/stage05_grid_heatmaps.png).
- **Giới hạn:** 27 candidate lặp cùng 140 file và OOF được dùng để chọn, không phải đánh giá độc lập. Chênh 2 WAV nhỏ; không suy HMM vượt BT1/BT2 vì protocol/feature có thể khác.
- **Câu báo cáo:** “Trên bốn fold train theo speaker, D26/S5/M1 dẫn grid 27 cấu hình với 133/140 OOF, hơn nhóm sau hai file.” **Slide:** cao.

## BT3-S05-02 — 08/12/2026 — Độ phức tạp không cải thiện đơn điệu

- **Trạng thái:** quan sát train CV; giả thuyết tăng S/M luôn giúp accuracy bị bác bỏ trong grid này.
- **Phạm vi:** cùng run Stage05, 140 OOF/file mỗi cấu hình, `n_iter=300`, neutral ML.
- **Số liệu:** D13/S5/M1 đúng 130/140 nhưng M2 chỉ 121/140; D39/S5/M3 có 1.184 tham số nhưng 127/140, thấp hơn D26/S5/M1 264 tham số và 133/140. Với S5/M1, D26 133, D13 130, D39 127: D26 không luôn nằm giữa hai chiều kia. **540/540 fit dừng tolerance**, không max_iter/warning dù cap 300; min delta raw toàn grid dương khoảng +0,000202.
- **Bằng chứng:** `grid_summary.csv`, `grid_fit_status.csv`, `grid_diagnostics.csv`, `em_history.csv`; [trade-off](assets/stage05_tradeoff.png), ba heatmap D13/26/39 trong run `cv/figures/`.
- **Giới hạn:** các cấu hình có init/ước lượng khác nhau, chênh prediction không quy nhân quả cho riêng số state/mixture hay delta. Không dùng train likelihood khác D để chọn model.
- **Câu báo cáo:** “Trong grid train, thêm mixture/state không bảo đảm tăng số file nhận dạng đúng; cấu hình thắng dùng một Gaussian/state.” **Slide:** cao.

## BT3-S06-01 — 08/12/2026 — Năm model mới retrain hợp lệ sau lock

- **Trạng thái:** đã kiểm chứng kỹ thuật trên train; không dùng train score làm test metric.
- **Phạm vi:** P0 D26/S5/M1 đã khóa, 28 chuỗi train/lớp, 140 WAV tổng; năm fit mới, không warm-start từ fold.
- **Số liệu:** vòng EM /a,e,i,o,u/ lần lượt 12/20/44/28/26, đều tolerance; 0 warning/failure. Min covariance từng lớp 0,03554/0,02746/0,04072/0,03489/0,04590. Bundle reload trên 5 WAV train seed 42: 25 Forward score khớp chính xác và 5 path bằng nhau.
- **Bằng chứng:** `results/bt3/stage05_06/final_20261208/retrain/fit_status.csv`, `diagnostics.csv`, `em_history.csv`, `verification.json`; [năm EM curve](assets/stage06_final_em_five_panel.png).
- **Giới hạn:** raw log likelihood giữa các lớp không là thước đo so chất lượng phân loại. Đây là model retrain, không phải các model CV có 21 chuỗi/lớp.
- **Câu báo cáo:** “Sau khi khóa cấu hình, năm GMM-HMM được fit mới từ 28 WAV/lớp và nạp lại cho score/path train trùng khớp.” **Slide:** trung bình.

## BT3-S06-02 — 08/12/2026 — Test 67/70, ba lỗi có hướng khác nhau

- **Trạng thái:** quan sát **test chính thức** sau khóa model; không dùng để tuning.
- **Phạm vi:** 70 WAV/14 speaker test vật lý, P0 D26/S5/M1, cùng bundle hash `537bc2f1…`; 0 file xử lý thất bại.
- **Số liệu:** **67/70 = 95,71%**; /o/, /u/ cùng 14/14; /a/, /e/, /i/ cùng 13/14. Ba lỗi: `test/35MMQ/a`→/o/, `test/42FQT/e`→/o/, `test/42FQT/i`→/u/. Confusion sum=70, diagonal=67. Hai lỗi thuộc `42FQT`, nhưng mẫu quá nhỏ để kết luận speaker này khó hơn.
- **Bằng chứng:** `results/bt3/stage05_06/final_20261208/test/test_metrics.json`, `test_predictions.csv`, `confusion_matrix.csv`; [hình highlight](assets/stage06_test_confusion_highlight.png).
- **Giới hạn:** test chỉ có 14 file/lớp, sai một file đổi recall 7,14 điểm phần trăm. Không quay lại đổi D/S/M, endpoint hoặc seed theo ba lỗi này; không suy chênh với OOF là hiệu ứng riêng retrain.
- **Câu báo cáo:** “Model đã khóa đạt 67/70 test, không lỗi xử lý; ba nhầm lẫn có hướng mỗi loại một file.” **Slide:** cao.

## BT3-S06-03 — 08/12/2026 — Viterbi của file dự đoán sai vẫn dùng model dự đoán

- **Trạng thái:** đã kiểm chứng trên năm mẫu test chọn trước dự đoán.
- **Phạm vi:** seed 42 chọn ngẫu nhiên từ 70 sample_id sorted; `test/42FQT/e`, `38MDS/a`, `40MHS/u`, `33MHP/a`, `45MDV/u`; P0 D26/S5/M1.
- **Số liệu:** 5/5 path có đúng T frame và transition self/next hợp lệ. Mẫu `42FQT/e` bị dự đoán /o/ và được decode bằng model `/o/`, không đổi sang model nhãn thật. Timestamp theo tâm frame WAV gốc; Viterbi path score tách Forward scores.
- **Bằng chứng:** `test/viterbi_selection.csv`, `viterbi_paths.csv`, `viterbi_status.csv`, năm PNG trong `test/figures/`; [ví dụ nhầm `/e/→/o/`](assets/stage06_viterbi_42FQT_e.png).
- **Giới hạn:** state index 0–4 là trạng thái ẩn của model, không thể gán trực tiếp thành âm vị hay khoảng lặng. Một path minh họa không giải thích nhân quả của lỗi nhận dạng.
- **Câu báo cáo:** “Năm Viterbi được chọn trước, kể cả file dự đoán sai; đường state luôn thuộc model hệ thống đã chọn.” **Slide:** trung bình.

## BT3-S07-01 — 08/12/2026 — Căn trục thời gian Viterbi là điều kiện đọc hình đúng

- **Trạng thái:** đã sửa bản trình bày, không đổi path/timestamp/prediction gốc.
- **Phạm vi:** đúng năm sample test đã chọn seed 42; vẽ lại từ bảng Viterbi và MFCC trích bằng config khóa chỉ để hiển thị.
- **Số liệu:** ba axes dữ liệu ở mỗi PNG có cùng mép trái, độ rộng, xlim theo WAV gốc; pixel x ở frame đầu/giữa/cuối lệch tối đa **0 px** trên cả năm hình. Với `test/42FQT/e`, full_start=3520 sample, T=49, tâm frame đầu/cuối 0,2325/0,7125 s; path của model dự đoán /o/.
- **Bằng chứng:** `results/bt3/stage07_handoff/handoff_20261208/FIGURE_CHECKS.json`; [hình mới](assets/stage07_viterbi_aligned_42FQT_e.png), [hình cũ](assets/stage06_viterbi_42FQT_e.png).
- **Giới hạn:** căn layout không cải thiện mô hình hay chứng minh nguyên nhân lỗi test. State 0–4 không được gán âm vị.

## BT3-S07-02 — 08/12/2026 — Đơn vị 264 thuộc một HMM nguyên âm

- **Trạng thái:** đã đối chiếu bảng grid và công thức tham số; chỉ sửa nhãn hình/tài liệu.
- **Phạm vi:** D26/S5/M1, covariance diag; năm model nhận dạng năm nguyên âm.
- **Số liệu:** `S × (2DM + M − 1) + (S − 1)` = **264/HMM** = 260 emission + 4 transition; **1.320/toàn hệ**. M=1 là một Gaussian/state, không có mixture weight tự do. Grid lưu 264 đúng đơn vị và được giữ nguyên.
- **Bằng chứng:** `cv/grid_summary.csv`, `cv/MODEL_SELECTION_LOCK.json` của run `final_20261208`; [trade-off mới](assets/stage07_tradeoff_per_hmm.png).
- **Giới hạn:** số tham số không tự suy ra accuracy; 27/27 candidate đủ điều kiện, nên chú thích `* ineligible` của heatmap cũ đã được bỏ ở [bản mới](assets/stage07_grid_heatmaps_eligible.png). Không dùng test để thay cấu hình.

## BT3-S08-01 — 08/12/2026 — Winner giữ vị trí khi bỏ speaker khỏi OOF cố định

- **Trạng thái:** đã quan sát, nghiên cứu sau chọn model (`exploratory_post_selection`); không phải validation độc lập mới.
- **Phạm vi:** đọc lại 27 candidate/140 OOF/candidate, 108 checkpoint; đối chứng D13/26/39 ở S5/M1, S3/4/5 ở D26/M1 và M1/2/3 ở D26/S5.
- **Số liệu:** D26/S5/M1 đúng 133/140, runner 131/140; với mỗi runner winner đúng riêng 4 và runner đúng riêng 2. Bỏ từng speaker khỏi bảng OOF còn 135 file, winner đứng riêng đầu 28/28 lần (128–130/135). Không retrain trong phép bỏ speaker.
- **Bằng chứng:** `results/bt3/stage08/study_20261208/contrasts.csv`, `contrasts_by_sample.csv`, `speaker_sensitivity.csv`; [hình](assets/stage08_controlled_grid.png).
- **Giới hạn:** hai file chênh không chứng minh ưu thế chắc chắn; không gọi phép này LOSO training hay so raw likelihood giữa D khác nhau.

## BT3-S08-02 — 08/12/2026 — M3 fit train tốt nhưng validation không tăng đều

- **Trạng thái:** bằng chứng phù hợp vấn đề tổng quát hóa; chưa chứng minh thiếu dữ liệu là nguyên nhân duy nhất.
- **Phạm vi:** D26/S5/M1 so M3, 7/14/21 speaker fit lồng nhau, cùng 7 speaker validation/fold; 80 fit mới, 40 fit điểm 21 speaker reuse.
- **Số liệu:** M1 validation 125/126/133 trên 140, M3 121/128/128; ở 14 speaker **M3 hơn hai file**, bác bỏ câu “M3 luôn kém ở mọi cỡ nhỏ” trong phạm vi này. M3 train accuracy và own-class log likelihood/frame tốt hơn, nhưng tại 21 speaker validation own-class likelihood/frame thấp hơn M1 (−38,577 so −38,054).
- **Bằng chứng:** `learning_curves.csv`, `learning_fit_status.csv`, `same_D_train_validation_likelihood.csv`; [hình](assets/stage08_learning_curves.png).
- **Giới hạn:** frame trong một WAV tương quan; min covariance/occupancy dương không đủ tự gọi overfit.

## BT3-S08-03 — 08/12/2026 — Thử K-means init khác thật nhưng không cứu M3 ổn định

- **Trạng thái:** đã bác bỏ trong ngân sách thử giả thuyết ba seed K-means này cải thiện bền vững; không loại trừ init khác.
- **Phạm vi:** D26/S5/M3 và D39/S5/M3, ba seed 17/42/2026, K-means trong từng state từ train fold, 120 fit mới.
- **Số liệu:** 40/40 tổ hợp D×fold×lớp có ba signature emission ban đầu khác nhau sau cộng qua mixture; D26 đúng 128/127/127 so C0 baseline 128, D39 124/123/127 so baseline 127. 120 fit dừng tolerance, 0 failure.
- **Bằng chứng:** `initialization.csv`, `initialization_fit_status.csv`, `VERIFICATION.json`; [hình](assets/stage08_initialization.png).
- **Giới hạn:** không chọn seed theo validation/test; kết quả không loại trừ phương pháp init hoặc regularization ngoài protocol.

## BT3-S08-04 — 08/12/2026 — HMM nhạy thứ tự, GMM cùng ngân sách chỉ kém ba file

- **Trạng thái:** đã quan sát trên CV train, không khẳng định nguyên nhân duy nhất của chênh lệch.
- **Phạm vi:** HMM D26/S5/M1 và GMM D26/K5 đều năm Gaussian diag và 264 tham số/model; 20 fit GMM mới, bốn fold speaker. Probe HMM D13/D26 đảo/xáo hàng frame, không refit hoặc tính lại delta.
- **Số liệu:** HMM 133/140, GMM 130/140; 5 file chỉ HMM đúng, 2 chỉ GMM đúng. HMM D26 đảo thứ tự còn 115/140, ba shuffle 116/119/122; D13 từ 130 còn 124/125/125/126. GMM score bất biến sai số tối đa 1,37×10⁻¹². Lần kiểm tra API đầu chặn 20 trường hợp trước fit vì nhầm `precisions_`; lỗi được giữ lại, bản sửa chạy đủ 20 fit.
- **Bằng chứng:** `equal_budget.csv`, `equal_budget_paired.csv`, `order_sensitivity.csv`, `equal_budget_api_check_failed_equal_budget_fit_status.csv`; [hình equal-budget](assets/stage08_equal_budget.png), [hình order](assets/stage08_order_sensitivity.png).
- **Giới hạn:** optimizer/topology/tiêu chí hội tụ HMM/GMM khác nhau; các shuffle một WAV không là mẫu độc lập.

## BT3-S08-05 — 08/12/2026 — Ba lỗi test đã có cơ chế điểm, chưa có nguyên nhân âm học

- **Trạng thái:** đã quan sát score từ **bundle cũ đã khóa**; nguyên nhân vật lý chưa giải thích được.
- **Phạm vi:** ba lỗi test duy nhất, Forward prefix hai model (pred/true), hai Viterbi path và static13/delta13/start/transition/gain phần đường khác; không fit/chấm model mới trên test.
- **Số liệu:** gap a→o 104,277 chủ yếu static +95,924; e→o 35,723 do đoạn cuối +70,557 vượt hai đoạn đầu/giữa âm; i→u 123,483 với static +197,540 và delta −71,059. Tổng decomposition khớp gap gốc sai số tối đa 1,14×10⁻¹². Cả 70 nhãn thật top-2 chỉ là mô tả, accuracy vẫn 67/70.
- **Bằng chứng:** `error_decomposition.csv`, `error_forward_prefix.csv`, `error_time_segments.csv`, `test_ranks_descriptive.csv`; [hình](assets/stage08_three_errors.png).
- **Giới hạn:** chênh hai path không phải causal feature importance; không suy bỏ delta sửa lỗi hoặc nhãn gốc sai. Test không dùng tạo ngưỡng hay model khác.
