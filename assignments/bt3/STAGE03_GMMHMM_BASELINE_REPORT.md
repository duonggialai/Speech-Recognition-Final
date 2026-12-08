# BT3 Stage 03 — baseline GMM-HMM trên một fold validation

**Ngày chạy:** 07/12/2026. **Run chính:** `results/bt3/stage03/stage03_final_20261207/`. Phạm vi: train chính thức 140 WAV; fold 0 dùng 105 file fit và 35 file validation. Không đọc waveform test, không chạy grid 27 cấu hình hoặc test chính thức.

## Kiểm tra đầu vào và môi trường

Đã đối chiếu Stage 02 với source/cache: frame thực 400 mẫu, hop 160, Hamming đối xứng, zero-pad FFT 512; D13/26/39 ghép đúng block và delta-delta là hồi quy 5 frame **trên delta** với lặp biên, tính riêng từng vùng/WAV. Cache có sample_id, region, timestamp, key theo SHA-256 WAV + config + version; run Stage 03 kiểm tra lại hash WAV và key trước mỗi lần nạp. `full_speech` dài 22–58 frame, `stable_third` 5–17 frame trong run v2, tổng lần lượt 5.591/1.490 frame. Không có scaler/CMN.

Đã xem các hình Stage 02 của `04MHB/i`, năm nhãn ở `01MDA`, rồi sinh và xem thêm hai cực trị: [tỷ lệ thấp `27MCM/i`](../../results/bt3/stage03/stage03_final_20261207/figures/endpoint_lowest_ratio.png) và [tỷ lệ cao `04MHB/u`](../../results/bt3/stage03/stage03_final_20261207/figures/endpoint_highest_ratio.png). Trường hợp thấp có vùng năng lượng tập trung giữa WAV; trường hợp cao giữ thêm biên âm yếu/nền tới khoảng 0,40 s. Do chưa có nhãn biên thủ công, cả nguy cơ cắt đuôi lẫn giữ nền đều còn mở. Kiểm tra synthetic cho thấy cap ngưỡng v1 nhận nền tĩnh; vì vậy đã thêm guard chung `P90(RMS)/P10(RMS) >= 2,5`, tăng `algorithm_version` thành `bt3-stage02-v2`, chạy lại **140/140 train** ở `results/bt3/stage02/stage02_v2_20261207/`. Nền tĩnh/white noise tổng hợp bị từ chối; run/cache v1 giữ nguyên. Đây là kiểm tra kỹ thuật trên train, chưa là đánh giá endpoint accuracy.

Môi trường `.venv` mới trong workspace dùng Windows Python 3.11.9, NumPy 1.26.4, SciPy 1.17.1, scikit-learn 1.5.2, hmmlearn 0.3.3, joblib 1.4.2. Chỉ cài các gói thiếu vào venv; không đổi dependency cấp repo. `hmmlearn.GMMHMM` được dùng trực tiếp, không tự cài EM/Viterbi. Module mới `stage03/model.py` quản lý khởi tạo, topology, fit và diagnostics; `stage03/run.py` quản lý fold, provenance, validation, export và hình. Foundation không bị sửa.

## Fold và cấu hình

Sorted 28 speaker train được shuffle bằng seed 42 rồi chia bốn nhóm 7 speaker. `fold_manifest.csv` lưu toàn bộ 140 sample_id và `validation_fold`; mỗi fold đúng 35 file/7 speaker, mỗi speaker chỉ thuộc một fold. Stage 03 chỉ chạy fold 0: 21 speaker/105 WAV fit (21 chuỗi mỗi nguyên âm), 7 speaker/35 WAV validation (7 mỗi nguyên âm). Tập test 14 speaker/70 WAV chỉ được đếm từ manifest, không trích feature hay score.

Baseline chính: `full_speech`, D13, `n_components=3` state, `n_mix=1`, covariance `diag`, seed 42, không CMN/scaler. Start probability `[1,0,0]` cố định. Transition khởi tạo self-loop 0,7, state kế 0,3; state cuối self-loop 1. `init_params=''` giữ tham số gán trước; `params='tmcw'` cho phép học transition/mean/covariance/mixture weights nhưng không học start. Source hmmlearn 0.3.3 của `_do_mstep` giữ transition bằng 0 ở cạnh cấm; run kiểm tra mask sau fit. Score Forward của thư viện cho phép dừng ở state khả dĩ, không ép đi qua hết state.

Mean/variance khởi tạo từ từng phần thời gian của **chuỗi fit cùng lớp**; với nhiều mixture, tách theo thứ tự C0 trong state làm seed, không dùng validation. Variance ban đầu tối thiểu 0,05. EM tối đa 100 vòng, tolerance 0,01, implementation `log`. Đối với covariance diag, `covars_prior=0`, `covars_weight=0,01` có mặt trong công thức M-step của hmmlearn 0.3.3; `min_covar` của constructor không được xem là floor hiệu lực sau từng M-step. Mọi chuỗi được nối cùng `lengths`; tổng score từng chuỗi khớp score của mảng nối với lengths trong sai số kiểm tra.

## Kết quả baseline một fold

| Nhãn | Frame fit | Vòng EM | Lý do dừng | Recall validation |
|---|---:|---:|---|---:|
| /a/ | 925 | 11 | likelihood giảm nhẹ | 4/7 |
| /e/ | 822 | 11 | tolerance | 4/7 |
| /i/ | 749 | 21 | tolerance | 7/7 |
| /o/ | 882 | 9 | tolerance | 7/7 |
| /u/ | 763 | 22 | tolerance | 7/7 |

**Fold 0 validation: 29/35 = 82,86%**, 35/35 prediction có đủ năm Forward score và 0 file lỗi. Sáu lỗi: /a/→/e/ 2, /a/→/i/ 1, /e/→/i/ 3. [Confusion matrix](docs/assets/stage03_confusion_fold0.png) có hàng là nhãn thật, cột là dự đoán. Không so score/frame giữa các file để đổi quyết định argmax; năm model dùng prior lớp bằng nhau. Đây không phải accuracy test, CV bốn fold hoặc cấu hình được chọn.

`em_history.csv` ghi từng iteration cho năm lớp, cả log-likelihood và delta. [Đồ thị EM baseline](docs/assets/stage03_em_baseline.png) vẽ history thật, không làm mượt. `/a/` giảm khoảng 0,022 ở vòng cuối; hmmlearn cảnh báo và run gắn `likelihood_decrease`, không gọi là hội tụ. Bốn lớp còn lại dừng theo tolerance; không lớp nào chạm 100 vòng. Final train score sau M-step được ghi riêng trong `diagnostics.csv`, vì history là likelihood tại E-step trước cập nhật.

Posterior state occupancy đều dương, transition cấm vẫn 0, xác suất start/transition/mixture hợp lệ, mean/covariance hữu hạn, variance nhỏ nhất baseline khoảng 0,557. Năm model được lưu trong `models/baseline.joblib` với config feature/endpoint, label order, region, fold, seed, phiên bản thư viện và SHA source. Sau khi nạp lại, 35×5 Forward scores và năm Viterbi paths đã chọn khớp trong tolerance/đúng từng state.

## Viterbi và cấu hình lớn

Năm validation sample ID được chọn ngẫu nhiên seed 42 từ danh sách sorted **trước dự đoán**, lưu trong `viterbi_selection.csv`. Decode trên model **đã dự đoán** kể cả dự đoán sai. Mỗi path dài T, chỉ self-loop hoặc tiến một state; `viterbi_paths.csv` lưu path score riêng, không đánh đồng với Forward score. [Ví dụ `train/24FTL/e`](docs/assets/stage03_viterbi_24FTL_e.png) được dự đoán `/i/`; state chỉ là biến ẩn, không gán nghĩa ngữ âm. Năm hình đầy đủ ở `figures/`.

Smoke riêng `full_speech` D39/S5/M3 trên cùng fold: **5/5 lớp fit thành công**, 32–68 iteration, không lớp nào chạm 100. `/a/` cũng giảm likelihood cuối khoảng 0,0104; [đồ thị EM lớn](docs/assets/stage03_em_large.png) giữ nguyên cảnh báo. Variance nhỏ nhất toàn smoke khoảng 0,00250, mixture occupancy kỳ vọng tối thiểu khoảng 21 frame; không thấy component chết theo chẩn đoán hiện tại. Cấu hình lớn chưa được dự đoán validation và không phải ứng viên thắng.

Thời gian run cuối: baseline năm lớp **5,30 s** fit, smoke năm lớp **15,34 s** fit, toàn run **24,98 s** gồm tải cache, prediction, export/hình. Đây là một tiến trình CPU, không chạy GPU; cảnh báo joblib về đếm physical cores chỉ ảnh hưởng thông tin tài nguyên. Nếu 540 fit của grid một khởi tạo có chi phí nằm giữa hai mốc trung bình quan sát (~1,06–3,07 s/fit), riêng fit ước tính khoảng **9,5–27,6 phút**; 1.080 fit khoảng **19–55 phút**, chưa kể overhead. Cấu hình/fold khác có thể lệch đáng kể; đây không phải thời gian cam kết.

## Kiểm thử, artifact và giới hạn

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s assignments/bt3/stage02/tests -v
.\.venv\Scripts\python.exe -m unittest discover -s assignments/bt3/stage03/tests -v
.\.venv\Scripts\python.exe -m assignments.bt3.stage03.run --project-root . --fold 0 --run-id <run_id_moi>
```

Stage 02 có 4/4 test đạt sau guard; Stage 03 có 2/2 test đạt về fold separation, topology, lengths và EM history. Run chính có `fit_status.csv` 10 dòng OK, `diagnostics.csv`, `em_history.csv`, `timing.csv`, 35 prediction, metrics, confusion, 5 Viterbi paths, 10 hình gồm hai cực trị endpoint, hai bundle model, config, split/fold manifest, môi trường, log và source hashes. SHA nguồn được kiểm tra khi nạp từng cache; WAV gốc không sửa. Run thử `baseline_smoke_20261207` và `stage03_delivery_20261207` giữ riêng, không ghi đè run cuối.

[Nhật ký phát hiện](docs/RESEARCH_FINDINGS.md) nối tiếp ID Stage 02 với bốn phát hiện Stage 03, có đường dẫn số liệu/hình và giới hạn. Stage 03 **sẵn sàng kỹ thuật để thiết kế pilot Stage 04**, nhưng độ đúng endpoint chưa có nhãn thủ công, EM `/a/` giảm nhẹ và kết quả 29/35 chỉ là một fold. Chưa chọn vùng, normalization, cấu hình tối ưu; chưa chạy grid hoặc test.

File mới/chỉnh: `stage03/{config.yaml,model.py,run.py,audit_endpoints.py,tests/test_model.py}`, `stage02/{config.yaml,pipeline.py,tests/test_pipeline.py}` cho guard v2, `docs/RESEARCH_FINDINGS.md`, bốn hình chọn lọc `docs/assets/stage03_*.png`, báo cáo này và `README.md`. `docs/PROJECT_STATUS.md` là tài liệu chung do người tích hợp quản lý trên branch bài tập, nên bằng chứng cập nhật được ghi ở đây.

Kiểm tra phạm vi `tools/check_task_scope.py --task bt3 --base origin/main` vẫn báo `SCOPE FAIL: gitignore` vì lịch sử branch khác `origin/main`; `git status --short` trong lượt này chỉ liệt kê thay đổi dưới `assignments/bt3/`. Không sửa `.gitignore`. Cần giải quyết chênh lệch branch này trước Pull Request.
