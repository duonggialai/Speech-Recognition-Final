# BT3 Stage 06 — retrain toàn train và đánh giá test chính thức

**Run:** `results/bt3/stage05_06/final_20261208/`. Cấu hình được khóa bởi [Stage05](STAGE05_GRID_SEARCH_REPORT.md) trước khi mở test: **P0 full_speech không scaler, MFCC D26, 5 state, 1 Gaussian/state**. Stage04 chọn P0 bằng train OOF trên bốn anchor; Stage05 chọn D26/S5/M1 bằng 4-fold speaker CV **133/140**. `MODEL_SELECTION_LOCK.json` SHA-256 `a220aa9c6f576b70e9ef372335cec74e6a8de5047159e3441ba577f520749129` giữ cờ `test_evaluated=false` tại thời điểm chọn. Không đổi D/S/M, endpoint, seed, covariance hay ngưỡng sau khi xem test.

## Model cuối trên 140 train

Sau khi kiểm tra lại 27 hàng grid, 540 model checkpoint, ranking/lock, 700 score selected nạp lại và SHA của 140 WAV train, chương trình khởi tạo **năm GMM-HMM mới**, mỗi lớp dùng 28 chuỗi WAV train. Không warm-start hay dùng model của bất kỳ fold nào. Feature cache `bt3-stage02-v2` được xác minh SHA WAV + config; full_speech `(T,26)` là static C0–C12 cộng delta C0–C12. HMM diag left-to-right, start cố định ở state 0, temporal/C0-quantile init deterministic, floor 0,05 chỉ lúc khởi tạo, covariance neutral ML `alpha=-1,5`, `beta=0`, EM log với `tol=0,01`, cap 300. Forward score năm lớp với prior bằng nhau.

| Model | Chuỗi train | Vòng EM | Stop reason | Min covariance | Delta raw nhỏ nhất | Fit s |
|---|---:|---:|---|---:|---:|---:|
| /a/ | 28 | 12 | tolerance | 0,03554 | +0,00967 | 0,36 |
| /e/ | 28 | 20 | tolerance | 0,02746 | +0,00605 | 0,64 |
| /i/ | 28 | 44 | tolerance | 0,04072 | +0,00794 | 1,41 |
| /o/ | 28 | 28 | tolerance | 0,03489 | +0,00644 | 0,95 |
| /u/ | 28 | 26 | tolerance | 0,04590 | +0,00441 | 0,79 |

Cả 5/5 model hợp lệ, covariance dương hữu hạn, topology/probability hợp lệ, 0 warning, 0 max_iter, 0 fit failure. `retrain/em_history.csv` lưu từng raw log likelihood/delta trước cập nhật; [năm đường EM cuối](docs/assets/stage06_final_em_five_panel.png) vẽ từ **28 chuỗi/lớp**, không làm mượt và không so độ cao giữa nguyên âm. Năm PNG riêng `retrain/figures/em_final_{a,e,i,o,u}.png` được giữ. `retrain/fit_status.csv`, `diagnostics.csv`, `timing.json` và `run.log` ghi chẩn đoán thật.

Bundle `retrain/final_bundle.joblib` chứa 5 model và tham số, P0/feature config, label order, SHA 140 WAV train, source/environment, SHA lock. SHA-256 bundle: `537bc2f1d6025007595473414f87285b291b31c0f5f6c5aa132c7d95a70561b5`. Sau nạp lại từ đĩa, **25 Forward score và 5 Viterbi path** trên năm WAV train được chọn với seed 42 khớp model trước lưu (max score diff 0), ghi trong `retrain/verification.json`. Chỉ sau bước này chương trình mới chạy test.

## Test chính thức 70 WAV/14 speaker

Inference nạp bundle đã lưu; hàm `predict_file` chỉ nhận WAV, model và feature config, không biết nhãn thật và không gọi `fit`. Metadata nhãn từ `configs/vowel_split.csv` chỉ dùng để đối chiếu sau dự đoán. Test có 70/70 file xử lý, 70/70 bộ năm score hữu hạn, 0 file failed và **67/70 đúng = 95,71%**. Mẫu số cố định 70; nếu file lỗi vẫn sẽ tính sai và hiện ngoài ma trận. Confusion hàng thật/cột dự đoán:

| Thật \ Dự đoán | a | e | i | o | u | Failed |
|---|---:|---:|---:|---:|---:|---:|
| a | 13 | 0 | 0 | 1 | 0 | 0 |
| e | 0 | 13 | 0 | 1 | 0 | 0 |
| i | 0 | 0 | 13 | 0 | 1 | 0 |
| o | 0 | 0 | 0 | 14 | 0 | 0 |
| u | 0 | 0 | 0 | 0 | 14 | 0 |

| Nhãn | Đúng/14 | Recall | Precision | Tổng sai (gồm failed) |
|---|---:|---:|---:|---:|
| a | 13 | 92,86% | 100,00% | 1 |
| e | 13 | 92,86% | 100,00% | 1 |
| i | 13 | 92,86% | 100,00% | 1 |
| o | 14 | 100,00% | 87,50% | 0 |
| u | 14 | 100,00% | 93,33% | 0 |

Hai lớp đồng hạng đúng nhiều nhất là **/o/, /u/ (14/14)**. Ba lớp đồng hạng tổng sai nhiều nhất là **/a/, /e/, /i/ (mỗi lớp 1)**. Ba cặp nhầm có hướng đồng hạng lớn nhất đều 1 file: /a/→/o/, /e/→/o/, /i/→/u/. Các file là `test/35MMQ/a`, `test/42FQT/e`, `test/42FQT/i`; hai lỗi thuộc cùng speaker `42FQT`, nhưng ba lỗi quá ít để suy kết luận về speaker. [Confusion có highlight](docs/assets/stage06_test_confusion_highlight.png) tô các đồng hạng và cặp nhầm; `test/test_predictions.csv`, `test_scores.csv`, `test_processing_status.csv`, `confusion_matrix.csv`, `test_metrics.json` có bảng từng file. Tổng ma trận 70, diagonal 67 và failed 0 khớp metrics.

## Năm mẫu Viterbi đã chọn trước dự đoán

Từ 70 sample_id test đã sort, `np.random.default_rng(42)` chọn **5 file không lặp**; `test/viterbi_selection.csv` được ghi trước khi score test. Không ép mỗi nguyên âm một mẫu, không thay file vì nhãn dự đoán sai. Decode bằng **model vừa dự đoán**, state 0-based. `viterbi_log_score` của path khác Forward score dùng quyết định lớp.

| Thứ tự | Sample | Thật → dự đoán | T frame | Path |
|---:|---|---|---:|---|
| 1 | `test/42FQT/e` | /e/ → /o/ | 49 | đã lưu, dự đoán sai |
| 2 | `test/38MDS/a` | /a/ → /a/ | 38 | đã lưu |
| 3 | `test/40MHS/u` | /u/ → /u/ | 35 | đã lưu |
| 4 | `test/33MHP/a` | /a/ → /a/ | 35 | đã lưu |
| 5 | `test/45MDV/u` | /u/ → /u/ | 41 | đã lưu |

Mỗi path có đúng T state, chỉ self-loop hoặc chuyển sang state kế, timestamp là tâm frame trong WAV gốc sau khi cộng endpoint offset. Năm hình `test/figures/viterbi_test_*.png` gồm waveform, MFCC D26 với colorbar và đường state theo thời gian WAV gốc; [ví dụ file dự đoán sai `/e/→/o/`](docs/assets/stage06_viterbi_42FQT_e.png) vẫn dùng model `/o/`. State là trạng thái ẩn trong một model nguyên âm, không được gán riêng thành khoảng lặng hay nguyên âm khác. `test/viterbi_paths.csv` lưu state/timestamp/path score từng frame; `viterbi_status.csv` đạt 5/5.

## Kiểm tra, phạm vi và bàn giao

Lệnh chạy sau lock:

```powershell
$env:OMP_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:NUMEXPR_NUM_THREADS='1'
.\.venv\Scripts\python.exe -m assignments.bt3.stage05_06.run_final --project-root . --run-id final_20261208
```

Lệnh chỉ suy luận một WAV bằng bundle đã lưu, không cần train data:

```powershell
.\.venv\Scripts\python.exe -m assignments.bt3.stage05_06.inference --bundle results/bt3/stage05_06/final_20261208/retrain/final_bundle.joblib --input <duong_dan_wav>
```

Đã chạy smoke CLI này trên một WAV test sau đánh giá với cùng bundle; không train hay chọn lại model. `test/timing.json` ghi 0 fit call trong inference và khoảng 2,19 s cho 70 file + 5 hình; `test/run.log`, `test_feature_provenance.csv` lưu hoạt động và SHA test. `FINAL_RUN_MANIFEST.json` liên kết CV, lock hash, bundle hash, retrain/test, source hash và trạng thái `complete`; lock vẫn ghi hai flag false của thời điểm chọn. CV đã dùng để chọn pipeline lẫn D/S/M, test chỉ được dùng **một lần cho đánh giá cuối**. Chênh lệch 95,00% OOF và 95,71% test là hai mẫu người nói khác nhau, không chứng minh cải thiện do retrain hay tổng quát hóa chắc chắn. Không so trực tiếp với BT1/BT2 nếu không thống nhất protocol và feature.

Sau đánh giá, lệnh điều phối được chạy lại như một phép **xác minh cùng bundle**: 108 checkpoint CV reuse, 0 fit và SHA bảng test prediction/lock/bundle không đổi. `FINAL_VERIFICATION.json` đối chiếu 70 prediction, 67 đúng, 5 path và 198 timestamp/frame Viterbi từ artifact đã lưu mà không fit hoặc chấm lại. Bản metrics/timing của lần đầu được giữ riêng trong `test_metrics_first_run.json` và `timing_first_run.json`.

**Sản phẩm:** 5 model retrain, 5 EM history/figure, 70 prediction, confusion/metrics, 5 Viterbi path/figure, lock/bundle/manifest hashes, log và provenance đều hiện hữu. Xem [báo cáo tổng hợp](STAGE05_06_FINAL_REPORT.md) và [RESEARCH_FINDINGS](docs/RESEARCH_FINDINGS.md) cho phát hiện gọn dùng trong bài báo cáo.
