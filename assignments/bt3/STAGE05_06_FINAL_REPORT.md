# BT3 Stage 05–06 — báo cáo tổng hợp độc lập

**Ngày chạy:** 08/12/2026. **Run duy nhất:** `results/bt3/stage05_06/final_20261208/` gồm `cv/`, `retrain/`, `test/`. Bài toán là nhận dạng năm nguyên âm `/a,e,i,o,u/` không phụ thuộc người nói. Split chính thức: **28 speaker/140 WAV train**, **14 speaker/70 WAV test**, không trùng speaker. Stage04 đã chọn P0 `full_speech` có padding, không scaler, bằng 4-fold train-only; Stage05 giữ P0 và chọn D/S/M từ CV; Stage06 retrain mới rồi test đúng một bundle. Không sửa WAV/split/foundation, không chạy lại 27 model trên test.

## Quy trình đã thực hiện

1. Nạp cache MFCC `bt3-stage02-v2` bằng SHA WAV + config key. D13=static, D26=static+delta, D39=static+delta+delta-delta; giữ `(T,D)`, lengths và endpoint v2. Dùng đúng bốn fold speaker của Stage03/04, mỗi fold 105 train-fit/35 validation.
2. Chạy **27 D/S/M × 4 fold × 5 lớp = 540 GMM-HMM fit**, một khởi tạo temporal/C0-quantile deterministic. Covariance diag neutral ML trong hmmlearn 0.3.3 (`covars_prior=-1,5`, `covars_weight=0`, `means_weight=0`), floor 0,05 **chỉ lúc init**. Topology left-to-right, start cố định, Forward argmax năm model. EM log, `tol=0,01`, `n_iter=300` chung vì audit Stage04 thấy cấu hình lớn còn tiến triển ở 100 vòng. Raw delta < −0,01 hoặc max_iter là warning; invalid/prediction lỗi hoặc giảm neutral đáng kể không eligible.
3. Khóa cấu hình từ OOF: số đúng/140 cao nhất, sau đó std fold `ddof=0` thấp hơn, ít tham số hơn, tuple `(D,S,M)` tăng dần; tolerance std `1e-12`. `MODEL_SELECTION_LOCK.json` được tạo **trước retrain/test** và giữ nguyên hai cờ false tại thời điểm chọn.
4. Fit **5 model mới trên toàn 140 train**, 28 chuỗi/lớp; lưu bundle và kiểm tra score/path train trước và sau nạp. Sau đó mới trích feature/chấm **70 WAV test** bằng bundle đã lưu và vẽ 5 Viterbi test chọn trước dự đoán.

## Kết quả CV và lựa chọn

Tất cả **108/108 job**, **540/540 fit**, **3.780/3.780 OOF prediction** thành công; 27/27 candidate complete/eligible, 0 fit/prediction failure, 0 warning, 0 max_iter. Mỗi candidate có 140 file OOF duy nhất; 3.780 dòng lặp lại cùng 140 WAV ở nhiều cấu hình. CV đầu chạy 737,5 s wall time trên một worker và các thread BLAS giới hạn một. Chạy lại checkpoint: 108 reuse/0 fit, 1,5 s xử lý job, lock SHA không đổi.

Số đúng/140 theo S (hàng 3/4/5) và M (cột 1/2/3):

| D | S=3: M1/M2/M3 | S=4: M1/M2/M3 | S=5: M1/M2/M3 |
|---|---|---|---|
| 13 | 125 / 128 / 125 | 130 / 123 / 127 | 130 / 121 / 126 |
| 26 | 126 / 129 / 129 | 129 / 125 / 131 | **133** / 128 / 128 |
| 39 | 130 / 127 / 126 | 130 / 131 / 130 | 127 / 126 / 127 |

**Cấu hình thắng: D26/S5/M1**, 133/140 = **95,00% OOF**, fold **31/34/34/34**, std 0,037115, 264 tham số tự do, 0 warning. Hai hàng tiếp theo D26/S4/M3 và D39/S4/M2 cùng 131/140; chênh hai WAV, không khẳng định ưu thế chắc chắn. Theo file, D26/S5/M1 đúng riêng bốn file so runner đầu và runner đúng riêng hai file. Formula tham số: `S*(2*D*M+M−1)+(S−1)` cho mean/diag covariance, mixture simplex và transition học được; start cố định. Chọn theo số đúng nên không cần tie-break ở vị trí đầu. [Bảng đủ 27 hàng, từng fold, runtime và chẩn đoán](STAGE05_GRID_SEARCH_REPORT.md); [heatmap](docs/assets/stage05_grid_heatmaps.png), [trade-off](docs/assets/stage05_tradeoff.png). Quan sát tăng S/M không cải thiện đơn điệu; ví dụ D13/S5/M1 130/140 nhưng M2 121/140. Đây là validation dùng để chọn model, không phải test độc lập.

`MODEL_SELECTION_LOCK.json` SHA-256 **`a220aa9c6f576b70e9ef372335cec74e6a8de5047159e3441ba577f520749129`** chứa pipeline/feature/EM/covariance/init, D26/S5/M1, fold/config/source SHA, phiên bản môi trường, ranking và `selected_by_train_cv=true`, `retrained_on_full_train=false`, `test_evaluated=false`. Hai cờ false mô tả đúng thời điểm tạo lock, không được cập nhật sau test.

## Retrain, lưu/nạp và EM

Năm model cuối là fit mới, không lấy model fold: mỗi model 28 WAV/chuỗi train, tổng 5 fit. Vòng EM `/a,e,i,o,u/` là **12/20/44/28/26**; tất cả dừng theo tolerance, covariance tối thiểu lần lượt 0,03554/0,02746/0,04072/0,03489/0,04590, 0 warning/failure. [Năm đường EM cuối](docs/assets/stage06_final_em_five_panel.png) từ 28 chuỗi/lớp; năm PNG riêng ở `retrain/figures/em_final_{a,e,i,o,u}.png`. Raw history không làm mượt. `retrain/final_bundle.joblib` lưu năm model, preprocessing, label order, nguồn train, hashes và môi trường. Bundle SHA-256 **`537bc2f1d6025007595473414f87285b291b31c0f5f6c5aa132c7d95a70561b5`**. Nạp lại từ đĩa kiểm tra 25 Forward score và 5 path trên năm WAV train seed 42: tất cả khớp, score diff 0 (`retrain/verification.json`).

## Test chính thức

Sau lock và xác minh bundle, inference nạp đúng một bundle, không fit và không dùng nhãn thật trong feature/scoring. **70/70 WAV test xử lý, 0 failed, 67/70 đúng = 95,71%**; tổng confusion=70, diagonal=67. Mỗi file có đủ năm Forward score, true/pred/correct/status/T và đường dẫn tương đối trong `test_predictions.csv`. Precision/recall: /a/ 100%/92,86%; /e/ 100%/92,86%; /i/ 100%/92,86%; /o/ 87,50%/100%; /u/ 93,33%/100%. Confusion hàng thật/cột dự đoán:

| Thật \ Dự đoán | a | e | i | o | u |
|---|---:|---:|---:|---:|---:|
| a | 13 | 0 | 0 | 1 | 0 |
| e | 0 | 13 | 0 | 1 | 0 |
| i | 0 | 0 | 13 | 0 | 1 |
| o | 0 | 0 | 0 | 14 | 0 |
| u | 0 | 0 | 0 | 0 | 14 |

/o/ và /u/ đồng hạng đúng nhiều nhất (14/14); /a/, /e/, /i/ đồng hạng nhiều lỗi nhất (mỗi lớp 1). Ba cặp nhầm lớn nhất cùng có một file: `test/35MMQ/a`→/o/, `test/42FQT/e`→/o/, `test/42FQT/i`→/u/. [Confusion có highlight](docs/assets/stage06_test_confusion_highlight.png); số liệu gốc `test/test_metrics.json`, `test/test_predictions.csv`, `test/confusion_matrix.csv`. Các lỗi được phân tích sau test, không dùng để đổi model. CV 95,00% và test 95,71% thuộc hai tập speaker khác nhau; chênh này không chứng minh một tác động riêng của retrain.

## Viterbi test

Từ 70 sample_id đã sort, seed 42 chọn ngẫu nhiên năm file không lặp **trước dự đoán**, lưu `test/viterbi_selection.csv`: `test/42FQT/e`, `test/38MDS/a`, `test/40MHS/u`, `test/33MHP/a`, `test/45MDV/u`. Cả **5/5** decode bằng model **đã dự đoán**, bao gồm `/e/→/o/` sai; không thay mẫu để có hình đúng. Mỗi path có T frame và transition hợp lệ, timestamp theo tâm frame trong WAV gốc sau endpoint offset; `test/viterbi_paths.csv` lưu frame/state 0-based/path score. Năm PNG `test/figures/viterbi_test_*.png` có waveform, MFCC D26, colorbar và path. [Ví dụ nhầm `/e/→/o/`](docs/assets/stage06_viterbi_42FQT_e.png) cho thấy path của model `/o/`; state không có nhãn ngữ âm riêng. Viterbi path score khác năm Forward score dùng quyết định lớp.

## Môi trường, nghiệm thu và chạy lại

Python 3.11.9, NumPy 1.26.4, SciPy 1.17.1, scikit-learn 1.5.2, hmmlearn 0.3.3 trên Windows; một worker, OMP/OpenBLAS/MKL/NumExpr một thread. `cv/source_hashes.json`, `train_hashes.json`, `fold_manifest.csv`, `protocol.yaml`, `environment.txt`, 108 job checkpoint và EM/diagnostics/predictions/metrics lưu dưới run. `cv/verification.json` kiểm tra 540 model, 140 block feature D13/26/39, 0 speaker overlap và 700 score nạp lại. `test/test_feature_provenance.csv` lưu SHA test; `FINAL_RUN_MANIFEST.json` liên kết lock hash, bundle hash và trạng thái `complete` mà không sửa lock. Test có 0 fit call (`test/timing.json`).

Đã chạy lại **lệnh điều phối một lần trên checkpoint hiện có** để kiểm tra resume: CV reuse 108/108 job, 0 fit; pha final nạp lại bundle cũ. Đây là phép xác minh lại cùng model, không phải chọn/test cấu hình mới. SHA của `test_predictions.csv`, lock và bundle trước/sau chạy **không đổi**. `test/test_metrics_first_run.json`, `test/timing_first_run.json` và `cv/timing_first_run.json` giữ dấu lần đầu. Audit chỉ đọc `stage05_06.verify_artifacts` được lưu ở `FINAL_VERIFICATION.json`: 27 candidate, 540 fit, 3.780 OOF, 5 model retrain, 70 prediction và 198 frame Viterbi của 5 mẫu đều khớp; timestamp được tính lại từ endpoint offset, frame/hop và sample rate. `compileall`, 2 test Stage03 và `git diff --check` đều qua.

Lệnh scope `python tools/check_task_scope.py --task bt3 --base origin/main` vẫn báo `gitignore` ngoài ownership do chênh lệch đã có giữa branch và `origin/main`; `git status` của lượt này chỉ có thay đổi trong `assignments/bt3/`. Không sửa `.gitignore` để làm phép kiểm tra qua giả tạo. Tệp prompt `assignments/bt3/docs/PROMPT_CODEX_BT3_STAGE05_06.md` đã untracked trước lượt này và được giữ nguyên.

| Bất biến cần nghiệm thu | Bằng chứng | Kết quả |
|---|---|---|
| CV chỉ dùng 140 train, 4 fold speaker | fold manifest, train hashes, `cv/verification.json` | đạt |
| 27 candidate, 540 fit, 3.780 OOF | grid CSV, 108 checkpoint | đạt, 0 warning/failure |
| Lock trước retrain/test, hash bất biến | `MODEL_SELECTION_LOCK.json`, bundle, manifest cuối | đạt |
| 5 model retrain × 28 chuỗi, save/load | fit status, EM history, `retrain/verification.json` | đạt |
| Test đúng 70 dòng/mẫu số, confusion | predictions, metrics, matrix | đạt, 67/70 |
| 5 mẫu Viterbi chọn trước và path hợp lệ | selection/status/paths, 5 PNG | đạt, 5/5 |
| Artifact và 198 timestamp/path frame sau lưu | `FINAL_VERIFICATION.json` | đạt |

Chạy liền mạch từ terminal mới tại project root (run-id mới nếu đổi code/protocol; run-id cũ chỉ resume khi fingerprint khớp):

```powershell
.\.venv\Scripts\python.exe -m assignments.bt3.stage05_06.run --project-root . --run-id final_20261208
```

Chỉ inference một WAV bằng bundle đã lưu, không cần train data hay fit:

```powershell
.\.venv\Scripts\python.exe -m assignments.bt3.stage05_06.inference --bundle results/bt3/stage05_06/final_20261208/retrain/final_bundle.joblib --input <duong_dan_wav>
```

Đánh giá lại **cùng bundle đã khóa** bằng `python -m assignments.bt3.stage05_06.evaluate --project-root . --run-id final_20261208`; đây là kiểm tra lại inference, không phải lần chọn model mới. `assignments/bt3/stage05_06/` chứa `protocol.yaml`, `run.py`, `run_cv.py`, `run_final.py`, `inference.py`, `evaluate.py`, `postprocess.py`; tài liệu cập nhật trong `assignments/bt3/README.md`, `docs/RESEARCH_FINDINGS.md` và hai báo cáo Stage05/06. Hình chọn lọc trong `docs/assets/`; model/cache/log đầy đủ chỉ ở `results/`, không commit. Không gửi/nộp/chia sẻ bên ngoài trong lượt này.

**Giới hạn:** 140 WAV train và 70 WAV test đều nhỏ, mỗi speaker chỉ có năm nhãn; chênh 1–2 file giữa candidate không nên diễn giải là khác biệt chắc chắn. Pilot P0 và grid D/S/M đều dùng train validation để lựa chọn; test cuối là đánh giá giữ lại, không dùng tuning. Không quy chênh với BT1/BT2 thành lợi ích riêng HMM khi preprocessing/protocol khác.
