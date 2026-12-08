# BT3 - MFCC và GMM-HMM nguyên âm

Phạm vi riêng của thành viên BT3. Stage 01 khảo sát dataset nằm trong `stage01/`; xem [báo cáo](STAGE01_DATASET_ANALYSIS.md). Stage 02–04 đã có pipeline MFCC, baseline GMM-HMM và pilot preprocessing trên train; `config.yaml` cũ không thay thế config khóa riêng của từng Stage.

Stage 02 đã xử lý 140 WAV train thành hai ứng viên chuỗi MFCC `(T,13/26/39)`; xem [báo cáo Stage 02](STAGE02_PREPROCESSING_MFCC_REPORT.md), [nhật ký phát hiện](docs/RESEARCH_FINDINGS.md) và [danh mục hình](docs/STAGE02_FIGURE_INDEX.md). Ở thời điểm Stage02, chưa huấn luyện HMM hoặc dùng test để lựa chọn vùng.

```powershell
py -3.11 -m unittest discover -s assignments/bt3/stage02/tests -v
py -3.11 -m assignments.bt3.stage02.run --project-root . --run-id stage02_local_run
```

Đặt `--run-id` mới cho mỗi lần chạy; artifact ghi vào `results/bt3/stage02/<run_id>/` và thư mục này bị Git ignore.

Stage 03 baseline một fold đã chạy với `hmmlearn`: xem [báo cáo Stage 03](STAGE03_GMMHMM_BASELINE_REPORT.md). Stage 02 có guard tương phản năng lượng phiên bản v2; cache mới ở `results/bt3/stage02/stage02_v2_20261207/` được Stage 03 kiểm tra bằng source hash/config key.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s assignments/bt3/stage03/tests -v
.\.venv\Scripts\python.exe -m assignments.bt3.stage03.run --project-root . --fold 0 --run-id stage03_local_run
```

Kết quả `results/bt3/stage03/<run_id>/` gồm fold manifest, EM history, diagnostics, 35 prediction validation, Viterbi, hình và bundle model. Ở thời điểm Stage03, chưa chạy test chính thức hay grid 27 cấu hình; các bước này đã hoàn tất ở Stage05–06 bên dưới.

Stage 04 đã đối chiếu công thức covariance của hmmlearn 0.3.3, kiểm tra seed khởi tạo và chạy đủ 4 pipeline × 4 anchor × 4 fold = 320 fit trên 140 WAV train. Xem [báo cáo Stage 04](STAGE04_PREPROCESSING_PILOT_REPORT.md), [nhật ký phát hiện](docs/RESEARCH_FINDINGS.md) và protocol `stage04/protocol.yaml`. Run pilot `results/bt3/stage04/pilot_20261208/` có 16 hàng `pilot_summary.csv`, 64 hàng `pilot_fold_metrics.csv`, prediction/diagnostics/history, model/scaler checkpoint, log, môi trường và hình. Audit trước pilot ở `results/bt3/stage04/prior_audit_20261208/`. P0 full_speech không scaler được khuyến nghị **cho Stage 05**, chưa chọn cấu hình D/S/M cuối hoặc chạy test.

```powershell
.\.venv\Scripts\python.exe -m assignments.bt3.stage04.pilot --project-root . --run-id pilot_20261208
.\.venv\Scripts\python.exe -m assignments.bt3.stage04.verify --project-root . --run-id pilot_20261208
```

Pilot có checkpoint theo job; dùng run-id mới khi đổi code/config/feature/fold/policy. Audit chẩn đoán nhận `--run-id` mới và không ghi đè audit cũ.

## Stage 05–06: grid, khóa model, retrain và test

Stage05–06 đã chạy trong `results/bt3/stage05_06/final_20261208/`: 27 D/S/M × 4 fold speaker = 540 fit CV, khóa **P0 full_speech không scaler, D26/S5/M1** bằng 133/140 OOF; retrain 5 model mới trên 140 train rồi đánh giá đúng bundle đã lưu trên 70 test, **67/70**. Xem [báo cáo tổng hợp](STAGE05_06_FINAL_REPORT.md), [bảng grid](STAGE05_GRID_SEARCH_REPORT.md), [đánh giá cuối](STAGE06_FINAL_EVALUATION_REPORT.md) và [nhật ký phát hiện](docs/RESEARCH_FINDINGS.md). Label order cố định là `a,e,i,o,u`.

Từ **terminal PowerShell mới tại project root**, chạy liền mạch hai pha bằng `.venv` đã có:

```powershell
.\.venv\Scripts\python.exe -m assignments.bt3.stage05_06.run --project-root . --run-id final_20261208
```

Wrapper giới hạn OMP/OpenBLAS/MKL/NumExpr về một thread và gọi `run_cv` rồi `run_final` trong hai process. `cv/jobs/` lưu checkpoint từng cấu hình/fold; cùng fingerprint/config/source/140 train SHA/fold/library sẽ reuse, đổi một phần thì phải dùng run-id mới. Run đầu fit 108 job trong 737,5 s; lần kiểm tra resume 108 reuse/0 fit, lock hash bất biến. `cv/` có `grid_summary.csv` (27 hàng), `grid_fold_metrics.csv` (108), `grid_predictions.csv` (3.780), fit/EM diagnostics, lock, hình và log. `retrain/` có bundle, 5 EM curves, save-load verification. `test/` có 70 prediction, metrics, confusion, 5 Viterbi và provenance. `FINAL_RUN_MANIFEST.json` nối ba pha; model/cache lớn ở `results/`, không đưa vào Git.

Chỉ suy luận một WAV từ bundle đã lưu, **không cần train data và không gọi fit**:

```powershell
.\.venv\Scripts\python.exe -m assignments.bt3.stage05_06.inference --bundle results/bt3/stage05_06/final_20261208/retrain/final_bundle.joblib --input <duong_dan_wav>
```

Đánh giá lại **cùng** bundle trên manifest test (không train lại, không chọn model khác):

```powershell
.\.venv\Scripts\python.exe -m assignments.bt3.stage05_06.evaluate --project-root . --run-id final_20261208
```

Lệnh đánh giá kiểm tra lock/bundle/config hash, chọn cùng năm Viterbi bằng seed 42, giữ đủ 70 file trong mẫu số và xuất `test/test_metrics.json`, `test_predictions.csv`, `confusion_matrix.csv`, `viterbi_paths.csv`. Test chỉ được dùng sau lock/retrain; không sửa model theo test.

Kiểm tra nhất quán các artifact đã lưu mà **không fit hoặc chấm test lại**:

```powershell
.\.venv\Scripts\python.exe -m assignments.bt3.stage05_06.verify_artifacts --project-root . --run-id final_20261208
```

Lượt kiểm tra sau cùng đã lưu kết quả ở `results/bt3/stage05_06/final_20261208/FINAL_VERIFICATION.json`; lệnh điều phối chạy lại trên cùng checkpoint đã reuse 108/108 job, không đổi lock, bundle hoặc bảng prediction.

## Stage 07 — Hình và tài liệu bàn giao

Xem [báo cáo bàn giao](STAGE07_HANDOFF_REPORT.md), [đoạn BT3 ghép báo cáo nhóm](docs/BT3_REPORT_READY.md), [dàn ý thuyết trình](docs/BT3_PRESENTATION_OUTLINE.md) và [danh mục hình](docs/BT3_FINAL_FIGURE_INDEX.md). Script dưới đây chỉ đọc bảng kết quả, WAV nguồn và config khóa để vẽ lại hình; không fit model hoặc chấm test lại:

```powershell
.\.venv\Scripts\python.exe -m assignments.bt3.stage07.plot_handoff --project-root .
```

Môi trường đã ghi trong `results/bt3/stage05_06/final_20261208/cv/environment.txt`: Python 3.11.9, NumPy 1.26.4, SciPy 1.17.1, scikit-learn 1.5.2, hmmlearn 0.3.3, Windows; một worker và các thư viện tính toán giới hạn một thread. Lệnh điều phối CV → retrain → test và lệnh inference một WAV ở phần trên. Inference chỉ cần WAV đầu vào, code, dependency và `retrain/final_bundle.joblib`; không cần train WAV, không gọi fit.

`configs/vowel_split.csv` là manifest bắt buộc. Đường dẫn của nó trỏ đến `Dataset_vowels/NguyenAmHuanLuyen-16k/<speaker>/<vowel>.wav` và `Dataset_vowels/NguyenAmKiemThu-16k/<speaker>/<vowel>.wav` tại project root. Hai thư mục là dữ liệu do nhóm/giảng viên cung cấp, bị Git ignore; không lấy từ repo clone hoặc tự chia lại. Cần đặt đúng cấu trúc manifest và kiểm tra đủ 140 train/70 test nếu tái chạy từ đầu. Với clone không có `results/`, tạo `.venv` và cài dependency theo môi trường dự án, nhận dataset theo kênh nội bộ, rồi dùng run-id mới cho lệnh điều phối. Không được nhận là đã tái lập kết quả `final_20261208` nếu thiếu dataset, config, source version và môi trường tương ứng.

`results/bt3/stage05_06/final_20261208/` chứa `cv/` (fold manifest, config, grid, lock, 108 checkpoint job), `retrain/` (bundle năm model, EM, verification), `test/` (70 prediction, metrics, confusion, năm path) và `FINAL_RUN_MANIFEST.json`. `results/bt3/stage07_handoff/handoff_20261208/` chứa hình phiên bản mới, hash nền và kiểm tra căn trục. Toàn bộ `results/`, `Dataset_vowels/`, `*.joblib` bị Git ignore; năm hình chọn lọc nhỏ được copy vào `docs/assets/` để dùng trong báo cáo. Bàn giao kết quả chạy cần chuyển riêng tối thiểu bundle, lock, best config, stage02 config, fold/manifest, bảng prediction/metric, verification, environment, figure checks và các hash/manifest; kiểm tra SHA trước khi sử dụng. Checkpoint CV chỉ cần nếu muốn resume đúng run và phải được chuyển riêng, không commit.

Người tích hợp cần quyết định kênh chia sẻ dataset và artifact ngoài Git, cùng cách xử lý kiểm tra scope khi `.gitignore` của branch lệch `origin/main`. Phạm vi BT3 không sửa `.gitignore`, foundation hoặc tài liệu trạng thái cấp dự án.

## Stage 08 — Nghiên cứu giải thích sau khóa

[Báo cáo Stage08](docs/STAGE08_EXPLANATORY_STUDY_REPORT.md), [bốn câu chuyện](docs/BT3_EXPLANATORY_STORIES.md) và [danh mục hình](docs/STAGE08_FIGURE_INDEX.md) phân tích grid/checkpoint cũ, fit đối chứng **chỉ trên train/CV**, và giải thích ba lỗi test bằng **bundle đã khóa**. Run là `results/bt3/stage08/study_20261208/`, chứa protocol, 123 hash nguồn, bảng CSV, checkpoint và 11 hình; toàn bộ bị Git ignore. Các kết quả này có nhãn `exploratory_post_selection/post_test_research`, không thay lock, final bundle hoặc test chính thức 67/70.

```powershell
.\.venv\Scripts\python.exe -m assignments.bt3.stage08.retrospective
.\.venv\Scripts\python.exe -m assignments.bt3.stage08.experiments
.\.venv\Scripts\python.exe -m assignments.bt3.stage08.equal_budget_v2
.\.venv\Scripts\python.exe -m assignments.bt3.stage08.order_probe
.\.venv\Scripts\python.exe -m assignments.bt3.stage08.forensics
.\.venv\Scripts\python.exe -m assignments.bt3.stage08.plots
.\.venv\Scripts\python.exe -m assignments.bt3.stage08.verify
```

`equal_budget_v2` giữ lại lỗi kiểm tra API GMM ban đầu và chạy 20 fit thật bằng scikit-learn 1.5.2. Mỗi job có fingerprint và không dùng test trong model mới; dùng cùng môi trường/giới hạn thread đã ghi ở Stage05–06. Không mở thêm grid hay lấy seed thắng theo validation từ nghiên cứu này.
