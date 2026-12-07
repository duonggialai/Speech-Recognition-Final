# BT3 - MFCC và GMM-HMM nguyên âm

Phạm vi riêng của thành viên BT3. Stage 01 khảo sát dataset nằm trong `stage01/`; xem [báo cáo](STAGE01_DATASET_ANALYSIS.md). Stage 02–04 đã có pipeline MFCC, baseline GMM-HMM và pilot preprocessing trên train; `config.yaml` cũ không thay thế config khóa riêng của từng Stage.

Stage 02 đã xử lý 140 WAV train thành hai ứng viên chuỗi MFCC `(T,13/26/39)`; xem [báo cáo Stage 02](STAGE02_PREPROCESSING_MFCC_REPORT.md), [nhật ký phát hiện](docs/RESEARCH_FINDINGS.md) và [danh mục hình](docs/STAGE02_FIGURE_INDEX.md). Chưa huấn luyện HMM hoặc dùng test để lựa chọn vùng.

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

Kết quả `results/bt3/stage03/<run_id>/` gồm fold manifest, EM history, diagnostics, 35 prediction validation, Viterbi, hình và bundle model. Chưa chạy test chính thức hay grid 27 cấu hình.

Stage 04 đã đối chiếu công thức covariance của hmmlearn 0.3.3, kiểm tra seed khởi tạo và chạy đủ 4 pipeline × 4 anchor × 4 fold = 320 fit trên 140 WAV train. Xem [báo cáo Stage 04](STAGE04_PREPROCESSING_PILOT_REPORT.md), [nhật ký phát hiện](docs/RESEARCH_FINDINGS.md) và protocol `stage04/protocol.yaml`. Run pilot `results/bt3/stage04/pilot_20261208/` có 16 hàng `pilot_summary.csv`, 64 hàng `pilot_fold_metrics.csv`, prediction/diagnostics/history, model/scaler checkpoint, log, môi trường và hình. Audit trước pilot ở `results/bt3/stage04/prior_audit_20261208/`. P0 full_speech không scaler được khuyến nghị **cho Stage 05**, chưa chọn cấu hình D/S/M cuối hoặc chạy test.

```powershell
.\.venv\Scripts\python.exe -m assignments.bt3.stage04.pilot --project-root . --run-id pilot_20261208
.\.venv\Scripts\python.exe -m assignments.bt3.stage04.verify --project-root . --run-id pilot_20261208
```

Pilot có checkpoint theo job; dùng run-id mới khi đổi code/config/feature/fold/policy. Audit chẩn đoán nhận `--run-id` mới và không ghi đè audit cũ.
