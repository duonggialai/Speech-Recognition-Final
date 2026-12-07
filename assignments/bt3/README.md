# BT3 - MFCC và GMM-HMM nguyên âm

Phạm vi riêng của thành viên BT3. Stage 01 khảo sát dataset nằm trong `stage01/`; xem [báo cáo](STAGE01_DATASET_ANALYSIS.md). Các mục MFCC/GMM-HMM trong `config.yaml` vẫn là dự kiến cho stage sau.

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
