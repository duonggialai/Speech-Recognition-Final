# Project Status

## Trạng thái tổng quan

- Ngày cập nhật: 03/12/2026.
- Stage hiện tại: **Stage 1 - Foundation**.
- Kết quả: **Hoàn thành Stage 1**.
- Stage 2: **Chưa bắt đầu**.
- Pipeline foundation: **Đã triển khai và kiểm thử**.
- Model/UI: **Chưa triển khai**.
- Kết quả accuracy/confusion matrix/checkpoint: **Chưa có**.

## Những gì đã kiểm tra

### Repository và công cụ

- Repository Git đã được khởi tạo, commit Stage 1 đã đồng bộ với `origin/main` trước đợt tái cấu trúc này.
- Đã triển khai loader/manifest, group split, audio, endpoint, framing, FFT, MFCC/delta, cache, Euclidean, metrics/export/plots và CLI audit.
- Git 2.45.1.windows.1 khả dụng.
- PowerShell 7.6.9, Windows 64-bit, 12 logical processors được quan sát.
- Đã cài Windows CPython 3.11.9 và tạo `.venv` riêng trong project.
- Đã cài/khóa NumPy, SciPy, librosa, SoundFile, scikit-learn, hmmlearn, Pandas, Matplotlib, Seaborn, joblib, PyYAML và pytest.
- Lệnh trong tài liệu dùng trực tiếp `.venv\Scripts\python.exe` để không phụ thuộc PATH/launcher.
- Không phát hiện `ffmpeg/ffprobe`; đây chưa phải blocker nếu SoundFile đọc được WAV ở Stage 1.

### Đề và tài liệu

- Đề Word 7 trang đã được đọc và lập requirements matrix.
- Tám PDF tham khảo đã được kiểm kê; các phần liên quan endpoint, short-time FFT, MFCC, K-means, Euclidean và HMM đã được đối chiếu.
- Không tìm thấy slide/code HMM mẫu riêng, video, mẫu báo cáo, nội dung Teams hoặc luận văn HMM được nhắc trong kế hoạch.

### Dataset

- Đã audit 210 WAV bằng standard library và hash SHA-256.
- Thư mục vật lý: 28 speaker/140 file train và 14 speaker/70 file test.
- Theo cập nhật chính thức của giảng viên ngày 03/12/2026, split BT1-BT3 là 28 speaker/140 file train và 14 speaker/70 file test qua `configs/vowel_split.csv`.
- Tất cả file mono PCM 16-bit, 16 kHz, đọc được và đủ nhãn.
- Không có speaker/hash overlap, file im lặng hoặc clipping số nguyên trực tiếp.
- Dataset BT4 và `TextLabels` chưa có.

## File được tạo ở Stage 0

- `.gitignore`
- `AGENTS.md`
- `README.md`
- `docs/REQUIREMENTS_MATRIX.md`
- `docs/DATASET_AUDIT.md`
- `docs/REFERENCE_NOTES.md`
- `docs/DESIGN.md`
- `docs/PROJECT_STATUS.md`
- `tools/audit_vowels.py` - audit chỉ-đọc, không cần package ngoài
- `pyproject.toml`, `requirements.txt`
- `configs/common.yaml`, `configs/vowel_split.csv` và `assignments/bt1..bt4/config.yaml`
- `src/speechlab/` và các subpackage rỗng
- `data/`, `documents/`, `experiments/`, `checkpoints/`, `results/`, `reports/`, `tests/`, `app/`

Không file dữ liệu hoặc tài liệu nguồn nào bị sửa.

## File triển khai ở Stage 1

- `src/speechlab/config.py`
- `src/speechlab/data/labels.py`, `manifest.py`, `splits.py`
- `src/speechlab/preprocessing/audio.py`, `endpoint.py`, `framing.py`
- `src/speechlab/features/fft.py`, `mfcc.py`, `deltas.py`, `cache.py`
- `src/speechlab/models/prototypes.py`
- `src/speechlab/evaluation/metrics.py`, `exports.py`, `plots.py`
- `src/speechlab/cli.py`, `src/speechlab/__main__.py`
- `tests/test_*.py` gồm unit và real-data integration tests
- `tools/stage1_smoke.py`
- `requirements-lock.txt`

## Blocker và rủi ro

| Mức | Vấn đề | Tác động | Hành động cần thiết |
|---|---|---|---|
| Cao | Chưa có dataset BT4/TextLabels | Không thể audit/train BT4 | Tải/copy dataset chính thức vào workspace và audit lại |
| Trung bình | Thiếu code/slide HMM GV | Topology/API có thể lệch mong đợi | Bổ sung slide/code hoặc xác nhận dùng hmmlearn |
| Trung bình | Chưa có post Teams/mẫu báo cáo | Rủi ro nộp GitHub/báo cáo sai format | Bổ sung trước Stage 6, tốt nhất từ sớm |

## Các kiểm tra/lệnh thực sự đã chạy

- Liệt kê toàn bộ workspace và tài liệu bằng PowerShell/`rg`.
- `git -C D:\XLTN\THICK rev-parse --show-toplevel` -> không phải Git repository.
- `python --version` -> Python 3.11.10.
- `python -m pip --version` -> không có module `pip`.
- Import discovery cho các dependency dự kiến -> chưa có package nào.
- Đọc metadata WAV, sample, duration và PCM bằng Python standard library.
- SHA-256 toàn bộ WAV và kiểm tra trùng lặp bằng Python/PowerShell.
- `pdfinfo` kiểm tra số trang của tám PDF; `pdftoppm` render các trang liên quan để đọc trực quan.
- Đọc XML nội bộ của DOCX; metadata ghi 7 trang và nội dung được đối chiếu đầy đủ.

## Kiểm thử và bằng chứng Stage 1

- `python -m pytest -q` sau khi tách vùng làm việc và cập nhật split -> **17 passed**.
- Coverage foundation -> **85%** tổng thể.
- `tools/stage1_smoke.py` -> **210 processed, 0 failed**.
- Mỗi nguyên âm xử lý đủ 28 file train và 14 file test.
- MFCC trên vùng 1/3 giữa có từ 2 đến 12 frame; chuỗi ngắn được delta xử lý xác định, không crash.
- CLI audit xuất `dataset_manifest.csv`, `summary.json`, `environment.json` tại `results/stage1/audit/`.
- Package wheel `speechlab==0.1.0` và lệnh `speechlab.exe` được tạo thành công.
- Không chạy classifier, không tính accuracy BT1 và không tạo confusion matrix BT1.

## Gate Stage 1

- [x] Windows CPython 3.11 và `.venv` hoạt động.
- [x] Dependency cài/import được và có lock file.
- [x] Manifest dùng split chính thức đúng 140/70, không leak speaker.
- [x] Audio loader xử lý mono/stereo/resample và lỗi đầu vào.
- [x] Endpoint có trạng thái/lý do, không fallback âm thầm.
- [x] Framing, Hamming và vùng 1/3 giữa có test.
- [x] FFT đủ `N_FFT` chiều có test đối xứng/shape.
- [x] MFCC/delta có shape 13/26/39 và xử lý chuỗi ngắn.
- [x] Cache, Euclidean, metrics, CSV/JSON, plot và CLI audit có test.
- [x] Smoke toàn bộ 210 WAV thật đạt.
- [x] Dừng trước Stage 2.

## Gate Stage 0

- [x] Đọc đề gốc và phân loại yêu cầu bắt buộc/đề xuất.
- [x] Kiểm kê workspace, Git và Python.
- [x] Audit trực tiếp dataset nguyên âm.
- [x] Kiểm kê và đọc các phần PDF liên quan.
- [x] Ghi rõ tài nguyên còn thiếu và không giả định đã có.
- [x] Thiết kế module, manifest, CV, output, checkpoint và CLI.
- [x] Ghi trạng thái các quyết định chưa chốt.
- [x] Tạo bộ tài liệu Stage 0 và quy tắc làm việc.
- [x] Dừng trước Stage 1.

## Điều kiện vào Stage 2

1. Dùng foundation/config Stage 1 và không thay split chính thức 28 train/14 test.
2. BT1 phải chạy đủ full FFT 512/1024/2048 và hai tầng trung bình.
3. Chỉ tạo kết quả từ run thật; lưu prediction/metric/plot theo `run_id`.
4. Không dùng test để điều chỉnh endpoint hoặc normalization.

## Đề xuất phạm vi Stage 2

Chỉ triển khai BT1: tạo prototype hai tầng, chạy `N_FFT=512/1024/2048`, xuất prediction đầy đủ, accuracy, năm prototype và confusion matrix theo đề. Dừng trước BT2.

## Tái cấu trúc làm việc nhóm ngày 03/12/2026

- Đã đơn giản hóa mỗi bài về một prefix duy nhất `assignments/bt1/` đến `assignments/bt4/`.
- BT1 có sẵn scaffold, test area và nhật ký `WORKLOG/ERRORS/DECISIONS`; BT2-BT4 chỉ giữ README/config cho đến khi bắt đầu.
- Đã thêm `docs/TEAM_WORKFLOW.md` quy định branch và quyền sở hữu đường dẫn.
- Đã thêm `tools/check_task_scope.py` và GitHub Action để chặn Pull Request bài tập sửa foundation hoặc vùng bài khác.
- Foundation và dataset vẫn dùng chung; thành viên BT1-BT3 đọc cùng `configs/vowel_split.csv`.
- Chưa triển khai thuật toán của Stage 2 hoặc các bài tiếp theo trong đợt tái cấu trúc này.

### Bằng chứng kiểm thử sau tái cấu trúc

- `python -m pytest -q` sau layout đơn giản -> **17 passed in 14.68s**.
- CLI audit -> train **140 file/28 speaker**, test **70 file/14 speaker**, tất cả `failed=0`.
- `tools/stage1_smoke.py` -> **210 processed, 0 failed**; mỗi nhãn có 28 train và 14 test.
- `python assignments/bt1/run.py` -> scaffold BT1 chạy được và báo rõ `pipeline status=not_started`.
- Bốn file `assignments/btX/config.yaml` đều kế thừa được `configs/common.yaml` và trả đúng `task`.
