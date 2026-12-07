# Báo cáo cấu trúc repository hiện tại

**Ngày khảo sát:** 07/12/2026  
**Nhánh:** `feature/bt3-Tai`  
**Phạm vi:** kiểm kê file/thư mục đang có trong workspace, không chạy mô hình hoặc thay đổi dữ liệu.

## 1. Cách đọc cấu trúc

Dự án có hai lớp code chính: `src/speechlab/` là **foundation dùng chung** cho bốn bài; `assignments/bt1/` đến `assignments/bt4/` là **vùng riêng của từng bài**. Các config ở root định nghĩa dữ liệu và xử lý chung; mỗi bài có config và lệnh chạy riêng. `results/` chứa đầu ra từ các lần chạy và bị Git bỏ qua. Vì vậy một bài có thể có code/tài liệu trong `assignments/` nhưng kết quả chạy lại nằm trong `results/`.

```text
Speech-Recognition-Final/
├── .github/             PR template và workflow kiểm tra phạm vi bài
├── app/                 vị trí dự kiến cho giao diện; hiện chỉ có README
├── assignments/         code, config, test, ghi chép theo BT1–BT4
├── checkpoints/         vị trí model; hiện chỉ có README
├── configs/             cấu hình chung và manifest split nguyên âm
├── data/                vị trí dự kiến cho BT4 và feature cache; hiện chỉ có README
├── Dataset_vowels/      dataset nguyên âm dùng trong pipeline hiện tại
├── docs/                thiết kế, yêu cầu, audit, quy trình nhóm, trạng thái chung
├── documents/           vị trí dự kiến để tổ chức tài liệu; hiện chỉ có README
├── reports/             vị trí báo cáo/slide tổng hợp; hiện chỉ có README
├── results/             đầu ra chạy thực tế; hiện có BT3 Stage 01
├── src/speechlab/       package foundation dùng chung
├── tests/               test của foundation
├── TLTK/                tài liệu nguồn local và một bản dataset nguyên âm khác
├── tools/               script audit, smoke test, kiểm tra phạm vi Git
├── AGENTS.md            quy tắc làm việc trong repository
├── README.md            giới thiệu và hướng dẫn tổng quan
├── pyproject.toml       package Python, CLI và cấu hình pytest
├── requirements.txt    dependency trực tiếp
└── requirements-lock.txt  phiên bản dependency đã khóa từ Stage 1
```

Các mục `app/`, `checkpoints/`, `data/`, `documents/`, `reports/` chủ yếu là chỗ dành sẵn. Sự có mặt của thư mục **không** có nghĩa chức năng hoặc dataset tương ứng đã triển khai.

## 2. Dataset và tài liệu nguồn

| Vị trí | Nội dung thực tế | Vai trò |
|---|---|---|
| `Dataset_vowels/NguyenAmHuanLuyen-16k/` | 28 thư mục speaker, 140 WAV | Train chính thức cho BT1–BT3 |
| `Dataset_vowels/NguyenAmKiemThu-16k/` | 14 thư mục speaker, 70 WAV | Test chính thức cho BT1–BT3 |
| `TLTK/Dataset_vowels/` | Cùng cây 210 WAV | Bản thứ hai trong tài liệu local; không được pipeline trỏ tới |
| `TLTK/Tai lieu tham khao/` | 9 PDF | Tài liệu học phần/tham khảo, gồm một bài báo về cách viết báo cáo |
| `TLTK/Mẫu quyển báo cáo/` | `Template_BaoCao.docx` | Mẫu báo cáo local |
| `TLTK/` | Đề thi `.docx` | Yêu cầu bài gốc |

Hai cây `Dataset_vowels/` và `TLTK/Dataset_vowels/` có cùng 210 đường dẫn WAV tương đối; SHA-256 khớp **210/210** cặp tại thời điểm khảo sát. `configs/vowel_split.csv` trỏ tới `Dataset_vowels/` ở root. Không tự di chuyển/xóa một trong hai cây: dữ liệu gốc thuộc phạm vi bảo vệ của `AGENTS.md`. `TLTK/` và `Dataset_vowels/` bị `.gitignore` loại khỏi Git.

`data/raw/words/` là **đường dẫn dự kiến** cho dữ liệu 52 từ của BT4, chưa có dataset/TextLabels trong workspace. `data/cache/` cũng chỉ là vị trí dự kiến cho cache đặc trưng.

## 3. Cấu hình và package dùng chung

| Vị trí | Chứa gì |
|---|---|
| `configs/common.yaml` | Đường dẫn dữ liệu, seed, audio, framing, endpoint, validation và runtime dùng chung |
| `configs/vowel_split.csv` | 210 hàng `sample_id`, path, train/test, speaker, nhãn; nguồn split chính thức 140/70 |
| `src/speechlab/config.py` | Đọc/kiểm tra config |
| `src/speechlab/data/` | Nhãn, manifest WAV, split validation theo speaker |
| `src/speechlab/preprocessing/` | Đọc audio, tìm endpoint, chia frame |
| `src/speechlab/features/` | FFT, MFCC, delta và cache |
| `src/speechlab/models/prototypes.py` | Prototype và quyết định bằng khoảng cách cho baseline |
| `src/speechlab/evaluation/` | Metrics, export và hình |
| `src/speechlab/cli.py`, `__main__.py` | CLI chung; hiện code CLI có lệnh `audit` |

`src/speechlab/models/` **chưa có** module GMM-HMM. Việc có `hmmlearn` trong dependency không có nghĩa mô hình BT3/BT4 đã được huấn luyện. `tests/` kiểm thử foundation; `tools/audit_vowels.py` audit dataset, `tools/stage1_smoke.py` thử pipeline nền, còn `tools/check_task_scope.py` kiểm tra file thay đổi trên branch bài tập.

## 4. Bốn bài tập trong `assignments/`

| Bài | File/thư mục hiện có | Trạng thái có thể xác nhận từ workspace |
|---|---|---|
| BT1 | `config.yaml`, `pipeline.py`, `run.py`, `validation.py`, `tests/`, `docs/` và hình chọn lọc | Đã có baseline FFT và các thí nghiệm được ghi trong README/báo cáo riêng |
| BT2 | `config.yaml`, `pipeline.py`, `run.py`, `tests/`, `docs/` và hình chọn lọc | Đã có baseline MFCC và phần K-means theo README riêng |
| BT3 | `config.yaml`, `README.md`, `STAGE01_DATASET_ANALYSIS.md`, `stage01/` gồm code EDA/config/test | Đã khảo sát dữ liệu; chưa có code MFCC/GMM-HMM riêng hoặc model BT3 |
| BT4 | `config.yaml`, `README.md` | Mới có cấu hình dự kiến; thiếu dataset/TextLabels để triển khai thực nghiệm |

`assignments/bt3/config.yaml` hiện chứa cấu hình dự kiến cho MFCC 13/26/39 và GMM-HMM; không phải bằng chứng một lần train. `assignments/bt3/stage01/` chỉ làm EDA với `analysis.py`, `plots.py`, `run.py`, `config.yaml`, `tests/test_analysis.py`. Báo cáo kết quả của Stage này ở `assignments/bt3/STAGE01_DATASET_ANALYSIS.md`.

## 5. Kết quả, báo cáo và Git

`results/` hiện có cây `results/bt3/stage01/`: 10 file ở gốc run (metadata, quality, issues, summary, leakage report, config, manifest, môi trường, log) và 19 PNG trong `figures/`. Không thấy thư mục `results/bt1/`, `results/bt2/` hoặc `results/bt4/` trong workspace hiện tại. BT1/BT2 vẫn có tài liệu kết quả và hình **chọn lọc** trong `assignments/bt1/docs/` và `assignments/bt2/docs/`; cần phân biệt chúng với artifact run đầy đủ. `results/*`, checkpoint lớn, dataset và tài liệu nguồn được `.gitignore` bỏ qua.

`.github/PULL_REQUEST_TEMPLATE.md` và `.github/workflows/task-scope.yml` phục vụ quy trình làm việc nhóm. Trên branch `feature/bt3-Tai`, quy tắc trong `AGENTS.md` và `docs/TEAM_WORKFLOW.md` giới hạn file chỉnh sửa vào `assignments/bt3/`; foundation và tài liệu cấp dự án do người tích hợp quản lý. Vì vậy báo cáo cấu trúc này được lưu trong vùng BT3.

## 6. Những điểm dễ gây nhầm lẫn

1. `TLTK/` chứa thêm một bản 210 WAV giống dữ liệu ở root; pipeline hiện dùng bản root qua manifest. Đây là **hai vị trí vật lý**, không phải 420 mẫu độc lập.
2. `docs/PROJECT_STATUS.md` ghi trạng thái chung cập nhật đến 03/12/2026 và còn nói Stage 2 chưa bắt đầu; các file BT1/BT2 và BT3 Stage 01 hiện có cho thấy tài liệu này chưa phản ánh toàn bộ tiến độ branch hiện tại. Nên đọc README của từng bài để biết phần việc riêng mới hơn.
3. `documents/` là nơi dự kiến tổ chức tài liệu, trong khi đề, PDF và mẫu hiện nằm thực tế ở `TLTK/`.
4. `reports/` dành cho sản phẩm tổng hợp; báo cáo và asset theo bài hiện ở `assignments/btX/docs/` hoặc `assignments/bt3/`.
5. `results/` bị Git bỏ qua; việc clone repository có thể không kèm các artifact chạy local. Hình chọn lọc của BT1/BT2 lại nằm trong thư mục bài và xuất hiện trong Git.
6. README/config của BT4 và thư mục rỗng không chứng minh hệ thống 52 từ đã hoạt động.

## 7. Đường đi của một lần chạy

```text
configs/common.yaml + configs/vowel_split.csv
                │
                ▼
Dataset_vowels/ → src/speechlab/ (foundation)
                         │
                         ▼
                 assignments/btX/ (logic từng bài)
                         │
                         ▼
                 results/btX/<run_id>/ (artifact local)
                         │
                         ▼
                 assignments/btX/docs/ hoặc reports/ (kết quả chọn lọc)
```

Riêng BT3 Stage 01, lệnh chạy là `py -3.11 -m assignments.bt3.stage01.run --project-root .`; nó đọc manifest/WAV và ghi vào `results/bt3/stage01/` mà không huấn luyện mô hình.

## 8. Cách khảo sát và giới hạn

Báo cáo được lập từ `rg --files`, liệt kê thư mục bằng PowerShell, đọc README/config/source liên quan, kiểm tra `git status`, đếm WAV và so SHA-256 hai cây dataset bằng Python 3.11. Đây là ảnh chụp workspace ngày 07/12/2026, không phải kiểm thử lại accuracy của BT1/BT2. Không sửa dữ liệu, foundation, dependency hoặc tài liệu trạng thái chung.
