# Nhận dạng nguyên âm và từ rời rạc bằng FFT, MFCC, K-means và GMM-HMM

| Thông tin | Nội dung |
| --- | --- |
| Học phần | Xử lí tiếng nói |
| Lớp học phần | 23.14 |
| Tên đề tài | Nhận dạng nguyên âm và từ rời rạc bằng FFT, MFCC, K-means và GMM-HMM |
| Giảng viên hướng dẫn | TS. Ninh Khánh Duy |

**Thành viên nhóm** (theo báo cáo hiện tại):

| Sinh viên | Mã số sinh viên | BT | ID
| --- | --- | --- | --- |
| Nguyễn Văn Dương | 102230341 | BT1,2 | duonggialai
| Nguyễn Văn Tài | 102230371 | BT3 | nvttai05
| Lưu Hoàng Phúc | 102230366 | BT4 | PhucLuu2809

## 1. Tổng quan và dữ liệu

Dự án gồm bốn bài nhận dạng tiếng nói không phụ thuộc người nói. BT1–BT3 nhận dạng năm nguyên âm `/a, e, i, o, u/`; BT4 nhận dạng 52 từ rời rạc. Phần xử lý chung ở `src/speechlab/`; mã riêng từng bài ở `assignments/bt1/` đến `assignments/bt4/`.

Theo **cập nhật chính thức ngày 03/12/2026**, bộ nguyên âm có **28 người/140 WAV Train** và **14 người/70 WAV Test**. Con số 21/21 trong đề Word cũ đã được thay thế. Các pipeline dùng `configs/vowel_split.csv`, đúng hai thư mục vật lý trong `Dataset_vowels/`; không tự chia lại WAV. BT4 dùng **20 người × 52 từ = 1.040 WAV Train** và validation theo người nói.

| Bài | Đặc trưng và mô hình | Kết quả đã báo cáo | Tập đánh giá |
| --- | --- | ---: | --- |
| BT1 | FFT, năm vector trung bình, Euclidean; bản tốt hơn dùng `log1p + L2` | 63/70 = **90,00%** | 70 WAV Test nguyên âm |
| BT2 | MFCC 13 chiều, K-means `K=2`, Euclidean | 65/70 = **92,86%** | 70 WAV Test nguyên âm |
| BT3 | MFCC 26 chiều, GMM-HMM 5 state × 1 Gaussian | 67/70 = **95,71%** | 70 WAV Test nguyên âm |
| BT4 | MFCC 39 chiều, GMM-HMM 7 state × 2 Gaussian, định tâm cepstral | 871/1.040 = **83,75%** | 5-fold validation trên Train; **chưa phải Test** |

Số liệu BT1–BT2 đối chiếu với artifact trong repo. Số liệu BT3–BT4 theo [báo cáo BT3](assignments/bt3/STAGE05_06_FINAL_REPORT.md) và [tổng hợp BT4](assignments/bt4/docs/KET_QUA_BT4_CHO_BAO_CAO.md). Run/bundle lớn của BT3 không có trong checkout này; cần artifact riêng để xác minh lại đúng run. Không so sánh trực tiếp 83,75% của BT4 với accuracy Test BT1–BT3 vì dữ liệu, số lớp và cách đánh giá khác nhau.

## 2. Cài đặt và chuẩn bị dữ liệu

Các lệnh dưới đây dùng **PowerShell tại thư mục gốc repository** và Python 3.11:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe -m pip install . --no-deps
```

Để mở notebook BT4 trong VS Code/Jupyter, cài thêm dependency riêng và chọn kernel `.venv`:

```powershell
.\.venv\Scripts\python.exe -m pip install -r assignments\bt4\requirements-bt4.txt
```

Đặt dữ liệu do nhóm/giảng viên cung cấp đúng vị trí. Repository không chứa WAV, `TextLabels.docx` hay tài liệu tham khảo có bản quyền.

```text
Dataset_vowels/
├── NguyenAmHuanLuyen-16k/<speaker>/<a|e|i|o|u>.wav
└── NguyenAmKiemThu-16k/<speaker>/<a|e|i|o|u>.wav

assignments/bt4/data/words/
├── train/A/ ... train/T/     # 20 người, mỗi người 52 từ
└── TextLabels.docx          # mã VC001–VC052 và tên từ
```

Kiểm kê bộ nguyên âm và kiểm thử BT1–BT2:

```powershell
.\.venv\Scripts\python.exe tools\audit_vowels.py Dataset_vowels
.\.venv\Scripts\python.exe -m pytest assignments\bt1\tests assignments\bt2\tests -q
```

Không dùng 70 WAV Test để chỉnh ngưỡng, seed hay chuẩn hóa. BT1–BT3 tách người nói giữa Train/Test; validation trên Train cũng tách theo người nói. Với lệnh tạo run, dùng `--run-id` chưa tồn tại hoặc bỏ cờ này để tự đặt tên. Các lệnh Python được viết trên **một dòng** để chạy thuận tiện trong PowerShell.

## 3. Bài tập 1 — FFT và vector mẫu trung bình

### 3.1. Quy trình

```text
Train: 140 WAV → tìm tiếng nói bằng STE → lấy 1/3 giữa → khung 25 ms, dịch 10 ms,
       Hamming → FFT độ lớn từng khung → trung bình theo file → trung bình 28 file/lớp
       → 5 vector mẫu /a, e, i, o, u/

Test:  70 WAV → cùng cách trích vector → 5 khoảng cách Euclidean tới 5 mẫu
       → chọn khoảng cách nhỏ nhất → nhãn dự đoán và Đúng/Sai
```

Baseline dùng FFT đủ `N_FFT=512, 1024, 2048`, chưa chuẩn hóa. Bản cải tiến nén biên độ phổ từng khung bằng `log1p` và chuẩn hóa L2 vector file/prototype. L2 riêng, pre-emphasis và smoothing được ghi trong `assignments/bt1/docs/`; validation dùng 5 fold theo `speaker_id` trên Train.

### 3.2. Kết quả và đầu ra

| Phiên bản | Đúng/70 Test | Accuracy |
| --- | ---: | ---: |
| Baseline FFT, cả ba `N_FFT` | 56 | 80,00% |
| FFT + L2 | 61 | 87,14% |
| FFT + `log1p` + L2, cả ba `N_FFT` | **63** | **90,00%** |
| FFT + `log1p` + L2 + smoothing 5 bin, `N_FFT=512` | 62 | 88,57% |

Run tốt ở `assignments/bt1/results/log_l2_v1/`. Với `N_FFT=512`, file `fft_512/predictions.csv` có đủ 70 nhãn thật/dự đoán, Đúng/Sai và năm khoảng cách/file; [hình năm vector](assignments/bt1/docs/assets/log_l2_prototypes_fft512.png) và [ma trận nhầm lẫn](assignments/bt1/docs/assets/log_l2_best_confusion_matrix.png) có bản chọn lọc trong Git. Bản Word local `reports/Bao_cao_XLTN_BT1_BT2_bang_tai_ket_qua.docx` có ma trận đã đánh dấu `/u/` đúng 14/14, `/i/` sai 3/14 và bảng 70 file ở mục 3.1.5. `summary.json` của run ghi accuracy ba giá trị `N_FFT`.

![Năm vector FFT của cấu hình log1p + L2](assignments/bt1/docs/assets/log_l2_prototypes_fft512.png)

### 3.3. Chạy BT1

```powershell
# Baseline: chạy đủ FFT 512, 1024, 2048
.\.venv\Scripts\python.exe assignments\bt1\run.py --run-id baseline_local

# Bản log1p + L2: chạy đủ ba kích thước FFT
.\.venv\Scripts\python.exe assignments\bt1\run.py --magnitude-transform log1p --normalization l2 --run-id log_l2_local

# 5-fold validation theo người nói trên Train
.\.venv\Scripts\python.exe assignments\bt1\validation.py --n-fft 512 --magnitude-transform log1p --normalization l2
```

Mỗi run mới nằm trong `assignments/bt1/results/<run_id>/` với config, manifest, log, prediction, metric, đồ thị vector mẫu và ma trận nhầm lẫn. Xem [hướng dẫn BT1](assignments/bt1/README.md).

## 4. Bài tập 2 — MFCC và K-means

### 4.1. Quy trình baseline và nâng cao

BT2 dùng cùng bước phân đoạn và vùng 1/3 giữa như BT1. Mỗi khung thành **MFCC 13 chiều (C0–C12)** bằng librosa. Baseline trung bình các khung thành một vector/file, rồi trung bình 28 vector/file cho mỗi nguyên âm để được năm mẫu; file Test được so với năm mẫu bằng Euclidean.

Phần nâng cao dùng **toàn bộ vector MFCC khung Train** thuộc từng nguyên âm để chạy K-means riêng cho nhãn đó, với `K=2, 3, 4, 5`. Mỗi K có `5×K` tâm 13 chiều. Vector Test là trung bình khung của một file; chương trình tính đủ `5×K` khoảng cách và lấy nhãn tâm gần nhất. Tâm cụm biểu diễn vùng MFCC, không phải nhãn nhóm người nói cố định.

### 4.2. Kết quả và đầu ra

| Phương án | Số vector/tâm | Đúng/70 Test | Accuracy |
| --- | ---: | ---: | ---: |
| Baseline, một vector/nguyên âm | 5 | 56 | 80,00% |
| K-means `K=2` | 10 | **65** | **92,86%** |
| K-means `K=3` | 15 | 61 | 87,14% |
| K-means `K=4` | 20 | 63 | 90,00% |
| K-means `K=5` | 25 | 61 | 87,14% |

[Hình năm vector MFCC baseline](assignments/bt2/docs/assets/baseline_k1_prototypes.png) và [ma trận K=2](assignments/bt2/docs/assets/advanced_best_confusion_matrix.png) có bản chọn lọc trong Git. Run local `assignments/bt2/results/advanced_kmeans_v1/` lưu accuracy theo K, tâm cụm, đủ khoảng cách và `best_predictions.csv`. K=2 có Test accuracy quan sát cao nhất; ma trận đánh dấu `/u/` đúng 14/14 và `/a/` sai 2/14. Bảng 70 file ở mục 3.2.4 của bản Word local `reports/Bao_cao_XLTN_BT1_BT2_bang_tai_ket_qua.docx`. K được xếp hạng trên Test để trình bày bốn giá trị đề quy định, không dùng Test để chỉnh lại model.

![Năm vector MFCC baseline](assignments/bt2/docs/assets/baseline_k1_prototypes.png)

### 4.3. Chạy BT2

```powershell
.\.venv\Scripts\python.exe assignments\bt2\run.py --run-id bt2_baseline_local
.\.venv\Scripts\python.exe assignments\bt2\run.py --mode advanced --run-id bt2_kmeans_local
```

Run ở `assignments/bt2/results/<run_id>/`; run nâng cao có `baseline_k1/`, `k_2/` đến `k_5/`, accuracy, prediction và confusion matrix. Xem [hướng dẫn BT2](assignments/bt2/README.md).

## 5. Bài tập 3 — MFCC chuỗi thời gian và GMM-HMM nguyên âm

### 5.1. Quy trình và kết quả

BT3 giữ **chuỗi** MFCC theo thời gian, thay vì trung bình thành một vector. Các ứng viên có 13, 26 hoặc 39 chiều (MFCC tĩnh, thêm delta, thêm delta-delta). Mỗi nguyên âm có một GMM-HMM left-to-right với covariance chéo. Forward log-likelihood chấm điểm năm mô hình; EM học tham số và Viterbi trực quan hóa đường state. Grid gồm `3×3×3 = 27` tổ hợp số chiều `D=13/26/39`, số state `S=3/4/5`, số Gaussian/state `M=1/2/3`.

Báo cáo BT3 ghi chọn **D26/S5/M1** bằng 4-fold validation theo người nói trên Train (**133/140 = 95,00%**), khóa cấu hình, huấn luyện lại năm mô hình trên 140 WAV Train, rồi Test **67/70 = 95,71%** với 0 file lỗi. Hình [grid cấu hình](assignments/bt3/docs/assets/stage05_grid_heatmaps.png), [hội tụ EM](assignments/bt3/docs/assets/stage06_final_em_five_panel.png), [ma trận Test](assignments/bt3/docs/assets/stage06_test_confusion_highlight.png) và [Viterbi](assignments/bt3/docs/assets/stage06_viterbi_42FQT_e.png) được lưu chọn lọc trong repo. Bundle và run đầy đủ ở `results/bt3/stage05_06/final_20261208/` theo báo cáo BT3, **không có sẵn trong checkout này**.

![Ma trận Test BT3](assignments/bt3/docs/assets/stage06_test_confusion_highlight.png)

### 5.2. Chạy BT3

BT3 Stage05–06 phụ thuộc cache Stage02 và fold manifest Stage03 mà `assignments/bt3/stage05_06/protocol.yaml` chỉ rõ. Nếu checkout chưa có `results/bt3/`, sau khi đặt dataset đúng manifest, tạo các artifact đầu vào theo đúng tên mà config hiện tại yêu cầu:

```powershell
.\.venv\Scripts\python.exe -m assignments.bt3.stage01.run --project-root .
.\.venv\Scripts\python.exe -m assignments.bt3.stage02.run --project-root . --run-id stage02_v2_20261207
.\.venv\Scripts\python.exe -m assignments.bt3.stage03.run --project-root . --fold 0 --run-id stage03_final_20261207
```

Các lệnh này tạo dữ liệu phân tích, cache đặc trưng và manifest fold; nếu thư mục run đã tồn tại, kiểm tra provenance trước khi dùng lại. Sau đó chạy grid, khóa cấu hình, retrain và Test từ thư mục gốc:

```powershell
.\.venv\Scripts\python.exe -m assignments.bt3.stage05_06.run --project-root . --run-id bt3_local
```

Lệnh chạy 4-fold grid, khóa cấu hình, retrain và đánh giá Test; có thể tốn nhiều phút. Run mới lưu ở `results/bt3/stage05_06/bt3_local/`, gồm `cv/`, `retrain/`, `test/` và manifest cuối. Chỉ suy luận một WAV bằng bundle đã lưu:

```powershell
.\.venv\Scripts\python.exe -m assignments.bt3.stage05_06.inference --bundle results\bt3\stage05_06\bt3_local\retrain\final_bundle.joblib --input <duong_dan_wav>
```

Xem [hướng dẫn và các bước chuẩn bị BT3](assignments/bt3/README.md). Không lấy Test để chọn D/S/M hoặc thay model đã khóa.

## 6. Bài tập 4 — MFCC39 và GMM-HMM cho 52 từ rời rạc

### 6.1. Quy trình và kết quả

BT4 cắt khoảng lặng ở hai đầu WAV bằng năng lượng ngắn hạn, giữ **toàn chuỗi từ**. Tín hiệu chia khung 25 ms, dịch 10 ms; MFCC39 gồm 13 hệ số tĩnh, 13 delta và 13 delta-delta. Mỗi từ có một GMM-HMM left-to-right với covariance chéo; điểm Forward chọn từ, EM huấn luyện tham số, Viterbi thể hiện state theo thời gian. Grid khảo sát 3–7 state và 1–3 Gaussian/state bằng **5-fold validation theo người nói** trên 1.040 WAV Train.

| Phiên bản trên cùng 1.040 WAV validation | Đúng | Accuracy |
| --- | ---: | ---: |
| Baseline 7 state × 2 Gaussian | 837 | 80,48% |
| Nới biên STE | 854 | 82,12% |
| Kết hợp nới biên và định tâm log-energy | 859 | 82,60% |
| Thêm định tâm cepstral theo từng WAV | **871** | **83,75%** |

Kết quả cuối trong [`metrics.json`](assignments/bt4/results_bt4/cepstral_centering_20261209/metrics.json) là **871/1.040 dự đoán ngoài fold**, không phải độ chính xác Test. Run có [`predictions.csv`](assignments/bt4/results_bt4/cepstral_centering_20261209/predictions.csv), [ma trận 52×52](assignments/bt4/results_bt4/cepstral_centering_20261209/confusion_validation.png), log EM và `model_bt4.npz`. **Chưa có bộ Test chính thức** ở checkout này; khi được cấp, chạy ô Test của notebook với model đã huấn luyện, không dùng Test để chỉnh cấu hình.

![Đối chứng định tâm cepstral BT4](assignments/bt4/results_bt4/cepstral_centering_20261209/cepstral_centering.png)

### 6.2. Chạy BT4

Sau khi cài `assignments/bt4/requirements-bt4.txt` và đặt dữ liệu vào `assignments/bt4/data/words/`, mở [`assignments/bt4/BAI4_NHAN_DANG_TU.ipynb`](assignments/bt4/BAI4_NHAN_DANG_TU.ipynb) bằng VS Code/Jupyter, chọn kernel `.venv` và **đặt working directory là `assignments/bt4/`**. Chạy notebook từ đầu; ô thiết lập tạo run mới ở `assignments/bt4/results_bt4/<timestamp>/`. Với tập Test chính thức, đặt `TEST_DIR` trong ô “Test chính thức” và dùng `MODEL_PATH` trỏ đến model đã huấn luyện. Xem [hướng dẫn BT4](assignments/bt4/README.md) và [số liệu chi tiết](assignments/bt4/docs/KET_QUA_BT4_CHO_BAO_CAO.md).

## 7. Báo cáo, tổ chức mã và giới hạn

Sơ đồ Train/Test, quy trình, các lần cải tiến, biểu đồ, ma trận và bảng Đúng/Sai của đủ 70 file cho BT1–BT2 nằm trong bản Word local `reports/Bao_cao_XLTN_BT1_BT2_bang_tai_ket_qua.docx`. Bản này hiện 26 trang; nếu nộp theo giới hạn 20 trang của đề, nhóm cần biên tập ngắn lại.

```text
assignments/bt1/ ... assignments/bt4/   mã và ghi chép riêng từng bài
configs/vowel_split.csv                split nguyên âm chính thức
src/speechlab/                         nền tảng dùng chung
assignments/bt1/results/               run BT1
assignments/bt2/results/               run BT2
results/bt3/                           run/cache/bundle BT3 khi có artifact
assignments/bt4/results_bt4/           run BT4
reports/                               báo cáo nhóm
docs/                                  trạng thái, yêu cầu, audit và thiết kế
```

Dataset và tài liệu tham khảo có bản quyền không đưa lên Git. Run kết quả, cache, model lớn và bản Word local cần chia sẻ riêng nếu người khác phải kiểm chứng đầy đủ; hình chọn lọc trong `docs/assets/` giúp đọc README mà không cần toàn bộ artifact. Khi chạy lại, kiểm tra `run_id`, manifest, môi trường và số file xử lý thành công trước khi so sánh accuracy.
