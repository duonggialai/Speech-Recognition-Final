# Thiết kế dự án sau Stage 0

## Mục tiêu thiết kế

Xây một pipeline Python dùng chung cho bốn bài, tái lập được, không rò rỉ test và có thể chạy BT4 offline tại buổi thi. Baseline đúng đề được hoàn thành trước mọi tối ưu hoặc giao diện.

## Kiến trúc hiện tại

```text
assignments/
├── bt1/                   # config, code, test và nhật ký BT1
├── bt2/                   # vùng riêng BT2
├── bt3/                   # vùng riêng BT3
└── bt4/                   # vùng riêng BT4

src/speechlab/
├── data/
│   ├── manifest.py       # audit/parse dataset, sample_id, metadata
│   ├── labels.py         # mapping nguyên âm và TextLabels BT4
│   └── splits.py         # group validation theo speaker
├── preprocessing/
│   ├── audio.py          # đọc WAV, mono/resample có kiểm soát
│   ├── endpoint.py       # speech/silence boundaries
│   └── framing.py        # frame/window/stable middle third
├── features/
│   ├── fft.py
│   ├── mfcc.py
│   ├── deltas.py
│   └── cache.py
├── models/
│   ├── prototypes.py     # mean templates và Euclidean
│   ├── kmeans.py
│   └── gmm_hmm.py
├── evaluation/
│   ├── metrics.py
│   ├── exports.py
│   └── plots.py
└── cli.py                # người tích hợp quản lý
```

Stage 1 đã triển khai package foundation và kiểm thử. Mỗi thành viên chỉ sửa một prefix `assignments/btX/` và import foundation dùng chung; không sao chép lại logic hoặc dataset.

## Hợp đồng dữ liệu

Manifest tối thiểu cho mỗi file:

```text
sample_id, path, dataset, split, speaker_id, label,
sample_rate, channels, sample_width, duration_sec,
status, reason, sha256
```

Quy tắc:

- Đường dẫn lưu tương đối với project root khi có thể.
- `speaker_id` giữ nguyên tên thư mục cha.
- Nhãn nguyên âm lấy từ stem và phải thuộc `a,e,i,o,u`.
- Không bỏ file lỗi; `status/reason` phải xuất hiện trong manifest và metrics.
- Feature cache khóa theo SHA-256 file, config feature và phiên bản pipeline.

## Tiền xử lý baseline

| Hạng mục | Baseline đề xuất | Trạng thái |
|---|---|---|
| Audio | mono float, giữ 16 kHz nếu đúng nguồn; resample chỉ khi config yêu cầu | Dataset nguyên âm đã xác minh 16 kHz mono |
| Frame | 25 ms | Đề xuất từ tài liệu, chưa phải yêu cầu GV |
| Hop | 10 ms | Đề xuất từ tài liệu |
| Window | Hamming | Đề xuất có căn cứ |
| Endpoint | STE; threshold `max(5*median edge noise, 0.05*peak)` | Baseline Stage 1, smoke 210/210 WAV |
| Stable region | 1/3 giữa đoạn nguyên âm | Bắt buộc BT1/BT2 |
| Pre-emphasis | Tắt ở baseline nếu tài liệu/code GV không yêu cầu | Chưa chốt |
| Padding/center | Endpoint/framing không center; không pad frame đặc trưng | Baseline Stage 1 |

Endpoint phải trả về `start_sample`, `end_sample`, trạng thái và lý do fallback. Với file không phát hiện được tiếng nói, không được âm thầm dùng toàn file; fallback phải có config, log và test.

## Đặc trưng

### BT1

- Với mỗi frame ổn định: Hamming -> `abs(fft(frame, n=N_FFT))`.
- `N_FFT` thuộc 512/1024/2048.
- Full FFT `N_FFT` chiều là baseline tạm thời để bám đề; lưu trục tần số và giải thích đối xứng.
- Trung bình theo frame trong từng file, rồi trung bình đồng trọng số theo file/speaker cho từng nhãn.

### BT2

- MFCC 13 chiều trên cùng vùng 1/3 giữa.
- Khai báo đầy đủ `sr`, `n_fft`, `win_length`, `hop_length`, `window`, `center`, `n_mels`, `n_mfcc`, `fmin`, `fmax` và quy ước C0.
- Baseline K=1 dùng hai tầng trung bình.
- K=2/3/4/5 chạy riêng theo nhãn trên tất cả frame train ổn định.
- Prediction dùng khoảng cách từ vector trung bình của test file đến toàn bộ `5*K` centroid.

### BT3/BT4

- Giữ chuỗi `(T,D)`, không trung bình thời gian.
- 13 = static; 26 = static+delta; 39 = static+delta+delta-delta.
- Giữ ranh giới utterance khi fit bằng danh sách chuỗi hoặc `lengths`.
- BT3: phạm vi toàn đoạn nguyên âm là đề xuất; cần xác nhận vì đề nói kế thừa BT2.
- BT4: dùng toàn đoạn từ đã endpoint; không lấy 1/3 giữa.

## Chia dữ liệu và model selection

- Test chính thức không tham gia chọn threshold, scaler, seed hoặc siêu tham số.
- Validation/CV nằm bên trong train và nhóm theo toàn bộ `speaker_id`.
- Đề xuất `GroupKFold(n_splits=5)` khi số speaker cho phép.
- Mọi scaler/CMN/K-means/model phải fit lại bên trong từng train fold.
- Split manifest và seed được lưu cùng run.
- Tie-break được khai báo trước: ưu tiên validation mean cao hơn, sau đó std thấp hơn, sau đó model đơn giản hơn.

BT3 search bắt buộc đủ 27 tổ hợp:

```text
N_MFCC: 13, 26, 39
nStates: 3, 4, 5
nMixes: 1, 2, 3
```

Mỗi tổ hợp phải có trạng thái `OK` hoặc `FAILED` cùng nguyên nhân; không âm thầm giảm cấu hình.

BT4 dự kiến thử `nMixes=1,2,3`; dải `nStates` chỉ chốt sau khi audit dataset/độ dài chuỗi. Giá trị 3/5/7 chỉ là ứng viên.

## GMM-HMM

- Ưu tiên code mẫu của giảng viên nếu có nguồn rõ và API phù hợp.
- Fallback dự kiến: `hmmlearn.hmm.GMMHMM`; Stage 1 đã khóa/import thành công `hmmlearn==0.3.3`, fit model thuộc Stage 4.
- Diagonal covariance và left-to-right topology là baseline đề xuất, không phải yêu cầu đề.
- Lưu start probability, transition matrix, mixture weights, means, covariances, label mapping, preprocessing config và dependency versions.
- Prediction chọn model có sequence log-likelihood lớn nhất trên cùng utterance.
- Lưu EM history, số iteration, cờ convergence, cảnh báo NaN/Inf/singular covariance.

## API mục tiêu

```python
load_audio(path, config) -> AudioSample
detect_speech(waveform, sample_rate, config) -> EndpointResult
frame_signal(waveform, sample_rate, config) -> Frames
extract_fft(frames, config) -> ndarray[T, N_FFT]
extract_mfcc(waveform_or_frames, sample_rate, config) -> ndarray[T, 13]
add_deltas(static, order) -> ndarray[T, 26_or_39]
make_group_folds(manifest, n_splits, seed) -> list[Fold]
fit_gmm_hmm(sequences, lengths, config) -> ModelBundle
evaluate_predictions(rows, labels) -> MetricsBundle
```

Các type foundation đã được hiện thực bằng dataclass/NumPy và không phụ thuộc UI.

## CLI mục tiêu

```text
speechlab audit --config ...
speechlab run --task bt1|bt2 --config ...
speechlab search --task bt3|bt4 --config ...
speechlab train --task bt3|bt4 --config ...
speechlab test --task bt4 --test-dir ... --model-dir ... --output ...
```

CLI phải hỗ trợ đường dẫn Unicode/khoảng trắng, seed, worker, smoke test, resume và exit code khác 0 khi lỗi nghiêm trọng. Lệnh test BT4 không retrain và không cần Internet.

## Cấu trúc output

```text
results/btX/<run_id>/
├── config.yaml
├── environment.txt
├── dataset_manifest.csv
├── split_manifest.csv
├── metrics.json
├── predictions.csv
├── scores.csv
├── search_results.csv
├── fold_results.csv
├── confusion_matrix.csv
├── confusion_matrix.png
├── plots/
├── logs/
└── RUN_SUMMARY.md
```

Metrics phải ghi `n_expected`, `n_total`, `n_success`, `n_failed`, `n_correct`, `accuracy` và policy tính lỗi.

## Môi trường mục tiêu

- Python Windows CPython 3.11 64-bit với `pip` và `.venv` trong project.
- Dependencies dự kiến: NumPy, SciPy, librosa, SoundFile, scikit-learn, hmmlearn, Pandas, Matplotlib, Seaborn, joblib, PyYAML và pytest.
- Version đã được khóa trong `requirements-lock.txt` sau khi Stage 1 đạt test/smoke.
- CPU là mặc định; không yêu cầu GPU.
- Không cài package global.

Môi trường hiện tại đạt: Windows CPython 3.11.9 trong `.venv`; dependency đã cài và kiểm thử. Dùng trực tiếp `.venv\Scripts\python.exe` để tránh nhầm với MSYS Python trên PATH.

## Quyết định mở

| ID | Quyết định | Trạng thái | Cách đóng |
|---|---|---|---|
| D-01 | Split 28/14 hay 21/21 | RESOLVED | Theo cập nhật chính thức 03/12/2026, dùng 28 train/14 test qua `configs/vowel_split.csv`; giữ nguyên WAV |
| D-02 | Thuật toán/ngưỡng endpoint | BASELINE LOCKED | STE; threshold `max(5*median edge noise, 0.05*peak)`, gap 30 ms, min speech 80 ms, padding 20 ms; smoke 210/210 |
| D-03 | Full FFT hay one-sided spectrum | BASELINE LOCKED | Full magnitude FFT đúng `N_FFT` chiều để bám đề; vẫn ghi rõ tính đối xứng trong báo cáo |
| D-04 | MFCC C0 hay energy | BASELINE LOCKED | Stage 1 dùng 13 hệ số có C0, không thay C0 bằng log-energy; config cho phép đổi nếu code GV yêu cầu |
| D-05 | BT3 toàn đoạn hay 1/3 giữa | OPEN | Đối chiếu slide/code hoặc hỏi GV |
| D-06 | HMM topology/covariance | OPEN | Ưu tiên code GV; smoke test fallback |
| D-07 | Dải state BT4 | BLOCKED | Audit TextLabels/độ dài chuỗi BT4 |
