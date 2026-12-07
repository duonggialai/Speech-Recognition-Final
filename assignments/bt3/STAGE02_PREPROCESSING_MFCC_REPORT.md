# BT3 Stage 02 — Phân đoạn và chuỗi MFCC trên tập train

**Ngày chạy:** 07/12/2026. **Run chính:** `results/bt3/stage02/stage02_delivery_20261207/`. Phạm vi chỉ gồm 140 WAV train/28 speaker trong manifest chính thức. Không huấn luyện HMM/GMM, không chọn cấu hình bằng test, không tính accuracy.

**Cập nhật khi kiểm tra Stage 03:** run chính của báo cáo này dùng thuật toán v1. Kiểm tra nền tĩnh đã dẫn đến guard tương phản RMS `P90/P10 >= 2,5`, thuật toán `bt3-stage02-v2` và run/cache mới `results/bt3/stage02/stage02_v2_20261207/` (140/140 train). Stage 03 chỉ dùng cache v2. Chi tiết và giới hạn ở [báo cáo Stage 03](STAGE03_GMMHMM_BASELINE_REPORT.md) và `BT3-S03-01` trong nhật ký phát hiện. Run v1 vẫn giữ làm bằng chứng lịch sử.

## Hiện trạng và cách tổ chức

Đã đọc `AGENTS.md`, đề DOCX trong `TLTK/`, kế hoạch BT3, báo cáo Stage 01, `configs/vowel_split.csv` và foundation liên quan. Nhánh là `feature/bt3-Tai`. Trước khi sửa, `assignments/bt3/docs/` đã là thư mục chưa được Git theo dõi; những file kế hoạch/prompt/báo cáo cấu trúc ở đó được giữ nguyên. `.venv` không hiện diện tại workspace này; `py -3.11` là Python 3.11.9 với NumPy, SciPy, Matplotlib, PyYAML nhưng thiếu `librosa`, `soundfile`, `pytest`. Không cài hay nâng dependency cấp repo.

Foundation có `frame_signal` 400 mẫu và endpoint STE có ích để tham chiếu. `speechlab.features.mfcc.extract_mfcc` gọi `librosa.feature.mfcc` với `n_fft=512`, `win_length=400`, `center=False`: số frame phụ thuộc 512 mẫu. Để bảo đảm frame vật lý 400 mẫu, Stage 02 dùng module riêng trong `assignments/bt3/stage02/`: đọc PCM16 bằng reader Stage 01, chia frame 400 mẫu, rFFT zero-pad 512, Mel/DCT bằng NumPy/SciPy. Không thay foundation. Code endpoint riêng dùng RMS theo frame để thử giả định nhiễu ở mép, giữ cả biên chưa đệm và có đệm.

## Thuật toán và cấu hình

- Audio: PCM16 mono 16 kHz, float `sample/32768`; sai rate, nhiều kênh, rỗng, NaN/Inf là lỗi. Không resample, normalize, pre-emphasis, lifter hay lưu WAV mới.
- Endpoint: RMS trên frame 400, hop 160, làm mượt trung bình 3 frame. Nhiễu lấy median 10% frame ở mỗi mép; mức tham chiếu là phân vị 90% RMS toàn file. Ngưỡng `max(min(4×noise, 0,5×reference), 0,04×reference, 1e-6)`. Lấp gap tối đa 3 frame; chọn run dài nhất có ít nhất 8 frame. Không thấy run thì ghi lỗi, không dùng âm thầm toàn file.
- `raw_start/raw_end`: biên vùng phát âm chưa đệm, chỉ số mẫu `[start,end)`; `full_speech`: mở rộng mỗi phía 320 mẫu (20 ms) trong giới hạn WAV. `stable_third`: đoạn `[raw_start+L//3, raw_start+2L//3)` của **vùng chưa đệm**. Tỷ lệ speech/raw tính trên vùng chưa đệm.
- Đặc trưng: crop waveform từng vùng **trước** khi chia frame và tính delta. Hamming đối xứng `np.hamming(400)`; frame không center, không tail-pad, số frame `1+floor((N-400)/160)`. rFFT 512 trên khung đã window; power là `|FFT|²` chưa chia cho 512. 40 tam giác Mel HTK 0–8000 Hz, không chuẩn hóa diện tích. `log(max(mel_power, 1e-10))` là log tự nhiên; DCT-II `norm=ortho`; lấy C0–C12. C0 là hệ số cepstral, không thay bằng log-energy.
- Delta: hồi quy 5 frame với trọng số `[-2,-1,0,1,2]/10`, lặp giá trị biên. Delta-delta áp dụng cùng phép hồi quy lên delta. Mỗi WAV/vùng tính riêng, không nối qua ranh giới utterance. D13=tĩnh, D26=tĩnh+delta, D39=tĩnh+delta+delta-delta, dtype float32, shape `(T,D)`. Timestamp là tâm frame quy về WAV gốc. Hai vùng có độ dài và ngữ cảnh delta khác nhau.
- Cache `npz` cho từng WAV/vùng chứa ba block, D13/26/39, timestamp, sample_id và offset. Key SHA-256 bao gồm SHA nguồn, tên vùng và toàn bộ config hiệu lực cùng `algorithm_version`. Cache chỉ nằm trong `results/` bị Git ignore.

## Kết quả thực tế

| Chỉ số trên train | full_speech | stable_third |
|---|---:|---:|
| Số chuỗi thành công / kỳ vọng | 140/140 | 140/140 |
| Frame nhỏ nhất / trung vị / trung bình / lớn nhất | 22 / 40 / 39,94 / 58 | 5 / 11 / 10,64 / 17 |
| Phân vị frame 5% / 95% | 27 / 55,05 | 6 / 16 |
| T<5 / T<9 | 0 / 0 | 0 / 35 |

Thời lượng vùng phát âm **chưa đệm** có min/trung vị/trung bình/max `0,195 / 0,375 / 0,375 / 0,555 s`. Tỷ lệ vùng này trên WAV gốc có min/trung vị/trung bình/max `0,122 / 0,268 / 0,282 / 0,770`. `train/27MCM/i` có tỷ lệ nhỏ nhất 0,122; cờ để xem thêm, không bị loại. Mỗi nhãn có đúng 28 file; bảng chi tiết theo nhãn và hai vùng nằm trong [summary.csv](../../results/bt3/stage02/stage02_delivery_20261207/summary.csv). Có 280 cache artifact và 28 PNG. Không trích đặc trưng của 70 file test.

Các vùng không có nhãn endpoint thủ công, nên số 140/140 chỉ nói rằng thuật toán tạo được chuỗi hữu hạn, **không** phải precision/recall phân đoạn. `stable_third` có 35 chuỗi T<9; đây là dấu hiệu cần theo dõi khi pilot số state/mixture, không phải điều kiện HMM bắt buộc. Scatter [C1/C2](docs/assets/stage02_scatter_c1_c2.png) chỉ minh họa 2 chiều, không dùng để kết luận khả năng nhận dạng.

## Phát hiện đáng chú ý và hình

[Nhật ký phát hiện](docs/RESEARCH_FINDINGS.md) ghi bốn mục với sample_id, số liệu, run và giới hạn. Lần đầu `pilot_20261207` chỉ đạt 139/140 vì `train/04MHB/i` có median RMS mép 0,00782; nhân 4 cho ngưỡng 0,03128, sát RMS cực đại 0,03175. Giới hạn thành phần nhiễu ở 50% phân vị RMS 90% là thay đổi chung có lý do từ train; run sau đạt 140/140. [Hình endpoint của file này](docs/assets/stage02_endpoint_04MHB_i.png) đã được xem trực tiếp. [Hình tổng quan](docs/assets/stage02_overview.png) và [heatmap MFCC](docs/assets/stage02_mfcc_01MDA_a.png) cũng đã kiểm tra trực quan; nhãn colorbar bị chồng ở bản đầu đã được sửa trong run delivery. [Danh mục hình](docs/STAGE02_FIGURE_INDEX.md) chứa caption, nguồn và phạm vi train.

## Kiểm tra kỹ thuật và tái lập

```powershell
py -3.11 -m unittest discover -s assignments/bt3/stage02/tests -v
py -3.11 -m assignments.bt3.stage02.run --project-root . --run-id <run_id_moi>
```

4/4 unit test đạt: đếm frame 400 thay vì 512, shape/timestamp/block D13/26/39, delta theo từng chuỗi kể cả T=1, và tín hiệu im lặng báo lỗi. Run chính có 140/140 dòng thành công trong `train_sequences.csv`, 280/280 dòng theo vùng trong `region_sequences.csv`, 0 lỗi feature/endpoint sau điều chỉnh. Trước khi xử lý mỗi file, SHA-256 được đối chiếu với metadata Stage 01; toàn bộ 140 file train khớp. Tập test chỉ đọc `official_split`/speaker ID để xác minh manifest 140/70 và không overlap, không đọc waveform hoặc trích feature.

Đã chạy `stage02_final_20261207` và `stage02_repeat_20261207` với cùng config/seed, không ghi đè run trước. `summary.json`, `train_sequences.csv`, `region_sequences.csv`, `cache_index.csv`, `sample_selection.csv` khớp byte giữa hai run. Run delivery bổ sung `summary.csv` và sửa nhãn hình. `sample_selection.csv` được tạo từ metadata/cờ Stage 01 **trước khi vẽ**, gồm năm nguyên âm, cực trị thời lượng/RMS và bốn file có cờ. Mỗi run lưu config, manifest, environment, log, bảng, cache index và hình.

## Giới hạn và trạng thái chuyển bước

Biên cắt chỉ được xem qua các hình mẫu; chưa có nhãn thủ công để định lượng sai lệch. Cần xem thêm trường hợp tỷ lệ speech/raw cực thấp và trường hợp nhiều đỉnh năng lượng. Các hệ số HTK Mel ở đây khác quy ước Slaney mặc định của một số thư viện; Stage sau phải dùng đúng config này khi so validation. Chưa chọn `full_speech` hay `stable_third` theo accuracy. Stage 02 **sẵn sàng về mặt kỹ thuật để pilot Stage 03**, với việc giám sát chuỗi ngắn và xác minh endpoint trên train là việc mở. Không có model hoặc kết luận nhận dạng ở Stage này.

File mới: `stage02/{config.yaml,pipeline.py,plots.py,run.py,tests/test_pipeline.py}`, `docs/{RESEARCH_FINDINGS.md,STAGE02_FIGURE_INDEX.md,assets/stage02_*.png}`, báo cáo này. `README.md` BT3 được cập nhật. Artifact đầy đủ ở `results/bt3/stage02/stage02_delivery_20261207/`; hai run thử trước được giữ làm lịch sử. Tài liệu `docs/PROJECT_STATUS.md` chung thuộc người tích hợp trên branch bài tập, nên chưa sửa ở đây.

Lệnh `py -3.11 tools/check_task_scope.py --task bt3 --base origin/main` trả `SCOPE FAIL: gitignore`. `git status --short` hiện chỉ liệt kê file BT3 do lượt này thay đổi; `.gitignore` khác `origin/main` trong lịch sử branch đã có sẵn. Stage 02 không sửa `.gitignore`; cần xử lý chênh lệch branch đó trước Pull Request theo quy trình nhóm.
