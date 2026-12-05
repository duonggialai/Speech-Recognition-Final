# BT3 Stage 01 – Khảo sát dataset nguyên âm

## 1. Mục tiêu

Khảo sát cấu trúc, tính toàn vẹn và đặc điểm tín hiệu thô trước khi thiết kế pipeline MFCC/GMM-HMM. Stage này không trích MFCC, cắt khoảng lặng, huấn luyện hay đánh giá mô hình. Kết quả dưới đây lấy từ lần chạy thực tế ngày 05/12/2026 trên `configs/vowel_split.csv`.

## 2. Mô tả dataset

Dataset nằm trong `Dataset_vowels/NguyenAmHuanLuyen-16k` và `Dataset_vowels/NguyenAmKiemThu-16k`. Có 28 thư mục speaker train (`01MDA` đến `30FTN`, không liên tục) và 14 thư mục test (`32MTP` đến `45MDV`). Mỗi thư mục chứa đúng `a.wav`, `e.wav`, `i.wav`, `o.wav`, `u.wav`. `speaker_id` lấy từ thư mục cha, nhãn lấy từ stem; split lấy từ manifest chính thức, không tự chia lại. Tên file đơn lẻ không phải ID duy nhất.

Không có tài liệu xác nhận chữ `M`/`F` trong mã speaker là giới tính; báo cáo không thống kê giới tính dựa trên suy đoán. Số thứ tự 13, 26, 31 không có trong tên thư mục, nhưng không đủ cơ sở kết luận thiếu mẫu.

## 3. Phương pháp khảo sát

Chương trình `assignments.bt3.stage01.run` đọc từng hàng manifest, quét hai cây thư mục để tìm file không được liệt kê và định dạng khác WAV, đọc PCM gốc bằng `wave`, tính SHA-256 của file và PCM. Tín hiệu được đổi sang thang số thực bằng phép chia 32768 chỉ để tính toán; không resample, normalize, trộn kênh hay lưu WAV mới. Mỗi file giữ lại trạng thái và lỗi riêng trong CSV.

Peak là `max(abs(x))`; RMS là `sqrt(mean(x²))`; DC offset là `mean(x)`; signal power là `mean(x²)`; ZCR là tỷ lệ đổi dấu giữa hai mẫu liên tiếp theo từng kênh. Tỷ lệ zero và gần clipping tính trên mẫu PCM gốc ở thang `[-1,1)`. Các hình cấu trúc thời gian chỉ dùng cửa sổ 25 ms, hop 10 ms và FFT 512 để quan sát, chưa phải lựa chọn thuật toán Stage 02.

Ngưỡng cảnh báo cố định trong `stage01/config.yaml`: RMS < 0,001 (gần im lặng), `|x| >= 0,99` ở ít nhất 0,1% mẫu (gần clipping), `|mean(x)| >= 0,05` (DC offset). Đây là ngưỡng kỹ thuật khảo sát, chưa tối ưu. Ngoại lệ thời lượng và RMS dùng hàng rào Tukey `Q1 ± 1,5 IQR` tính **chỉ từ train** rồi áp dụng cho train/test. Test không dùng để chọn ngưỡng. Cờ không làm mẫu bị loại.

## 4. Kết quả thống kê

| Chỉ số | Train | Test | Tổng |
|---|---:|---:|---:|
| Speaker | 28 | 14 | 42 |
| WAV kỳ vọng / phát hiện | 140 / 140 | 70 / 70 | 210 / 210 |
| Đọc thành công / thất bại | 140 / 0 | 70 / 0 | 210 / 0 |
| Mỗi nhãn a/e/i/o/u | 28 | 14 | 42 |
| Thời lượng nhỏ nhất (s) | 0,495 | 0,670 | 0,495 |
| Trung vị (s) | 1,369 | 1,404 | 1,391 |
| Trung bình (s) | 1,445 | 1,466 | 1,452 |
| Độ lệch chuẩn quần thể (s) | 0,447 | 0,365 | 0,421 |
| Thời lượng lớn nhất (s) | 3,102 | 2,598 | 3,102 |
| Tổng thời lượng (s) | 202,363 | 102,627 | 304,990 |
| RMS trung bình | 0,0329 | 0,0365 | 0,0341 |

Các phân vị thời lượng 5/25/75/95% lần lượt: train `0,849 / 1,169 / 1,641 / 2,300 s`; test `0,919 / 1,274 / 1,677 / 2,197 s`; toàn bộ `0,880 / 1,182 / 1,647 / 2,287 s`. Toàn bộ 210 file là mono, PCM 16-bit, 16.000 Hz. Mỗi speaker có đúng một file cho mỗi nhãn, không thiếu hoặc trùng nhãn trong cùng speaker.

## 5. Đặc điểm tín hiệu

Peak trong khoảng `0,0420–0,9648`, RMS `0,00654–0,11138`, ZCR toàn file `0,0496–0,1665`, DC offset `-0,000188–0,000058`. Hình [cấu trúc thời gian của /a/](../../../results/bt3/stage01/figures/time_structure_a.png) ở `01MDA/a.wav` cho thấy biên độ và RMS tăng rõ khoảng 0,42–0,6 s, còn hai đầu file có năng lượng thấp hơn. Spectrogram cùng hình thể hiện vùng năng lượng này; ZCR biến thiên nên không thể dùng riêng một giá trị ZCR để chốt điểm đầu/cuối. Các hình tương tự có cho đủ năm nguyên âm.

Hình [năm nguyên âm cùng speaker](../../../results/bt3/stage01/figures/waveforms_one_speaker.png) và năm hình cùng nguyên âm ở năm speaker giữ chung thang biên độ `[-1,1]`. Các biểu đồ phân bố và boxplot nằm trong `results/bt3/stage01/figures/` (19 PNG, 220 DPI). Mẫu train được chọn với seed 42.

## 6. Chất lượng dữ liệu

`dataset_issues.csv` có 21 cờ: 9 ngoại lệ thời lượng (7 train, 2 test) và 12 ngoại lệ RMS (6 train, 6 test). Hai file test `32MTP/a.wav` và `32MTP/e.wav` có cờ thời lượng; năm nguyên âm train của `27MCM` cùng có cờ này. Đây là ngoại lệ thống kê theo phân bố train, không có bằng chứng file sai. Không phát hiện file không đọc được, rỗng, sai sample rate, nhiều kênh, gần im lặng theo RMS < 0,001, gần clipping theo tỷ lệ đã nêu, DC offset quá ngưỡng hay giá trị không hữu hạn.

Tất cả file kỳ vọng được đưa vào mẫu số kiểm kê. Nếu một WAV không đọc được trong lần chạy khác, hàng đó vẫn có trong `dataset_metadata.csv` với `is_valid=false` và `error_message`, được tính vào `n_failed`; chỉ các đại lượng tín hiệu không thể tính mới để trống.

## 7. Toàn vẹn và rò rỉ dữ liệu

Không có `speaker_id` giao giữa train/test. Không có nhóm trùng SHA-256, trùng PCM, trùng nội dung khác nhãn hoặc trùng nhãn trong một speaker. Có năm **tên** file lặp (`a.wav`…`u.wav`) vì mỗi speaker sử dụng cùng quy ước; tên trùng không chứng minh nội dung trùng. Báo cáo chi tiết ở `data_leakage_report.json`. Tên thư mục chỉ là mã nhóm; không xác nhận danh tính sinh trắc học của người nói.

## 8. Đối chiếu với đề bài

Đề Word tại `TLTK/K23KTMT_Yêu cầu bài thi CK_Phân tích phổ và nhận dạng tiếng nói.docx` ghi 21 speaker/105 file cho train và 21/105 cho test. Cập nhật chính thức của giảng viên ngày 03/12/2026 theo `docs/DATASET_AUDIT.md` chốt **28/140 train và 14/70 test**; hai thư mục vật lý và manifest cũng đúng như vậy. Tổng vẫn là 42 speaker/210 file. Không loại bảy speaker train để ép theo số cũ trong đề.

## 9. Đề xuất cho Stage 02

Nghiên cứu speech/silence segmentation trên **train** bằng short-time energy hoặc RMS và ngưỡng thích nghi; dùng ZCR như tín hiệu hỗ trợ. Waveform `01MDA/a.wav` nêu trên cho thấy hai đầu tương đối yên, nhưng vùng chính xác cần đánh giá trên nhiều speaker. Đối chiếu việc giữ toàn bộ vùng phát âm với lấy vùng ổn định trước khi thiết kế đặc trưng; quyết định này còn mở trong `docs/DESIGN.md`. Các đề xuất này chưa được triển khai ở Stage 01.

## 10. Hạn chế

Chỉ giải mã PCM 16-bit không nén; định dạng WAV khác được ghi lỗi thay vì chuyển đổi âm thầm. Không có metadata giới tính và định danh người nói độc lập. Không kiểm tra near-duplicate bằng phép căn chỉnh hay so khớp âm học, và cờ clipping số không chứng minh vắng clipping analog. Các ngưỡng cảnh báo không phải ngưỡng tiền xử lý tối ưu. Chưa có kết luận nào về hiệu quả GMM-HMM.

## 11. Tái lập

Từ project root trong PowerShell, dùng Python 3.11 với NumPy, SciPy, Matplotlib và PyYAML:

```powershell
py -3.11 -m unittest discover -s assignments/bt3/stage01/tests -v
py -3.11 -m assignments.bt3.stage01.run --project-root .
```

Có thể thêm `--dataset-root Dataset_vowels --output results/bt3/stage01`; config ở `assignments/bt3/stage01/config.yaml`. Lần chạy đã kiểm chứng: 4 unit test đạt, 210/210 WAV đọc thành công, 19 hình được sinh. Thư mục output còn lưu config nguồn và hiệu lực, môi trường, manifest split, metadata, quality, issues, summary, leakage report và log. SHA-256 của 210 file nguồn đối chiếu lại khớp 210 giá trị đã ghi trong metadata sau khi chạy.

Kiểm tra phạm vi bằng `py -3.11 tools/check_task_scope.py --task bt3 --base origin/main` báo `SCOPE FAIL` do `.gitignore` đã có thay đổi chưa commit trước Stage này; Stage 01 không sửa file đó. Chỉ các file BT3 nêu trong báo cáo được tạo/chỉnh sửa trong Stage này. `docs/PROJECT_STATUS.md` là tài liệu chung do người tích hợp quản lý theo AGENTS.md, vì vậy chưa chỉnh trực tiếp trên branch bài tập; các lệnh và bằng chứng để cập nhật đã ghi tại đây.
