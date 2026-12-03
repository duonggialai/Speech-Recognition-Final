# Dataset Audit - Stage 0

Ngày audit: 02/12/2026; cập nhật split: 03/12/2026. Phạm vi: `Dataset_vowels/` trong project root. Audit chỉ đọc; không file nào được đổi tên, di chuyển hoặc sửa nội dung.

## Kết luận chính

Dataset có tổng cộng 42 speaker và 210 WAV. Theo cập nhật chính thức của giảng viên do người dùng cung cấp ngày 03/12/2026, split đúng là 28 speaker/140 WAV train và 14 speaker/70 WAV test. Split này trùng với hai thư mục vật lý; WAV không bị di chuyển.

## Thống kê split

| Thuộc tính | `NguyenAmHuanLuyen-16k` | `NguyenAmKiemThu-16k` |
|---|---:|---:|
| Speaker thực tế | 28 | 14 |
| Speaker theo cập nhật chính thức | 28 | 14 |
| WAV thực tế | 140 | 70 |
| WAV theo cập nhật chính thức | 140 | 70 |
| Nhãn | a, e, i, o, u | a, e, i, o, u |
| Số file mỗi nhãn | 28 | 14 |
| Sample rate | 16.000 Hz cho 140/140 file | 16.000 Hz cho 70/70 file |
| Channels | mono cho 140/140 file | mono cho 70/70 file |
| Độ sâu mẫu | PCM 16-bit cho 140/140 file | PCM 16-bit cho 70/70 file |
| Thời lượng nhỏ nhất | 0,495 s | 0,6699375 s |
| Thời lượng trung vị | 1,3685 s | 1,4041875 s |
| Thời lượng trung bình | 1,445449 s | 1,466101 s |
| Thời lượng lớn nhất | 3,102375 s | 2,5975 s |

## Tính toàn vẹn

- Tất cả 210 file mở được bằng bộ đọc WAV chuẩn của Python.
- Mỗi speaker có đúng một file cho từng nhãn `a`, `e`, `i`, `o`, `u`.
- Không có file ngoài định dạng WAV trong hai cây split.
- Không có speaker ID xuất hiện ở cả train và test.
- Không có nhóm file trùng SHA-256 trong toàn bộ 210 file.
- Không có file rỗng/im lặng hoàn toàn theo kiểm tra peak bằng 0.
- Không phát hiện mẫu PCM chạm biên `|sample| >= 32767`; không có dấu hiệu clipping số nguyên trực tiếp.
- Không phát hiện lỗi đọc, sample rate sai, stereo hoặc compression khác PCM.

Kiểm tra clipping ở đây chỉ phát hiện mẫu chạm biên số nguyên; nó không thay thế kiểm tra trực quan waveform hoặc đánh giá clipping analog.

## Speaker ID quan sát được

**Train, 28 speaker:** `01MDA`, `02FVA`, `03MAB`, `04MHB`, `05MVB`, `06FTB`, `07FTC`, `08MLD`, `09MPD`, `10MSD`, `11MVD`, `12FTD`, `14FHH`, `15MMH`, `16FTH`, `17MTH`, `18MNK`, `19MXK`, `20MVK`, `21MTL`, `22MHL`, `23MTL`, `24FTL`, `25MLM`, `27MCM`, `28MVN`, `29MHN`, `30FTN`.

**Test, 14 speaker:** `32MTP`, `33MHP`, `34MQP`, `35MMQ`, `36MAQ`, `37MDS`, `38MDS`, `39MTS`, `40MHS`, `41MVS`, `42FQT`, `43MNT`, `44MTT`, `45MDV`.

Các số thứ tự 13, 26 và 31 không xuất hiện. Không kết luận đây là dữ liệu thiếu chỉ dựa vào số thứ tự; cần nguồn chính thức để xác nhận.

## Split chính thức cho BT1-BT3

File cấu hình: `configs/vowel_split.csv`.

- **Train, 28 speaker:** toàn bộ speaker trong `NguyenAmHuanLuyen-16k`, tổng 140 WAV và 28 file cho mỗi nguyên âm.
- **Test, 14 speaker:** toàn bộ speaker trong `NguyenAmKiemThu-16k`, tổng 70 WAV và 14 file cho mỗi nguyên âm.
- Bảy speaker `23MTL`, `24FTL`, `25MLM`, `27MCM`, `28MVN`, `29MHN`, `30FTN` thuộc train theo cập nhật chính thức.
- Pipeline vẫn phải đọc `configs/vowel_split.csv` làm hợp đồng dữ liệu chung; không tự tạo split trong từng bài.

## Kiểm tra rò rỉ dữ liệu

| Kiểm tra | Kết quả | Cách xử lý |
|---|---|---|
| Speaker ID trùng giữa split | 0 | Đạt |
| Hash file trùng giữa split | 0 | Đạt |
| Hash file trùng trong toàn dataset | 0 nhóm | Đạt |
| Chia validation theo speaker | Chưa thực hiện ở Stage 0 | Stage 1 phải dùng GroupKFold hoặc split nhóm tương đương |

Tên speaker chỉ được dùng như mã nhóm; không suy luận danh tính người nói từ mã.

## Dataset BT4

Không tìm thấy dataset 52 từ, thư mục speaker A-T hoặc file `TextLabels` trong workspace. Vì vậy chưa thể audit:

- 20 speaker và 1.040 file kỳ vọng;
- mapping 52 từ;
- sample rate/kênh/thời lượng;
- quy tắc tên file và nhãn;
- speaker/hash overlap;
- khả năng chạy test-only.

Stage 5 bị chặn cho đến khi dataset BT4 được cung cấp local. Stage 1-4 vẫn có thể chuẩn bị sau khi giải quyết split nguyên âm.

## Quyết định dữ liệu

1. Giữ nguyên hai thư mục vật lý; không di chuyển hoặc sao chép WAV.
2. Dùng `configs/vowel_split.csv` làm nguồn split chính thức cho BT1-BT3.
3. Parser lấy `speaker_id` từ tên thư mục cha và `label` từ `Path.stem.lower()`.
4. Mỗi sample dùng ID duy nhất theo `official_split/speaker_id/label`, không dùng riêng `a.wav`.
5. Loader phải xác minh đường dẫn tồn tại, sample ID duy nhất, train/test không trùng speaker, train đủ 140 file và test đủ 70 file.
6. Nếu giảng viên cung cấp manifest khác, thay cấu hình có ghi nguồn và audit lại; không sửa dữ liệu gốc.

## Phương pháp audit

Audit dùng Python 3.11 standard library (`pathlib`, `wave`, `array`, `hashlib`) để đọc header/audio PCM, thống kê duration và hash SHA-256. Không cần package bên ngoài. Kết quả được đối chiếu lại bằng PowerShell `Get-ChildItem` và `Get-FileHash`.
