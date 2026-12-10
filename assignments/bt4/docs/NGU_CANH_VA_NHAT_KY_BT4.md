# BT4 — Ngữ cảnh kỹ thuật và nhật ký

Cập nhật 08/12/2026. [Notebook](../BAI4_NHAN_DANG_TU.ipynb) · [Đề thi](<K23KTMT_Yêu cầu bài thi CK_Phân tích phổ và nhận dạng tiếng nói.docx.md>) · [Ý tưởng BT3](BAO_CAO_Y_TUONG_BT3.md)

## Phạm vi

| Mục | Quy định |
| --- | --- |
| Dữ liệu | 20 người A–T, 52 nhãn, khoảng lặng hai đầu, mapping từ TextLabels. Test do giảng viên cấp đầu buổi. |
| Đặc trưng và mô hình | MFCC39 cố định. HMM mức từ. Khảo sát nStates theo dải có căn cứ và nMixes = 1, 2, 3. |
| Train | Validation hoặc k-fold trên train. Xuất accuracy theo cấu hình và log-likelihood EM. Retrain cấu hình được chọn bằng toàn bộ train. |
| Test | Dự đoán từng WAV, accuracy, confusion matrix 52×52 và Viterbi trên 5 mẫu ngẫu nhiên. |
| Nộp nhóm | BT4 chiếm 30% điểm. Nhóm làm đủ 4 bài có 15 phút theo cập nhật 05/12. Báo cáo PDF ≤ 20 trang, slide PDF, file text link GitHub và bản in đầu buổi. Theo đề ngày 11/12/2026, gửi link GitHub 07:00–17:00 và nộp online từ 20:00 trong 5 phút. |

Mạch bài tập là FFT + mẫu đại diện (BT1) → MFCC + K-means (BT2) → chuỗi MFCC + GMM-HMM nguyên âm (BT3) → GMM-HMM mức từ (BT4). BT4 triển khai và học mô hình trên dữ liệu từ riêng. Tham khảo ý tưởng BT3 khi cần.

## Dữ liệu

| Tập | Kiểm kê |
| --- | --- |
| Nguyên âm | 28 người / 140 WAV train, 14 người / 70 WAV test. Đúng 5 nguyên âm/người, mỗi WAV có SHA-256 riêng, các mã người tách biệt. Đề mô tả split nguyên âm 21/21. Số 28/14 lấy từ thư mục vật lý. |
| BT4, `data/words/train` | 20 người / 1.040 WAV, đủ 52 WAV/người, 1.040 SHA-256 riêng. WAV mono PCM16, 16 kHz. Thời lượng min / trung vị / max = 0,5625 / 1,6986 / 3,1375 s. Một WAV có mẫu chạm biên số. |
| Mapping | `A01.wav → A, VC001, Chủ` · `A51.wav → A, VC051, U` · `A52.wav → A, VC052, Thổ địa`. Tên nhãn lấy trực tiếp từ `data/words/TextLabels.docx`. |

[Drive dữ liệu BT4](https://drive.google.com/drive/folders/1cI1Osib9oFyVJT878WEDKrw-AWsg-YIc?usp=sharing)

## Pipeline đang dùng

1. Quét tên WAV, đối chiếu mã người–mã từ với TextLabels. Kiểm tra format, thời lượng, clipping và hash. Xuất manifest.
2. Cắt hai biên bằng STE và đệm 30 ms. Giữ mọi frame giữa hai biên. Đối chứng dùng toàn WAV.
3. Hamming 25 ms, hop 10 ms, FFT512, 40 dải Mel, log, DCT. C1–C12 và log năng lượng khung tạo 13 chiều tĩnh. Ghép Δ và Δ² để thành `T × 39`. Tính riêng từng WAV.
4. GroupKFold 5. Mỗi fold 16 người / 832 WAV fit và 4 người / 208 WAV validation. Chuẩn hóa theo thống kê train-fold.
5. GMM-HMM left-to-right với 52 mô hình. Mỗi state có self-loop và bước tiến một state. Covariance chéo, sàn phương sai `1e-3`. Khởi tạo theo đoạn thời gian, EM với ranh giới từng WAV. Dải 3–7 state × 1–3 mix, tối đa 20 vòng, seed 42.
6. Chọn nhãn bằng Forward log-likelihood. Chọn cấu hình theo accuracy ngoài fold gộp, khi hòa ưu tiên ít tham số. Retrain toàn bộ 1.040 WAV và lưu `model_bt4.npz`. Viterbi truy hồi state của mô hình thắng.
7. Khi có test, chạy ô thiết lập và ô test với `TEST_DIR`, `MODEL_PATH` và manifest train cạnh model. Kiểm tra trùng dữ liệu rồi xuất dự đoán, accuracy, ma trận và Viterbi. Mỗi WAV lỗi vẫn có dòng và tính sai trong tổng mẫu.

Cài thư viện bằng `python -m pip install -r requirements-bt4.txt`. Notebook xuất hình, CSV và config vào `results_bt4/`.

## Nhật ký kỹ thuật

| Ngày | Hiện tượng | Xử lý / bằng chứng |
| --- | --- | --- |
| 07/12 | Repo `cki` mới có đề, ghi chú BT3, 8 PDF và 210 WAV nguyên âm. Ghi chú BT3 ghi 20 phút cho bốn bài. | Rà 239 trang tài liệu, kiểm tra 210 WAV. Lấy mốc 15 phút từ bản cập nhật trong đề. |
| 08/12 | Trang danh sách Drive trả 50 WAV/người. Thiếu VC051 và VC052 trong danh sách đầu. | Đọc danh sách đầy đủ và tải bù 40 WAV. Manifest xác nhận 1.040 cặp người–từ. |
| 08/12 | Toàn WAV có 54–312 frame, trung vị 168. STE giữ 14–158 frame, trung vị 33. | Cùng 5 fold và 3 state × 1 mix, accuracy tăng từ 580/1.040 (55,77%) lên 782/1.040 (75,19%). Có 236 WAV sai → đúng và 34 WAV đúng → sai. Mẫu A08 minh họa biên và MFCC. |
| 08/12 | Lượt thử prior covariance ban đầu có bước giảm likelihood. Backend còn chạy K-means toàn lớp dù đã có emission khởi tạo. | Dùng prior covariance chéo mặc định, giữ variance floor, bỏ lượt K-means dư. Ghi lý do dừng vào EM trace. |
| 08/12 | CV lặp tính mật độ Gaussian theo state và từng file. | Tính theo mảng cho từng nhóm, reset Forward ở biên WAV. Đối chiếu score với backend trên WAV thật. So khớp lịch sử EM và tham số với backend cho 1 và 3 mix trên chuỗi kiểm tra. |
| 08/12 | Kiểm tra đường chạy test từ model đã lưu, gồm trường hợp không đọc được WAV. | Dùng 6 WAV giữ lại theo speaker và 1 file hỏng tạo để kiểm tra. Xuất đủ 7 dòng, 1 lỗi và 5 mục Viterbi. |
| 08/12 | Grid có 13/15 cấu hình đủ 5 fold. Cấu hình 4 state × 2 mix lỗi EM ở VC024 (Xóa), fold 1. Cấu hình 6 state × 3 mix lỗi ở VC046 (Chín), fold 3. Backend cảnh báo phép chia khi cập nhật Gaussian. | Giữ cả hai dòng lỗi trong CSV và loại khỏi phép chọn. Cấu hình 7 state × 2 mix đạt 837/1.040 (80,48%) ngoài fold. So với 7 state × 1 mix là 835/1.040 (80,29%). |
| 08/12 | Retrain trên 20 người. Có 45/52 mô hình chạm giới hạn 20 vòng và 7/52 đạt dung sai. | Lưu đủ 52 đường EM và bundle. Viterbi tổng duyệt trên 5 mẫu validation. Chờ tập test chính thức. |
| 08/12 | Chạy lại ô test trên toàn bộ fold 1 với model 7 state × 2 mix lưu từ 16 người train của fold. Giữ riêng E, J, O, T. | Đúng 172/208 (82,69%), sai 36, lỗi xử lý 0. Điểm và nhãn của 208 WAV khớp lần CV. Đã kiểm tra tổng ma trận 52×52 và 5 chuỗi Viterbi. Kết quả trong `results_bt4/kiem_thu_fold1_20261208/`. |
| 08/12 | Bước M của EM chia cho số frame hiệu dụng gần 0 trong hai cấu hình lỗi. | Giữ mean và covariance vòng trước khi số frame hiệu dụng ≤ 10⁻¹². Giữ hàng transition trước nếu state thiếu dữ liệu chuyển tiếp. Chạy lại 5 fold. 4 × 2 đạt 826/1.040 (79,42%) và 6 × 3 đạt 814/1.040 (78,27%). 7 × 2 khớp toàn bộ 1.040 dự đoán và điểm số. Kết quả ở `results_bt4/em_occupancy_20261208/`. |
| 08/12 | Thử nới biên để giữ phần âm yếu và định tâm log-energy để giảm ảnh hưởng mức thu. | Cùng 5 fold, 7 × 2. Baseline 837/1.040, nới biên 854/1.040, định tâm 831/1.040, kết hợp 859/1.040. Chọn kết hợp. Ngưỡng theo đỉnh 0,5%, đệm 45 ms, định tâm log-energy trước khi tính delta. Kết quả ở `results_bt4/feature_ablation_20261208/`. |
| 09/12 | Thử định tâm C1–C12 theo từng WAV để giảm khác biệt phổ trung bình giữa bản thu. | Cùng 5 fold và 7 × 2, tăng 859 → 871/1.040 (83,75%). Người I tăng 11 → 14/52. Giữ thay đổi, retrain và kiểm tra nạp model. |
| 09/12 | Một WAV sai tên hoặc mã từ làm dừng cả tập test. | Ghi lỗi từng WAV, giữ trong mẫu số và tiếp tục xử lý các WAV hợp lệ. Đã kiểm tra 2 WAV hợp lệ, 2 tên/mã lỗi và 1 WAV hỏng. |

| 09/12 | Thử dùng số frame sau cắt biên làm điểm phụ cho từng từ. | Ước lượng log-duration từ train-fold. Baseline đạt 871/1.040, phương án có trọng số tốt nhất đạt 869/1.040. Giữ Forward nguyên bản. |
| 09/12 | 48/52 mô hình retrain chạm giới hạn 20 vòng EM. | Chạy đối chứng 40 vòng trên cùng 5 fold: 872/1.040, thêm 1 WAV đúng. Giữ ngân sách 20 vòng cho model hiện tại. |

| 09/12 | STE nhấn mạnh đỉnh mạnh. Thử dùng thêm MA ở sát hai biên để giữ tín hiệu yếu. | Cùng 5 fold, MFCC39, 7 × 2. Baseline 871/1.040, tìm trong 40 ms được 877/1.040, tìm trong 80 ms được 873/1.040. Chọn 40 ms và retrain. Hình và CSV trong `results_bt4/ste_ma_endpoint_20261209/`. |

Mẫu ghi run `ngày / hiện tượng + WAV / thay đổi + lý do / fold + seed / trước → sau / bảng hoặc hình / quyết định`.

Run `results_bt4/validation_20261208_final/` chứa `cv_results.csv`, `04_doi_chung_endpoint.png`, `05_heatmap_chon_mo_hinh.png` và `06_confusion_validation.png`. Hình chính đã lưu trong output của notebook.

[Số liệu và hình cho báo cáo](KET_QUA_BT4_CHO_BAO_CAO.md). Hình được xuất sẵn để trình bày. Tập test chính thức được xử lý riêng khi có dữ liệu do giảng viên cấp.

## Tài liệu đã rà

| Nguồn | Mục dùng để tra |
| --- | --- |
| [Chapter 6](<../books/Chapter6_SPEECH SIGNAL PROCESSING_NKDuy.pdf>) | Tr. 8–13 khung ngắn, tr. 17–31 STE/MA/ZCR và tr. 33–54 F0, hài âm, FFT. |
| [Lab miền thời gian](<../books/Hands-on lab on Speech Processing-Time-domain processing_2021.pdf>) | Tr. 1–11 cửa sổ, STE/ZCR, phân vùng hữu thanh/vô thanh/lặng. |
| [Lab miền tần số](<../books/Hands-on lab on Speech Processing-Frequency-domain processing_2021.pdf>) | Tr. 1–6 STFT và độ phân giải, tr. 7–10 pitch và đỉnh hài. |
| [IIT Guwahati](<../books/Short-Term Frequency Domain Processing of Speech_IIT GUWAHATI Virtual Lab.pdf>) | Tr. 1–7 phổ và STFT, tr. 7–18 ảnh hưởng cửa sổ và chiều dài khung. |
| [Slide CMU](<../books/Spectrogram-Cepstrum-and Mel-Frequency Analysis_CMU.pdf>) | Slide 3–15 chuỗi phổ, 16–39 cepstrum và 40–49 Mel/MFCC. |
| [CITA 2021](<../books/CITA_SoSanhPhuongPhapDuongBaoPhovaPhuongPhapAnhPhoTrongTimKiemAmNhac_NKDuy_2021.pdf>) | Mục 2, 3.1 và 3.2 về so khớp, K-means, đường bao phổ và ảnh phổ. |
| [Luận văn formant](<../books/Luận văn_PHÂN TÍCH FORMANT CÁC NGUYÊN ÂM_PĐThiện_2021.pdf>) | Ch. I–III về phổ ngắn hạn, cepstrum và phân bố formant theo nhóm người. |
| [CITA 2017](<../books/Paper_2017_CITA_Hoa_ĐiềuKhiểnBằngGiọngNói.pdf>) | Mục 2 và 4 về Forward, Viterbi, Baum–Welch, GMM-HMM mức từ, MFCC39, covariance chéo và dải state 3–7. |
