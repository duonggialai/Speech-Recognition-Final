# BT4 — Số liệu và hình để ghép báo cáo

**08/12/2026 · MFCC39 + GMM-HMM mức từ · 20 người × 52 từ**

## Cải tiến đã chọn · Nới biên STE bằng MA

**Vấn đề.** STE bình phương biên độ, nên vùng có đỉnh mạnh dễ chi phối ngưỡng và phần âm yếu ở sát biên có thể bị bỏ. Dùng Magnitude Average (MA) làm tín hiệu phụ. Giữ đoạn STE và chỉ kiểm tra thêm các frame gần hai biên. Cách này giới hạn khoảng nới và giữ toàn bộ vùng từ giữa hai biên.

| Cửa sổ tìm bằng MA | WAV đổi biên | Đúng / 1.040 | Accuracy | Sai → đúng | Đúng → sai |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 ms · STE hiện tại | 0 | 871 | 83,75% | 0 | 0 |
| **40 ms** | **230** | **877** | **84,33%** | 23 | 17 |
| 80 ms | 235 | 873 | 83,94% | 20 | 18 |

Cùng 5 fold theo người nói, MFCC39, 7 state × 2 Gaussian, seed 42 và tối đa 20 vòng EM. Chọn 40 ms vì có thêm 6 WAV đúng so với baseline (+0,58 điểm phần trăm). Người nói I tăng từ 14 lên 16/52. Ở `I24.wav`, biên từ mở thêm 10 ms mỗi đầu và nhãn chuyển từ Chạy sang đúng Xóa. Ca này minh họa thay đổi về biên và dự đoán trên validation. Dataset chưa có nhãn thời gian theo âm vị để xác định phần nào là phụ âm bị cắt. [Đối chứng accuracy](../results_bt4/ste_ma_endpoint_20261209/accuracy_ste_ma.png) · [Waveform I24](../results_bt4/ste_ma_endpoint_20261209/case_boundary.png) · [Ma trận 52×52 mới](../results_bt4/ste_ma_endpoint_20261209/confusion_validation.png)

Căn cứ: Chapter 6, slide 21–25 so sánh STE với MA. Lab miền thời gian mô tả đặc trưng theo frame và khác biệt hữu thanh/vô thanh. Cửa sổ tìm 40 ms là lựa chọn từ đối chứng BT4.

Đã fit lại 52 mô hình trên toàn bộ train. 4 mô hình đạt dung sai và 48 chạm giới hạn 20 vòng EM. Điểm và nhãn khớp sau khi nạp lại trên 26 WAV kiểm tra. [Log retrain](../results_bt4/ste_ma_endpoint_20261209/em_retrain.csv) · [Cấu hình](../results_bt4/ste_ma_endpoint_20261209/selected_config.json)

## Thử nghiệm thêm điểm độ dài từ

Chấm điểm bằng Forward + `λ × log-density` của log-số frame sau cắt biên. Với mỗi từ, ước lượng trung bình và độ lệch chuẩn từ đúng 16 người train của fold. Giữ cùng MFCC39, HMM 7 × 2, seed và 5 fold. Tại λ = 0, mọi nhãn và điểm đều khớp với baseline đã lưu.

| λ | Đúng / 1.040 | Accuracy | Sai → đúng | Đúng → sai | Người I / 52 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | **871** | **83,75%** | 0 | 0 | 14 |
| 1 | 869 | 83,56% | 0 | 2 | 14 |
| 3 | 869 | 83,56% | 0 | 2 | 14 |
| 10 | 868 | 83,46% | 2 | 5 | 15 |
| 30 | 869 | 83,56% | 12 | 14 | 16 |

Giữ λ = 0. Độ dài có ích cho một số WAV, nhưng làm giảm số dự đoán đúng ở mức gộp. [Biểu đồ](../results_bt4/duration_probe_20261209/duration_ablation.png) · [Bảng kết quả](../results_bt4/duration_probe_20261209/comparison.csv) · [Thống kê chỉ học từ train-fold](../results_bt4/duration_probe_20261209/duration_stats_by_fold.csv)

## Thử tăng số vòng EM

Ở lần retrain cấu hình hiện tại, 48/52 mô hình chạm giới hạn 20 vòng. Chạy lại cùng 5 fold, 7 × 2 và cùng đặc trưng với giới hạn 40 vòng. Kết quả tăng từ **871/1.040 (83,75%)** lên **872/1.040 (83,85%)**. Có 3 WAV sai → đúng và 2 WAV đúng → sai. Trong 260 lượt fit CV ở cấu hình 40 vòng, 202 dừng do đạt dung sai và 58 chạm giới hạn. Giữ 20 vòng cho bộ model hiện tại vì chênh lệch chỉ một WAV trên validation trong khi ngân sách tối đa tăng gấp đôi. [Biểu đồ](../results_bt4/em_iterations_20261209/em_iteration_ablation.png) · [Bảng kết quả](../results_bt4/em_iterations_20261209/comparison.csv) · [Lịch sử EM](../results_bt4/em_iterations_20261209/em_history.csv)

## Đối chứng đặc trưng trước khi bổ sung MA

**Cập nhật 09/12.** Thêm định tâm cepstral theo từng WAV vào cấu hình kết hợp bên dưới. Trên cùng 5 fold, accuracy tăng từ **859/1.040 (82,60%)** lên **871/1.040 (83,75%)**, tương đương **1,15 điểm phần trăm**. Có 55 WAV sai → đúng và 43 WAV đúng → sai. Người nói I tăng từ 11 lên 14/52. Giữ thay đổi và fit lại 52 mô hình. [Biểu đồ đối chứng](../results_bt4/cepstral_centering_20261209/cepstral_centering.png) · [Ma trận validation](../results_bt4/cepstral_centering_20261209/confusion_validation.png)

Cùng 5 fold và 7 state × 2 Gaussian. Nới biên STE bằng cách giảm ngưỡng tối thiểu theo đỉnh từ 2% xuống 0,5% và tăng đệm từ 30 lên 45 ms. Định tâm log-energy bằng trung bình từng WAV trước khi tính delta.

| Đặc trưng | Đúng / 1.040 | Accuracy | Sai → đúng | Đúng → sai |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 837 | 80,48% | 0 | 0 |
| Nới biên STE | 854 | 82,12% | 61 | 44 |
| Định tâm log-energy | 831 | 79,90% | 32 | 38 |
| Kết hợp | **859** | **82,60%** | 59 | 37 |

Chọn cấu hình kết hợp, tăng **2,12 điểm phần trăm** so với baseline. Accuracy của người nói I vẫn là 11/52 ở cấu hình được chọn. Kết quả chọn trên cùng dữ liệu validation. [Biểu đồ đối chứng](../results_bt4/feature_ablation_20261208/feature_ablation.png) · [CSV](../results_bt4/feature_ablation_20261208/feature_ablation.csv) · [Ma trận 52×52 của cấu hình mới](../results_bt4/feature_ablation_20261208/confusion_validation.png)

Đã retrain 52 mô hình và kiểm tra lại điểm sau khi nạp. EM có 6 mô hình dừng theo dung sai và 46 chạy đến giới hạn 20 vòng. Fold 1 đạt 173/208 (83,17%). [Model đã chọn](../results_bt4/feature_ablation_20261208/model_bt4.npz) · [EM retrain](../results_bt4/feature_ablation_20261208/em_retrain.csv) · [Viterbi fold 1](../results_bt4/feature_ablation_20261208/viterbi_fold1/)

## Kết quả với đặc trưng baseline

Trình bày quy trình và kết quả đã xuất sẵn. Đề cập nhật 05/12 dành 15 phút cho nhóm làm đủ bốn bài và quy định không có mục demo định kỳ. Yêu cầu chạy test của BT4 vẫn áp dụng khi giảng viên cấp dữ liệu đầu buổi. [Đề thi](<K23KTMT_Yêu cầu bài thi CK_Phân tích phổ và nhận dạng tiếng nói.docx.md>)

## Quy trình và kết quả

| Bước | Nội dung | Hình có sẵn |
| --- | --- | --- |
| Dữ liệu và đặc trưng | Đủ 1.040 WAV PCM16 mono 16 kHz. Cắt hai biên bằng STE, giữ toàn chuỗi từ. Hamming 25 ms, hop 10 ms. MFCC39 gồm 13 tĩnh, 13 delta, 13 delta-delta. | [Waveform, STE, log-Mel và MFCC39 của A08](../results_bt4/bao_cao/02_waveform_ste_mel_mfcc.png) |
| Đối chứng STE | Cùng 5 fold theo người nói, 3 state × 1 Gaussian. Từ 580/1.040 (55,77%) lên 782/1.040 (75,19%), tăng **19,42 điểm phần trăm**. Trung vị giảm từ 168 xuống 33 frame/WAV. Có 236 WAV sai → đúng và 34 WAV đúng → sai. | [Biểu đồ trước/sau](../results_bt4/bao_cao/04_doi_chung_endpoint.png) |
| Chọn cấu hình | 5 fold, mỗi fold 16 người fit và 4 người validation. **7 state × 2 Gaussian: 837/1.040 (80,48%)**. Cấu hình 7 state × 1 Gaussian đạt 835/1.040 (80,29%). | [Heatmap 15 cấu hình sau sửa EM](../results_bt4/em_occupancy_20261208/heatmap_em_occupancy.png) · [Accuracy theo người nói](../results_bt4/bao_cao/accuracy_theo_nguoi_noi.png) |
| Retrain và EM | Fit lại 52 mô hình trên toàn bộ 20 người. 7 mô hình dừng theo dung sai, 45 chạy tới giới hạn 20 vòng. | [Hình EM đại diện](../results_bt4/bao_cao/08_em_1.png) · [Log EM đủ 52 từ](../results_bt4/validation_20261208_final/em_retrain.csv) |
| Phân tích lỗi | Ma trận ngoài fold gồm 1.040 dự đoán. Các cặp Tăng → Tám và Lưu → Lui xảy ra 3 lần mỗi cặp. | [Ma trận 52×52](../results_bt4/bao_cao/06_confusion_validation.png) · [WAV minh họa Tăng → Tám](../results_bt4/bao_cao/07_ca_nham_validation.png) · [PCA 2D của 4 từ](../results_bt4/bao_cao/pca_4_tu.png) |
| Viterbi | 5 WAV ngẫu nhiên từ fold 1. Model của fold fit trên 16 người và đánh giá trên E, J, O, T. Accuracy fold này **172/208 (82,69%)**, 0 lỗi xử lý. | [5 hình Viterbi](../results_bt4/bao_cao/viterbi_fold1/) |

**Nhãn số liệu.** 80,48% là kết quả validation gộp khi chọn số state/Gaussian với đặc trưng baseline. 82,69% chỉ là kết quả trên một fold của baseline. Dự đoán, accuracy, ma trận và 5 mẫu Viterbi của tập test chính thức sẽ lấy từ bộ WAV do giảng viên cấp.

**Biến thiên theo người nói.** Mã I đạt 11/52 (21,15%), trong khi có người đạt 52/52. Chưa xác định nguyên nhân chênh lệch từ dữ liệu hiện có. [Accuracy theo người nói](../results_bt4/bao_cao/accuracy_theo_nguoi_noi.png)

## Accuracy validation (%)

| Số state | 1 Gaussian | 2 Gaussian | 3 Gaussian |
| ---: | ---: | ---: | ---: |
| 3 | 75,19 | 77,21 | 79,23 |
| 4 | 75,96 | 79,42 | 76,73 |
| 5 | 76,63 | 79,33 | 78,56 |
| 6 | 77,98 | 78,85 | 78,27 |
| 7 | 80,29 | **80,48** | 78,37 |

Lượt đầu lỗi ở Xóa (4 × 2, fold 1) và Chín (6 × 3, fold 3). Ở bước M của EM, giữ mean và covariance của vòng trước nếu số frame hiệu dụng của Gaussian ≤ 10⁻¹². Sau sửa, cả hai cấu hình chạy đủ 5 fold. Chạy lại cấu hình đã chọn 7 × 2 cho đúng cùng 1.040 dự đoán và điểm số. [CSV đã cập nhật](../results_bt4/em_occupancy_20261208/cv_results.csv) · [Log can thiệp EM](../results_bt4/em_occupancy_20261208/occupancy_repairs.csv)

## Căn cứ cho phần phương pháp

- STE và khung ngắn theo Chapter 6. Bài thực hành miền thời gian dùng cả STE/ZCR. Thực nghiệm BT4 trên đây chỉ sử dụng STE ở khâu cắt biên. [Chapter 6](<../books/Chapter6_SPEECH SIGNAL PROCESSING_NKDuy.pdf>) · [Lab miền thời gian](<../books/Hands-on lab on Speech Processing-Time-domain processing_2021.pdf>)
- Phân tích phổ theo khung, cửa sổ và chuỗi Mel–log–cepstrum. Hình PCA dùng trung bình 13 chiều tĩnh của 80 WAV thuộc bốn nhãn để minh họa. GMM-HMM vẫn nhận chuỗi MFCC39 theo thời gian. [Lab miền tần số](<../books/Hands-on lab on Speech Processing-Frequency-domain processing_2021.pdf>) · [IIT Guwahati](<../books/Short-Term Frequency Domain Processing of Speech_IIT GUWAHATI Virtual Lab.pdf>) · [CMU](<../books/Spectrogram-Cepstrum-and Mel-Frequency Analysis_CMU.pdf>)
- Dùng một GMM-HMM mỗi từ và covariance chéo. Baum–Welch học tham số, Forward chấm điểm nhãn, Viterbi xuất một đường state. Dải 3–7 state lấy từ thực nghiệm CITA 2017, dải 1–3 Gaussian lấy theo đề. [CITA 2017, mục 2 và 4](<../books/Paper_2017_CITA_Hoa_ĐiềuKhiểnBằngGiọngNói.pdf>)
