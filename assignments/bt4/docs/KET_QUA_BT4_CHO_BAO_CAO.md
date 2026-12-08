# BT4 — Số liệu và hình để ghép báo cáo

**08/12/2026 · MFCC39 + GMM-HMM mức từ · 20 người × 52 từ**

[Danh mục 22 hình cho slide và báo cáo](HINH_SLIDE_BT4.md)

## Cấu hình đặc trưng đã chọn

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

Trình bày quy trình và kết quả đã xuất sẵn. Đề cập nhật 05/12 dành 15 phút cho nhóm làm đủ bốn bài và quy định không có mục demo định kỳ. Yêu cầu chạy test của BT4 vẫn áp dụng khi giảng viên cấp dữ liệu đầu buổi. [Yêu cầu BT4](../../../docs/REQUIREMENTS_MATRIX.md#bt4---52-từ-rời-rạc-và-gmm-hmm-30)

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

- STE và khung ngắn theo Chapter 6. Bài thực hành miền thời gian dùng cả STE/ZCR. Thực nghiệm BT4 trên đây chỉ sử dụng STE ở khâu cắt biên. Chapter 6 · Lab miền thời gian
- Phân tích phổ theo khung, cửa sổ và chuỗi Mel–log–cepstrum. Hình PCA dùng trung bình 13 chiều tĩnh của 80 WAV thuộc bốn nhãn để minh họa. GMM-HMM vẫn nhận chuỗi MFCC39 theo thời gian. Lab miền tần số · IIT Guwahati · CMU
- Dùng một GMM-HMM mỗi từ và covariance chéo. Baum–Welch học tham số, Forward chấm điểm nhãn, Viterbi xuất một đường state. Dải 3–7 state lấy từ thực nghiệm CITA 2017, dải 1–3 Gaussian lấy theo đề. CITA 2017, mục 2 và 4
