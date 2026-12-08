# Hình cho slide và báo cáo BT4

**Kết quả đã chọn** · MFCC39 + GMM-HMM, 7 state × 2 Gaussian, **871/1.040 (83,75%)** trên 5 fold theo người nói. Mỗi fold fit trên 16 người và validation trên 4 người. Bộ test chính thức chờ giảng viên cấp.

[Xem nhanh toàn bộ hình](../results_bt4/hinh_bao_cao_20261209/00_xem_nhanh.jpg) · [Thư mục ảnh gốc](../results_bt4/hinh_bao_cao_20261209/) · [Bảng số liệu và đối chứng](KET_QUA_BT4_CHO_BAO_CAO.md)

| Bước | Số liệu hoặc cách đọc | Hình |
| --- | --- | --- |
| 1. Kiểm kê dữ liệu | 20 người × 52 nhãn, 1.040 WAV mono PCM16, 16 kHz. Phân bố số frame trong hình dùng cắt biên STE baseline. | [Dữ liệu và số frame](../results_bt4/hinh_bao_cao_20261209/01_du_lieu.png) |
| 2. Cắt biên, log-Mel, MFCC39 | Ví dụ A08, vùng giữ lại trên waveform và ngưỡng STE. Ba dải ở đáy lần lượt là 13 tĩnh, 13 delta và 13 delta-delta, với cấu hình đã chọn. | [Waveform → STE → Mel → MFCC39](../results_bt4/hinh_bao_cao_20261209/02_waveform_ste_mel_mfcc39.png) |
| 3. Chia fold | Mỗi người chỉ xuất hiện ở một fold validation. Hình đánh dấu từng nhóm 4 người. | [Sơ đồ fold](../results_bt4/hinh_bao_cao_20261209/03_chia_fold.png) |
| 4. Đối chứng STE | Toàn WAV 55,77% → cắt biên 75,19%, cùng cấu hình 3 state × 1 Gaussian. | [Trước và sau cắt biên](../results_bt4/hinh_bao_cao_20261209/04_doi_chung_cat_bien.png) |
| 5. Chọn số state và Gaussian | 15 cấu hình trên đặc trưng baseline. 7 × 2 đạt 80,48% ở bước này. | [Heatmap 5×3](../results_bt4/hinh_bao_cao_20261209/05_luoi_state_gaussian.png) |
| 6. Đối chứng đặc trưng | Nới biên STE và định tâm log-energy đạt 82,60%. Thêm định tâm cepstral theo WAV đạt 83,75%, tăng 12 WAV đúng. | [Bốn phương án đầu](../results_bt4/hinh_bao_cao_20261209/06_doi_chung_dac_trung.png) · [Thêm định tâm cepstral](../results_bt4/hinh_bao_cao_20261209/07_doi_chung_cmn.png) |
| 7. Kết quả validation | Ma trận 52×52, hàng là nhãn thật. Biểu đồ theo người cho thấy mã I tăng từ 11/52 lên 14/52. | [Ma trận](../results_bt4/hinh_bao_cao_20261209/08_confusion_52_tu.png) · [Theo người nói](../results_bt4/hinh_bao_cao_20261209/09_accuracy_theo_nguoi_noi.png) · [Theo fold](../results_bt4/hinh_bao_cao_20261209/10_accuracy_theo_fold.png) |
| 8. Phân tích lỗi | O47 có nhãn thật A và bị dự đoán O. Cặp A → O xuất hiện 5 lần trong validation. PCA dùng MFCC tĩnh trung bình của 4 từ ở đặc trưng baseline để minh họa. | [Ca nhầm](../results_bt4/hinh_bao_cao_20261209/11_waveform_ca_nham.png) · [PCA 2D](../results_bt4/hinh_bao_cao_20261209/12_pca_minh_hoa_baseline.png) |
| 9. EM khi retrain | Đường log-likelihood của đủ 52 mô hình từ. 4 mô hình đạt dung sai, 48 mô hình đến giới hạn 20 vòng. | [VC001–012](../results_bt4/hinh_bao_cao_20261209/13_em_01.png) · [VC013–024](../results_bt4/hinh_bao_cao_20261209/13_em_02.png) · [VC025–036](../results_bt4/hinh_bao_cao_20261209/13_em_03.png) · [VC037–048](../results_bt4/hinh_bao_cao_20261209/13_em_04.png) · [VC049–052](../results_bt4/hinh_bao_cao_20261209/13_em_05.png) |
| 10. Viterbi | Năm WAV ngẫu nhiên từ validation fold 1, seed 42. Dùng model fit trên 832 WAV còn lại trong fold. Mỗi hình gồm waveform, MFCC39 và đường state. | [Năm hình và bảng state theo frame](../results_bt4/hinh_bao_cao_20261209/14_viterbi_fold1/) |

**Hình đưa lên slide** · Hình 02 cho pipeline, hình 07 cho cải tiến cuối, hình 08 hoặc 09 cho phân tích lỗi, một hình EM và một hình Viterbi. Các hình còn lại có thể dùng trong báo cáo.
