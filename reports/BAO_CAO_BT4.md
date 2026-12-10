# Báo cáo phân tích phổ và nhận dạng tiếng nói

**Bài 4 · Nhận dạng từ rời rạc không phụ thuộc người nói bằng MFCC và GMM-HMM**




## 1. Mục tiêu và phạm vi

Mỗi WAV chứa một lần đọc thuộc bộ từ vựng cố định **52 nhãn**. Hệ thống dự đoán một nhãn từ cho mỗi WAV, kể cả khi người nói được giữ ngoài tập fit. BT4 phát triển ý tưởng GMM-HMM của BT3 từ mức nguyên âm lên mức toàn từ, dùng chuỗi **MFCC39** và một HMM cho mỗi từ. Đề yêu cầu khảo sát số state và **1–3 Gaussian mỗi state**, báo cáo accuracy validation, huấn luyện lại cấu hình đã chọn và đánh giá trên bộ test giảng viên cấp.

![Sơ đồ từ WAV đầu vào đến nhãn từ](../assignments/bt4/results_bt4/ste_ma_endpoint_20261209/visualization/report/01_pipeline_bt4.png)

*Hình 1. Luồng BT4 từ WAV thô đến nhãn dự đoán. Hai ô dưới tóm tắt cách chia fold và cách đọc kết quả.*

| Cấu hình | Giao thức | Đúng / tổng | Accuracy | Lỗi xử lý |
| --- | --- | ---: | ---: | ---: |
| Baseline sau khi chọn số state và Gaussian | 5 fold theo người nói | 837 / 1.040 | 80,48% | 0 |
| Tiền xử lý đã cải tiến, trước bước dò MA | Cùng 5 fold | 871 / 1.040 | 83,75% | 0 |
| **Bản chốt STE + MA 40 ms, MFCC39, GMM-HMM 7 × 2** | **Cùng 5 fold** | **877 / 1.040** | **84,33%** | **0** |
| Test chính thức | Dữ liệu do giảng viên cấp | Chờ cập nhật | Chờ cập nhật | Chờ cập nhật |

Bộ 52 mô hình đã được huấn luyện lại trên toàn bộ tập train. Kết quả bảng trên dùng cho phần validation và chọn mô hình. Đề bài · [Bảng đối chứng cuối](../assignments/bt4/results_bt4/ste_ma_endpoint_20261209/comparison.csv)

## 2. Dữ liệu và quy trình xử lý

### 2.1. Tập dữ liệu

| Thuộc tính | Dữ liệu đã kiểm kê |
| --- | --- |
| Người nói | 20 mã, A–T |
| Từ và mẫu | 52 nhãn, mỗi người một WAV cho mỗi nhãn, tổng 1.040 WAV |
| Định dạng | PCM16, mono, 16 kHz |
| Thời lượng | Nhỏ nhất 0,563 s, trung vị 1,699 s, lớn nhất 3,138 s |
| Nguồn nhãn | `TextLabels.docx`, mã `VC001`–`VC052` |
| Kiểm tra trùng | 1.040 SHA-256 riêng biệt |

Ví dụ, `A01.wav` là người **A**, mã **VC001**, nhãn **Chủ**. Code kiểm tra file đọc được, cặp người–từ, nhãn, thời lượng, thông số âm thanh, mức chạm biên và hash. Mã người dùng để chia fold, nhãn dùng để huấn luyện và đối chiếu dự đoán. [Manifest train](../assignments/bt4/results_bt4/ste_ma_endpoint_20261209/manifest_train.csv)

### 2.2. Tiền xử lý và cắt biên

![Waveform, ngưỡng STE và vùng dò MA trên I24.wav](../assignments/bt4/results_bt4/ste_ma_endpoint_20261209/visualization/report/02_ste_ma_tung_buoc.png)

*Hình 2. Đọc từ trên xuống. STE tìm hai khung biên, MA kiểm tra vùng lân cận, waveform tô phần âm thanh giữ thêm. I24.wav được giữ thêm 10 ms mỗi đầu.*

Âm thanh được chuyển sang số thực. Khi cần, code lấy trung bình các kênh và resample về 16 kHz. Sau đó trừ trung bình tín hiệu để giảm thành phần DC. WAV rỗng, có giá trị không hữu hạn hoặc gần như im lặng được ghi nhận là lỗi.

STE được tính bằng trung bình bình phương biên độ trên khung **25 ms**, bước trượt **10 ms**. Mức nền là trung vị năng lượng khung ở hai đầu WAV. Ngưỡng STE dùng cả mức nền và đỉnh của WAV. Hai biên ban đầu là khung đầu tiên và cuối cùng vượt ngưỡng.

```text
STE = mean(x²)
Ngưỡng = min(0,25 × đỉnh, max(5 × mức nền, 0,005 × đỉnh))
```

**Vấn đề quan sát.** STE nhấn mạnh các giá trị biên độ lớn. Đoạn tín hiệu yếu ở gần hai đầu từ có thể nằm dưới ngưỡng khi phần giữa có đỉnh mạnh.

**Cách xử lý.** Giữ toàn vùng STE rồi dùng Magnitude Average, tức biên độ tuyệt đối trung bình, để tìm các khung vượt ngưỡng ở tối đa **40 ms phía ngoài mỗi biên**. Code bình phương MA để tính ngưỡng cùng dạng với STE. Sau khi nới biên nếu cần, giữ thêm **45 ms đệm mỗi đầu** và giới hạn trong WAV gốc. Mỗi file có thể nới ít hơn 40 ms hoặc giữ nguyên biên. Chapter 6, slide 21–25 · [Code tiền xử lý](../assignments/bt4/bt4.py)

### 2.3. MFCC39 và chuẩn hóa

![Hamming, phổ FFT, Mel và ba nhóm đặc trưng MFCC39 trên A08.wav](../assignments/bt4/results_bt4/ste_ma_endpoint_20261209/visualization/report/03_mfcc39_tung_buoc.png)

*Hình 3. Hàng trên theo một khung qua Hamming, FFT và log-Mel. Hàng dưới cho toàn chuỗi với 13 chiều tĩnh, 13 delta và 13 delta-delta. Vạch đứt đánh dấu tâm khung minh họa. Ba heatmap dùng thang màu riêng.*

Mỗi khung 25 ms gồm 400 mẫu ở 16 kHz. Dịch khung 160 mẫu, áp cửa sổ Hamming rồi tính **FFT 512 điểm**, phổ công suất, **40 dải Mel**, log năng lượng Mel và DCT-II. Vector tĩnh gồm **C1–C12 và log năng lượng khung**. Tính delta từ hai khung trước và hai khung sau, rồi áp cùng phép tính cho delta-delta. Mỗi WAV cho ra chuỗi **`T × 39`** theo thứ tự thời gian.

Ở cấu hình chốt, trừ mean của từng hệ số cepstral và mean log năng lượng theo từng WAV trước khi tính delta. Bước này giảm ảnh hưởng của mức thu và phổ trung bình khác nhau giữa bản ghi. Ngoài ra, trước khi fit HMM, chuẩn hóa từng chiều MFCC theo mean và độ lệch chuẩn học **chỉ từ train-fold**. Validation dùng thống kê của đúng fold. Model toàn tập lưu riêng thống kê huấn luyện để dùng khi test. Tài liệu MFCC

## 3. Huấn luyện và nhận dạng bằng GMM-HMM

### 3.1. Mô hình và quá trình huấn luyện

Mỗi từ có **một GMM-HMM**. Cấu hình cuối có **7 state, 2 Gaussian mỗi state và covariance đường chéo**. HMM bắt đầu ở state đầu tiên. Mỗi state có thể tự lặp hoặc tiến sang state kế tiếp. Cấu trúc này mô hình hóa diễn biến thời gian của toàn từ.

1. Chia đều mỗi chuỗi train thành các đoạn theo số state. Gom các đoạn cùng vị trí của một từ để khởi tạo state tương ứng.
2. Dùng K-means trong từng state để khởi tạo mean, phương sai và trọng số Gaussian. Covariance đường chéo giảm số tham số trên mỗi Gaussian.
3. Dùng **Baum–Welch/EM** để cập nhật xác suất chuyển trạng thái và tham số GMM. Khi ghép các chuỗi để fit, truyền độ dài từng WAV để HMM nhận biết ranh giới chuỗi.
4. Giới hạn **20 vòng EM**, dung sai **0,1** và seed **42**. Dùng sàn phương sai `1e-3`. Nếu Gaussian có số frame hiệu dụng gần 0, giữ mean và covariance của vòng trước. Biện pháp này giúp hai cấu hình từng lỗi số học chạy hết 5 fold.
5. Ghi log-likelihood theo vòng và lý do dừng. Các thống kê xử lý trường hợp Gaussian gần rỗng được lưu cùng log.

Tài liệu GMM-HMM, CITA 2017 · [Cấu hình chốt](../assignments/bt4/results_bt4/ste_ma_endpoint_20261209/selected_config.json)

### 3.2. Chấm điểm và giải mã

Với chuỗi MFCC `X` của một WAV, tính điểm Forward `log P(X | λw)` trên cả 52 mô hình. Nhãn dự đoán là từ `w` có điểm cao nhất. Forward tổng hợp đóng góp của các đường state hợp lệ. Sau khi chọn nhãn, **Viterbi** truy hồi đường state có xác suất cao nhất của mô hình thắng. Chuỗi state được vẽ cùng waveform và MFCC theo thời gian của WAV.

Trong bảng dự đoán, `margin_per_frame` là hiệu điểm Forward giữa hai từ đứng đầu, chia cho số frame của WAV. Giá trị càng nhỏ, hai ứng viên đứng đầu càng sát nhau theo điểm của mô hình. [Hàm `predict` và `viterbi`](../assignments/bt4/bt4.py)

## 4. Thực nghiệm và lựa chọn cấu hình

Dùng **GroupKFold 5 fold theo người nói**. Mỗi fold có **16 người và 832 WAV để fit**, **4 người và 208 WAV để validation**. Mỗi WAV xuất hiện đúng một lần ở phía validation. Accuracy gộp lấy tổng dự đoán đúng chia 1.040. Các đối chứng so trên cùng split. Test chính thức dành cho đánh giá sau khi khóa mô hình.

Hai nguyên tắc được giữ trong các đối chứng. Thống kê chuẩn hóa và tham số mô hình học từ phần fit của từng fold. Mẫu số gồm toàn bộ WAV kỳ vọng, nên một WAV lỗi xử lý được tính là một dự đoán sai. Khi cả hai cấu hình đều xử lý đủ WAV, có thể ghép theo đường dẫn để đếm chính xác các mẫu đổi từ sai sang đúng hoặc ngược lại.

![Năm fold chia theo người nói A đến T](../assignments/bt4/results_bt4/hinh_bao_cao_20261209/03_chia_fold.png)

*Hình 4. Mỗi hàng là một fold. Bốn ô xanh là bốn người được giữ ngoài tập fit.*

### 4.1. Chọn số state và Gaussian

Lưới dưới đây dùng đặc trưng baseline và STE, trước các cải tiến định tâm và MA. Sau khi sửa lỗi số học ở bước M của EM, cả 15 cấu hình đều có kết quả đủ 5 fold.

![Heatmap accuracy theo state và Gaussian](../assignments/bt4/results_bt4/em_occupancy_20261208/heatmap_em_occupancy.png)

*Hình 5. Lưới 3–7 state và 1–3 Gaussian trên đặc trưng baseline. Ô 7 × 2 đạt 80,48%.*

| State | 1 Gaussian | 2 Gaussian | 3 Gaussian |
| ---: | ---: | ---: | ---: |
| 3 | 75,19% | 77,21% | 79,23% |
| 4 | 75,96% | 79,42% | 76,73% |
| 5 | 76,63% | 79,33% | 78,56% |
| 6 | 77,98% | 78,85% | 78,27% |
| 7 | 80,29% | **80,48%** | 78,37% |

Chọn **7 × 2**, đạt **837/1.040** ở bước này, rồi giữ kiến trúc khi so sánh các thay đổi ở đầu vào. [CSV lưới](../assignments/bt4/results_bt4/em_occupancy_20261208/cv_results.csv) · [Heatmap](../assignments/bt4/results_bt4/em_occupancy_20261208/heatmap_em_occupancy.png)

### 4.2. Đối chứng từng cải tiến

![Các mốc cải tiến từ 80,48 phần trăm đến 84,33 phần trăm](../assignments/bt4/results_bt4/ste_ma_endpoint_20261209/visualization/report/04_moc_cai_tien_accuracy.png)

*Hình 6. Các cấu hình được giữ lại qua từng bước, cùng HMM 7 × 2 và cùng 5 fold. Bảng bên dưới có cả các phương án bị loại.*

| Vấn đề hoặc giả thuyết | Đối chứng | Kết quả và quyết định |
| --- | --- | --- |
| Khoảng lặng chiếm nhiều frame | Toàn WAV và cắt biên STE, cùng HMM 3 × 1 | **55,77% → 75,19%**. Giữ STE. |
| Biên STE có thể quá chặt và mức thu thay đổi | Với HMM 7 × 2, thử nới STE và định tâm log năng lượng riêng, rồi kết hợp | Baseline **80,48%**, nới biên **82,12%**, định tâm năng lượng riêng **79,90%**, kết hợp **82,60%**. Giữ kết hợp. |
| Phổ trung bình thay đổi giữa các WAV | Thêm định tâm C1–C12 theo từng WAV | **82,60% → 83,75%**. Có 55 WAV sai → đúng và 43 WAV đúng → sai. Giữ định tâm. |
| Độ dài có thể bổ sung thông tin phân biệt từ | Thêm điểm log-duration, thống kê học trong train-fold | Kết quả tốt nhất có dùng độ dài là **83,56%**, với mốc Forward **83,75%**. Giữ chấm điểm Forward. |
| Nhiều mô hình chạm giới hạn EM | So 20 và 40 vòng trên cấu hình trước khi bổ sung MA | **871 → 872 WAV đúng**. Giữ 20 vòng vì chỉ thêm một WAV đúng khi tăng gấp đôi giới hạn. |
| Khung âm yếu ở sát biên STE | So phạm vi dò MA **0, 40 và 80 ms**, cùng HMM 7 × 2 | Lần lượt **83,75%, 84,33%, 83,94%**. Chọn **40 ms**. |

[Kết quả và hình từng đối chứng](../assignments/bt4/docs/KET_QUA_BT4_CHO_BAO_CAO.md)

### 4.3. Ca minh họa cải tiến STE + MA

Phương án **40 ms** thay đổi biên của **230/1.040 WAV**, trong đó có **23 WAV sai → đúng** và **17 WAV đúng → sai**. Kết quả gộp tăng **6 WAV đúng, tương đương 0,58 điểm phần trăm**. Người nói I tăng từ **14/52** lên **16/52**.

Ở `I24.wav` trong Hình 2, vùng giữ lại mở thêm **10 ms mỗi đầu**. Dự đoán đổi từ **Chạy** sang đúng **Xóa**. Đây là bằng chứng về sự thay đổi biên và dự đoán trên một mẫu. Bộ dữ liệu chưa có nhãn thời gian theo âm vị để quy kết phần âm cụ thể.

![Đối chứng STE, MA 40 ms và MA 80 ms](../assignments/bt4/results_bt4/ste_ma_endpoint_20261209/accuracy_ste_ma.png)

*Hình 7. Đối chứng một thay đổi ở bước cắt biên. Cửa sổ dò MA 40 ms cho accuracy cao nhất trong ba cấu hình.*

## 5. Kết quả và phân tích

### 5.1. Validation theo người nói

| Fold | Người nói giữ riêng | Đúng / tổng | Accuracy |
| ---: | --- | ---: | ---: |
| 1 | E, J, O, T | 179 / 208 | 86,06% |
| 2 | D, I, N, S | 150 / 208 | 72,12% |
| 3 | C, H, M, R | 173 / 208 | 83,17% |
| 4 | B, G, L, Q | 184 / 208 | 88,46% |
| 5 | A, F, K, P | 191 / 208 | 91,83% |
| **Gộp** | **20 người** | **877 / 1.040** | **84,33%** |

Có **163 dự đoán sai và 0 lỗi xử lý**. Kết quả dao động giữa các nhóm người nói. Trong ma trận nhầm lẫn, **A → O** là cặp nhầm theo một chiều nhiều nhất, **5 lần**. Các cặp **Kế → I** và **Một → Mục** xuất hiện **3 lần** mỗi cặp. [Dự đoán từng WAV](../assignments/bt4/results_bt4/ste_ma_endpoint_20261209/predictions.csv) · [Ma trận số đếm](../assignments/bt4/results_bt4/ste_ma_endpoint_20261209/confusion_validation.csv)

![Ma trận nhầm lẫn 52 từ trên validation](../assignments/bt4/results_bt4/ste_ma_endpoint_20261209/confusion_validation.png)

*Hình 8. Hàng là nhãn thật, cột là nhãn dự đoán. Ma trận dùng kết quả ngoài fold.*

### 5.2. Kết quả theo từ và phân tích lỗi

![Số WAV đúng của từng từ trước và sau khi thêm MA](../assignments/bt4/results_bt4/ste_ma_endpoint_20261209/visualization/report/05_ket_qua_theo_tu.png)

*Hình 9. Thanh xanh là số WAV đúng với STE + MA, vạch cam là số WAV đúng trước khi dò MA. Mỗi từ có 20 WAV validation, một WAV cho mỗi người nói.*

Sau khi thêm MA, **12 từ tăng**, **8 từ giảm** và **32 từ giữ nguyên số WAV đúng**. Trong cấu hình cuối, **Cuối, Xóa và Thổ địa** đạt 20/20. **Kế** và **Hai** thấp nhất với 13/20. Bảng dưới chọn các từ có thay đổi rõ hoặc có lỗi lặp lại. [Bảng đầy đủ 52 từ và các nhãn bị nhầm](../assignments/bt4/results_bt4/ste_ma_endpoint_20261209/visualization/report/05_ket_qua_theo_tu.csv)

| Từ thật | Đúng trước MA | Đúng sau MA | Lỗi thường gặp sau MA |
| --- | ---: | ---: | --- |
| Kế | 13/20 | 13/20 | I (3) |
| Hai | 13/20 | 13/20 | Tới (3) |
| A | 15/20 | 14/20 | O (5) |
| Một | 13/20 | 15/20 | Mục (3) |
| Đọc | 19/20 | 17/20 | Một (1), Đúng (1), Lặp (1) |
| Xóa | 19/20 | 20/20 | 0 lỗi |

| WAV | Fold | Nhãn thật | Dự đoán trước MA | Dự đoán sau MA | Diễn biến |
| --- | ---: | --- | --- | --- | --- |
| `I24.wav` | 2 | Xóa | Chạy | Xóa | Sửa được lỗi, xem Hình 2 |
| `O11.wav` | 1 | Đọc | Đọc | Một | Phát sinh lỗi |
| `I47.wav` | 2 | A | A | E | Phát sinh lỗi |
| `O47.wav` | 1 | A | O | O | Lỗi còn lại ở cả hai cấu hình |

Từ **Hai** giữ nguyên 13/20 dù hai WAV được sửa và hai WAV khác phát sinh lỗi. Đối chiếu từng WAV giúp thấy các thay đổi này ngay cả khi accuracy của một từ giữ nguyên. Với **A → O**, biên cải tiến vẫn còn năm lần nhầm trên 20 WAV của từ A. [Dự đoán trước MA](../assignments/bt4/results_bt4/cepstral_centering_20261209/predictions.csv) · [Dự đoán sau MA, lọc `radius_ms=40`](../assignments/bt4/results_bt4/ste_ma_endpoint_20261209/predictions.csv)

### 5.3. Retrain và trực quan mô hình

Sau khi khóa cấu hình, huấn luyện lại **52 mô hình trên toàn bộ 1.040 WAV**. Có **4 mô hình dừng theo dung sai** và **48 mô hình chạm giới hạn 20 vòng**. Điểm và nhãn của **26 WAV kiểm tra** khớp trước và sau khi nạp bundle. Bundle lưu cấu hình đặc trưng, nhãn, thống kê chuẩn hóa và tham số từng GMM-HMM. [Model](../assignments/bt4/results_bt4/ste_ma_endpoint_20261209/model_bt4.npz) · [Log retrain](../assignments/bt4/results_bt4/ste_ma_endpoint_20261209/em_retrain.csv)

| Hình | Cách đọc |
| --- | --- |
| [5 trang log-likelihood EM](../assignments/bt4/docs/HINH_SLIDE_BT4.md#hình-trực-quan-cho-model-chốt-8433) | Một panel cho mỗi từ. Xem mức tăng và đoạn cuối của log-likelihood theo vòng. |
| [Trọng số Gaussian theo state](../assignments/bt4/results_bt4/ste_ma_endpoint_20261209/visualization/gmm_weights_xoa_chin.png) | Hai từ Xóa và Chín, mỗi từ 7 state. Mỗi panel ghi hai trọng số Gaussian theo vòng EM. Hai lượt fit được chạy lại và kiểm tra khớp log-likelihood và trọng số cuối với model đã lưu. |
| [Năm ví dụ Viterbi](../assignments/bt4/results_bt4/ste_ma_endpoint_20261209/visualization/viterbi_validation_fold1/) | Năm WAV chọn ngẫu nhiên bằng seed 42 từ fold 1 của bản chốt. Huấn luyện lại trên 16 người thuộc phần fit và đối chiếu toàn bộ 208 nhãn, điểm Forward với lần CV đã lưu. |

![Log-likelihood qua từng vòng EM của 12 từ đầu tiên](../assignments/bt4/results_bt4/ste_ma_endpoint_20261209/visualization/em_01.png)

*Hình 10. Một trang đại diện trong bộ đồ thị EM của 52 mô hình ở cấu hình chốt. Mỗi ô ứng với một từ.*

![Viterbi của mẫu T08.wav thuộc validation fold 1](../assignments/bt4/results_bt4/ste_ma_endpoint_20261209/visualization/viterbi_validation_fold1/viterbi_01_T08.png)

*Hình 11. Waveform, MFCC39 và đường state Viterbi của T08.wav trong fold 1. Các mẫu còn lại nằm trong thư mục hình.*

### 5.4. Kiểm thử chính thức

**Trạng thái hiện tại: chờ tập test do giảng viên cấp.**

Mở [notebook](../assignments/bt4/BAI4_NHAN_DANG_TU.ipynb), chạy ô thiết lập và đặt `TEST_DIR` trong ô test. Notebook nạp model đã retrain, kiểm tra mã người trùng và hash trùng với train, rồi dùng đúng cấu hình tiền xử lý đã khóa. File lỗi được ghi riêng và vẫn tính vào mẫu số. Xuất dự đoán từng WAV, accuracy, ma trận **52 × 52** và hình Viterbi cho **5 WAV lấy ngẫu nhiên với seed 42**.

| Mục điền sau khi chạy | Kết quả |
| --- | --- |
| Tập test, ngày chạy và model sử dụng | Chờ dữ liệu |
| Tổng WAV, số xử lý thành công và số lỗi | Chờ dữ liệu |
| Số đúng / tổng và accuracy chính thức | Chờ dữ liệu |
| Bảng dự đoán và ma trận nhầm lẫn | Chờ dữ liệu |
| Danh sách 5 WAV và hình Viterbi | Chờ dữ liệu |

## 6. Khả năng tái lập và nguồn kết quả

### 6.1. Cách chạy lại

Từ thư mục gốc của repo, sử dụng môi trường Python đã cài bộ thư viện BT4.

```powershell
cd assignments/bt4
python -m pip install -r requirements-bt4.txt
```

Đặt dữ liệu theo [hướng dẫn BT4](../assignments/bt4/README.md), mở notebook với thư mục làm việc `assignments/bt4` và chạy các ô theo thứ tự. Để chạy lại đối chứng đặc trưng, đặt `RUN_FEATURE_ABLATION = True`. Để fit lại bản đã chọn, đặt `RETRAIN_SELECTED = True`. Kết quả của lần chạy mới được ghi trong thư mục `OUT` do notebook in ở ô thiết lập.

Run MA đã lưu dùng Python **3.12.14**, NumPy **2.5.5**, SciPy **1.18.1**, scikit-learn **1.9.1** và hmmlearn **0.3.3**. Seed, nhóm người nói của từng fold và tham số từng biến thể nằm trong [run.json](../assignments/bt4/results_bt4/ste_ma_endpoint_20261209/run.json).

### 6.2. Kiểm thử triển khai

| Kiểm tra | Bằng chứng và kết quả |
| --- | --- |
| Ổn định bước M khi Gaussian gần rỗng | Kiểm tra mean và phương sai trong các cấu hình có ít frame hiệu dụng. Sau khi giữ tham số cũ cho thành phần gần rỗng, hoàn tất 5 fold cho cả 15 tổ hợp state và Gaussian. [Kết quả lưới](../assignments/bt4/results_bt4/em_occupancy_20261208/cv_results.csv) |
| Đánh giá lại fold 1 bằng bản chốt | 208 dự đoán và điểm Forward khớp kết quả CV đã lưu. Có 179 WAV đúng và 5 hình Viterbi để kiểm tra đầu ra. [Thông tin lần chạy](../assignments/bt4/results_bt4/ste_ma_endpoint_20261209/visualization/viterbi_validation_fold1/run.json) |
| Đọc lại model và chấm theo lô | Nạp đủ 52 mô hình từ bundle đã lưu. Trên 5 WAV train dùng kiểm tra kỹ thuật, chạy theo lô và từng WAV cho cùng nhãn, điểm Forward và điểm chênh lệch trên mỗi frame. Cả 5 đường Viterbi có đúng số frame và chỉ tự lặp hoặc tiến một state. [Bundle](../assignments/bt4/results_bt4/ste_ma_endpoint_20261209/model_bt4.npz) · [Danh sách WAV](../assignments/bt4/results_bt4/ste_ma_endpoint_20261209/visualization/viterbi_validation_fold1/samples.csv) |
| Kiểm tra bảng và hình theo từ | Ghép hai bộ dự đoán theo đường dẫn WAV, xác nhận cùng 1.040 mẫu, cùng fold, đúng 20 WAV mỗi từ và 0 lỗi xử lý ở cả hai cấu hình. Cộng bảng theo từ kiểm lại được 871 và 877 WAV đúng. [Bảng 52 từ](../assignments/bt4/results_bt4/ste_ma_endpoint_20261209/visualization/report/05_ket_qua_theo_tu.csv) |

### 6.3. Đối chiếu đầu ra theo đề

| Đầu ra BT4 | Tình trạng |
| --- | --- |
| MFCC39 cố định, khảo sát state và 1–3 Gaussian | Đã chạy 15 cấu hình và báo cáo accuracy validation ở Mục 4.1. |
| Cấu hình tối ưu và retrain trên toàn tập train | Đã lưu bộ 52 mô hình ở Mục 5.3. |
| Accuracy, ma trận nhầm lẫn và dự đoán từng file | Có kết quả validation ở Mục 5.1–5.2. Kết quả test chính thức chờ tập test của giảng viên. |
| Viterbi cho 5 mẫu ngẫu nhiên trong tập kiểm thử | Đã kiểm tra quy trình và có 5 ví dụ trên validation. Mục 5.4 dành cho 5 mẫu của tập test chính thức. |
| Minh họa hội tụ EM và trọng số Gaussian theo state | Đã có hình và hướng dẫn đọc ở Mục 5.3. |

### 6.4. Tệp kết quả và mã nguồn

| Đầu ra | Nguồn |
| --- | --- |
| Cấu hình, seed, các nhóm người nói và phiên bản thư viện | [Run đối chứng MA](../assignments/bt4/results_bt4/ste_ma_endpoint_20261209/run.json) · [Cấu hình model chốt](../assignments/bt4/results_bt4/ste_ma_endpoint_20261209/selected_config.json) |
| Kiểm kê dữ liệu và biên sau xử lý | [Manifest train](../assignments/bt4/results_bt4/ste_ma_endpoint_20261209/manifest_train.csv) · [Biên trước và sau MA](../assignments/bt4/results_bt4/ste_ma_endpoint_20261209/boundaries.csv) |
| Bảng kết quả, dự đoán và lịch sử huấn luyện | [Bảng accuracy](../assignments/bt4/results_bt4/ste_ma_endpoint_20261209/comparison.csv) · [Dự đoán validation](../assignments/bt4/results_bt4/ste_ma_endpoint_20261209/predictions.csv) · [EM retrain](../assignments/bt4/results_bt4/ste_ma_endpoint_20261209/em_retrain.csv) |
| Mã nguồn, notebook và hình | [Mô-đun BT4](../assignments/bt4/bt4.py) · [Notebook](../assignments/bt4/BAI4_NHAN_DANG_TU.ipynb) · [Danh mục hình](../assignments/bt4/docs/HINH_SLIDE_BT4.md) |

## 7. Kết luận

Chuỗi **STE + MA → MFCC39 → GMM-HMM** đạt **84,33%** trên 5 fold validation chia theo người nói. Cắt khoảng lặng tạo mức tăng lớn nhất trong đối chứng đầu. Ở cấu hình đã chuẩn hóa cepstral, thêm MA để nới biên có kiểm soát tăng từ **83,75% lên 84,33%**. Kết quả theo fold và các ca nhầm còn lại cho thấy mô hình vẫn nhạy với khác biệt giữa người nói.

## Phụ lục. Nhật ký cập nhật báo cáo

| Ngày | Thay đổi hoặc phát hiện | Kết quả và bằng chứng |
| --- | --- | --- |
| 07–08/12/2026 | Kiểm kê dữ liệu, xây dựng pipeline và lưới cấu hình, xử lý lỗi EM. | 1.040 WAV, 15 cấu hình, mốc baseline 7 × 2 đạt 80,48%. |
| 09/12/2026 | Đối chứng ngưỡng STE, định tâm đặc trưng, độ dài, ngân sách EM và nới biên bằng MA. | Chốt STE + MA 40 ms, đạt 877/1.040. Retrain và xác minh bundle. |
| 11/12/2026 | Tổng hợp theo khung báo cáo BT1–BT2 và chạy lại Viterbi của bản chốt trên fold 1. | Khớp 208 dự đoán và điểm Forward đã lưu, 179 WAV đúng. Có 5 hình Viterbi validation cùng hình EM và GMM. Mục 5.4 chờ test chính thức. |
| 11/12/2026 | Nhúng hình ngay tại các bước xử lý và thực nghiệm. | Có sơ đồ pipeline, hình STE/MA của I24, hình MFCC39 của A08 và biểu đồ các mốc accuracy từ dữ liệu đã lưu. |
| 11/12/2026 | Đối chiếu phần phân tích kết quả và kiểm thử với báo cáo BT1–BT2. | Thêm bảng và biểu đồ đủ 52 từ, ca sửa được và ca phát sinh lỗi, kiểm tra chấm điểm theo lô và bảng đối chiếu đầu ra theo đề. |

Mỗi lần cập nhật, ghi **vấn đề quan sát, thay đổi và lý do, cấu hình đối chứng, kết quả trước/sau, quyết định giữ hay bỏ và đường dẫn bằng chứng**. Các kết quả từng lượt chạy lưu trong `results_bt4/`. [Nhật ký kỹ thuật chi tiết](../assignments/bt4/docs/NGU_CANH_VA_NHAT_KY_BT4.md)
