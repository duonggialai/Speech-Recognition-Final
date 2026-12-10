# BÁO CÁO PHÂN TÍCH PHỔ VÀ NHẬN DẠNG TIẾNG NÓI

## Bài 1: FFT và Bài 2: MFCC kết hợp K-means

> **Trạng thái tài liệu:** Bản báo cáo kỹ thuật hoàn chỉnh cho BT1–BT2, sẵn sàng ghép vào báo cáo chung sau khi BT3–BT4 hoàn thành.  
> **Nhóm:** _Bổ sung tên nhóm_  
> **Thành viên thực hiện BT1–BT2:** _Bổ sung họ tên và MSSV_  
> **Ngày tổng hợp:** 04/12/2026

---

## 1. Mục tiêu và phạm vi

Báo cáo trình bày quá trình xây dựng hai hệ thống nhận dạng năm nguyên âm tiếng Việt `/a/, /e/, /i/, /o/, /u/` không phụ thuộc người nói:

- **BT1:** đặc trưng phổ FFT, prototype trung bình và khoảng cách Euclidean.
- **BT2:** đặc trưng MFCC 13 chiều, prototype trung bình và phần nâng cao K-means với `K=2,3,4,5`.

Nội dung tập trung vào cách triển khai, tham số, thí nghiệm và kết quả định lượng. Các số liệu và hình ảnh đều lấy từ run thật trong `results/bt1/` và `results/bt2/`; không sử dụng số liệu ước lượng.

Kết quả chính:

| Bài | Cấu hình | Đúng/Tổng | Accuracy | Failed |
|---|---|---:|---:|---:|
| BT1 baseline | FFT tuyến tính, không chuẩn hóa | 56/70 | 80,00% | 0 |
| BT1 cải tiến | `log1p magnitude + L2`, FFT512 | 63/70 | 90,00% | 0 |
| BT2 baseline | MFCC13, một prototype/nguyên âm | 56/70 | 80,00% | 0 |
| BT2 nâng cao | MFCC13, K-means `K=2` | **65/70** | **92,86%** | 0 |

---

## 2. Dữ liệu và quy trình chung

### 2.1. Dataset

Theo cập nhật chính thức của giảng viên ngày 03/12/2026, BT1–BT3 sử dụng split vật lý:

| Tập | Người nói | File WAV | File/nguyên âm |
|---|---:|---:|---:|
| Train | 28 | 140 | 28 |
| Test | 14 | 70 | 14 |
| Tổng | 42 | 210 | 42 |

Tất cả file đều là WAV mono PCM 16-bit, tần số lấy mẫu 16 kHz. Audit dữ liệu xác nhận:

- 210/210 file đọc được;
- mỗi speaker có đủ năm nguyên âm;
- không có speaker hoặc hash file trùng giữa train và test;
- không có file rỗng, im lặng hoàn toàn hoặc sai sample rate;
- pipeline luôn đọc split từ `configs/vowel_split.csv`, không tự chia lại và không di chuyển WAV.

### 2.2. Tiền xử lý dùng chung

Pipeline tiền xử lý của hai bài:

```text
WAV 16 kHz
  -> chuẩn hóa kiểu dữ liệu âm thanh
  -> phân khung 25 ms, dịch khung 10 ms, cửa sổ Hamming
  -> phát hiện vùng tiếng nói bằng năng lượng ngắn hạn
  -> chia vùng nguyên âm thành ba phần bằng nhau
  -> giữ phần 1/3 giữa có phổ ổn định
  -> trích đặc trưng FFT hoặc MFCC
```

Các tham số endpoint được khóa trước khi chạy bài tập:

| Tham số | Giá trị |
|---|---:|
| Phần biên dùng ước lượng nhiễu | 15% |
| Hệ số ngưỡng nhiễu | 5,0 |
| Ngưỡng tương đối so với peak | 0,05 |
| Độ dài tiếng nói tối thiểu | 80 ms |
| Khoảng trống tối đa được nối | 30 ms |
| Padding hai biên | 20 ms |

Ngưỡng năng lượng được tính theo `max(5 × median năng lượng vùng biên, 0,05 × năng lượng peak)`. Nếu không phát hiện được tiếng nói, pipeline báo lỗi thay vì âm thầm dùng toàn file.

### 2.3. Chính sách thực nghiệm

- File train lỗi làm dừng cấu hình, tránh huấn luyện trên tập dữ liệu bị thiếu.
- File test lỗi vẫn được ghi vào prediction và tính là sai.
- Các cải tiến BT1 được lựa chọn bằng 5-fold GroupKFold trên 28 speaker train; một speaker không xuất hiện ở cả train-fold và validation-fold.
- Test chính thức chỉ chạy sau khi khóa candidate bằng validation.
- Mỗi run lưu config, seed, environment, manifest, prediction, metric, log và hình.
- Seed chung là 42.

---

## 3. Bài 1 – Nhận dạng nguyên âm bằng FFT

### 3.1. Yêu cầu và kiến trúc baseline

Mỗi frame trong vùng ổn định được biến đổi Fourier và lấy magnitude toàn phần:

\[
F_m[k] = |FFT(x_m)[k]|,\quad k=0,\ldots,N_{FFT}-1
\]

Với một file có `M` frame, vector file là trung bình theo thời gian:

\[
v_s = \frac{1}{M}\sum_{m=1}^{M}F_m
\]

Với mỗi nguyên âm `c`, prototype được tính bằng trung bình đồng trọng số của 28 vector file train:

\[
p_c = \frac{1}{28}\sum_{s=1}^{28}v_{s,c}
\]

File test được so với năm prototype bằng khoảng cách Euclidean. Nhãn dự đoán là nhãn có khoảng cách nhỏ nhất:

\[
\hat{c}=\arg\min_c \|v_{test}-p_c\|_2
\]

Ba kích thước phổ theo đề được chạy độc lập: `N_FFT=512,1024,2048`. Pipeline lưu đủ năm khoảng cách cho mỗi file test.

### 3.2. Kết quả baseline

Run: `results/bt1/baseline_v1`.

| N_FFT | Đúng | Tổng | Accuracy | Failed |
|---:|---:|---:|---:|---:|
| 512 | 56 | 70 | 80,00% | 0 |
| 1024 | 56 | 70 | 80,00% | 0 |
| 2048 | 56 | 70 | 80,00% | 0 |

Ba giá trị `N_FFT` cho cùng prediction. Theo quy tắc ưu tiên cấu hình đơn giản hơn khi accuracy bằng nhau, FFT512 được chọn để trình bày confusion matrix.

![Độ chính xác BT1 baseline theo N_FFT](../assignments/bt1/docs/assets/accuracy_by_fft.png)

Kết quả theo lớp tại FFT512:

| Nhãn thật | Đúng/Tổng | Accuracy | Nhầm nổi bật |
|---|---:|---:|---|
| /a/ | 12/14 | 85,71% | 1 → /i/, 1 → /o/ |
| /e/ | 12/14 | 85,71% | 2 → /o/ |
| /i/ | 13/14 | 92,86% | 1 → /u/ |
| /o/ | 10/14 | 71,43% | 2 → /a/, 2 → /e/ |
| /u/ | 9/14 | 64,29% | 5 → /i/ |

![Ma trận nhầm lẫn BT1 baseline](../assignments/bt1/docs/assets/best_confusion_matrix.png)

Nhận xét:

- `/i/` được nhận dạng tốt nhất, 13/14.
- `/u/` thấp nhất, 9/14; lỗi lớn nhất là `/u/ → /i/` với năm file.
- Tăng `N_FFT` chỉ tăng mật độ lấy mẫu trên trục tần số, không tạo thêm thông tin mới cho cùng frame; vì vậy accuracy không thay đổi.
- Prototype full FFT có hai nửa đối xứng do tín hiệu đầu vào là tín hiệu thực. Đây là tính chất kỳ vọng, không phải lỗi.

![Năm prototype FFT512 baseline](../assignments/bt1/docs/assets/prototypes_fft512.png)

### 3.3. Cải tiến 1 – L2 normalization

#### Giả thuyết

Magnitude FFT thô phụ thuộc mạnh vào biên độ/loudness. Hai người phát âm cùng nguyên âm nhưng âm lượng khác nhau có thể tạo khoảng cách Euclidean lớn. Mỗi vector file được chuẩn hóa:

\[
v' = \frac{v}{\|v\|_2}
\]

Prototype cũng được chuẩn hóa lại sau khi lấy trung bình lớp.

#### Lựa chọn bằng train-only validation

| Cấu hình | Validation mean | Std | Min | Max |
|---|---:|---:|---:|---:|
| Linear + none | 69,07% | 5,82% | 63,33% | 76,67% |
| Linear + L2 | **86,53%** | 6,71% | 76,67% | 93,33% |

L2 tăng 17,47 điểm phần trăm trên validation nên được chọn trước khi chạy test.

#### Kết quả test

| N_FFT | Baseline | L2 | Chênh lệch |
|---:|---:|---:|---:|
| 512 | 56/70 | 61/70 | +5 file |
| 1024 | 56/70 | 61/70 | +5 file |
| 2048 | 56/70 | 61/70 | +5 file |

L2 đạt 87,14%, tăng 7,14 điểm phần trăm. `/u/` tăng từ 9 lên 12 file đúng và `/o/` tăng từ 10 lên 12, nhưng `/i/` giảm từ 13 xuống 11. Điều này cho thấy L2 giảm ảnh hưởng loudness nhưng vẫn còn nhầm lẫn về hình dạng phổ giữa `/i/` và `/u/`.

### 3.4. Cải tiến 2 – Log magnitude kết hợp L2

#### Giả thuyết

Phép biến đổi

\[
F' = \log(1+|FFT|)
\]

nén các đỉnh phổ có biên độ rất lớn, giúp khoảng cách chú ý hơn đến hình dạng phổ. Thí nghiệm được tiến hành theo hai bước:

1. thử `log1p` độc lập để tách tác dụng của phép nén phổ;
2. kết hợp `log1p + L2` nếu validation cho thấy lợi ích bổ sung.

#### Kết quả validation

| Cấu hình | Mean | Std | Min | Max | Quyết định |
|---|---:|---:|---:|---:|---|
| Linear + none | 69,07% | 5,82% | 63,33% | 76,67% | Baseline |
| Log1p + none | 81,87% | 12,96% | 64,00% | 96,67% | Không chạy test vì thua L2 |
| Linear + L2 | 86,53% | 6,71% | 76,67% | 93,33% | Candidate 1 |
| Log1p + L2 | **92,00%** | **4,69%** | 86,67% | 96,67% | Candidate tốt nhất |

#### Kết quả test của candidate tốt nhất

Run: `results/bt1/log_l2_v1`.

| N_FFT | Đúng/Tổng | Accuracy | Failed |
|---:|---:|---:|---:|
| 512 | 63/70 | 90,00% | 0 |
| 1024 | 63/70 | 90,00% | 0 |
| 2048 | 63/70 | 90,00% | 0 |

Kết quả theo lớp tại FFT512:

| Nhãn | Đúng/Tổng | Accuracy | Nhầm nhiều nhất |
|---|---:|---:|---|
| /a/ | 13/14 | 92,86% | /o/: 1 |
| /e/ | 12/14 | 85,71% | /o/: 2 |
| /i/ | 11/14 | 78,57% | /u/: 3 |
| /o/ | 13/14 | 92,86% | /a/: 1 |
| /u/ | 14/14 | 100,00% | Không |

Candidate tăng từ 56 lên 63 file đúng so với baseline. `/u/` được sửa hoàn toàn, nhưng `/i/ → /u/` còn ba trường hợp và trở thành lỗi chính.

![Accuracy BT1 log1p + L2](../assignments/bt1/docs/assets/log_l2_accuracy_by_fft.png)

![Ma trận nhầm lẫn BT1 log1p + L2](../assignments/bt1/docs/assets/log_l2_best_confusion_matrix.png)

![Prototype BT1 log1p + L2](../assignments/bt1/docs/assets/log_l2_prototypes_fft512.png)

### 3.5. Các thử nghiệm không được chọn

#### Pre-emphasis

Pre-emphasis `y[n]=x[n]-αx[n-1]` được thử với `α=0,95` và `0,97` trên nền `log1p + L2`.

| Alpha | Validation mean | Std | Kết luận |
|---:|---:|---:|---|
| 0 | **92,00%** | 4,69% | Giữ lại |
| 0,95 | 87,73% | 4,18% | Loại |
| 0,97 | 87,73% | 4,18% | Loại |

Pre-emphasis không sửa được `/i/`, chỉ tăng `/o/` một mẫu validation nhưng làm giảm `/a/`, `/e/` và `/u/`. Hai cấu hình thua validation nên không được chạy trên test chính thức.

#### Frequency smoothing

Moving average 3 và 5 bin được dùng để giảm độ nhạy với vị trí harmonic.

| Số bin | Validation mean | Std | Test FFT512 |
|---:|---:|---:|---:|
| 1 | 92,00% | 4,69% | 63/70 |
| 3 | 92,00% | 4,69% | Không chọn để test |
| 5 | 92,00% | **3,30%** | 62/70 |

Smoothing 5 bin có độ lệch chuẩn validation thấp hơn nhưng không tăng số mẫu đúng. Trên test FFT512, kết quả giảm một file; FFT1024/2048 giữ 63/70. Vì vậy cấu hình cuối cùng vẫn là `log1p + L2`, không smoothing.

### 3.6. Minh họa không gian đặc trưng FFT 2D

Hình sau lấy 140 vector file train của cấu hình `log1p + L2`, FFT512 và chiếu lên hai bin cố định: bin 16 (500 Hz), bin 48 (1500 Hz). Dấu X là prototype từng nguyên âm. Các vùng có chồng lấn trên hình không chứng minh mô hình nhầm tương ứng vì quyết định thực tế dùng đủ 512 chiều.

![Minh họa 2D BT1: vector train và prototype](../assignments/bt1/docs/assets/train_2d_log_l2_v1_fft512_bins16_48.png)

Tọa độ của 140 điểm và năm prototype được lưu trong CSV cùng tên với hình.

### 3.7. Kết luận BT1

- Baseline đúng đề đạt 80,00%.
- L2 xử lý khác biệt mức năng lượng, nâng accuracy lên 87,14%.
- Log1p kết hợp L2 đạt 90,00%, là cấu hình tốt nhất đã được chọn hợp lệ bằng train-only validation.
- Pre-emphasis và smoothing không tạo cải thiện tổng thể nên được giữ dưới dạng thí nghiệm tái lập, không đưa vào cấu hình cuối.
- FFT512 được chọn vì cho cùng accuracy với FFT1024/2048 nhưng có kích thước và chi phí thấp hơn.

---

## 4. Bài 2 – Nhận dạng nguyên âm bằng MFCC và K-means

### 4.1. Baseline MFCC

BT2 thay vector FFT chi tiết bằng MFCC phản ánh đường bao phổ. Mỗi frame được trích 13 hệ số gồm C0 với các tham số:

| Tham số | Giá trị |
|---|---:|
| N_MFCC | 13 |
| N_FFT nội bộ | 512 |
| Số Mel filter | 40 |
| Fmin–Fmax | 0–8000 Hz |
| Frame/hop | 25/10 ms |
| Window | Hamming |
| Center | False |

Baseline sử dụng hai tầng trung bình giống BT1:

1. trung bình `M` vector MFCC frame thành một vector 13 chiều cho một file;
2. trung bình 28 vector file cùng nguyên âm thành một prototype;
3. tính năm khoảng cách Euclidean và chọn khoảng cách nhỏ nhất.

Run: `results/bt2/baseline_v1`.

| Nhãn | Đúng/Tổng | Accuracy | Nhầm nhiều nhất |
|---|---:|---:|---|
| /a/ | 13/14 | 92,86% | /o/: 1 |
| /e/ | 12/14 | 85,71% | /i/: 1, /o/: 1 |
| /i/ | 11/14 | 78,57% | /u/: 2 |
| /o/ | 8/14 | 57,14% | /a/: 5 |
| /u/ | 12/14 | 85,71% | /o/: 2 |
| **Tổng** | **56/70** | **80,00%** | Failed=0 |

![Năm prototype MFCC baseline](../assignments/bt2/docs/assets/baseline_k1_prototypes.png)

![Ma trận nhầm lẫn BT2 baseline](../assignments/bt2/docs/assets/baseline_k1_confusion_matrix.png)

Baseline chỉ dùng một prototype cho toàn bộ 28 người nói ở mỗi nguyên âm. Lớp `/o/` có biến thiên giữa người nói lớn và bị ép về một tâm duy nhất, dẫn đến 5/14 mẫu `/o/` bị nhận thành `/a/`.

### 4.2. Phần nâng cao K-means

#### Cách huấn luyện

Với từng nguyên âm, toàn bộ vector MFCC frame thuộc vùng ổn định của 28 speaker train được ghép lại. Số frame thực tế:

| Nguyên âm | Số frame train ổn định |
|---|---:|
| /a/ | 234 |
| /e/ | 236 |
| /i/ | 219 |
| /o/ | 240 |
| /u/ | 212 |
| **Tổng** | **1.141** |

K-means được fit riêng cho từng nhãn với `K=2,3,4,5`, `n_init=20`, thuật toán Lloyd và seed gốc 42. Mỗi cấu hình tạo `5×K` centroid.

Lưu ý: K-means được fit trên **tất cả frame train ổn định**, không fit trên 28 vector trung bình file. Cách này bám đúng phần nâng cao của đề và giữ được nhiều trạng thái giọng nói hơn.

#### Cách nhận dạng

Mỗi file test vẫn được biểu diễn bằng vector MFCC trung bình 13 chiều. Với cấu hình K, vector này được so với toàn bộ `5×K` centroid:

\[
\hat{c}=label\left(\arg\min_{c,j}\|v_{test}-\mu_{c,j}\|_2\right)
\]

Pipeline lưu đầy đủ 10, 15, 20 hoặc 25 khoảng cách cho mỗi file tương ứng với K=2,3,4,5.

### 4.3. Kết quả theo K

Run: `results/bt2/advanced_kmeans_v1`.

| N_MFCC | K | Tổng centroid | Đúng/Tổng | Accuracy | Failed |
|---:|---:|---:|---:|---:|---:|
| 13 | 2 | 10 | 65/70 | **92,86%** | 0 |
| 13 | 3 | 15 | 61/70 | 87,14% | 0 |
| 13 | 4 | 20 | 63/70 | 90,00% | 0 |
| 13 | 5 | 25 | 61/70 | 87,14% | 0 |

![Accuracy BT2 theo K](../assignments/bt2/docs/assets/advanced_accuracy_by_k.png)

K=2 đạt accuracy cao nhất. Bốn giá trị K là danh sách cố định của đề; K tốt nhất chỉ được dùng để chọn confusion matrix phải báo cáo, không dùng để thay đổi endpoint, MFCC, seed hoặc retrain.

K tăng không đảm bảo accuracy tăng. Với tập train nhỏ, K lớn làm mỗi cụm chứa ít frame hơn và centroid dễ mô tả biến thiên cục bộ/harmonic thay vì đường bao phổ khái quát. K=2 tạo cân bằng tốt nhất giữa khả năng biểu diễn nhiều nhóm giọng và khả năng tổng quát hóa.

### 4.4. Phân tích cấu hình tốt nhất K=2

| Nhãn thật | Đúng/Tổng | Accuracy | Các lỗi |
|---|---:|---:|---|
| /a/ | 12/14 | 85,71% | 1 → /e/, 1 → /o/ |
| /e/ | 13/14 | 92,86% | 1 → /o/ |
| /i/ | 13/14 | 92,86% | 1 → /u/ |
| /o/ | 13/14 | 92,86% | 1 → /a/ |
| /u/ | 14/14 | 100,00% | Không |

![Ma trận nhầm lẫn K=2](../assignments/bt2/docs/assets/advanced_best_confusion_matrix.png)

Trong hình, ô `/u/ → /u/` được viền xanh vì đúng nhiều nhất; toàn bộ hàng `/a/` được viền đỏ vì `/a/` có tổng số lỗi lớn nhất.

Năm file bị nhận dạng sai:

| File | Nhãn thật | Dự đoán |
|---|---|---|
| `34MQP/o.wav` | /o/ | /a/ |
| `35MMQ/a.wav` | /a/ | /e/ |
| `35MMQ/i.wav` | /i/ | /u/ |
| `39MTS/a.wav` | /a/ | /o/ |
| `42FQT/e.wav` | /e/ | /o/ |

![Mười centroid MFCC của cấu hình K=2](../assignments/bt2/docs/assets/advanced_best_centroids_k2.png)

Ví dụ bảng dự đoán 14 file `/o/`; màu xanh là đúng, màu đỏ là sai:

![Bảng dự đoán nguyên âm o ở K=2](../assignments/bt2/docs/assets/advanced_predictions_k2/predictions_o.png)

### 4.5. Minh họa không gian đặc trưng MFCC 2D

Hình sau dùng hai hệ số C1 và C2 cố định, cùng 140 vector trung bình file train. Khung trái đánh dấu năm prototype baseline; khung phải đánh dấu mười centroid K=2. Centroid K-means được học trên các vector **frame**, nên chúng không nhất thiết nằm tại tâm các chấm **file** trên hình. Phân loại thực tế dùng đủ 13 hệ số MFCC.

![Minh họa 2D BT2: prototype baseline và centroid K=2](../assignments/bt2/docs/assets/train_2d_advanced_kmeans_v1_mfcc1_2.png)

Tọa độ các điểm và tham chiếu được lưu trong CSV cùng tên với hình.

### 4.6. So sánh baseline và K-means

| Chỉ số | Baseline MFCC | K-means K=2 | Thay đổi |
|---|---:|---:|---:|
| Tổng số prototype/centroid | 5 | 10 | +5 |
| Đúng | 56 | 65 | +9 file |
| Accuracy | 80,00% | 92,86% | +12,86 điểm % |
| /o/ đúng | 8/14 | 13/14 | +5 file |
| /u/ đúng | 12/14 | 14/14 | +2 file |

Cải thiện lớn nhất nằm ở `/o/`. Điều này phù hợp với giả thuyết rằng một prototype trung bình chưa biểu diễn tốt nhiều nhóm giọng; hai centroid cho mỗi nguyên âm giúp mô hình giữ hai vùng đặc trưng thay vì ép toàn bộ dữ liệu về một tâm.

### 4.7. Vấn đề gặp phải trong quá trình triển khai

1. **Phân loại sai phạm vi baseline/nâng cao:** mô tả Output của đề nhắc đến K=2–5, nhưng phần cuối xác định K-means là nâng cao. Pipeline được tách lại thành mode `baseline` và `advanced`, giữ baseline độc lập trước khi triển khai K-means.
2. **Pytest import nhầm module BT1:** hai thư mục đều có `test_pipeline.py`. Thêm `assignments/bt2/tests/__init__.py` để tạo namespace riêng; toàn bộ suite sau merge đạt 41 test.
3. **Quản lý đầu ra:** các run sinh tự động nằm trong `results/bt2/` và không commit; hình chọn lọc được sao chép vào `assignments/bt2/docs/assets/` để đưa lên Git và dùng trong báo cáo.
4. **Bằng chứng quyết định:** ngoài `predictions.csv`, mỗi K có `all_centroid_distances.csv` để chứng minh thực sự tính đủ `5×K` khoảng cách.

### 4.8. Kết luận BT2

- Baseline MFCC đáp ứng đúng ba thuật toán cơ bản và đạt 80,00%.
- K-means K=2–5 được triển khai đúng trên toàn bộ frame train ổn định theo từng nguyên âm.
- K=2 đạt 92,86%, tăng 12,86 điểm phần trăm và chín file đúng so với baseline.
- Mọi cấu hình xử lý đủ 140 file train và 70 file test, không có file lỗi.
- Toàn bộ prediction, khoảng cách, centroid, metric, confusion matrix và hình bảng Đúng/Sai đã được xuất.

---

## 5. So sánh BT1 và BT2

| Tiêu chí | BT1 tốt nhất | BT2 tốt nhất |
|---|---|---|
| Đặc trưng | Full FFT512 + log1p + L2 | MFCC13 |
| Mô hình lớp | 1 prototype/nguyên âm | 2 centroid/nguyên âm |
| Số vector tham chiếu | 5 | 10 |
| Accuracy | 90,00% | **92,86%** |
| Số file đúng | 63/70 | **65/70** |
| Chiều vector | 512 | 13 |
| Lớp tốt nhất | /u/: 14/14 | /u/: 14/14 |
| Lỗi đáng chú ý | /i/ → /u/: 3 | /a/ có 2 lỗi |

Nhận xét:

- FFT giữ chi tiết phổ nhưng nhạy với mức năng lượng và vị trí harmonic. Log1p và L2 giúp giảm hai ảnh hưởng này.
- MFCC nén phổ thành đường bao 13 chiều, nhỏ hơn đáng kể so với FFT512 và phù hợp hơn cho nhận dạng nội dung âm vị.
- K-means giúp biểu diễn biến thiên người nói tốt hơn một prototype trung bình duy nhất.
- BT2 K=2 vừa đạt accuracy cao hơn, vừa sử dụng vector ngắn hơn; đổi lại cần huấn luyện clustering và lưu nhiều centroid hơn.

---

## 6. Khả năng tái lập và kiểm thử

### 6.1. Lệnh chạy BT1

Baseline:

```powershell
.\.venv\Scripts\python.exe assignments\bt1\run.py --run-id baseline_moi
```

Candidate tốt nhất:

```powershell
.\.venv\Scripts\python.exe assignments\bt1\run.py `
  --magnitude-transform log1p `
  --normalization l2 `
  --run-id log_l2_moi
```

### 6.2. Lệnh chạy BT2

Baseline:

```powershell
.\.venv\Scripts\python.exe assignments\bt2\run.py --mode baseline --run-id baseline_moi
```

Đầy đủ phần nâng cao:

```powershell
.\.venv\Scripts\python.exe assignments\bt2\run.py --mode advanced --run-id advanced_kmeans_moi
```

### 6.3. Kiểm thử

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Sau khi merge BT2 vào `main`, toàn bộ dự án đạt **41 passed**. Các run chính đều có `failed=0`.

### 6.4. Run và tài liệu nguồn

| Nội dung | Run/tài liệu |
|---|---|
| BT1 baseline | `results/bt1/baseline_v1/` |
| BT1 L2 | `results/bt1/l2_v1/` |
| BT1 log1p + L2 | `results/bt1/log_l2_v1/` |
| BT1 validation | `results/bt1/validation_*/` |
| BT2 baseline | `results/bt2/baseline_v1/` |
| BT2 nâng cao | `results/bt2/advanced_kmeans_v1/` |
| Nhật ký BT1 | `assignments/bt1/docs/WORKLOG.md` |
| Nhật ký BT2 | `assignments/bt2/docs/WORKLOG.md` |

---

## 7. Kết luận chung

Hai bài đã được hoàn thành từ baseline đúng đề đến các phần cải tiến có đối chứng:

- BT1 tăng từ 80,00% lên 90,00% nhờ log magnitude và L2 normalization được chọn bằng train-only validation.
- BT2 tăng từ 80,00% lên 92,86% nhờ K-means K=2 biểu diễn nhiều nhóm giọng cho mỗi nguyên âm.
- Không có file train/test bị bỏ qua; mọi lỗi đều được tính theo chính sách thống nhất.
- Quy trình lưu đầy đủ config, manifest, environment, prediction, khoảng cách, metric và hình, cho phép chạy lại và kiểm chứng.

Kết quả hiện tại đủ để chốt BT1 và BT2. Khi hoàn thành BT3–BT4, phần này có thể được rút gọn và ghép vào báo cáo cuối không quá 20 trang theo yêu cầu môn học.

---

## Phụ lục – Thông tin cần bổ sung trước khi nộp

- Tên trường, khoa, học phần và giảng viên.
- Tên nhóm, danh sách thành viên, MSSV và phân công.
- Link GitHub chính thức.
- Ngày nộp và định dạng bìa theo mẫu của giảng viên nếu có.
- Đánh số bảng/hình tự động khi chuyển sang Word/PDF.
- Rút gọn số hình nếu báo cáo chung BT1–BT4 vượt giới hạn 20 trang.
