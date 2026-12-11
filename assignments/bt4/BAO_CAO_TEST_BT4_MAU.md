# Báo cáo kết quả kiểm thử Bài 4

**Kết quả chính thức: 181/260 WAV đúng (69,62%), 79 WAV nhầm nhãn, 0 lỗi xử lý.**

## 1. Dữ liệu và cấu hình

Tập kiểm thử gồm **5 mã người nói U, V, X, Y, Z**, mỗi người đọc 52 từ. Lần chạy ngày **11/12/2026** kiểm tra mã người nói và mã băm WAV, không phát hiện trùng với tập huấn luyện A–T. Nhãn thật được lấy từ mã từ trong tên WAV và bảng nhãn lưu cùng mô hình.

Nhóm dùng cấu hình đã chốt trên tập huấn luyện: cắt biên bằng **STE + MA 40 ms**, trích **MFCC39** với khung 25 ms và bước dịch 10 ms, rồi chấm điểm bằng **52 GMM-HMM**, mỗi mô hình có **7 trạng thái và 2 Gaussian đường chéo mỗi trạng thái**. Với mỗi WAV, nhãn dự đoán là từ đạt điểm Forward cao nhất. Các tham số được giữ cố định trong lần kiểm thử. [Cấu hình lần chạy](results_bt4/test_runs/test_20261211_182535_677966/run.json)

## 2. Kết quả nhận dạng

| Mã người nói | WAV đúng / tổng | WAV nhầm | Accuracy |
| --- | ---: | ---: | ---: |
| U | 39/52 | 13 | 75,00% |
| V | 48/52 | 4 | 92,31% |
| X | 33/52 | 19 | 63,46% |
| Y | 35/52 | 17 | 67,31% |
| Z | 26/52 | 26 | 50,00% |
| **Gộp** | **181/260** | **79** | **69,62%** |

Cả 260 WAV đều có dự đoán. Accuracy được tính trên toàn bộ tập kiểm thử. [Dự đoán từng WAV](results_bt4/test_runs/test_20261211_182535_677966/predictions.csv) · [Chỉ số tổng hợp](results_bt4/test_runs/test_20261211_182535_677966/metrics.json)

## 3. Ma trận nhầm lẫn và giải thích kết quả

![Ma trận nhầm lẫn 52 từ trên tập kiểm thử](results_bt4/test_runs/test_20261211_182535_677966/confusion_test.png)

*Hàng là nhãn thật, cột là nhãn dự đoán. Các ô đường chéo chứa 181 dự đoán đúng. [Ma trận số đếm](results_bt4/test_runs/test_20261211_182535_677966/confusion_matrix.csv)*

**Vì sao accuracy chung thấp hơn validation.** Kết quả test **69,62%** thấp hơn mốc **84,33%** trên 5 fold validation **14,71 điểm phần trăm**. Chênh lệch thể hiện rõ theo người nói: V đúng 48 WAV, còn Z đúng 26 WAV trên cùng danh sách 52 từ. Riêng Z chiếm **26/79 lỗi, khoảng 33%**. Sau cắt biên, chuỗi MFCC của Z có trung vị **36 khung**, so với **43–46 khung** ở bốn người còn lại. Đây là khác biệt quan sát được trong dữ liệu đưa vào HMM. Cần kiểm tra thêm đoạn âm gốc để biết chuỗi ngắn do cách phát âm, do cắt biên hay do yếu tố khác.

**Vì sao một số mẫu được nhận đúng rõ ràng.** Có **9/52 từ đạt 5/5**, trong đó có *Cuối*, *Lui* và *Thổ địa*. Với `V06.wav` (*Cuối*), điểm Forward là **−2.119,58**, cao hơn ứng viên thứ hai (*Thổ địa*, **−2.353,13**) khoảng **5,70 điểm mỗi khung** trên 41 khung. Trên toàn bộ test, trung vị khoảng cách giữa hai ứng viên đứng đầu là **2,10 điểm/khung** ở nhóm đúng và **0,37 điểm/khung** ở nhóm sai. Nhóm sai thường có hai ứng viên cạnh tranh sát hơn theo điểm của mô hình.

**Vì sao còn nhầm.** Cặp **O → To** xuất hiện nhiều nhất, **3/5 WAV** của từ *O* (`V50.wav`, `X50.wav`, `Z50.wav`). Với `X50.wav`, *To* đạt **−2.164,33**, còn *O* đứng thứ hai với **−2.165,27**. Chênh lệch chỉ **0,018 điểm/khung** trên 52 khung, đủ để đổi nhãn đầu bảng. Cặp này cũng xuất hiện ở validation (**2/20 WAV** của từ *O*). Hai ví dụ khác là **Lặp → Lại** và **Chạy → Sai**, mỗi cặp xuất hiện hai lần. Từ *Tám* khó nhất trên test (**1/5 đúng**), trong đó hai WAV bị đoán thành *Vào*. Trường hợp `X37.wav` cho thấy một kiểu lỗi khác: mô hình *Ngày* đạt **−2.145,62**, còn nhãn thật *Bài* chỉ đạt **−2.228,55** trên cùng WAV. Hệ thống ưu tiên *Ngày* rõ hơn ở mẫu này. Các điểm trên giải thích quyết định của mô hình trên từng WAV. Việc xác định âm nào gây nhầm cần nghe đối chiếu bản ghi và kiểm tra vùng cắt.

## 4. Đường trạng thái Viterbi trên 5 mẫu ngẫu nhiên

Năm mẫu được chọn bằng **seed 42**. Mỗi hình đọc từ trên xuống gồm dạng sóng và vùng giữ lại, MFCC39, rồi đường trạng thái Viterbi. Viterbi chạy bên trong mô hình đã thắng theo điểm Forward, kể cả khi nhãn thắng bị sai. [Chuỗi state theo từng khung](results_bt4/test_runs/test_20261211_182535_677966/viterbi_paths.csv)

| WAV | Nhãn thật | Nhãn dự đoán | Kết quả |
| --- | --- | --- | --- |
| `V06.wav` | Cuối | Cuối | Đúng |
| `U13.wav` | Lui | Lui | Đúng |
| `X37.wav` | Bài | Ngày | Sai |
| `X22.wav` | Chậm | Chậm | Đúng |
| `X11.wav` | Đọc | Đọc | Đúng |

![Viterbi của V06.wav trên mô hình Cuối](results_bt4/test_runs/test_20261211_182535_677966/viterbi_01_V06.png)

![Viterbi của U13.wav trên mô hình Lui](results_bt4/test_runs/test_20261211_182535_677966/viterbi_02_U13.png)

![Viterbi của X37.wav trên mô hình Ngày](results_bt4/test_runs/test_20261211_182535_677966/viterbi_03_X37.png)

![Viterbi của X22.wav trên mô hình Chậm](results_bt4/test_runs/test_20261211_182535_677966/viterbi_04_X22.png)

![Viterbi của X11.wav trên mô hình Đọc](results_bt4/test_runs/test_20261211_182535_677966/viterbi_05_X11.png)

## 5. Kết luận

Mô hình xử lý đủ **260 WAV** và đạt **69,62%** trên tập kiểm thử. Kết quả thay đổi rõ giữa người nói và giữa các từ. Cặp **O → To** là lỗi lặp lại cần phân tích thêm. Trường hợp `X50.wav` cho thấy hệ thống có thể đổi nhãn khi hai mô hình đạt điểm Forward gần nhau, còn `X37.wav` cho thấy vẫn có mẫu mà mô hình xếp nhãn thật thấp hơn rõ rệt.
