# Requirements Matrix - bốn bài nhận dạng tiếng nói

Ngày audit: 02/12/2026; cập nhật split: 03/12/2026. Nguồn ưu tiên là đề Word và cập nhật chính thức sau đó của giảng viên. Khi hai nguồn khác nhau, cập nhật mới hơn được áp dụng. Các lựa chọn không xuất hiện trong nguồn chính thức được đánh dấu là đề xuất hoặc chưa chốt.

## Yêu cầu chung

| ID | Yêu cầu bắt buộc | Nguồn | Bằng chứng nghiệm thu dự kiến | Trạng thái Stage 0 |
|---|---|---|---|---|
| GEN-01 | Nộp báo cáo PDF không quá 20 trang, mã nguồn GitHub và slide PDF | Đề, trang 1 | Ba sản phẩm mở được; báo cáo <=20 trang | Đã xác minh yêu cầu |
| GEN-02 | Chỉ báo cáo cách làm từng bước và kết quả bằng hình ảnh/số liệu, không trình bày lý thuyết dài | Đề, trang 1 | Mỗi BT có pipeline, tham số, bảng/hình và nhận xét định lượng | Đã xác minh yêu cầu |
| GEN-03 | Link nộp mở 20:00 và khóa 20:05 ngày 11/12/2026 | Đề, trang 1 | Chuẩn bị sẵn sản phẩm trước giờ nộp | Đã xác minh yêu cầu |
| GEN-04 | Thời lượng trình bày lần lượt 5/10/15/20 phút cho 1/2/3/4 BT | Đề, trang 1 | Slide phù hợp số BT hoàn thành | Đã xác minh yêu cầu |
| GEN-05 | GV theo dõi quá trình trên GitHub; vẫn phải sẵn sàng demo khi được yêu cầu | Đề, trang 1 | Lịch sử làm việc thật, README chạy lại được | Thiếu yêu cầu chi tiết trên Teams |
| GEN-06 | Không dùng test để thiết lập/hiệu chỉnh mô hình | Nguyên tắc thực nghiệm từ kế hoạch, phù hợp phân tách train/test trong đề | Log search chỉ dùng train/validation; test chạy sau khi chốt config | Quy tắc dự án |

## BT1 - FFT, 20%

| ID | Yêu cầu bắt buộc | Nguồn | Bằng chứng nghiệm thu dự kiến | Trạng thái Stage 0 |
|---|---|---|---|---|
| BT1-01 | Nhận dạng `/a,e,i,o,u/` không phụ thuộc người nói | Đề, trang 2 | Prediction cho từng file có true/predicted/correct | Đã xác minh |
| BT1-02 | Train 28 người/140 file và test 14 người/70 file | Cập nhật chính thức của giảng viên ngày 03/12/2026, thay cho mô tả 21/21 ở đề trang 2 | Manifest và thống kê đúng split | Đã cập nhật `configs/vowel_split.csv` theo hai thư mục vật lý |
| BT1-03 | Phân đoạn nguyên âm và khoảng lặng theo Chapter 6 | Đề, trang 2 | Biên endpoint và hình waveform kiểm tra được | Phương pháp/ngưỡng cụ thể chưa chốt |
| BT1-04 | Chia đoạn nguyên âm thành ba phần bằng nhau, dùng phần giữa | Đề, trang 2 | Chỉ số sample/frame vùng ổn định trong manifest/debug plot | Đã xác minh |
| BT1-05 | Trích vector FFT từng frame với `N_FFT` 512, 1024, 2048; số chiều được mô tả bằng `N_FFT` | Đề, trang 2 | Test shape và config ba giá trị | Quy ước full FFT/rFFT cần chốt; baseline đề xuất full magnitude FFT |
| BT1-06 | Trung bình M frame cho một file, sau đó trung bình theo người nói cho mỗi nguyên âm | Đề, trang 2 | Năm prototype đúng shape; kiểm thử hai tầng trung bình | Đã xác minh |
| BT1-07 | Tự thực hiện quyết định bằng khoảng cách Euclidean nhỏ nhất tới năm prototype | Đề, trang 2 | Score từng lớp và prediction khớp argmin | Đã xác minh |
| BT1-08 | Xuất năm vector trên một đồ thị, accuracy cho ba `N_FFT`, confusion matrix của cấu hình test cao nhất và highlight đúng/sai nhiều nhất | Đề, trang 2 | PNG/CSV/JSON và 105 prediction nếu split được xác nhận | Đã xác minh yêu cầu |

## BT2 - MFCC và K-means, 30%

| ID | Yêu cầu bắt buộc | Nguồn | Bằng chứng nghiệm thu dự kiến | Trạng thái Stage 0 |
|---|---|---|---|---|
| BT2-01 | Dùng cùng bài toán/dataset nguyên âm và endpoint/vùng 1/3 giữa như BT1 | Đề, trang 3-4 và cập nhật split 03/12/2026 | Manifest dùng chung, feature config riêng | Dùng split chính thức 28/14 |
| BT2-02 | MFCC cố định 13 chiều, dùng Voicebox hoặc librosa | Đề, trang 3 | Test shape `(T,13)` và config đầy đủ | Quy ước C0/năng lượng chưa chốt |
| BT2-03 | Baseline: trung bình frame theo file, trung bình toàn bộ 28 người train theo nguyên âm, Euclidean nhỏ nhất | Đề, trang 3 và cập nhật split 03/12/2026 | Năm prototype, prediction và score | Đã cập nhật số người train |
| BT2-04 | K-means riêng cho từng nguyên âm trên tất cả vector frame ổn định; K=2,3,4,5 | Đề, trang 4 | Mỗi K có `5*K` centroid; seed/n_init được lưu | Đã xác minh |
| BT2-05 | Test vector trung bình được so với `5*K` centroid; nhóm tự cài phần quyết định khoảng cách nhỏ nhất | Đề, trang 4 | Score và prediction khớp argmin | Đã xác minh |
| BT2-06 | Xuất năm vector MFCC, accuracy theo K, confusion matrix của K tốt nhất và highlight | Đề, trang 3-4 | PNG/CSV/JSON và prediction từng file | Đã xác minh yêu cầu |

## BT3 - MFCC và GMM-HMM nguyên âm, 20%

| ID | Yêu cầu bắt buộc | Nguồn | Bằng chứng nghiệm thu dự kiến | Trạng thái Stage 0 |
|---|---|---|---|---|
| BT3-01 | Mở rộng BT2, thay K-means bằng HMM để học đặc trưng MFCC từng nguyên âm | Đề, trang 5 | Năm model cho mỗi config, score theo lớp | Đã xác minh |
| BT3-02 | `N_MFCC` thuộc 13/26/39; 26 và 39 dùng thêm đặc trưng động bậc 1 và 2 | Đề, trang 5 | Shape 13, 26, 39; static+delta(+delta-delta) | Đã xác minh cách hiểu tổng chiều |
| BT3-03 | `nStates` thuộc 3/4/5 và `nMixes` thuộc 1/2/3 | Đề, trang 5 | Search đủ 27 tổ hợp | Đã xác minh |
| BT3-04 | Chọn mô hình bằng validation hoặc k-fold cross-validation | Đề, trang 5 | Split theo speaker; mean/std qua fold | Đã xác minh; đề xuất 5-fold |
| BT3-05 | Xuất biến thiên log-likelihood EM qua các vòng lặp cho HMM mỗi nguyên âm | Đề, trang 5 | CSV và đồ thị history; cờ hội tụ | Đã xác minh |
| BT3-06 | Retrain cấu hình tối ưu trên toàn bộ tập train vì dữ liệu nhỏ | Đề, trang 5 | Năm checkpoint final và config best | Đã xác minh |
| BT3-07 | Test mô hình tối ưu, xuất accuracy và confusion matrix có highlight | Đề, trang 5 | Prediction, metrics, matrix CSV/PNG | Đã xác minh |
| BT3-08 | Được dùng lại mã Python cung cấp trên slide học phần | Đề, trang 5 | Ghi nguồn và thay đổi nếu code được tìm thấy | **BLOCKED:** chưa có slide/code mẫu |
| BT3-09 | Phạm vi frame cho HMM và topology HMM | Đề không nêu rõ | Quyết định có nguồn trong config/design | Chưa chốt |

## BT4 - 52 từ rời rạc và GMM-HMM, 30%

| ID | Yêu cầu bắt buộc | Nguồn | Bằng chứng nghiệm thu dự kiến | Trạng thái Stage 0 |
|---|---|---|---|---|
| BT4-01 | Train gồm 20 speaker A-T, mỗi speaker 52 từ và nhãn `TextLabels` | Đề, trang 6 | Audit 1.040 file kỳ vọng và mapping 52 lớp | **BLOCKED:** dataset/TextLabels chưa có local |
| BT4-02 | Test có cấu trúc tương tự, GV cấp đầu buổi thi | Đề, trang 6 | CLI test-only chạy trên thư mục mới | Chưa có test, đúng kỳ vọng |
| BT4-03 | MFCC cố định 39 chiều | Đề, trang 6 | Shape `(T,39)` và config | Đã xác minh yêu cầu |
| BT4-04 | `nStates` thay đổi trong một dải do nhóm chọn, thường liên quan số âm vị | Đề, trang 6 | Dải có lý do và bảng validation | Chưa chốt; 3/5/7 chỉ là đề xuất |
| BT4-05 | `nMixes` thử từ 1 đến 3 | Đề, trang 6 | Search có 1/2/3 mixture | Đã xác minh |
| BT4-06 | Yêu cầu huấn luyện/đánh giá tương tự BT3 | Đề, trang 6 | CV, EM history, retrain, checkpoint, prediction | Đã xác minh |
| BT4-07 | Xuất accuracy, bảng chọn siêu tham số và confusion matrix 52 lớp | Đề, trang 6 | CSV/PNG độ phân giải cao và top lỗi | Đã xác minh |
| BT4-08 | Phải chạy test được tại chỗ mà không phụ thuộc Internet hay retrain | Suy ra trực tiếp từ quy trình thi; ràng buộc dự án | Bundle model/config/mapping và CLI offline | Quyết định thiết kế |

## Điểm cần xác nhận trước hoặc trong Stage 1

1. Quy tắc endpoint/ngưỡng chính xác mà giảng viên mong đợi.
2. Full magnitude FFT `N_FFT` chiều hay biểu diễn phổ một phía.
3. MFCC 13 có dùng C0 hay thay bằng log-energy.
4. BT3 dùng toàn đoạn nguyên âm hay chỉ vùng 1/3 giữa.
5. Topology HMM và code mẫu của giảng viên.
6. Nội dung post Teams về GitHub, mẫu báo cáo và video hướng dẫn.
7. Dataset BT4, `TextLabels` và mapping 52 từ.
