# BT2 Decision Log

## BT2-D001 - Hoàn thành baseline K=1 trước K-means

- Quyết định: triển khai MFCC mean prototype và Euclidean trước K-means K=2..5.
- Lý do: tạo mốc đối chứng đúng đề và kiểm tra toàn bộ tiền xử lý/MFCC/output trước khi thêm clustering.
- Trạng thái: ACCEPTED.

## BT2-D002 - Quy ước MFCC baseline

- Quyết định: 13 hệ số gồm C0, không thay C0 bằng log-energy; N_FFT=512, 40 Mel filters, Hamming 25/10 ms, center=false.
- Lý do: dùng đúng convention đã khóa ở foundation/config và chưa có code giảng viên yêu cầu khác.
- Trạng thái: BASELINE_LOCKED.

## BT2-D003 - Hai tầng trung bình đồng trọng số

- Quyết định: trung bình frame thành vector file, sau đó trung bình 28 vector file cho mỗi nguyên âm.
- Lý do: đúng yêu cầu baseline và không để file có nhiều frame chi phối prototype.
- Trạng thái: ACCEPTED.

## BT2-D004 - Chính sách file lỗi

- Quyết định: bất kỳ file train lỗi sẽ dừng training; file test lỗi vẫn xuất prediction và tính là sai.
- Bằng chứng: run baseline có 140/140 train và 70/70 test thành công.
- Trạng thái: ACCEPTED.

## BT2-D005 - K-means được tách sang phần nâng cao

- Bối cảnh: đề đầy đủ đặt K-means K=2,3,4,5 trong mục “Phần nâng cao”.
- Quyết định: không để code hoặc kết quả K-means trong baseline hiện tại.
- Baseline được chốt ở năm prototype MFCC trung bình và năm khoảng cách Euclidean.
- K-means chỉ được triển khai sau khi baseline được review/commit và người dùng bắt đầu stage nâng cao.
- Phần nâng cao đã được triển khai trong run `advanced_kmeans_v1`; baseline vẫn giữ độc lập.
- Trạng thái: IMPLEMENTED_IN_ADVANCED_STAGE.

## BT2-D006 - K-means fit trên toàn bộ frame train ổn định

- Quyết định: với mỗi nguyên âm, nối tất cả vector frame MFCC 13 chiều của 28 file train rồi fit K-means riêng cho K=2,3,4,5.
- Không fit trên 28 vector trung bình file vì đề nâng cao yêu cầu dùng tất cả frame trong vùng ổn định.
- Không normalization, không dùng test để fit centroid hoặc chỉnh seed.
- Trạng thái: ACCEPTED.

## BT2-D007 - K tốt nhất chỉ dùng cho đầu ra báo cáo

- Bốn K là danh sách cố định từ đề, không phải search tự do.
- Đề yêu cầu ma trận nhầm lẫn của K có accuracy tổng hợp cao nhất, nên test được dùng để chọn hình cần báo cáo, không dùng để thay đổi pipeline hoặc retrain.
- Nếu hòa accuracy, chọn K nhỏ hơn; quy tắc được khai báo trước trong config.
- Trạng thái: ACCEPTED_FOR_REQUIRED_REPORTING.

## BT2-D008 - Lưu đầy đủ bằng chứng 5*K khoảng cách

- Mỗi thư mục `k_X/` có `all_centroid_distances.csv` với đúng 5*K cột khoảng cách cho mỗi file test.
- `predictions.csv` lưu nhãn thật, nhãn dự đoán, centroid thắng, khoảng cách nhỏ nhất theo từng nhãn và `Đúng/Sai`.
- Trạng thái: ACCEPTED.
