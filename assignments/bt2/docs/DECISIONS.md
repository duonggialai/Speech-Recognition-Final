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
- K-means chỉ được triển khai lại sau khi baseline được review/commit và người dùng bắt đầu stage nâng cao.
- Trạng thái: DEFERRED_TO_ADVANCED_STAGE.
