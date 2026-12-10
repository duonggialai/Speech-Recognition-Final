# BT2 Worklog

## 04/12/2026 - BT2-A baseline MFCC K=1

- Branch: `feature/bt2-duong`, bắt đầu từ `origin/main` sạch.
- Phạm vi: chỉ `assignments/bt2/**`.
- Mục tiêu: hoàn thành baseline MFCC 13 chiều trước K-means và trước mọi cải tiến.
- Triển khai: endpoint và 1/3 giữa dùng foundation; MFCC `(M,13)`; trung bình hai tầng; 5 prototype; Euclidean nhỏ nhất.
- Test ban đầu gặp lỗi pytest trùng module `test_pipeline.py` với BT1; sửa bằng `tests/__init__.py`.
- Test sau sửa: `34 passed in 13.90s`.
- Lần chạy phát triển đầu tiên chỉ kiểm tra K=1; kết quả này sau đó được hợp nhất vào baseline đầy đủ.
- Dataset: 140 train, 70 test; failed=0.
- Kết quả: 56/70 = 80.00%.
- Lớp yếu nhất: `/o/` đúng 8/14, nhầm `/a/` 5 mẫu.
- Tái lập K=1 cho prediction và prototype có SHA-256 trùng run đầu.
- K-means K=2..5: chưa triển khai.
- Cải tiến: chưa thực hiện.

## 04/12/2026 - Chốt lại phạm vi baseline theo đề đầy đủ

- Đề đầy đủ xác nhận K-means K=2,3,4,5 thuộc **phần nâng cao**, không thuộc baseline cơ bản.
- Quyết định: baseline hiện tại chỉ giữ MFCC 13 chiều, trung bình hai tầng, 5 prototype và 5 khoảng cách Euclidean.
- Code, test, output và tài liệu K-means được rút khỏi giai đoạn baseline; sẽ triển khai lại ở stage nâng cao khi được giao.
- Baseline chính thức: `results/bt2/baseline_v1`, 56/70 = 80.00%, failed=0.
- Không áp dụng normalization, clustering hoặc cải tiến đặc trưng.

## 04/12/2026 - BT2-B nâng cao K-means K=2,3,4,5

- Lệnh: `.\.venv\Scripts\python.exe assignments\bt2\run.py --project-root . --mode advanced --run-id advanced_kmeans_v1`.
- K-means chạy riêng cho từng nguyên âm trên toàn bộ frame MFCC thuộc vùng ổn định của 28 speaker train.
- Seed=42, `n_init=20`, thuật toán Lloyd; seed thực tế theo nhãn là `42 + label_index` và được lưu trong config model.
- Mỗi test vector được so với đúng `5*K` centroid; CSV khoảng cách có lần lượt 10/15/20/25 cột.
- K=2: 65/70 = 92.86%; K=3: 61/70 = 87.14%; K=4: 63/70 = 90.00%; K=5: 61/70 = 87.14%.
- K=2 cao nhất, dùng để xuất ma trận nhầm lẫn theo yêu cầu; đây chỉ là lựa chọn hình báo cáo từ bốn K cố định của đề, không dùng để chỉnh endpoint/MFCC/seed.
- K=2 nhận dạng đúng theo lớp: `/a/` 12, `/e/` 13, `/i/` 13, `/o/` 13, `/u/` 14; failed=0.
- Đã xuất bảng ảnh dự đoán Đúng/Sai cho từng nguyên âm và highlight `/u/` đúng nhiều nhất, `/a/` có tổng số lỗi nhiều nhất.

## Mẫu lần làm việc tiếp theo

## 09/12/2026 - Minh họa không gian MFCC hai chiều

- Lệnh: `.\.venv\Scripts\python.exe assignments\bt2\visualize_2d.py`.
- Đọc 140 vector MFCC train từ `advanced_kmeans_v1`; vẽ C1–C2 với năm prototype baseline và mười centroid K=2.
- Xuất PNG và CSV tọa độ trong `docs/assets/`; không thay đổi model, prediction hay accuracy.
- Centroid fit từ frame riêng lẻ; chấm train trên hình là vector trung bình của file, nên hình chỉ minh họa vị trí tương đối trong 2/13 chiều.

- Thời gian:
- Commit trước khi chạy:
- Mục tiêu:
- Lệnh đã chạy:
- Kết quả:
- Vấn đề phát hiện:
- Thay đổi thực hiện:
- Việc tiếp theo:

## 10/12/2026 - Chuyển nơi lưu các run BT2

- Hai run `baseline_v1` và `advanced_kmeans_v1` được đưa từ `results/bt2/` vào `assignments/bt2/results/`.
- Cấu hình mặc định của `run.py`, pipeline và script minh họa 2D đã đổi theo đường dẫn mới.
- Các dòng cũ của nhật ký giữ nguyên để thể hiện đường dẫn tại thời điểm từng thí nghiệm được chạy.

## 10/12/2026 - Hình kết quả cho từng phiên bản BT2

- Lệnh: `.\.venv\Scripts\python.exe assignments\bt2\plot_results.py`.
- Tạo hình baseline và hình K-means từ CSV/JSON đã lưu: năm vector MFCC, accuracy K=1–5, confusion matrix và bảng đúng/sai của 14 người test.
- Thêm hình năm cấu hình tâm cụm /a/ theo K=1–5 và minh họa phân đoạn STE của run baseline. Không fit K-means hay thay đổi prediction.
