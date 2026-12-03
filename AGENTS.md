# AGENTS.md

## Phạm vi dự án

Repository này triển khai bốn bài thực hành nhận dạng tiếng nói cổ điển:

- BT1: FFT, prototype trung bình và khoảng cách Euclidean.
- BT2: MFCC 13 chiều, K-means và khoảng cách Euclidean.
- BT3: MFCC 13/26/39 chiều và GMM-HMM cho năm nguyên âm.
- BT4: MFCC 39 chiều và GMM-HMM cho 52 từ rời rạc.

## Quy tắc bắt buộc

1. Đọc `docs/PROJECT_STATUS.md`, `docs/REQUIREMENTS_MATRIX.md`, `docs/DATASET_AUDIT.md` và `docs/DESIGN.md` trước khi thay đổi code.
2. Đề Word và hướng dẫn chính thức của giảng viên có ưu tiên cao hơn tài liệu thiết kế nội bộ.
3. Chỉ làm Stage được giao. Không tự chuyển sang Stage tiếp theo.
4. Không đổi tên, di chuyển, sửa hoặc sinh thay thế dữ liệu gốc.
5. Không commit dataset, tài liệu tham khảo có bản quyền, cache đặc trưng hoặc checkpoint lớn.
6. Không dùng test để chọn ngưỡng, chuẩn hóa, seed hoặc siêu tham số. Mọi scaler phải fit bên trong train fold.
7. Split validation phải theo `speaker_id`; không để một speaker xuất hiện ở cả train và validation của cùng fold.
8. Không bỏ qua file lỗi để tăng accuracy. Phải ghi số file kỳ vọng, xử lý thành công, thất bại và chính sách tính lỗi.
9. Mỗi run phải lưu config, seed, manifest/split, môi trường, prediction, metric, log và hình cần thiết.
10. Không bịa số liệu, đồ thị hội tụ, kết quả chạy hoặc nội dung tài liệu chưa kiểm chứng.
11. Không commit/push, tải dữ liệu lên Internet hoặc thực hiện thao tác phá hủy nếu người dùng chưa yêu cầu.
12. Cập nhật `docs/PROJECT_STATUS.md` sau mỗi Stage bằng lệnh thực sự đã chạy và bằng chứng kiểm thử.

## Quy tắc split nguyên âm đã chốt

Theo cập nhật chính thức của giảng viên ngày 03/12/2026, BT1-BT3 dùng 28 speaker/140 WAV train và 14 speaker/70 WAV test. Mọi pipeline phải đọc `configs/vowel_split.csv`; manifest này phản ánh đúng hai thư mục vật lý. Không tự chia lại và không di chuyển WAV.

## Phạm vi làm việc theo bài

- Thành viên BTX chỉ sửa `configs/btX.yaml`, `src/speechlab/tasks/btX/`, `experiments/btX/`, `tests/tasks/btX/` và `docs/tasks/btX/`.
- `src/speechlab/data/`, `preprocessing/`, `features/`, `evaluation/`, `configs/common.yaml` và `configs/vowel_split.csv` là foundation dùng chung; chỉ người tích hợp sửa sau khi cả nhóm thống nhất.
- Không sửa trực tiếp `src/speechlab/cli.py`, `README.md`, dependency hoặc tài liệu trạng thái trên branch bài tập.
- Chạy `python tools/check_task_scope.py --task btX --base origin/main` trước khi tạo Pull Request.
