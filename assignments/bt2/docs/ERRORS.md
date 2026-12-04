# BT2 Error Log

## BT2-E001 - Pytest trùng tên module test

- Thời điểm: 04/12/2026.
- Biểu hiện: pytest import `assignments/bt1/tests/test_pipeline.py` khi thu thập `assignments/bt2/tests/test_pipeline.py`.
- Nguyên nhân: hai thư mục test không phải package và có cùng basename `test_pipeline.py`.
- Cách sửa: thêm `assignments/bt2/tests/__init__.py` để tạo namespace riêng.
- Kiểm chứng: toàn bộ suite đạt `34 passed`.
- Ảnh hưởng dữ liệu/kết quả: không; lỗi xảy ra trước khi chạy test thuật toán.
