# BT1 Error Log

Không có file audio hoặc lần fit/predict nào thất bại trong baseline run. Hai lỗi quy trình đã gặp được giữ lại dưới đây.

### BT1-E001 - Branch BT1 chưa nhận cấu trúc assignments

- Thời gian: 03/12/2026, trước khi triển khai.
- Run ID/commit: branch `feature/bt1-duong` còn ở commit trước `ff04d19`.
- Lệnh gây lỗi: đọc `assignments/bt1/config.yaml`.
- Kỳ vọng: scaffold BT1 tồn tại.
- Kết quả thực tế: PowerShell báo `Cannot find path`.
- Nguyên nhân: branch BT1 được tạo trước commit đơn giản hóa layout trên `main`.
- Cách sửa: `git rebase main` trước khi bắt đầu.
- Test bổ sung: đọc lại toàn bộ scaffold và tài liệu bắt buộc.
- Kết quả sau sửa: branch cập nhật thành công, worktree sạch.
- Trạng thái: RESOLVED.

### BT1-E002 - Lệnh PowerShell hậu kiểm có pipeline rỗng

- Thời gian: 03/12/2026, sau baseline run hiện được đặt tên `baseline_v1`.
- Lệnh gây lỗi: nối trực tiếp `foreach (...) { ... } | Format-Table` trong câu lệnh một dòng.
- Kỳ vọng: in số prediction/failed/correct của ba cấu hình.
- Kết quả thực tế: `ParserError: An empty pipe element is not allowed`.
- Nguyên nhân: cú pháp pipeline sau statement `foreach` không hợp lệ trong ngữ cảnh đã viết.
- Cách sửa: gán kết quả vòng lặp vào `$checks`, sau đó chạy `$checks | Format-Table`.
- Test bổ sung: xác minh từng CSV có 70 dòng, failed=0 và correct=56.
- Kết quả sau sửa: hậu kiểm đạt cho cả FFT512/1024/2048.
- Trạng thái: RESOLVED.

## Mẫu lỗi

### BT1-E001 - Tên ngắn

- Thời gian:
- Run ID/commit:
- Lệnh gây lỗi:
- Kỳ vọng:
- Kết quả thực tế:
- Thông báo lỗi:
- Nguyên nhân:
- Cách sửa:
- Test bổ sung:
- Kết quả sau sửa:
- Trạng thái: OPEN/RESOLVED
