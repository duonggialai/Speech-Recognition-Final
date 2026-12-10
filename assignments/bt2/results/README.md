# BT2 - các run đã giữ lại

| Run | Nội dung | Kết quả |
|---|---|---|
| `baseline_v1` | MFCC 13 chiều, một prototype cho mỗi nguyên âm | 56/70 = 80,00% |
| `advanced_kmeans_v1` | MFCC 13 chiều, K-means K=2,3,4,5 | K=2: 65/70; K=3: 61/70; K=4: 63/70; K=5: 61/70 |

Run nâng cao chứa lại baseline K=1 làm mốc đối chứng nội bộ. Không có run BT2 độc lập nào khác cần chuyển. Lệnh `run.py` mặc định ghi mỗi run mới vào thư mục này và từ chối ghi đè `run_id` đã tồn tại.

Hình trình bày được tạo lại bằng `python assignments/bt2/plot_results.py` và nằm trong `slide_figures/` của từng run. Run `baseline_v1` có hình minh họa phân đoạn STE; run `advanced_kmeans_v1` có hình năm vector MFCC, độ chính xác K=1–5, ma trận nhầm lẫn, đúng/sai theo người nói và tâm cụm /a/ theo K. Không tạo biểu đồ Elbow vì chưa chạy K ngoài dải yêu cầu.
