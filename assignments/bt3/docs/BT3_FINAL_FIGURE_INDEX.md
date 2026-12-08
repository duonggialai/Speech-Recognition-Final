# Danh mục hình BT3 dùng ghép báo cáo

Run gốc: `results/bt3/stage05_06/final_20261208/`. Bản vẽ Stage07 nằm trong `results/bt3/stage07_handoff/handoff_20261208/figures/` và không ghi đè hình lịch sử. Năm hình chọn lọc dưới `assets/` được theo dõi cùng tài liệu BT3; năm Viterbi riêng đều có trong run Stage07.

| Hình mới và caption đề xuất | Giải thích / nguồn dữ liệu | Pha | Bản cũ |
| --- | --- | --- | --- |
| [Grid 27 cấu hình](assets/stage07_grid_heatmaps_eligible.png) — Số đúng OOF trên 140 WAV; 27/27 hợp lệ. | D26/S5/M1 đạt 133; `cv/grid_summary.csv`. | CV train | [Heatmap Stage05](assets/stage05_grid_heatmaps.png) có chú thích `* ineligible` không cần thiết. |
| [Trade-off theo HMM](assets/stage07_tradeoff_per_hmm.png) — Mỗi điểm là một cấu hình; trục x tính tham số **mỗi HMM**, hệ năm model gấp năm. | D26/S5/M1: 264/HMM, 1.320/hệ; `cv/grid_summary.csv`. Kích thước điểm thể hiện thời gian fit trong bảng. | CV train | [Trade-off Stage05](assets/stage05_tradeoff.png) chưa rõ đơn vị. |
| [Năm đường EM](assets/stage07_em_captioned.png) — 28 WAV train/lớp, trục y riêng. | Số vòng 12/20/44/28/26; `retrain/em_history.csv`, `retrain/diagnostics.csv`. Không so độ cao giữa lớp. | Retrain | [EM Stage06](assets/stage06_final_em_five_panel.png). |
| [Confusion test](assets/stage07_confusion_captioned.png) — Hàng nhãn thật, cột dự đoán; tổng 70, đường chéo 67. | Ba nhầm đồng hạng; o/u đúng 14/14, a/e/i mỗi lớp một lỗi; `test/confusion_matrix.csv`, `test/test_metrics.json`. | Test | [Confusion Stage06](assets/stage06_test_confusion_highlight.png). |
| [Viterbi e→o đã căn trục](assets/stage07_viterbi_aligned_42FQT_e.png) — WAV/MFCC/state dùng chung giây WAV gốc. | `test/viterbi_selection.csv`, `test/viterbi_paths.csv`, `test/viterbi_status.csv`, `test/test_predictions.csv`; MFCC trích lại chỉ để vẽ bằng config khóa. Path thuộc model /o/. | Test | [Viterbi Stage06](assets/stage06_viterbi_42FQT_e.png) có panel MFCC hẹp vì colorbar. |

## Năm hình Viterbi riêng trong run Stage07

- [test/42FQT/e](../../../results/bt3/stage07_handoff/handoff_20261208/figures/viterbi_aligned_test_42FQT_e.png) — nhãn thật /e/, dự đoán /o/.
- [test/38MDS/a](../../../results/bt3/stage07_handoff/handoff_20261208/figures/viterbi_aligned_test_38MDS_a.png).
- [test/40MHS/u](../../../results/bt3/stage07_handoff/handoff_20261208/figures/viterbi_aligned_test_40MHS_u.png).
- [test/33MHP/a](../../../results/bt3/stage07_handoff/handoff_20261208/figures/viterbi_aligned_test_33MHP_a.png).
- [test/45MDV/u](../../../results/bt3/stage07_handoff/handoff_20261208/figures/viterbi_aligned_test_45MDV_u.png).

Chi tiết kiểm tra cùng pixel x tại frame đầu/giữa/cuối, SHA nguồn WAV và SHA từng PNG: [FIGURE_CHECKS.json](../../../results/bt3/stage07_handoff/handoff_20261208/FIGURE_CHECKS.json). Các đường dẫn trong `results/` chỉ hoạt động khi có gói artifact bên ngoài Git.
