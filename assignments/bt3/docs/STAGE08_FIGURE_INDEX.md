# Hình Stage08 — nghiên cứu giải thích sau khóa model

Run `results/bt3/stage08/study_20261208/` có [11 PNG và SHA-256](../../../results/bt3/stage08/study_20261208/FIGURE_SHA256.json). Sáu hình dưới được chép vào `assets/` để ghép báo cáo/phụ lục; hình đầy đủ trong `results/` bị Git ignore. Mọi hình so model mới là **train/CV exploratory**, hình ba lỗi là **test descriptive bằng bundle cũ**.

| Hình chọn lọc và caption tiếng Việt | Dữ liệu/điều cần đọc | Pha |
| --- | --- | --- |
| [Đối chứng grid](assets/stage08_controlled_grid.png) — Đổi riêng D, S hoặc M; số WAV đúng trên cùng 140 OOF train. | `contrasts.csv`, `contrasts_by_sample.csv`; winner 133, runner 131. Không so margin giữa D khác đơn vị. | CV cũ, đọc lại |
| [Learning curves](assets/stage08_learning_curves.png) — 7/14/21 speaker fit lồng nhau, giữ cố định 7 speaker validation/fold. | `learning_curves.csv`, `learning_subsets.csv`; mỗi điểm mờ là một fold, đường đậm trung bình bốn fold. | CV mới, exploratory |
| [Ba seed init](assets/stage08_initialization.png) — K-means trong state cho M3, so baseline C0 nét đứt. | `initialization.csv`, `initialization_fit_status.csv`; giữ cả ba seed, không chọn seed theo validation. | CV mới, exploratory |
| [HMM và GMM cùng ngân sách](assets/stage08_equal_budget.png) — D26/năm Gaussian/264 tham số mỗi model, 133 so 130 đúng. | `equal_budget.csv`, `equal_budget_paired.csv`; còn confound optimizer/topology/tol. | CV mới, exploratory |
| [Độ nhạy thứ tự](assets/stage08_order_sensitivity.png) — Đảo/xáo hàng vector frame của HMM CV, giữ T và giá trị frame. | `order_sensitivity.csv`, `order_by_sample.csv`; D13 và D26, delta không được tính lại. | Probe CV cũ, exploratory |
| [Ba lỗi test](assets/stage08_three_errors.png) — Trên: Δ Forward tích lũy; dưới: chênh static/delta/transition/marginal. | `error_forward_prefix.csv`, `error_time_segments.csv`, `error_decomposition.csv`; chỉ bundle đã khóa. | Test mô tả sau khóa |

Hình phụ lục: [bỏ speaker khỏi OOF](../../../results/bt3/stage08/study_20261208/figures/speaker_sensitivity.png) chỉ là độ nhạy bảng cố định; ba panel waveform/MFCC/Forward [a→o](../../../results/bt3/stage08/study_20261208/figures/forward_test_35MMQ_a.png), [e→o](../../../results/bt3/stage08/study_20261208/figures/forward_test_42FQT_e.png), [i→u](../../../results/bt3/stage08/study_20261208/figures/forward_test_42FQT_i.png) có cùng x pixel (0 px lệch); [phân rã riêng](../../../results/bt3/stage08/study_20261208/figures/error_score_decomposition.png). Không dùng các hình Stage08 để thay hình test chính 67/70 trong báo cáo toàn nhóm.
