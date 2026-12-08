# Stage07 — Bàn giao hình và nội dung BT3

Ngày 08/12/2026. Phạm vi chỉ là trình bày, tài liệu và kiểm tra artifact đã khóa của run `results/bt3/stage05_06/final_20261208/`. Không huấn luyện lại, không chạy grid, không chấm test lần nữa, không đổi cấu hình, prediction hay dataset.

## Sản phẩm

- [Đoạn BT3 để ghép báo cáo nhóm](docs/BT3_REPORT_READY.md): quy trình, quyết định, bảng/hình, giới hạn và nguồn. Đây là bản nội dung khoảng 3–4 trang khi dàn trang; chưa phải PDF toàn nhóm.
- [Dàn ý 6 slide](docs/BT3_PRESENTATION_OUTLINE.md): khoảng 3–4 phút, hình và câu hỏi thường gặp; chưa tạo PPTX.
- [Danh mục hình cuối](docs/BT3_FINAL_FIGURE_INDEX.md): caption, nguồn CSV, pha train/CV/test và liên kết hình cũ/mới.
- [Nhật ký phát hiện](docs/RESEARCH_FINDINGS.md) thêm BT3-S07-01/02, giữ nguyên lịch sử.
- [README BT3](README.md) bổ sung môi trường, lệnh vẽ, vị trí dữ liệu/bundle và cách chuyển artifact ngoài Git.
- `stage07/plot_handoff.py` vẽ lại chín PNG trong [run Stage07](../../results/bt3/stage07_handoff/handoff_20261208/figures/); `stage07/verify_handoff.py` kiểm tra read-only hash, số lượng và link. Năm PNG chọn lọc được chép vào `docs/assets/` với tiền tố `stage07_`; hình Stage05/06 cũ vẫn còn.

## Kiểm tra hình

Năm Viterbi giữ đúng [danh sách seed 42](../../results/bt3/stage05_06/final_20261208/test/viterbi_selection.csv). GridSpec 3×2 dành cột riêng cho colorbar, ba axes waveform/MFCC/state dùng `sharex`, cùng mép trái, độ rộng và xlim theo thời lượng WAV gốc. Ma trận MFCC được trích lại đúng config `bt3-stage02-v2` chỉ để vẽ; source WAV SHA, endpoint, T và tâm frame được đối chiếu với bảng path gốc. Với mỗi hình, pixel x của tâm frame đầu/giữa/cuối trên cả ba axes chênh **0,0 px** sau `canvas.draw()`, thấp hơn ngưỡng 1 px. Nguồn kiểm tra: [FIGURE_CHECKS.json](../../results/bt3/stage07_handoff/handoff_20261208/FIGURE_CHECKS.json).

Ví dụ [test/42FQT/e đã căn trục](docs/assets/stage07_viterbi_aligned_42FQT_e.png) có `full_start=3520` sample, `T=49`, tâm đầu/cuối `0,2325/0,7125 s`; nhãn thật /e/, dự đoán /o/, path vẫn thuộc model /o/. Mép ô heatmap của `imshow` nằm cách tâm nửa hop; không sửa timestamp để ép hình. Đã xem trực quan PNG ví dụ và bốn hình grid/trade-off/confusion/EM. Năm PNG riêng nằm trong run Stage07.

[Trade-off mới](docs/assets/stage07_tradeoff_per_hmm.png) ghi rõ trục x là tham số tự do **mỗi HMM**. Với D26/S5/M1: `S(2DM + M − 1) + (S − 1) = 264/HMM` = 260 emission + 4 transition, năm HMM tổng **1.320**. Một Gaussian/state là M=1 hợp lệ. [Heatmap mới](docs/assets/stage07_grid_heatmaps_eligible.png) bỏ chú thích `* ineligible` sau khi kiểm tra 27/27 cấu hình hợp lệ. [Confusion mới](docs/assets/stage07_confusion_captioned.png) chỉ rõ hàng thật/cột dự đoán, tổng 70/đường chéo 67, ba lỗi đồng hạng; [EM mới](docs/assets/stage07_em_captioned.png) ghi 28 WAV/lớp và trục y riêng.

## Bảo toàn kết quả thực nghiệm

Trước chỉnh hình đã ghi SHA-256 của **15 file gốc** vào [BASELINE_SHA256.json](../../results/bt3/stage07_handoff/handoff_20261208/BASELINE_SHA256.json): grid summary/fold/prediction, best config, `MODEL_SELECTION_LOCK.json`, bundle, EM/fit status, test metrics/prediction/confusion/Viterbi và `FINAL_RUN_MANIFEST.json`. Script vẽ kiểm tra hash trước và sau; script bàn giao kiểm tra lại. Lock `a220aa9c…`, bundle `537bc2f1…`, manifest `6bcd977b…` vẫn khớp hash nền. Hình mới có SHA riêng trong `FIGURE_CHECKS.json`; không sửa `FINAL_RUN_MANIFEST.json`.

Số liệu giữ nguyên: 27 candidate, 108 fold job, 540 fit; P0 D26/S5/M1 đạt 133/140 OOF (fold 31/34/34/34), hai hàng sau 131/140; năm model mới fit 28 WAV/lớp với 12/20/44/28/26 vòng EM; test 70/70 xử lý, 67/70 đúng, năm Viterbi. Bằng chứng nguồn: [grid](../../results/bt3/stage05_06/final_20261208/cv/grid_summary.csv), [retrain status](../../results/bt3/stage05_06/final_20261208/retrain/fit_status.csv), [test metrics](../../results/bt3/stage05_06/final_20261208/test/test_metrics.json). Mọi số liệu test chỉ dùng trình bày, không quay lại chọn model.

## Lệnh đã chạy và việc còn mở

```powershell
.\.venv\Scripts\python.exe -m compileall -q assignments\bt3\stage07
.\.venv\Scripts\python.exe -m assignments.bt3.stage07.plot_handoff --project-root .
.\.venv\Scripts\python.exe -m assignments.bt3.stage07.verify_handoff
git diff --check
```

Kết quả kiểm tra cuối được ghi vào [HANDOFF_MANIFEST.json](../../results/bt3/stage07_handoff/handoff_20261208/HANDOFF_MANIFEST.json). Dataset, bundle và toàn bộ `results/` bị Git ignore. Người tích hợp cần quyết định kênh chuyển dataset/artifact, ghép nội dung vào báo cáo tối đa 20 trang, và xử lý lệch `.gitignore`/scope giữa branch với `origin/main` nếu muốn mở PR. Không sửa file cấp dự án hay tự nộp báo cáo trong Stage07.
