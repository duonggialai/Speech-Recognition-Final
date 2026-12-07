# BT3 Stage 05 — grid GMM-HMM trên train, khóa model trước test

**Run:** `results/bt3/stage05_06/final_20261208/cv/`. Báo cáo này ghi pha CV đã hoàn thành và lựa chọn khóa **trước** pha retrain/test của cùng lượt. `MODEL_SELECTION_LOCK.json` giữ nguyên `test_evaluated=false`, `retrained_on_full_train=false` là trạng thái tại thời điểm chọn; kết quả cuối nằm ở [báo cáo Stage06](STAGE06_FINAL_EVALUATION_REPORT.md). Không dùng 70 WAV test để chọn D/S/M, seed, endpoint hay covariance.

## Protocol và provenance

P0 `full_speech` có padding, không scaler/CMN, feature `bt3-stage02-v2` từ cache `stage02_v2_20261207`. 13/26/39 lần lượt là static, static+delta, static+delta+delta-delta; mỗi WAV giữ chuỗi `(T,D)` và lengths. Grid là tích Descartes D={13,26,39}, S={3,4,5}, M={1,2,3}: **27 candidate × 4 fold × 5 lớp = 540 fit**. Dùng đúng fold Stage03/04, mỗi fold 21 speaker/105 WAV fit và 7 speaker/35 WAV validation; mỗi file có một prediction OOF mỗi candidate. `configs/vowel_split.csv` vẫn là split chính thức; CV không trích feature test.

Model là `hmmlearn.GMMHMM` diag, topology left-to-right, start cố định ở state 0, Forward score cho cả 5 lớp với prior bằng nhau. Khởi tạo temporal/C0-quantile deterministic, một khởi tạo thực, seed 42 lưu metadata. `init_params=''`, `params='tmcw'`; variance floor **0,05 chỉ ở khởi tạo**, không là floor sau M-step. Covariance neutral ML đã kiểm tra Stage04: hmmlearn 0.3.3 dùng `covars_prior=-1,5`, `covars_weight=0`, `means_weight=0`, cho cập nhật diag `S/N` theo source local. `implementation='log'`, `tol=0,01`, `n_iter=300` chung grid. Cap tăng từ 100 Stage04 do audit 39/5/3 `/u/` còn delta dương khi chạm 100; không xem accuracy để quyết định cap.

Warning đã khóa: raw tổng log likelihood giảm **dưới −0,01** hoặc chạm 300 vòng. Fit invalid khi exception, covariance/score/probability/topology sai. Candidate có 4 fold và 140 OOF unique nhưng lỗi prediction/fit hoặc giảm likelihood đáng kể không eligible; max_iter hợp lệ vẫn có thể eligible và phải báo. Mẫu lỗi vẫn nằm trong mẫu số 140. Chọn trong candidate eligible theo số đúng OOF giảm dần, std 4 fold (`ddof=0`) tăng dần với tolerance so sánh `1e-12`, số tham số tự do tăng dần, cuối cùng tuple `(D,S,M)` tăng dần. Số tham số là `S*(2*D*M+M−1)+(S−1)`: emission diag + mixture simplex + các hàng transition tự học; start và hàng cuối cố định.

Protocol được lưu trước chạy ở `stage05_06/protocol.yaml` và bản effective trong run. Fingerprint checkpoint gồm protocol, source model/feature/orchestration, SHA 140 WAV train, config cache, fold manifest và phiên bản thư viện. Môi trường: Python 3.11.9, NumPy 1.26.4, SciPy 1.17.1, scikit-learn 1.5.2, hmmlearn 0.3.3, Windows, một worker và OMP/OpenBLAS/MKL/NumExpr mỗi loại một thread. Không reuse checkpoint Stage04 vì cap/protocol khác.

## Bảng 27 cấu hình

Mỗi hàng có 140/140 OOF prediction thành công, 0 fit failure, 0 prediction failure, 0 warning và 0 max_iter; toàn bộ 27 candidate eligible. Bốn số fold là số đúng trên 35 WAV/fold. `Fit s` là tổng thời gian fit 20 model của candidate; toàn run CV đầu mất **737,5 s wall time**.

| D/S/M | Đúng/140 | Fold 0/1/2/3 | Std (ddof=0) | Tham số | Fit s | Warning/max_iter |
|---|---:|---|---:|---:|---:|---:|
| 13/3/1 | 125 | 29/31/32/33 | 0,0423 | 80 | 4,6 | 0/0 |
| 13/3/2 | 128 | 30/33/32/33 | 0,0350 | 161 | 11,3 | 0/0 |
| 13/3/3 | 125 | 28/31/34/32 | 0,0619 | 242 | 17,1 | 0/0 |
| 13/4/1 | 130 | 32/31/34/33 | 0,0319 | 107 | 6,5 | 0/0 |
| 13/4/2 | 123 | 28/31/32/32 | 0,0468 | 215 | 16,5 | 0/0 |
| 13/4/3 | 127 | 30/30/33/34 | 0,0510 | 323 | 24,8 | 0/0 |
| 13/5/1 | 130 | 31/31/34/34 | 0,0429 | 134 | 8,4 | 0/0 |
| 13/5/2 | 121 | 28/31/32/30 | 0,0423 | 269 | 40,8 | 0/0 |
| 13/5/3 | 126 | 31/31/33/31 | 0,0247 | 404 | 33,3 | 0/0 |
| 26/3/1 | 126 | 30/32/32/32 | 0,0247 | 158 | 4,7 | 0/0 |
| 26/3/2 | 129 | 30/32/33/34 | 0,0423 | 317 | 23,5 | 0/0 |
| 26/3/3 | 129 | 30/31/34/34 | 0,0510 | 476 | 29,9 | 0/0 |
| 26/4/1 | 129 | 30/33/33/33 | 0,0371 | 211 | 9,1 | 0/0 |
| 26/4/2 | 125 | 29/31/33/32 | 0,0423 | 423 | 26,4 | 0/0 |
| 26/4/3 | 131 | 32/32/34/33 | 0,0237 | 635 | 32,7 | 0/0 |
| **26/5/1** | **133** | **31/34/34/34** | **0,0371** | **264** | **20,5** | **0/0** |
| 26/5/2 | 128 | 29/32/34/33 | 0,0535 | 529 | 35,7 | 0/0 |
| 26/5/3 | 128 | 31/33/31/33 | 0,0286 | 794 | 55,5 | 0/0 |
| 39/3/1 | 130 | 30/33/35/32 | 0,0515 | 236 | 4,7 | 0/0 |
| 39/3/2 | 127 | 29/32/32/34 | 0,0510 | 473 | 17,9 | 0/0 |
| 39/3/3 | 126 | 29/32/33/32 | 0,0429 | 710 | 39,4 | 0/0 |
| 39/4/1 | 130 | 30/34/33/33 | 0,0429 | 315 | 11,1 | 0/0 |
| 39/4/2 | 131 | 30/34/34/33 | 0,0468 | 631 | 33,3 | 0/0 |
| 39/4/3 | 130 | 32/32/33/33 | 0,0143 | 947 | 46,5 | 0/0 |
| 39/5/1 | 127 | 28/33/33/33 | 0,0619 | 394 | 19,5 | 0/0 |
| 39/5/2 | 126 | 29/32/33/32 | 0,0429 | 789 | 41,9 | 0/0 |
| 39/5/3 | 127 | 32/30/32/33 | 0,0311 | 1184 | 65,7 | 0/0 |

## Lựa chọn và giới hạn

**D26/S5/M1: 133/140 = 95,00% OOF**; fold 31/34/34/34, std 0,037115, 264 tham số, 0 warning/failure. Hai hàng thứ hai đều 131/140: D26/S4/M3 (std 0,023690; 635 tham số) và D39/S4/M2 (std 0,046839; 631 tham số). Vì chênh **2 file**, không gọi đây là cải thiện chắc chắn. Tie-break không cần dùng để chọn hàng đầu. So top hai theo file: hàng thắng sửa bốn file runner sai, runner sửa hai file hàng thắng sai, năm file cả hai cùng sai. Mỗi WAV là đơn vị so sánh; 3.780 dòng OOF lặp 140 WAV ở 27 candidate, không phải 3.780 mẫu độc lập.

Selected OOF per-class recall: /a/ 26/28, /e/ 26/28, /i/ 27/28, /o/ 26/28, /u/ 28/28. Min covariance 0,02629 và min mixture occupancy 85,83 frame kỳ vọng ở candidate chọn; cả hai dương. Không có max_iter ở grid dù cap 300; 540/540 fit dừng theo tolerance, không có delta dưới ngưỡng warning. Tăng M/S không cải thiện đơn điệu: D13/S5/M1 đúng 130, M2 chỉ 121; D39/S5/M3 đúng 127 dù có 1.184 tham số. D26 không luôn nằm giữa D13 và D39: ở S5/M1, D26 đạt 133, D13 130, D39 127. Đây là quan sát validation trên train, không là test và không chứng minh nguyên nhân riêng của một block đặc trưng.

[Ba heatmap D13/26/39](docs/assets/stage05_grid_heatmaps.png) biểu diễn cùng thang màu và số đúng/140; [trade-off](docs/assets/stage05_tradeoff.png) đối chiếu accuracy, số tham số và thời gian fit. Run lưu thêm `grid_heatmap_D13/26/39.png`, `top_fold_scores.png`, `selected_oof_confusion.png`, `selected_cv_em_fold0.png`. Đường EM fold 0 của candidate chọn dùng **21 chuỗi/lớp**, không phải model retrain. Bảng đầy đủ precision/recall và confusion từng candidate ở `grid_per_class.csv`, `grid_confusion_matrices.csv`; paired top hai ở `top_two_paired.csv`.

`best_config.yaml` và `MODEL_SELECTION_LOCK.json` được ghi sau CV. Lock SHA-256: `a220aa9c6f576b70e9ef372335cec74e6a8de5047159e3441ba577f520749129`. Lock chứa P0, D/S/M, feature/endpoint, EM/neutral covariance/init, label order, criterion, ranking, n_correct/fold, warning, source/config/fold SHA, environment và cờ false tại thời điểm chọn. Lock không bị sửa trong pha test; `FINAL_RUN_MANIFEST.json` riêng ghi trạng thái cuối. OOF đã dùng chọn pipeline/hyperparameters nên không là đánh giá độc lập.

## Kiểm tra và chạy lại

```powershell
$env:OMP_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:NUMEXPR_NUM_THREADS='1'
.\.venv\Scripts\python.exe -m assignments.bt3.stage05_06.run_cv --project-root . --run-id final_20261208
```

Run đầu 108 job fit/0 reuse, 540 model. Chạy lại cùng fingerprint: **0 fit/108 reuse**, lock hash không đổi; `cv/timing_first_run.json` và `cv/timing.json` giữ hai lượt. `cv/verification.json` tính lại 27 summary, 108 fold, 3.780 OOF, 540 fit; kiểm tra 540 model shape/topology/covariance prior sau broadcast, 140 cache D13/D26/D39, 0 speaker overlap và **700 score** của selected checkpoint nạp lại khớp CSV. `run.log`, `source_hashes.json`, `train_hashes.json`, `environment.txt`, `fingerprint.txt`, `protocol.yaml`, `fold_manifest.csv`, 108 `jobs/*.joblib`, diagnostics/fit status/EM history/prediction/confusion/timing/figures là bằng chứng đầy đủ trong run, không commit model/cache.

**Pha tiếp theo trong cùng lượt đã thực hiện:** [Stage06 retrain và test](STAGE06_FINAL_EVALUATION_REPORT.md). Báo cáo tổng hợp độc lập: [STAGE05_06_FINAL_REPORT.md](STAGE05_06_FINAL_REPORT.md).
