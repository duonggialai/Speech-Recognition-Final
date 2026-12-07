# BT3 Stage 04 — pilot vùng tín hiệu và chuẩn hóa trên train

**Ngày chạy:** 08/12/2026. **Phạm vi:** 140 WAV train chính thức, 28 speaker; không đọc waveform/feature/score test. Đã đối chiếu đề Word BT3: N_MFCC 13/26/39, nStates 3/4/5, nMixes 1/2/3, cần EM history, bảng chọn mô hình và retrain sau chọn; Stage04 chỉ là pilot preprocessing trước các bước đó. Chưa chạy grid 27 cấu hình, retrain toàn train hay đánh giá test. Run pilot: `results/bt3/stage04/pilot_20261208/`. Audit prior: `results/bt3/stage04/prior_audit_20261208/`. Feature hiện dùng là `bt3-stage02-v2` trong `stage02_v2_20261207`; run v1 chỉ là lịch sử.

## Kiểm tra covariance và khởi tạo trước pilot

Đã đọc source **GMMHMM** cài tại `.venv/Lib/site-packages/hmmlearn/hmm.py` (hmmlearn 0.3.3), cụ thể `_init_covar_priors`, `_fix_priors_shape` và `_do_mstep` nhánh `diag`. Khi `means_weight=0`, code tính `c_n = S + 2 beta`, `c_d = N + 1 + 2(alpha+1)`, với `N=post_mix_sum`, `S=stats['c_n']` của implementation, `alpha=covars_prior`, `beta=covars_weight`. Scalar prior được broadcast thành mảng `(states, mixtures, dimensions)`. Do đó Stage03 `(alpha=0, beta=0,01)` dùng `(S+0,02)/(N+3)`, còn giá trị mặc định diag `(alpha=-1,5, beta=0)` triệt các hạng cộng, cho `S/N`. `min_covar` của hmmlearn chỉ được dùng khi thư viện tự tạo covariance ban đầu; Stage03/04 gán covariance ban đầu riêng, không có floor tự động sau từng M-step.

Audit dùng **21 chuỗi fit/lớp của fold 0**, full_speech, cùng khởi tạo và topology, cho D13/S3/M1 và D39/S5/M3; mỗi lớp chạy cả hai chính sách. Tổng 20 fit audit đều hợp lệ. Run Stage03 cũ được giữ nguyên và giá trị `/a/` ở chính sách cũ khớp history đã báo cáo; chạy lại A để bảo đảm đối chứng cùng code và môi trường.

| Spec, nhãn | Chính sách | Vòng | Delta raw cuối (tổng log likelihood) | Final train score sau M-step | Min variance | Dừng |
|---|---|---:|---:|---:|---:|---|
| 13/3/1, /a/ | Stage03 | 11 | −0,02224 | −27126,335 | 0,91099 | likelihood giảm |
| 13/3/1, /a/ | neutral ML | 13 | +0,00107 | −27125,982 | 0,92708 | tolerance |
| 39/5/3, /a/ | Stage03 | 68 | −0,01041 | −25131,788 | 0,00416 | likelihood giảm |
| 39/5/3, /a/ | neutral ML | 62 | +0,00958 | −25296,547 | 0,00399 | tolerance |
| 39/5/3, /u/ | neutral ML | 100 | +0,02045 | −20772,623 | 0,00294 | max_iter |

Hai mức giảm của Stage03 là **raw likelihood** trước M-step, trong khi M-step có prior; chúng không tự chứng minh lỗi dữ liệu. Audit neutral không có delta âm trong 10 fit, variance/occupancy dương hữu hạn; `/u/` spec lớn chạm 100 vòng với delta vẫn dương, được ghi là giới hạn vòng, không gọi divergence. Chính sách **neutral ML** được khóa cho cả pilot vì công thức rõ và ổn định trong đối chứng nhỏ, không chọn qua accuracy validation. Pilot dùng các anchor nhỏ hơn, 320 fit đều dừng bởi tolerance. Không đặt floor sau cập nhật; floor khởi tạo là 0,05 đơn vị variance feature gốc. Khi scale, nó được chia cho `scale_²`, giữ cùng mức khởi tạo vật lý. Nếu cấu hình lớn của Stage05 sinh variance suy biến, cần đánh giá riêng trước khi mở grid; không suy từ audit này rằng mọi cấu hình đều an toàn. [Đồ thị audit `/a/`](docs/assets/stage04_prior_audit_a.png) vẽ raw history, không làm mượt; dữ liệu đầy đủ có `prior_audit.csv` và `prior_history.csv`.

`temporal_initialization` chia chuỗi fit theo thời gian rồi xếp frame theo C0 để chia mixture; không gọi RNG. Với `init_params=''`, hmmlearn giữ mean/covariance/weight/start/transition đã gán; `random_state` không tạo khởi tạo khác. Fit thật trên `/a/` fold 0 với seed 42 và 2026 cho cả 13/3/1 và 39/5/3 có **tham số và EM history khớp chính xác** (`init_seed_check.json`). Pilot dùng một khởi tạo, seed 42 được lưu cho tái lập API; hai seed hình thức không tính thành hai lần khởi tạo độc lập.

## Protocol đã khóa

`stage04/protocol.yaml` được tạo trước pilot. Bốn pipeline: P0=`full_speech` không scaler, P1=`stable_third` không scaler, P2=`full_speech` + global StandardScaler, P3=`stable_third` + global StandardScaler. Bốn anchor cố định: D13/S3/M1, D13/S3/M2, D39/S3/M1, D39/S3/M2. Bốn fold đọc nguyên `stage03_final_20261207/fold_manifest.csv`; mỗi fold 21 speaker/105 WAV fit, 7 speaker/35 WAV validation. Mỗi WAV là một mẫu OOF đúng một lần cho từng pipeline×anchor.

Scaler của P2/P3 fit **một lần chung năm lớp** trên tất cả frame của 105 WAV fit trong fold, vì vậy WAV dài đóng góp nhiều frame hơn. Nó áp dụng nguyên trạng lên validation; không dùng frame validation khi fit mean/variance. scikit-learn xử lý chiều variance bằng 0 với `scale_=1`; cả 32 scaler kiểm tra có scale hữu hạn dương. Chuỗi WAV và lengths vẫn tách biệt. Năm class model dùng `GMMHMM` diag, left-to-right, start `[1,0,0]`, Forward score và prior lớp bằng nhau. `n_iter=100`, `tol=0,01`, implementation `log`; cờ warning trước pilot là **delta raw tổng log likelihood < −0,01** ở bất kỳ vòng nào hoặc chạm `max_iter`. `fit_valid`, `fit_warning`, `stop_reason`, `eligible` được lưu riêng. File validation lỗi luôn nằm trong mẫu số 35; thiếu một class model thì toàn fold không được chấm như hệ năm lớp. Candidate chỉ hoàn chỉnh khi có 4 fold, 140 sample_id độc nhất, đủ năm score/file và không có fit/prediction lỗi.

Điểm chọn pipeline đã khóa: trung bình bốn accuracy OOF của bốn anchor **nếu tất cả hoàn chỉnh**; hòa thì ít fit warning hơn, rồi trung bình độ lệch chuẩn accuracy giữa bốn fold thấp hơn, cuối cùng cách xử lý đơn giản hơn. Không dùng raw train likelihood để so khác chiều, vùng hoặc scaler. Checkpoint mỗi job `P*_A*_F*.joblib` chứa model/scaler; fingerprint ràng buộc protocol, source pilot/model/feature, config Stage02, fold manifest và phiên bản thư viện. Cache Stage02 được xác minh lại bằng SHA WAV + config key khi nạp. Nếu job thiếu phải tính lại; run khác fingerprint không được reuse.

## Kết quả pilot train-only

Mọi ô có **140/140** OOF prediction, 0 fit failure, 0 prediction failure và 0 fit warning. Trong bảng, bốn số fold là số đúng trên **35** file/fold; thời gian là tổng fit năm lớp × bốn fold, chưa gồm IO, kiểm tra và vẽ hình.

| Pipeline | Anchor (D/S/M) | Fold 0/1/2/3 đúng | OOF đúng/140 | Accuracy | Fit giây |
|---|---|---|---:|---:|---:|
| P0 | 13/3/1 | 29 / 31 / 32 / 33 | 125 | 89,29% | 9,73 |
| P0 | 13/3/2 | 30 / 33 / 32 / 33 | 128 | 91,43% | 18,75 |
| P0 | 39/3/1 | 30 / 33 / 35 / 32 | 130 | 92,86% | 7,51 |
| P0 | 39/3/2 | 29 / 32 / 32 / 34 | 127 | 90,71% | 20,05 |
| P1 | 13/3/1 | 28 / 32 / 30 / 32 | 122 | 87,14% | 6,42 |
| P1 | 13/3/2 | 27 / 32 / 28 / 31 | 118 | 84,29% | 11,84 |
| P1 | 39/3/1 | 29 / 29 / 31 / 30 | 119 | 85,00% | 9,15 |
| P1 | 39/3/2 | 29 / 31 / 30 / 29 | 119 | 85,00% | 14,93 |
| P2 | 13/3/1 | 29 / 31 / 32 / 33 | 125 | 89,29% | 9,62 |
| P2 | 13/3/2 | 30 / 33 / 32 / 33 | 128 | 91,43% | 18,15 |
| P2 | 39/3/1 | 30 / 33 / 35 / 32 | 130 | 92,86% | 9,07 |
| P2 | 39/3/2 | 29 / 32 / 32 / 34 | 127 | 90,71% | 19,80 |
| P3 | 13/3/1 | 28 / 32 / 30 / 32 | 122 | 87,14% | 7,49 |
| P3 | 13/3/2 | 27 / 32 / 28 / 31 | 118 | 84,29% | 12,36 |
| P3 | 39/3/1 | 29 / 29 / 31 / 30 | 119 | 85,00% | 10,17 |
| P3 | 39/3/2 | 29 / 31 / 30 / 29 | 119 | 85,00% | 15,65 |

Trung bình bốn anchor: **P0=P2 91,07%**, **P1=P3 85,36%**. Độ lệch chuẩn fold trung bình theo anchor: P0=P2 0,04494; P1=P3 0,03842. P0 và P2 có cùng **560/560 nhãn dự đoán** trên cùng file/anchor; P1 và P3 cũng vậy. Scaler đổi đơn vị score và covariance nhưng không thêm thông tin hay đổi quyết định trong pilot này. Theo tie-break đã khóa, **khuyến nghị P0 full_speech không scaler** làm pipeline đầu vào cho Stage05. Kết luận giới hạn ở bốn anchor này; chưa chọn D/S/M tối ưu trên grid 27. P1 kém P0 ở cả bốn anchor, nên không giữ pipeline thứ hai chỉ dựa vào pilot hiện tại.

Confusion OOF và precision/recall của **cả 16 ô** nằm trong `confusion_matrices.csv` và `pilot_per_class.csv`. Ví dụ P0 13/3/1: recall /a/ 23/28, /e/ 23/28, /i/ 26/28, /o/ 26/28, /u/ 27/28; /i/ precision 26/31. P0 39/3/1 đạt 130/140, nhưng vẫn nhầm /u/→/i/ ba lần; không lấy riêng ô cao nhất làm tiêu chí pipeline. [Confusion bốn pipeline ở 13/3/1](docs/assets/stage04_oof_confusions_anchor0.png), [heatmap 16 ô](docs/assets/stage04_pilot_heatmap.png), [điểm từng fold](docs/assets/stage04_fold_scores.png).

So sánh paired trên đúng 140 file cùng anchor: P1 so P0 sửa 5/4/4/4 file và làm sai thêm 8/14/15/12 file theo bốn anchor; chênh lệch lần lượt −3/−10/−11/−8 file. P2 so P0 và P3 so P1 có 0 nhãn thay đổi. Ở anchor 13/3/1, 13 file đổi tình trạng đúng/sai trải trên nhiều speaker và nhãn; chẳng hạn `train/21MTL/i` từ sai ở full_speech (31 frame) sang đúng ở stable_third (8 frame), còn `train/03MAB/u` từ đúng (29 frame) sang sai (7 frame). Đây là quan sát theo file, không chứng minh rút ngắn chuỗi gây lỗi; bốn anchor lặp lại cùng 140 WAV, không phải 560 mẫu độc lập. [Hình paired](docs/assets/stage04_paired_errors.png) và `paired_errors.csv` lưu chi tiết speaker, nhãn, T.

| Hình chọn lọc | Chú thích tiếng Việt | Nguồn số liệu |
|---|---|---|
| [Heatmap](docs/assets/stage04_pilot_heatmap.png) | Số file OOF đúng trên 140 của 16 pipeline×anchor. | `pilot_20261208/pilot_summary.csv` |
| [Từng fold](docs/assets/stage04_fold_scores.png) | Accuracy validation của từng fold speaker trong 16 ô. | `pilot_20261208/pilot_fold_metrics.csv` |
| [Confusion](docs/assets/stage04_oof_confusions_anchor0.png) | Ma trận lỗi OOF bốn pipeline cùng anchor 13/3/1. | `pilot_20261208/pilot_predictions.csv` |
| [Audit prior](docs/assets/stage04_prior_audit_a.png) | Raw log likelihood của `/a/` fold 0 với hai chính sách covariance. | `prior_audit_20261208/prior_history.csv` |
| [Paired errors](docs/assets/stage04_paired_errors.png) | Số file P1 sửa hoặc làm sai thêm so P0 trên cùng OOF. | `pilot_20261208/paired_errors.csv` |

## Kiểm tra và tái lập

`.venv` chạy Python 3.11.9, NumPy 1.26.4, SciPy 1.17.1, scikit-learn 1.5.2, hmmlearn 0.3.3. Pilot hoàn thành **64 job/320 model fit** trong khoảng 226,1 giây wall time; tổng thời gian chỉ riêng fit model khoảng 200,7 giây. Cả 320 fit dừng theo tolerance, covariance dương hữu hạn, posterior occupancy dương, transition cấm vẫn 0. Min mixture occupancy trong P0 khoảng 35,86 frame kỳ vọng; P1 khoảng 7,00. Min variance P0 0,00348 và P1 0,000669 theo đơn vị feature chưa scale; không so trực tiếp số variance với P2/P3 vì đơn vị khác. Không có delta raw âm dưới −0,01, thực tế không có delta dưới −0,00001 trong pilot.

Lệnh đã chạy:

```powershell
.\.venv\Scripts\python.exe -m assignments.bt3.stage04.audit
.\.venv\Scripts\python.exe -m assignments.bt3.stage04.pilot --project-root . --run-id pilot_20261208
.\.venv\Scripts\python.exe -m assignments.bt3.stage04.verify --project-root . --run-id pilot_20261208
```

`verify` nạp lại 64 checkpoint, kiểm tra 320 model, đủ 2.240 OOF prediction và **11.200 score nạp lại** khớp CSV; tính lại mean/variance của 32 scaler chỉ trên fit fold, không có speaker overlap. Nó cũng chạy đối chứng seed thật. `verification.json` ghi kết quả. `run.log`, `protocol.yaml`, `fold_manifest.csv`, `environment.txt`, `fingerprint.txt`, `jobs/`, `pilot_fit_status.csv`, `pilot_diagnostics.csv`, `pilot_em_history.csv`, `pilot_predictions.csv`, `pilot_summary.csv`, `pilot_fold_metrics.csv`, `pilot_per_class.csv`, `confusion_matrices.csv`, `pipeline_ranking.csv` và `figures/` nằm trong run pilot. Audit có `prior_audit.csv`, `prior_history.csv`, `init_audit.csv`; seed thật còn có `init_seed_check.json` trong pilot. Hình chọn lọc trong `docs/assets/` là bản sao nhỏ để gắn báo cáo; model và cache đầy đủ ở `results/`, không đưa vào Git.

Đã chạy `python -m compileall -q assignments/bt3/stage04` và 2 test Stage03, đều qua. Chạy lại lệnh pilot cùng run-id nạp **64/64 checkpoint** trong khoảng 1,9 giây xử lý job, không fit lại; `run.log` lưu cả lượt đầu 226,1 giây và lượt reuse. `git diff --check` không báo lỗi nội dung. `tools/check_task_scope.py --task bt3 --base origin/main` báo `gitignore` ngoài ownership do chênh lệch đã có trên branch so với `origin/main`; `git status` của lượt này chỉ có file trong `assignments/bt3/`, không sửa `.gitignore` để làm scope check qua giả tạo.

Nếu Stage05 xét 27 D/S/M × bốn fold × năm lớp với **một khởi tạo thật**, ngân sách là **540 fit cho P0**; nếu sau này có lý do giữ hai pipeline thì 1.080 fit. Đổi seed trong cách khởi tạo hiện tại không nhân đôi số khởi tạo khác nhau. OOF Stage04 đã dùng để chọn pipeline nên không là test độc lập; đánh giá test chính thức chỉ sau khi khóa toàn bộ model ở Stage sau.

**Tệp gửi ChatGPT:** báo cáo này; `docs/RESEARCH_FINDINGS.md`; `pilot_summary.csv`; `pilot_fold_metrics.csv`; `prior_audit.csv` và `init_audit.csv` (kèm `init_seed_check.json` nếu cần chứng cứ seed thật); 5 hình `stage04_pilot_heatmap.png`, `stage04_fold_scores.png`, `stage04_oof_confusions_anchor0.png`, `stage04_prior_audit_a.png`, `stage04_paired_errors.png`.
