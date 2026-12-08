# Stage08 — Nghiên cứu giải thích BT3 sau khi khóa model

**Trạng thái:** `exploratory_post_selection/post_test_research`, thực hiện ngày 08/12/2026. Kết quả chính giữ nguyên: P0 `full_speech`, MFCC D26/S5/M1, 133/140 OOF train và 67/70 test. Các đối chứng mới chỉ dùng 140 WAV train và bốn fold speaker đã khóa; ba lỗi test chỉ được phân tích bằng bundle cuối cũ. Không chọn lại model, không chấm model mới trên test. [Protocol được lưu trước fit](../stage08/protocol.yaml), [bản run](../../../results/bt3/stage08/study_20261208/protocol.yaml).

## 1. Nguồn, đối chứng và kiểm soát

Run nguồn là `results/bt3/stage05_06/final_20261208/`. Trước thí nghiệm, Stage08 ghi [123 SHA-256](../../../results/bt3/stage08/study_20261208/SOURCE_SHA256.json): 15 file số liệu/lock/bundle/manifest của Stage07 và 108 checkpoint CV. Kiểm tra cuối [VERIFICATION.json](../../../results/bt3/stage08/study_20261208/VERIFICATION.json) xác nhận cả 123 giữ nguyên. Feature cache được đối chiếu hash WAV/config; split [28 speaker train/14 test](../../../configs/vowel_split.csv) không đổi. Biến cố định cho fit mới: `full_speech`, MFCC v2, covariance diag neutral ML, topology và EM cap 300/tol tổng 0,01 của HMM cũ. Mọi scaler/khởi tạo mới chỉ học từ tập fit của fold.

Protocol hỏi bốn điều: cấu hình thắng do D/S/M nào; M3 kém có phù hợp hạn chế dữ liệu hay khởi tạo; HMM có nhạy thứ tự hơn GMM cùng số tham số; ba lỗi test bị quyết định ở phần điểm và đoạn thời gian nào. Các phép đo đã chốt trước là OOF paired errors, train/validation likelihood **trong cùng D**, learning curves speaker lồng nhau, ba seed khởi tạo, GMM K5 và probe hoán vị frame, Forward prefix và phân rã điểm. Tăng train likelihood của M3 mà validation giảm sẽ phù hợp giả thuyết tổng quát hóa kém; khởi tạo khác nhưng không cải thiện sẽ không ủng hộ lời giải thích “chỉ do init”. Đây là đối chứng quan sát, không chứng minh nguyên nhân duy nhất.

## 2. Đọc lại grid/checkpoint đã khóa

Đọc 27 cấu hình, 108 fold, 3.780 prediction OOF, 540 fit diagnostics và 108 checkpoint; không fit lại grid. [Bảng đối chứng](../../../results/bt3/stage08/study_20261208/contrasts.csv) và [1.400 dòng ghép cặp theo file](../../../results/bt3/stage08/study_20261208/contrasts_by_sample.csv) cho kết quả:

| Đối chứng giữ cố định hai trục | Số đúng/140 | So với D26/S5/M1 |
| --- | ---: | --- |
| D13/S5/M1 → **D26/S5/M1** → D39/S5/M1 | 130 → **133** → 127 | Đổi riêng D; 7/8 nhãn đổi giữa D13/D39 và D26. |
| D26/S3/M1 → S4/M1 → **S5/M1** | 126 → 129 → **133** | Đổi riêng S. |
| **D26/S5/M1** → M2 → M3 | **133** → 128 → 128 | Đổi riêng M. |
| D26/S4/M3; D39/S4/M2; D39/S5/M3 | 131; 131; 127 | Hai runner cách 2 WAV; model lớn nhất có 1.184 tham số/HMM. |

![Đối chứng grid](assets/stage08_controlled_grid.png)

Giữa cấu hình thắng và mỗi runner có **4 file chỉ cấu hình thắng đúng, 2 file chỉ runner đúng**, nên cách biệt ròng là 2. [Bảng theo fold/speaker/lớp](../../../results/bt3/stage08/study_20261208/contrasts_by_group.csv) ghi số đúng, nhãn đổi và mean signed true margin/frame. Không so độ lớn margin hay raw likelihood giữa D13/26/39 vì đơn vị đặc trưng khác. Với cùng D26/S5, M3 có min mixture occupancy 13,05 frame kỳ vọng và min covariance 0,00769, còn M1 là 85,83 và 0,02629; các giá trị dương, không đủ để tự kết luận “overfit”. Nguồn: [contrasts.csv](../../../results/bt3/stage08/study_20261208/contrasts.csv), [diagnostics gốc](../../../results/bt3/stage05_06/final_20261208/cv/grid_diagnostics.csv).

Loại từng speaker khỏi **bảng OOF cố định** còn 135 file, D26/S5/M1 vẫn đứng **riêng đầu cả 28/28 lần**, số đúng từ 128 đến 130. Bỏ `24FTL` làm số đúng còn 130 vì cấu hình thắng chỉ đúng 3/5 file của speaker đó; bỏ một speaker 5/5 đúng làm số đúng còn 128. Đây là độ nhạy của bảng đã lưu, **không phải LOSO retraining hay kiểm định ý nghĩa**. Nguồn: [speaker_sensitivity.csv](../../../results/bt3/stage08/study_20261208/speaker_sensitivity.csv), [hình đầy đủ](../../../results/bt3/stage08/study_20261208/figures/speaker_sensitivity.png).

## 3. Tập fit nhỏ và khởi tạo M3

Trong mỗi fold giữ nguyên 7 speaker validation. Từ 21 speaker fit, shuffle seed 42 rồi lấy tập lồng 7/14/21 speaker, đủ năm WAV/speaker. Điểm 21 tái dùng checkpoint gốc sau kiểm tra provenance; 7/14 tạo **80 fit mới**. Accuracy là trung bình bốn fold, tương đương số đúng trên 140 validation ở từng kích thước:

| Speaker fit/fold | M1 train | M1 validation | M3 train | M3 validation |
| ---: | ---: | ---: | ---: | ---: |
| 7 | 98,57% | 125/140 | 100,00% | 121/140 |
| 14 | 97,86% | 126/140 | 98,93% | **128/140** |
| 21 | 97,86% | **133/140** | 98,33% | 128/140 |

![Learning curves](assets/stage08_learning_curves.png)

M3 fit train nhỉnh hơn ở cả ba cỡ, nhưng validation không tăng đều: ở 14 speaker M3 hơn M1 hai file, còn ở 21 thua năm file. Với **cùng D26**, pooled own-class log likelihood/frame trung bình qua fold/lớp ở M1 là −35,928 train/−38,054 validation, M3 là −32,940 train/−38,577 validation. Khoảng cách train–validation mở rộng khi tăng M; mẫu hình phù hợp vấn đề tổng quát hóa, nhưng đường học không chứng minh thiếu dữ liệu là nguyên nhân duy nhất. Frame cùng WAV tương quan, không coi số frame là số speaker độc lập. Nguồn: [learning_curves.csv](../../../results/bt3/stage08/study_20261208/learning_curves.csv), [subsets](../../../results/bt3/stage08/study_20261208/learning_subsets.csv), [likelihood cùng D](../../../results/bt3/stage08/study_20261208/same_D_train_validation_likelihood.csv).

Đối chứng init fit K-means **trong từng state** trên train fold cho D26/S5/M3 và D39/S5/M3, ba seed 17/42/2026 (`k-means++`, `n_init=1`): **120 fit HMM mới**, mọi seed được giữ. Mật độ emission ban đầu sau khi cộng qua mixture khác nhau ở cả **40/40 tổ hợp D×fold×lớp** (mỗi tổ hợp có ba signature); đây không chỉ là hoán vị tên mixture. D26 đạt 128/127/127 OOF so baseline C0 128; D39 đạt 124/123/127 so baseline C0 127. Không có cải thiện bền vững trong ngân sách này; cũng không bác bỏ mọi kiểu init khác. [Bảng seed](../../../results/bt3/stage08/study_20261208/initialization.csv), [fit status](../../../results/bt3/stage08/study_20261208/initialization_fit_status.csv), [hình](assets/stage08_initialization.png). Không chọn seed theo validation.

## 4. Cùng số Gaussian/tham số, rồi phá thứ tự

HMM D26/S5/M1 có năm Gaussian diag và bốn transition tự do: 264 tham số/model. GMM độc lập K5 có năm Gaussian diag và bốn mixture weight tự do: cũng 264/model. GMM dùng cùng chuỗi MFCC D26 nhưng cộng log density frame độc lập. Khởi tạo theo năm nhóm thời gian **chỉ trên train fold**, `reg_covar=0`, một init, cap 300, `tol=10⁻⁶` theo **average likelihood/frame** của scikit-learn; tiêu chí dừng này không bằng tol tổng 0,01 của HMM. Kiểm tra API xác nhận mean/weight/precision khởi tạo không bị thay; 20/20 fit GMM hội tụ (30–93 vòng), min covariance 0,01306. Lần thử đầu có 20 lỗi **trước fit** vì kiểm tra nhầm thuộc tính `precisions_` của scikit-learn 1.5.2; bảng lỗi được lưu riêng và bản sửa chạy 20 fit thực sự. Nguồn: [fit status đúng](../../../results/bt3/stage08/study_20261208/equal_budget_fit_status.csv), [lỗi API giữ lại](../../../results/bt3/stage08/study_20261208/equal_budget_api_check_failed_equal_budget_fit_status.csv), [trạng thái sửa](../../../results/bt3/stage08/study_20261208/equal_budget_v2_status.json).

GMM đạt **130/140 OOF** (fold 30/32/34/34), HMM gốc **133/140** (31/34/34/34). Ghép từng WAV: 128 cả hai đúng, 5 chỉ HMM đúng, 2 chỉ GMM đúng, 5 cả hai sai; bảy nhãn đổi. Đây là lợi thế nhỏ của hệ HMM trong đối chứng này; khác biệt optimizer/topology/tiêu chí hội tụ vẫn tồn tại, nên chưa cô lập nhân quả chỉ riêng transition. Nguồn: [equal_budget.csv](../../../results/bt3/stage08/study_20261208/equal_budget.csv), [paired](../../../results/bt3/stage08/study_20261208/equal_budget_paired.csv), [hình](assets/stage08_equal_budget.png).

Probe không refit lấy HMM CV D13/S5/M1 và D26/S5/M1, chấm mỗi validation X nguyên thứ tự, đảo X[::-1], rồi shuffle hàng với ba seed. T và vector frame giữ nguyên; delta D26 **không được tính lại**. GMM K5 giữ score qua phép đảo thứ tự trong sai số tối đa (1,37×10^{-12}). HMM D13 từ 130/140 xuống 124 khi đảo, 125/125/126 ở ba shuffle; HMM D26 từ 133 xuống 115 khi đảo, 116/119/122 ở ba shuffle. Own-class likelihood/frame cũng giảm; đây là bằng chứng model nhạy với thứ tự vector. D26 vẫn mang thông tin động cục bộ trong delta, nên probe D13 giúp tách phần nào cách diễn giải; các bản shuffle của cùng WAV là repeated measures, không phải các mẫu độc lập mới. Nguồn: [order_sensitivity.csv](../../../results/bt3/stage08/study_20261208/order_sensitivity.csv), [hình](assets/stage08_order_sensitivity.png).

## 5. Ba lỗi test của bundle đã khóa

Từ [70 prediction gốc](../../../results/bt3/stage05_06/final_20261208/test/test_predictions.csv), 67 nhãn thật xếp hạng 1 và ba nhãn thật xếp hạng 2; [test_ranks_descriptive.csv](../../../results/bt3/stage08/study_20261208/test_ranks_descriptive.csv) chỉ là mô tả sau test, **không biến accuracy thành 100% và không dùng chọn reject rule**. Mỗi lỗi có một file đúng cùng nhãn, T gần nhất (hòa thì sample ID) làm đối chứng trình bày: `35MMQ/a` ↔ `32MTP/a` (T=38/38), `42FQT/e` ↔ `34MQP/e` (49/48), `42FQT/i` ↔ `36MAQ/i` (46/44). Nguồn: [error_controls.csv](../../../results/bt3/stage08/study_20261208/error_controls.csv).

Forward prefix được tính bằng `model.score(X[:t])` của **hai model cũ**: nhãn thật và nhãn dự đoán. Gap cuối khớp CSV gốc. Với M1/diag, giải mã Viterbi từng model, cộng log emission static13/delta13, start, transition; hiệu Forward còn thêm chênh lệch `(Forward−Viterbi)` hai model. Tổng khớp gap trong sai số tối đa **1,14×10⁻¹²**. `Forward−Viterbi` là gain cộng các đường state khác, không gọi là entropy. Phép phân rã dùng **hai path khác nhau**, nên là giải thích score của model đã fit, không phải feature importance nhân quả.

| Lỗi | Gap Forward pred−true | Static | Delta | Start+transition | Gain phần đường khác | Đoạn đầu/giữa/cuối đóng góp |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `35MMQ/a→o` | 104,277 | +95,924 | +7,007 | +0,221 | +1,124 | +29,495 / +36,027 / +38,755 |
| `42FQT/e→o` | 35,723 | +32,854 | +3,595 | +0,077 | −0,804 | −10,503 / −24,332 / **+70,557** |
| `42FQT/i→u` | 123,483 | **+197,540** | **−71,059** | −1,819 | −1,180 | +45,771 / +62,696 / +15,017 |

![Ba lỗi test](assets/stage08_three_errors.png)

Trường hợp /e/→/o/ thú vị: model /e/ dẫn ở hai phần đầu theo prefix, rồi phần cuối đảo quyết định. Trường hợp /i/→/u/: phần **delta trên hai Viterbi path chống lại** nhãn /u/, còn static vượt đủ lớn để quyết định cuối cùng; không suy rằng bỏ delta sẽ sửa lỗi. Ba WAV lỗi không bị clipping ở ngưỡng PCM gần bão hòa; C0 mean và delta RMS so phân bố **train** của nhãn thật không là ngoại lệ lớn theo robust z đã ghi. Endpoint, RMS, T, SHA WAV và file đối chứng nằm trong [error_acoustic_descriptors.csv](../../../results/bt3/stage08/study_20261208/error_acoustic_descriptors.csv). Chưa xác định được nguyên nhân vật lý/âm học của ba lỗi từ các kiểm tra này; đã xác định phần score của bundle tạo ra nhãn.

Ba hình waveform/MFCC/Forward riêng [a→o](../../../results/bt3/stage08/study_20261208/figures/forward_test_35MMQ_a.png), [e→o](../../../results/bt3/stage08/study_20261208/figures/forward_test_42FQT_e.png), [i→u](../../../results/bt3/stage08/study_20261208/figures/forward_test_42FQT_i.png) có cùng mép trái, độ rộng, xlim và pixel x giữa ba axes (lệch 0 px). Dữ liệu chi tiết: [prefix từng frame](../../../results/bt3/stage08/study_20261208/error_forward_prefix.csv), [ba đoạn cố định](../../../results/bt3/stage08/study_20261208/error_time_segments.csv), [decomposition](../../../results/bt3/stage08/study_20261208/error_decomposition.csv).

## 6. Tái lập, ngân sách và kết luận

Từ project root, dùng `.venv` hiện có và giới hạn OMP/OpenBLAS/MKL/NumExpr một thread như run nguồn:

```powershell
.\.venv\Scripts\python.exe -m assignments.bt3.stage08.retrospective
.\.venv\Scripts\python.exe -m assignments.bt3.stage08.experiments
.\.venv\Scripts\python.exe -m assignments.bt3.stage08.equal_budget_v2
.\.venv\Scripts\python.exe -m assignments.bt3.stage08.order_probe
.\.venv\Scripts\python.exe -m assignments.bt3.stage08.forensics
.\.venv\Scripts\python.exe -m assignments.bt3.stage08.plots
.\.venv\Scripts\python.exe -m assignments.bt3.stage08.verify
```

Các lệnh đã chạy thật, checkpoint có fingerprint và resume; `results/bt3/stage08/study_20261208/jobs/` chứa bản mới, không ghi vào bundle cuối. Có **220 fit mới thực sự**: 80 learning + 120 HMM init + 20 GMM; 40 fit của điểm 21 speaker được reuse. Cộng `fit_seconds` của model mới khoảng **324,7 giây**, chưa gồm feature load/score/plot. 80/80 learning, 120/120 init và 20/20 GMM fit thành công; HMM dừng tolerance, không có EM step âm theo ngưỡng `−1e−5`; GMM hội tụ. Lỗi API pre-fit ban đầu được giữ lại, không tính thành 20 fit. [Bảng trạng thái](../../../results/bt3/stage08/study_20261208/learning_fit_status.csv), [init](../../../results/bt3/stage08/study_20261208/initialization_fit_status.csv), [GMM](../../../results/bt3/stage08/study_20261208/equal_budget_fit_status.csv).

[Nhật ký lệnh](../../../results/bt3/stage08/study_20261208/STAGE08_RUN_LOG.md), [môi trường Stage08](../../../results/bt3/stage08/study_20261208/STAGE08_ENVIRONMENT.json), [split](../../../results/bt3/stage08/study_20261208/vowel_split.csv), [fold manifest](../../../results/bt3/stage08/study_20261208/fold_manifest.csv) và [study manifest SHA](../../../results/bt3/stage08/study_20261208/STUDY_MANIFEST.json) đi kèm artifact ngoài Git.

**Câu trả lời hiện có:** D26/S5/M1 đứng đầu *grid đã chọn* nhờ kết hợp D và S này với M1 trên bốn fold speaker, nhưng hơn runner chỉ hai file. M3 fit train tốt hơn, có gap train–validation lớn hơn và không được ba seed K-means cứu ổn định; điều này phù hợp hạn chế tổng quát hóa trong protocol, **chưa tách được thiếu dữ liệu, khởi tạo và cấu trúc model thành nguyên nhân duy nhất**. HMM hơn GMM cùng số tham số ba file và nhạy rõ với thứ tự frame; đây là bằng chứng vai trò của chuỗi theo thời gian trong hệ hiện tại, không phải chứng minh HMM luôn hơn GMM. Ba lỗi test đã có giải thích định lượng ở mức score và thời đoạn, còn nguyên nhân âm học chưa xác định. Kết quả test chính thức **67/70 = 95,71%** và lock không đổi.

Phần cập nhật `docs/PROJECT_STATUS.md` cấp dự án và ghép nội dung vào báo cáo toàn nhóm thuộc người tích hợp; Stage08 chỉ ghi báo cáo, README và nhật ký trong `assignments/bt3/` theo phạm vi đã giao.
