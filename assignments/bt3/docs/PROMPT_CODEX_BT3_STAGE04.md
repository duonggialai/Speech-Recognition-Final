# Prompt Codex — BT3 Stage04: Kiểm tra EM và pilot tiền xử lý

Dán toàn bộ khối bên dưới vào Codex tại root repository Speech-Recognition-Final.

```text
Tiếp tục BT3/XLTN từ Stage03. Hãy cài đặt, thực sự chạy Stage04 trên train chính thức, lưu kết quả và báo cáo. Mục tiêu: kiểm tra cơ chế cập nhật covariance/khởi tạo, sau đó so sánh vùng tín hiệu và chuẩn hóa bằng cùng 4 folds theo speaker. Chưa chạy grid 27 cấu hình, chưa retrain/test chính thức.

1. BỐI CẢNH VÀ PHẠM VI

Đọc AGENTS.md áp dụng, git status, README BT3, báo cáo/source/config Stage02–03 và RESEARCH_FINDINGS.md. Bảo toàn thay đổi có sẵn; không reset/checkout/commit/push. Đề DOCX là căn cứ yêu cầu chính, các thiết kế cũ chỉ tham khảo. Dùng hmmlearn; được dùng module nền phù hợp hoặc viết module BT3 riêng khi cần, không tự cài lại EM/Viterbi.

Code/tài liệu sửa trong assignments/bt3/ theo quy tắc repo; runtime artifacts ở results/bt3/stage04/<run_id>/. Không sửa BT1/BT2/BT4, WAV, manifest/split chính thức, gitignore/foundation/dependency cấp repo vượt phạm vi. Không cần tạo venv mới nếu .venv Stage03 vẫn hoạt động; xác minh interpreter/phiên bản thực tế. Không tự sửa chênh lệch .gitignore từ lịch sử branch để làm scope check đẹp.

Train chính thức 140 WAV/28 speaker; test 70 WAV/14 speaker chỉ được đọc metadata split, không waveform/feature/score. Dùng đúng fold_manifest Stage03: 4 folds, mỗi fold 21 speaker/105 file fit và 7 speaker/35 file validation; mỗi file OOF đúng 1 lần. Không chia lại để có accuracy tốt hơn.

Stage03 chính ở results/bt3/stage03/stage03_final_20261207/:
- baseline full_speech D13/S3/M1, fold 0, seed 42:29/35 validation=82,86%,6 lỗi tập trung ở/a/,/e/;
- large_smoke D39/S5/M3 fit được 5 lớp, chưa chấm validation;
- topology left-to-right, start cố định, covariance diag, EM 100 vòng/tol0,01/log;
- covariance prior dùng covars_prior=0, covars_weight=0,01; /a/ giảm raw log-likelihood cuối khoảng 0,0222 ở baseline và 0,0104 ở smoke;
- khởi tạo chia thời gian và mixture theo thứ tự C0; có thể không sử dụng random_state thực sự;
- feature hiện tại là bt3-stage02-v2, có guard P90(RMS)/P10(RMS)>=2,5, cache tại stage02_v2_20261207. Run v1 chỉ là lịch sử.

Đối chiếu các dữ kiện trên với artifact local. Nếu chỉ thiếu một bản báo cáo, đọc code/config/log để phục hồi thông tin có bằng chứng; không bịa dữ liệu. Không làm lại toàn bộ EDA hoặc đổi endpoint rộng trong Stage04.

2. KIỂM TRA EM/PRIOR TRƯỚC PILOT — GIỚI HẠN NHỎ

Mở source hmmlearn 0.3.3 thực sự cài trong venv, kiểm tra GMMHMM._init_covar_priors và _do_mstep cho diag; ghi đường dẫn, phiên bản và công thức. Không nhầm với GaussianHMM và không coi min_covar là floor sau mọi M-step.

Trong source công khai của GMMHMM, khi means_weight=0, công thức diag có dạng:
  covariance = (S + 2*beta) / (N + 1 + 2*(alpha+1))
với alpha=covars_prior, beta=covars_weight, N là occupancy, S là tổng bình phương sai số có trọng số mà implementation dùng.
Hãy XÁC MINH công thức trên trong bản local trước khi áp dụng. Nếu đúng, prior Stage03 tương ứng (S+0,02)/(N+3), không phải chỉ đặt floor 0,01. Quy ước mặc định diag có thể dùng alpha=-1,5/beta=0 để triệt phần cộng và cho cập nhật S/N. Đừng đặt giá trị âm theo cảm tính: giải thích đúng ý nghĩa implementation và tham số thực tế sau khi thư viện broadcast/initialize.

Chạy một đối chứng nhỏ trên phần FIT của fold 0, cùng feature/init/topology, cho 13/3/1 và 39/5/3:
A. chính sách covariance Stage03;
B. cập nhật likelihood trung tính theo source local nếu xác minh được, với biện pháp variance floor chỉ khi cần và được mô tả rõ.
Có thể dùng kết quả A đã lưu nếu provenance/config/source phù hợp; nếu cần chạy lại thì ghi lý do. Không dùng accuracy validation để chọn chính sách ở bước chẩn đoán này.

Ghi đầy đủ raw likelihood/delta trước cập nhật và final score sau cập nhật, min variance, occupancy, warning, stop_reason. Phân biệt mục tiêu likelihood với cập nhật có prior/penalty; không buộc raw likelihood tăng nếu không thực sự tối ưu đúng mục tiêu đó. Không gọi giảm nhỏ là lỗi dữ liệu hoặc chỉ do float32 khi chưa có bằng chứng.

Khóa một chính sách covariance dùng chung cho toàn pilot dựa trên đúng công thức, tính hợp lệ và ổn định train. Ưu tiên phương án đơn giản giải thích được; không mở grid prior/lifter/endpoint/topology. Nếu neutral update ổn định thì dùng nó và ghi thay đổi so với Stage03. Nếu cần floor, dùng quy tắc theo scale TRAIN-FOLD (ví dụ tỷ lệ cố định của variance toàn cục từng chiều với epsilon kỹ thuật), cấu hình rõ và áp dụng nhất quán sau cập nhật; không âm thầm vá NaN/Inf bằng 0. Giữ cả snapshot/histories cũ, không ghi đè.

Khi so scaled/unscaled ở dưới, bảo đảm floor/prior có ý nghĩa nhất quán trong không gian đặc trưng hoặc giải thích khác biệt; không dùng cùng hằng số covariance một cách máy móc rồi quy mọi cải thiện cho normalization. Nếu chưa có cơ chế giữ ổn định hợp lý, báo blocker cụ thể trước khi chạy một pilot lớn không đáng tin.

3. KIỂM TRA KHỞI TẠO VÀ SEED

Đọc source init BT3: random_state có thực sự ảnh hưởng tham số khi init_params='' và mixture chia theo C0 không? So fingerprint tham số khởi tạo của một trường hợp seed 42/2026 nếu cần.

Nếu giống nhau, ghi rõ initialization deterministic; pilot chỉ chạy 1 khởi tạo, không nhân đôi chi phí bằng hai seed hình thức. Không cần tạo random jitter hoặc thay initialization rộng chỉ để có nhiều seed. Nếu thực sự có randomness, dùng seed 42 cố định, lưu seed/config và so sánh cùng điều kiện.

Khóa initialization này trước pilot; giữ cùng phương pháp khởi tạo cho mọi pipeline. Nếu variance floor được xác định trong đơn vị gốc rồi scale, chuyển đổi đúng theo bình phương scale. Không dùng frame validation hoặc nhãn dự đoán để khởi tạo model.

4. THIẾT KẾ PILOT CỐ ĐỊNH

So sánh 4 pipeline:
P0 full_speech + không scaler;
P1 stable_third + không scaler;
P2 full_speech + global StandardScaler fit từ train-fold;
P3 stable_third + global StandardScaler fit từ train-fold.

Global scaler là MỘT phép biến đổi dùng chung cho cả 5 lớp trong cùng fold/pipeline, không fit riêng theo lớp và không CMN từng WAV. Fit bằng frame của phần train-fold, ghi rõ frame weighting, mean/scale và cách xử lý chiều gần constant. Áp dụng nguyên trạng cho validation; không fit trên toàn 140 trước CV. Giữ ranh giới chuỗi/timestamps/labels, chỉ biến đổi chiều feature. Cache Stage02 chưa scale vẫn có thể dùng; scaler/artifact mới phải gắn fold và pipeline.

Mỗi pipeline chạy 4 cấu hình neo, cùng S=3:
- D13/M1, D13/M2, D39/M1, D39/M2.
Chạy đủ 4 folds có sẵn. Tổng 4 pipeline×4 anchors×4 folds×5 lớp=320 lượt fit,1 initialization. Không cần đưa thêm D26/S4/S5/M3 vào pilot này, các giá trị đó thuộc grid 27 sau.

Không đổi endpoint, chuẩn MFCC, cách tính delta, scoring, topology, số vòng/tolerance hay init riêng cho pipeline đang thua. Nếu cần sửa lỗi chung, ghi version và chạy lại phần bị ảnh hưởng. Không loại file ngắn hoặc tạo thêm frame bằng lặp tín hiệu. Dưới 9 frame chỉ là cờ, không phải điều kiện loại HMM.

Có thể chạy smoke một ứng viên để phát hiện lỗi scaler/orchestration rồi tiếp tục tự động toàn 320 fit khi đúng kỹ thuật; chưa cần xin xác nhận lại. Kết quả smoke chỉ được reuse nếu provenance/config hoàn toàn khớp.

5. FIT, SCORE, CHÍNH SÁCH LỖI VÀ CHẨN ĐOÁN

Dùng logic multi-sequence Stage03 đã kiểm tra: mỗi lớp fit các WAV cùng nhãn với lengths, Forward score cả5 model để argmax, prior lớp bằng nhau. Log toàn bộ EM cho mỗi fit. Kiểm tra start/transition/weights, covariance hữu hạn dương, mask topology, scores và state/mixture occupancy.

Tách fit_valid, fit_warning, stop_reason, model_selection_eligible; không gọi mọi warning là thất bại, cũng không gọi status=ok là đã hội tụ. Chốt tolerance số học trước pilot, nêu đơn vị tổng/frame/relative nếu dùng. Lưu số lần và mức giảm likelihood. Với chế độ ML đã xác minh, giảm đáng kể cần điều tra; với cập nhật có prior phải ghi mục tiêu đang theo dõi. Không nâng tolerance sau khi xem accuracy để che cảnh báo. Tới max_iter cần ghi riêng, chưa tự tuyên bố divergence.

File validation lỗi giữ trong mẫu số. Nếu thiếu model hợp lệ của 1 lớp, không chấm với 4 lớp còn lại như hệ thống 5 lớp hoàn chỉnh. Giữ candidate/fold failure trong bảng và không tính điểm trung bình trên các fold còn lại rồi gọi là đủ CV. Lỗi kỹ thuật chung phải sửa nhất quán, không thử seed/regularization riêng cho một lớp cho đến khi accuracy đẹp.

Không so raw train likelihood giữa D13 và D39, giữa vùng có T khác nhau, hoặc giữa scaled/unscaled để chọn pipeline. Với phép biến đổi scale toàn cục chung, Jacobian gây đổi score tuyệt đối; quan tâm prediction/accuracy trên cùng validation. Scale không mặc nhiên bổ sung thông tin phân biệt; ảnh hưởng thực tế còn qua khởi tạo, regularization và tính số.

Mỗi pipeline×anchor hoàn chỉnh phải có 140 OOF prediction, mỗi file xuất hiện validation đúng 1 lần, đủ 5 score và metadata fold/speaker. Lưu confusion matrix gộp và per-class recall/precision; không chỉ nhìn/a/,/e/ của fold 0. Không biến fold 0 thành mục tiêu tối ưu riêng.

6. TIÊU CHÍ ĐỌC KẾT QUẢ VÀ KHUYẾN NGHỊ

Ghi thiết kế và tiêu chí vào config/protocol trước pilot:
- Với mỗi pipeline×anchor: OOF đúng/140, accuracy gộp, mean/std 4 folds, per-class recall, fit failures/warnings, runtime và min occupancy/variance.
- Với mỗi pipeline: điểm chính là trung bình accuracy OOF qua 4 anchors cố định nếu tất cả hoàn chỉnh/hợp lệ; báo cả từng anchor và độ biến thiên, không chỉ chọn một ô may mắn.
- Nếu bằng điểm chính: ưu tiên ít vấn đề kỹ thuật đã định nghĩa, rồi độ phân tán giữa folds thấp hơn; nếu vẫn khó phân biệt thì ghi đồng hạng và ưu tiên xử lý đơn giản hơn. Không sửa tie-break sau khi thấy bảng.
- Nếu có tương tác mạnh với D/M hoặc pipeline không hoàn chỉnh, không ép chọn một phương án duy nhất bằng trung bình của phần còn lại. Có thể đề xuất giữ 2 ứng viên để đánh giá tiếp ở Stage05; giải thích rõ ngân sách và giới hạn, chưa tự chạy grid.

Phân tích paired errors giữa pipeline trên cùng 140 file OOF: những sample nào được sửa/làm sai, theo speaker/nhãn và T. So sánh theo file, không coi hàng nghìn frame là các mẫu kiểm định độc lập. Chênh 1–2 file phải trình bày dưới dạng số đếm, không gọi là cải thiện chắc chắn.

Pipeline thắng pilot chưa chắc là lựa chọn tối ưu trên toàn 27 cấu hình. OOF đã dùng để lựa chọn không phải test độc lập; chỉ test chính thức sau khóa model mới dùng để báo đánh giá cuối. Không tự đặt mục tiêu phải vượt 92,86% BT2 dựa vào test cũ.

7. HÌNH, PHÁT HIỆN VÀ TÁI LẬP

Hình hữu ích:
- bảng/heatmap pipeline×anchor của accuracy OOF, có số đúng/140;
- điểm từng fold để thấy chênh lệch speaker;
- confusion matrices OOF của một số so sánh đại diện, ghi rõ pipeline/anchor;
- sơ đồ/số liệu train-only của audit prior và init, likelihood trước/sau nếu khác;
- paired errors theo độ dài chuỗi, giữ tính thăm dò và không suy nhân quả từ tương quan.

Tiếp tục RESEARCH_FINDINGS.md, mục mới BT3-S04-xx, giữ lịch sử cũ. Có thể bổ sung quan sát từ confusion Stage03: /i/ recall 7/7 nhưng precision 7/11≈63,64% vì nhận nhầm thêm 4 file của/a/,/e/; ghi rõ đây chỉ là fold 0, không suy rộng sang test. Cập nhật phần đầu để phân biệt v1 lịch sử, v2 feature hiện dùng và policy model Stage04; không để header nói run chính v1 mà toàn báo cáo dùng v2. Mỗi phát hiện có trạng thái quan sát/giả thuyết/đã kiểm chứng/bị bác bỏ, sample/config/scope, số liệu, hình/bảng/run_id, giới hạn và câu dùng trong báo cáo. Giữ kết quả không cải thiện và các giả thuyết bị bác bỏ.

Giữ vài hình/bảng bằng chứng trong docs/assets BT3 theo chính sách Git, có caption tiếng Việt và nguồn run. Dữ liệu đầy đủ, effective config, fold manifest, scaler, logs, fit/EM diagnostics, cache/source hashes, environment và timings ở thư mục run riêng. Không sao chép toàn bộ model/cache vào Git, không sửa gitignore.

Orchestration có checkpoint để tiếp tục run bị gián đoạn: reuse chỉ khi config/code/feature/fold/init/policy khớp hoàn toàn, không đếm candidate thiếu dữ liệu là hoàn tất. Kiểm tra quan trọng: scaler không dùng validation, đủ OOF coverage, đúng prediction denominator, model/scaler save-load, topology/lengths. Không viết test lớn chỉ mirror code.

8. BÁO CÁO VÀ ĐIỂM DỪNG

Tạo STAGE04_PREPROCESSING_PILOT_REPORT.md trong vùng BT3 và cập nhật README, ghi:
- audit covariance: công thức bản local, policy cũ/mới, raw objective, cảnh báo và bằng chứng; phần chưa giải thích;
- initialization có thật sự ngẫu nhiên không, seed có tác dụng gì;
- protocol 4 pipelines/4 anchors/4 folds, scaler học từ đâu và policy đã khóa;
- bảng 16 pipeline×anchor đầy đủ cùng từng fold, số OOF, confusion/per-class errors, warnings/failures, runtime;
- khuyến nghị pipeline cho grid, hoặc lý do cần giữ 2 ứng viên; không chốt D/S/M tối ưu;
- phát hiện phục vụ báo cáo, hình chọn lọc, kiểm tra đã chạy, file tạo/sửa, lệnh chạy lại và artifact paths;
- ngân sách Stage05 theo số initialization THỰC SỰ khác nhau, không nhân 2 vì đổi seed khi init vẫn giống nhau.

Kết thúc bằng tóm tắt và các file tôi cần gửi ChatGPT: báo cáo Stage04, RESEARCH_FINDINGS.md, pilot_summary.csv (16 hàng cấu hình, bao gồm trạng thái lỗi), pilot_fold_metrics.csv, prior_audit.csv/init audit và khoảng 3–5 hình quan trọng. Nếu thiết kế phải đổi vì blocker, nói rõ thay đổi và không giả bảng đã hoàn thành.

Thực hiện hết Stage04 trong phạm vi này, tự xử lý lựa chọn nhỏ có thể kiểm chứng. Không chạy Stage05/grid 27, không retrain toàn train hoặc đọc waveform/test chính thức trong lượt này.
```

## Ghi chú nguồn cho bước kiểm tra covariance

Đã đối chiếu tài liệu chính thức [GMMHMM API](https://hmmlearn.readthedocs.io/en/stable/api.html#hmmlearn.hmm.GMMHMM) và [mã nguồn công khai nhánh main](https://github.com/hmmlearn/hmmlearn/blob/main/src/hmmlearn/hmm.py). Công thức trong prompt là hướng kiểm tra có căn cứ; Codex vẫn phải xác minh source phiên bản 0.3.3 đang cài, không thay thế bằng giả định rằng nhánh main giống hoàn toàn môi trường local.
