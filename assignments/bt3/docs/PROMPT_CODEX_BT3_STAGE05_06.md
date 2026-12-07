# Prompt Codex — BT3 Stage05–06: Grid, retrain và test trong một lượt

Ngày chuẩn bị: 08/12/2026. Prompt này thay thế prompt Stage05 riêng. Dán toàn bộ khối dưới vào Codex tại root repository Speech-Recognition-Final. Nếu grid đã chạy một phần, kiểm tra checkpoint và tiếp tục phần còn thiếu khi provenance khớp; không chạy hai prompt song song.

```text
Tiếp tục BT3/XLTN sau Stage04. Người dùng yêu cầu GỘP STAGE05 VÀ STAGE06 TRONG MỘT LƯỢT. Hãy thực sự cài đặt và chạy liền mạch: grid 27 cấu hình bằng 4-fold theo speaker -> tự chọn và khóa cấu hình bằng CV -> retrain 5 model mới trên toàn 140 train -> lưu/nạp kiểm tra -> chấm 70 file test -> xuất metrics/confusion, EM và 5 Viterbi test, nhật ký và báo cáo. Tổng chuẩn 540 fit CV + 5 fit retrain=545 fit. Không dừng chờ người dùng xem báo cáo giữa hai stage. Chỉ dừng sớm nếu có blocker thực sự không thể giải quyết trong phạm vi được giao; không tự tạo một bước xin phê duyệt trước test.

1. ĐỌC HIỆN TRẠNG VÀ GIỮ PHẠM VI

Đọc AGENTS.md áp dụng, git status, README BT3, báo cáo/source/config/protocol Stage03–04 và RESEARCH_FINDINGS.md. Đề DOCX là căn cứ yêu cầu chính; báo cáo ý tưởng cũ chỉ tham khảo. Người dùng đã chốt dùng hmmlearn; được tái sử dụng module phù hợp hoặc viết phần riêng trong BT3. Không tự cài lại lõi EM/Viterbi.

Sửa code/tài liệu trong assignments/bt3/ theo quy định repo; runtime artifacts dưới results/bt3/, đề xuất một run cha results/bt3/stage05_06/<run_id>/ với các phần cv/, retrain/, test/. Có thể dùng đường dẫn stage05/stage06 riêng theo cấu trúc hiện tại nếu liên kết run/config/model-selection lock rõ ràng. Bảo toàn các thay đổi hiện hữu, không reset/checkout/commit/push. Không sửa WAV, split chính thức, gitignore, foundation/dependency cấp repo vượt phạm vi; không ảnh hưởng BT1/BT2/BT4. Vấn đề gitignore có sẵn trong lịch sử branch không thuộc nhiệm vụ này.

Dùng .venv đã hoạt động ở Stage04, kiểm tra interpreter và phiên bản thực tế. Không tạo môi trường/cài lại dependency khi không cần.

Trong pha CV chỉ dùng 140 WAV TRAIN chính thức/28 speaker. Test có 70 WAV/14 speaker theo manifest được cung cấp, giữ nguyên split. Chỉ bắt đầu trích feature/chấm test SAU KHI đã khóa cấu hình từ CV và retrain/lưu/nạp thành công model cuối. Test không được dùng chọn cấu hình, seed, threshold, endpoint, policy covariance hoặc số vòng. Đọc metadata manifest để kiểm tra split và chọn trước danh sách 5 mẫu Viterbi được phép.

2. NHỮNG QUYẾT ĐỊNH ĐÃ CHỐT TỪ STAGE04

Chọn P0 làm pipeline chính:
- full_speech có padding như config feature bt3-stage02-v2;
- không StandardScaler, không CMN/CMVN theo WAV, không thay bằng vector MFCC trung bình;
- giữ nguyên framing 400/hop 160/Hamming/FFT 512, HTK Mel 40, log tự nhiên, DCT-II ortho, C0–C12 và cách tính delta/delta-delta hiện tại;
- endpoint guard và biên vùng như v2; không mở lại tìm ngưỡng endpoint trong Stage05;
- covariance diag, cập nhật neutral ML theo source hmmlearn 0.3.3 đã được Stage04 xác minh;
- temporal/C0-quantile initialization hiện tại là deterministic, một khởi tạo thật; random_state 42 chỉ giữ metadata/API, không nhân đôi bằng seed 2026.

Giữ nguyên 4-fold manifest từ stage03_final_20261207 mà Stage04 đã dùng. Mỗi fold có 21 speaker/105 WAV fit và 7 speaker/35 WAV validation, đủ 21/7 chuỗi mỗi lớp. Mọi cấu hình dùng cùng folds; mỗi sample_id OOF đúng 1 lần.

Bằng chứng Stage04 ở results/bt3/stage04/pilot_20261208/:
P0 OOF đúng 125/128/130/127 trên 140 theo anchors 13/3/1,13/3/2,39/3/1,39/3/2; trung bình 91,07%. P1 stable_third đạt 122/118/119/119, trung bình 85,36%. Scaled/unscaled tương ứng có cùng nhãn. Đây chỉ là pilot dùng để chọn pipeline, không chốt D/S/M tối ưu hoặc test accuracy.

Đối chiếu provenance/source thực tế trước khi kế thừa. Không tạo pipeline thứ hai hoặc mở lại scaler chỉ vì một ô grid chưa đạt accuracy mong muốn.

3. PROTOCOL GRID PHẢI ĐƯỢC LƯU TRƯỚC KHI CHẠY

Lưới đầy đủ:
  D in {13,26,39}; S in {3,4,5}; M in {1,2,3}.
Tổng 27 cấu hình×4 folds×5 lớp=540 fit, 108 job mỗi job là một hệ 5 model của một cấu hình/fold. Không thêm nhiều seed hình thức hoặc chọn state/mix riêng từng lớp.

D13=[static13], D26=[static13,delta13], D39=[static13,delta13,delta-delta13]. Giữ X[T,D], ranh giới WAV và lengths, không lặp frame để đủ state, không bỏ file ngắn. Cache Stage02 v2 chỉ được reuse khi SHA/config/version/region khớp. Không đổi chuẩn MFCC giữa các D.

HMM left-to-right, start state đầu cố định, chỉ self-loop/state kế, state cuối self-loop; học transition trên mask hợp lệ. Giữ init_params/params đúng logic đã kiểm tra, không để hmmlearn tự khởi tạo lại. Forward score dùng quy ước kết thúc hiện tại, không tự ép đến state cuối. Giữ covariance/mean/mixture initialization đã kiểm tra, ghi rõ floor 0,05 CHỈ ở khởi tạo trong đơn vị feature gốc, không gọi nó là floor mỗi M-step.

Giữ neutral ML của Stage04: means_weight=0, diag prior/weight theo source local đã xác minh (alpha=-1,5,beta=0 trong implementation hiện tại), ghi tham số thực tế sau initialization/broadcast. Không thay lại prior Stage03 hoặc vá covariance riêng cho một candidate đang thua.

EM dùng implementation='log', tol=0,01, n_iter=300 CHUNG cho toàn grid. Tăng cap từ 100 lên 300 vì audit neutral 39/5/3 đã có /u/ chạm 100 mà delta vẫn dương; không phải để tối ưu accuracy. Các model đạt tolerance sớm vẫn dừng sớm. Không đổi cap/tolerance theo từng lớp sau khi nhìn validation.

Lưu protocol/config hiệu lực, fold manifest, feature/model versions, initialization rule, policy lỗi/cảnh báo, tiêu chí chọn và source hashes trước chạy. Giữ lịch sử Stage04.

Chạy grid mới với protocol này; không cần tái dùng checkpoint HMM từ Stage04 có cap/fingerprint khác. Được reuse raw feature cache đúng provenance. Không làm lại audit prior/seed hoặc EDA khi source không đổi và không có nghi vấn mới.

4. ORCHESTRATION, CHECKPOINT VÀ KIỂM TRA

Viết module/entry point Stage05 phù hợp cấu trúc BT3, tái sử dụng model/training/scoring đã kiểm tra. Có thể tham khảo orchestration Stage04; tránh sao chép nguyên nhiều phiên bản pipeline làm mất nhất quán.

Kiểm tra trước khi launch: đủ140 file train, speaker separation, D blocks, lengths, hyperparameter enumeration đúng 27 và model shapes cho D26/M3/S4/S5. Smoke một job mới nếu cần rồi tiếp tục tự động khi đúng; smoke được tính vào grid chỉ khi fingerprint hoàn toàn khớp. Không chọn fold smoke theo accuracy.

Checkpoint từng config/fold, fingerprint gồm protocol/source model+feature, data/cache hash, fold manifest, môi trường, D/S/M, init và covariance policy. Resume chỉ reuse job có fingerprint khớp hoàn toàn và đủ model/predictions/diagnostics. Không giữ job từ code cũ rồi ghép với job code mới như một run thống nhất.

Giới hạn song song theo CPU/RAM thực tế nếu có; kiểm soát thread oversubscription, ghi runtime/thread/process. Không yêu cầu GPU, không đổi implementation log sang scaling giữa run để chạy nhanh. Có tiến độ và lưu lỗi theo job để một job hỏng không làm mất những job đã hoàn tất.

5. CHẨN ĐOÁN FIT VÀ CHÍNH SÁCH HỢP LỆ

Mỗi trong 540 model cần có EM history đầy đủ, n_iter, stop_reason, runtime, raw delta, final train score sau M-step, min covariance/weight, state/mixture occupancy và warnings. Giữ labels start/transition/weights/covariance shapes rõ.

Kiểm tra covariance finite>0, mean/score finite, probability sums, transition mask và ranh giới chuỗi. Phân biệt component occupancy nhỏ với component chết; không tự đặt ngưỡng loại sau khi nhìn accuracy. Không âm thầm thay NaN/Inf bằng 0 hoặc cho phép transition bị cấm để model fit được.

Kế thừa cờ warning đã định nghĩa ở Stage04: raw likelihood tổng giảm dưới −0,01 ở bất kỳ iteration hoặc chạm max_iter. Ghi cả min delta, delta/frame, số lần giảm để phân tích; không nâng ngưỡng sau khi thấy kết quả. Tiny numerical decrease phải giữ log, không làm mượt.

Tách fit_valid, fit_warning, stop_reason, candidate_complete, model_selection_eligible:
- Lỗi numerical/exception, covariance không dương, topology/probabilities sai hoặc score không hữu hạn là fit_invalid.
- Một fold thiếu một class model hợp lệ không được score bằng 4 model còn lại như hệ 5 lớp đầy đủ.
- Candidate đủ 4 folds/140 OOF unique nhưng có prediction lỗi vẫn phải giữ đầy đủ dòng và mẫu số; không được coi là eligible để chọn mô hình cuối khi còn lỗi chưa khắc phục.
- Giảm raw likelihood dưới −0,01 trong chế độ neutral là cảnh báo cần điều tra; candidate này chưa eligible nếu chưa có giải thích/khắc phục được kiểm chứng. Không coi prior cũ là lý do cho neutral.
- Chạm 300 vòng nhưng số học/model/prediction hợp lệ là max_iter warning, không tự gọi divergence; vẫn có thể eligible với giới hạn ngân sách huấn luyện đã khóa, nhưng phải báo rõ nếu cấu hình được chọn có warning này, không tuyên bố mọi model đã hội tụ.

Chính sách trên phải được ghi trước grid. Không thay fit_valid/eligible chỉ để chọn candidate có accuracy cao. Nếu cần sửa lỗi chung, lưu run cũ, tăng version/protocol rồi chạy lại phần cần thiết nhất quán. Nếu muốn thêm variance floor/prior do suy biến, đánh giá train-only và ghi thay đổi áp dụng chung; không silently patch riêng từng cấu hình rồi so chúng dưới cùng config. Nếu không có candidate eligible, báo blocker cụ thể và chưa tạo khóa lựa chọn giả.

6. DỰ ĐOÁN OOF VÀ BẢNG27 CẤU HÌNH

Mỗi config/fold score đủ 35 validation WAV bằng cả 5 model, Forward log-likelihood + argmax, prior lớp bằng nhau. Không đưa nhãn thật vào quyết định. Lưu sample_id/speaker/fold/D/S/M/T/true/pred/correct/status cùng 5 scores.

Một candidate hoàn tất có 140 OOF sample_id unique, 35 mỗi fold, 28 mỗi nhãn; mỗi file validation đúng 1 lần. Khi hoàn tất toàn grid có 3.780 dòng OOF và 18.900 score, không coi chúng là 3.780 mẫu độc lập vì cùng 140 WAV lặp giữa các cấu hình.

Xuất bảng 27 hàng gồm D/S/M, đúng/tổng, accuracy OOF gộp, mean/std fold, fold counts, per-class recall/precision, số lỗi/warnings/max_iter, fit/elapsed time, min variance/occupancy, complete/eligible và lý do. Candidate lỗi vẫn có hàng; không tính mean trên folds còn lại rồi coi là đủ.

Không so raw train likelihood giữa D13/26/39 để lựa chọn, không so độ cao các đường EM của lớp khác nhau như chất lượng phân loại. Dùng confusion matrix 5×5 gộp OOF cùng label order nhất quán và thêm bảng lỗi ngoài ma trận nếu thiếu prediction; mẫu số vẫn đầy đủ.

7. QUY TẮC CHỌN VÀ KHÓA CẤU HÌNH

Trong các candidate eligible, xếp theo:
1) accuracy OOF gộp cao nhất, tương đương số đúng/140;
2) nếu hòa số đúng, độ lệch chuẩn accuracy 4 folds thấp hơn;
3) nếu tiếp tục hòa, ít tham số tự do hơn với cùng topology/covariance;
4) cuối cùng thứ tự tuple(D,S,M) tăng dần.

Ghi cách tính std(ddof) và tolerance so sánh float trước chạy. Số tham số emission diag=S*(2*D*M+M-1), cộng transition/start thực sự được học để báo độ phức tạp. Start cố định không có tham số tự do; các hàng self/next có 1 tham số, hàng cuối fixed có 0 theo thiết kế hiện tại. Không đánh đồng số Gaussian với số tham số.

Báo top candidates và chênh lệch số file, không gọi chênh 1 file là cải thiện chắc chắn. Chỉ có 140 file/28 speaker, không dùng hàng nghìn frame làm mẫu độc lập để tuyên bố significance. Không đổi tie-break hoặc chọn cấu hình khác vì train likelihood/đường EM đẹp hơn sau khi xem bảng.

Tạo best_config.yaml/json và MODEL_SELECTION_LOCK.json, ghi:
- D/S/M và toàn pipeline P0/feature/endpoint/covariance/init/EM policy;
- fold manifest hash, config/source hashes, label order, package versions, validation criterion và bảng xếp hạng;
- n_correct/140, fold metrics và warning của cấu hình được chọn;
- trạng thái selected_by_train_cv, test_evaluated=false, retrained_on_full_train=false.

Ngay sau khi ghi và kiểm tra MODEL_SELECTION_LOCK, TỰ ĐỘNG chuyển sang retrain toàn 140 train và test theo các phần 10–12 dưới đây, không dừng ở báo cáo CV. Không lấy bộ model của fold tốt nhất làm model cuối. OOF dùng chọn pipeline/hyperparameters là validation để lựa chọn, không phải test độc lập. Các flag false trong lock ghi trạng thái TẠI THỜI ĐIỂM chọn; giữ lock bất biến và hash của nó, lưu kết quả retrain/test vào FINAL_RUN_MANIFEST riêng.

8. HÌNH VÀ PHÁT HIỆN PHỤC VỤ BÁO CÁO

Sinh 3 heatmap S×M tương ứng D13/26/39, cùng color scale, ghi số đúng/140 hoặc %, đánh dấu candidate lỗi/không eligible. Thêm hình từng fold của nhóm đầu, OOF confusion của candidate được chọn và bảng trade-off accuracy/độ phức tạp/runtime.

Có thể vẽ 5 EM curves của candidate được chọn ở fold 0 cố định để minh họa, ghi rõ đó là CV fold 0 với 21 chuỗi/lớp, chưa phải retrain toàn train. Không chọn riêng fold có accuracy đẹp nhất. Curves retrain và 5 Viterbi TEST phải được sinh sau retrain/test trong CÙNG LƯỢT này. Phân biệt hình CV với hình của model cuối.

Tiếp tục RESEARCH_FINDINGS.md với BT3-S05-xx, giữ ID/lịch sử cũ; cập nhật header run/model policy hiện dùng. Ưu tiên lưu các quan sát thực tế như:
- D26 nằm giữa D13/D39 về accuracy hay không;
- tăng M/S có luôn cải thiện không;
- cấu hình đơn giản có thể ngang/vượt phức tạp, lỗi thay đổi theo speaker;
- variance/occupancy/max_iter ở các candidate lớn;
- trường hợp kết quả trái kỳ vọng hoặc khác pilot ở vùng hyperparameter chưa thử.
Các câu trên là câu hỏi khảo sát, không phải kết luận đã có. Mỗi phát hiện cần số liệu/run/config, hình/bảng, phạm vi OOF, trạng thái và giới hạn. Không sửa model dựa riêng vào một ví dụ OOF sau grid mà vẫn gọi đó là config đã khóa.

Giữ vài hình/bảng chọn lọc trong docs/assets BT3 có caption tiếng Việt và nguồn run; artifact đầy đủ trong results. Không đưa toàn bộ checkpoint/cache vào Git và không sửa gitignore. Nếu kết luận khác phát hiện cũ, thêm bằng chứng/trạng thái mới thay vì xóa lịch sử.

9. KIỂM TRA CV VÀ BÁO CÁO TRUNG GIAN — KHÔNG PHẢI ĐIỂM DỪNG

Chạy các kiểm tra cần thiết: enumeration 27, folds/speaker, cache provenance, D26 blocks, topology/lengths, numeric validity, OOF completeness, recompute metrics/tie-break từ prediction CSV, selected config consistency, save-load score của model được chọn và checkpoint resume. Tận dụng verification Stage04 nhưng kiểm tra đúng assumptions của Stage05; không viết bộ test lớn mirror code.

Chuẩn bị lệnh chạy/verify trong README; thực sự chạy bằng .venv. Ghi lệnh chính xác và số job/model thực fit/reuse/fail, không khẳng định hoàn tất grid khi còn candidate thiếu.

Tạo STAGE05_GRID_SEARCH_REPORT.md ở vùng BT3 phù hợp, gồm:
- protocol đã khóa, vì sao cap 300 và initialization một lần;
- bảng đủ 27 cấu hình và từng fold, failure/warning/max_iter, timing;
- candidate được chọn, tie-break, chênh số file với nhóm đầu và giới hạn;
- hình chọn lọc, findings, kiểm tra đã chạy và khả năng tái lập;
- file tạo/sửa, code/config/data provenance, đường dẫn artifacts;
- nội dung MODEL_SELECTION_LOCK và liên kết tới pha retrain/test tiếp theo. Đây là báo cáo trung gian, ghi xong tiếp tục thực hiện.

Output tối thiểu trong run: effective config/protocol, folds, environment/source hashes, jobs, grid_summary.csv(27 hàng), grid_fold_metrics.csv, grid_predictions.csv, grid_fit_status.csv, grid_diagnostics.csv, em_history.csv, confusion matrices/per-class metrics, timing, verification, best config/model-selection lock, figures và log.

Giữ báo cáo CV cùng bảng/hình làm bằng chứng; chưa trả lời kết thúc hoặc yêu cầu người dùng gửi báo cáo lúc này. Tiếp tục các bước dưới.

10. RETRAIN MODEL CUỐI TRÊN TOÀN BỘ TRAIN

Sau khi đủ bảng27 cấu hình, chọn được candidate eligible và kiểm tra lock/config khớp bảng xếp hạng:
- Đóng băng pipeline P0, D/S/M, endpoint/feature v2, neutral covariance, topology/init, label order, EM cap 300/tol0,01/log. Dùng đúng chính sách đã đánh giá CV.
- Khởi tạo 5 GMM-HMM MỚI từ 140 file train, mỗi model học 28 chuỗi của nguyên âm tương ứng. Không warm-start từ fold tốt nhất hoặc chọn 5 class model từ những fold khác nhau.
- Cache feature train v2 có thể reuse nếu khớp SHA/config; giữ lengths và ranh giới chuỗi. Không dùng feature test ở bất kỳ bước fit/khởi tạo nào.
- Ghi EM history toàn bộ iteration của mỗi model cuối, final train score sau M-step, min variance/occupancy, probability/topology checks, warnings và lý do dừng theo policy đã khóa.
- Max_iter warning được báo trung thực theo policy, không gọi là đã hội tụ. Numeric invalid/NaN/covariance không dương/topology sai là blocker, chưa score test. Nếu cần thay đổi thuật toán/policy có ảnh hưởng model, đánh giá lại trên train/CV và tạo lock mới TRƯỚC khi mở test; không vá riêng model cuối rồi coi nó là cấu hình đã được CV.
- Lưu model bundle gồm 5 model + toàn bộ preprocessing/config/label order + nguồn dữ liệu train + environment/source hashes + MODEL_SELECTION_LOCK hash. Lưu model parameters để kiểm tra được, không chỉ lưu tên cấu hình.
- Nạp bundle từ đĩa trong đường inference và kiểm tra score/pred/path trên vài chuỗi TRAIN đã chọn có seed, không dùng test cho smoke này. Score trước/sau nạp phải khớp trong tolerance và label/path giống nhau. Lưu verification thực tế.
- Vẽ 5 đường EM của model RETRAIN cuối, trục iteration và train log likelihood, chú thích dùng 28 chuỗi/lớp. Không nhầm với EM của CV 21 chuỗi/lớp. Giữ cảnh báo/điểm giảm nếu có, không làm mượt để che lỗi.

Nếu đã có hook snapshot GMM thật, có thể lưu khởi tạo/một số iteration/cuối của 1 model đại diện trong chính lần retrain để phục vụ báo cáo. Phần này tùy chọn, không được cản các sản phẩm chính; không gọi fit khởi tạo lại để giả snapshot hội tụ.

11. TEST CHÍNH THỨC VÀ 5 MẪU VITERBI

Đây là hành động đã được người dùng cho phép trong lượt gộp. Tự thực hiện sau khi model cuối hợp lệ; không hỏi xin phê duyệt thêm.

Trước dự đoán test:
- Xác minh lock và bundle hash, lưu bằng chứng retrain hoàn tất, model config và inference config khớp.
- Từ manifest test đã sorted theo sample_id, chọn ngẫu nhiên 5 file không lặp bằng seed 42, ghi viterbi_selection.csv trước khi xem dự đoán/đúng-sai. Đây là 5 file ngẫu nhiên, không ép mỗi nguyên âm một file.

Inference:
- Nạp model bundle đã lưu, áp dụng đúng endpoint/feature/D đã khóa cho từng WAV test. Không fit bất cứ tham số nào trong inference.
- Feature/scoring không được biết nhãn thật; nhãn từ tên file chỉ dùng đối chiếu ở bước evaluate. Tính Forward score bằng cả 5 model rồi argmax theo label order cố định/prior lớp bằng nhau.
- Đánh giá đủ 70 WAV, mỗi file có 1 dòng true/pred/correct/status/T và 5 score. Sample_id phải duy nhất, giữ speaker/split/path tương đối/provenance. Không thử toàn 27 model trên test để chọn model thắng.
- Nếu file không đọc được, endpoint không phát hiện hoặc score không hợp lệ: giữ dòng lỗi và tính sai trong mẫu số 70. Không tự thay threshold theo test, không bỏ file hoặc âm thầm fallback toàn WAV. Điều tra lỗi thực thi độc lập với nhãn khi khả thi; nếu cần thay thuật toán đã khóa dựa trên quan sát test, báo giới hạn thay vì tạo kết quả test mới được gọi là độc lập.
- Accuracy=số đúng/70; xuất n_expected/n_success/n_failed/n_correct/n_incorrect và precision/recall theo lớp. Confusion 5×5 hàng thật/cột dự đoán, label order a/e/i/o/u. Khi có failed prediction, báo riêng ngoài ma trận: tổng ma trận=n_success, cộng n_failed=70, diagonal=n_correct. Không để ma trận làm mất mẫu lỗi.
- Highlight tất cả lớp đồng hạng có số đúng cao nhất, lớp có tổng sai cao nhất (tính cả failed của lớp nếu có), cặp nhầm lẫn có hướng lớn nhất ngoài đường chéo. Nếu không có lỗi, không tạo cặp nhầm giả. Có bảng đúng/sai từng file và confusion CSV để kiểm tra.

Viterbi:
- Decode 5 file đã chọn bằng MODEL ĐÃ DỰ ĐOÁN, kể cả dự đoán sai; không chọn model nhãn thật để vẽ đường đẹp hơn.
- Mỗi hình có waveform, MFCC theo thời gian và state path bậc thang; ghi sample_id, true/pred, đúng/sai, model D/S/M. Trục thời gian phải quy về WAV gốc bằng endpoint offset và frame center; path đúng T frame, transition hợp lệ.
- Ghi colorbar/thang màu MFCC, phân biệt Forward log-likelihood với Viterbi path score, state index nhất quán 0-based/1-based. Không tự gán S1=lặng hoặc mỗi state là một nguyên âm.
- Lưu viterbi_selection.csv, viterbi_paths.csv hoặc npz đủ state/timestamp/path_score cho 5 mẫu và 5 hình. Không thay mẫu chỉ vì sai. Nếu mẫu đã chọn gặp lỗi kỹ thuật khiến không decode được, ghi rõ và không bịa path; báo sản phẩm chưa đủ thay vì thay mẫu âm thầm.

Lưu test_metrics.json, test_predictions.csv, test_scores.csv, confusion_matrix.csv/png, test_processing_status.csv, feature provenance, selection/paths, timing và log. Test cache nếu có phải tách split và đúng config; không được đưa vào CV/retrain khi resume.

Sau test chỉ phân tích để giải thích kết quả/giới hạn. Không quay lại chỉnh D/S/M/seed/endpoint/prior/init để test accuracy đẹp hơn. Nếu lặp inference nhằm xác minh cùng bundle, lưu đó là verification của CÙNG model và cùng prediction, không chọn giữa nhiều kết quả.

12. BÀN GIAO HOÀN CHỈNH, PHÁT HIỆN VÀ ĐIỂM DỪNG

Tiếp tục RESEARCH_FINDINGS.md với các mục Stage05/Stage06 có run/config/bằng chứng, giữ lịch sử. Đánh dấu rõ phát hiện từ train/CV hay test, quan sát hay giả thuyết; ghi cả kết quả không như kỳ vọng. Các phát hiện từ test dùng để thảo luận, không dùng tuning.

Tạo STAGE06_FINAL_EVALUATION_REPORT.md và một báo cáo tổng hợp STAGE05_06_FINAL_REPORT.md có thể đọc độc lập, gồm:
- pipeline cuối và lý do chọn P0 từ pilot;
- bảng 27 cấu hình CV hoặc link/bảng tóm tắt cùng top candidates/tie-break;
- cấu hình đã khóa, policy covariance/init/EM, hash lock và giới hạn CV đã dùng lựa chọn;
- retrain 140 file, 28 chuỗi/lớp, 5 model mới,5 EM curves và warnings thật;
- test đúng/tổng 70, số lỗi xử lý, confusion có highlight, precision/recall và các lỗi tiêu biểu;
- 5 mẫu Viterbi ngẫu nhiên, cách chọn và giải thích đường state;
- những phát hiện đáng trình bày, phân biệt bằng chứng và giả thuyết;
- môi trường, source/config/data provenance, timing, kiểm tra tái lập, file tạo/sửa và đường dẫn artifacts;
- bảng nghiệm thu đủ sản phẩm hoặc blocker cụ thể, không tuyên bố hoàn thành nếu số liệu/hình quan trọng còn thiếu.

Nếu so BT1/BT2, chỉ dùng số liệu gốc có sẵn đáng tin và cùng split, ghi rõ khác protocol chọn cấu hình; không suy chênh lệch là lợi ích riêng của HMM khi preprocessing cũng khác. Không đặt mục tiêu phải vượt accuracy cũ để đổi model sau test.

Tạo FINAL_RUN_MANIFEST.json liên kết run cha/CV/retrain/test, MODEL_SELECTION_LOCK hash, bundle hash, metrics/artifacts và trạng thái thực tế. Giữ nguyên lock có flag false tại thời điểm lựa chọn; manifest cuối ghi retrained_on_full_train/test_evaluated/completed đúng theo thực tế. Không sửa lock sau test để làm mất dấu thứ tự.

README phải có:
- lệnh chạy liền mạch grid->lock->retrain->test bằng .venv;
- checkpoint/resume đúng provenance, không train lại khi đã có job hợp lệ;
- lệnh inference/evaluate riêng dùng bundle đã lưu, không cần fit và không bắt buộc có train data để suy luận;
- hướng dẫn chạy lại từ terminal mới trên Windows, label mapping và các đầu ra.
Có thể dùng wrapper gọi stage05 và stage06 hoặc một CLI điều phối chung; không cần gộp toàn bộ code vào một file.

Kiểm tra các bất biến cần thiết: CV không dùng test, train/test speaker separation, model-selection lock tạo trước test, 5 model retrain đủ 28 chuỗi/lớp, bundle save-load, inference không gọi fit, 70 dòng prediction/mẫu số, confusion sums, 5 sample/path/timestamp, config/hash consistency và bảng số liệu báo cáo khớp CSV. Sinh lại hình từ dữ liệu đã lưu khi chỉ sửa trình bày; không huấn luyện/test model khác để sửa ảnh.

Chọn ít hình/bảng đủ dùng cho báo cáo vào docs/assets theo chính sách repo, caption tiếng Việt và nguồn run; không đưa cả model/cache lớn vào Git hoặc tự sửa gitignore. Không gửi email/chia sẻ/nộp bài trong nhiệm vụ này.

Kết thúc CHỈ SAU KHI cả Stage05 và Stage06 đã thực sự chạy và báo cáo, hoặc có blocker không thể giải quyết trong phạm vi được phép. Không dừng sau bảng grid để xin xác nhận. Câu trả lời cuối nêu D/S/M được chọn, CV đúng/140, test đúng/70, fit warnings/failures và liệt kê file tôi gửi lại ChatGPT:
- STAGE05_06_FINAL_REPORT.md, RESEARCH_FINDINGS.md;
- grid_summary.csv, grid_fold_metrics.csv, best_config và MODEL_SELECTION_LOCK.json;
- test_metrics.json, test_predictions.csv, confusion_matrix.csv, FINAL_RUN_MANIFEST.json;
- diagnostics/fit_status nếu có warnings, 5 EM curves cuối, confusion và 5 Viterbi test.
Không dán toàn bộ log/cache/model vào câu trả lời. Thực hiện tự chủ những lựa chọn nhỏ đã được cho phép; không tự mở thêm vòng tối ưu sau test.
```
