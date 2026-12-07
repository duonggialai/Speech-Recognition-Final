# Prompt Codex — BT3 Stage03: Kiểm chứng baseline GMM-HMM

Dán toàn bộ khối dưới vào Codex tại root repository Speech-Recognition-Final.

```text
Tiếp tục BT3/XLTN sau Stage02. Hãy thực sự cài đặt, kiểm tra, chạy baseline GMM-HMM bằng hmmlearn và tạo báo cáo có kết quả thật. Chỉ làm Stage03, chưa chạy grid 27 cấu hình và chưa đánh giá test chính thức.

1. BỐI CẢNH VÀ QUYỀN THỰC HIỆN

Đọc AGENTS.md áp dụng, git status, README/config/code BT3 và báo cáo Stage02 thực tế trước khi sửa. Bảo toàn mọi thay đổi có sẵn. Đề DOCX là căn cứ yêu cầu chính; các báo cáo ý tưởng chỉ tham khảo. Người dùng đã chốt dùng hmmlearn trước mắt, được tái sử dụng foundation khi phù hợp hoặc viết riêng trong BT3. Không tự cài toàn bộ EM/Viterbi lúc này.

Code/tài liệu mới thuộc assignments/bt3/; runtime artifacts theo chính sách repo ở results/bt3/stage03/<run_id>/. Không sửa WAV, split chính thức, foundation/dependency cấp repo/gitignore vượt phạm vi được phép; không sửa BT1/BT2/BT4. Không reset/checkout/commit/push trong lượt này. Kiểm tra venv và phiên bản package thực tế, không nâng dependency hàng loạt.

Train chính thức: 140 WAV/28 speaker, mỗi speaker đủ 5 nguyên âm; test: 70 WAV/14 speaker. Giữ nguyên split. Stage03 chỉ xử lý train chính thức; test không được trích feature, score hoặc dùng để điều chỉnh.

Stage02 đã báo cáo run results/bt3/stage02/stage02_delivery_20261207/, algorithm bt3-stage02-v1. Đối chiếu thực tế thay vì coi thông tin dưới là bằng chứng đã được kiểm tra lại:
- full_speech: 140 chuỗi, T min/median/max=22/40/58, tổng 5.591 frame;
- stable_third: 140 chuỗi, T=5/11/17, tổng 1.490 frame, 35 chuỗi T<9;
- full_speech có padding, stable_third lấy giữa vùng phát âm chưa padding;
- có sửa endpoint: chặn thành phần 4×noise tại 0,5×quantile90(RMS) theo cùng quy tắc cho mọi file, xử lý trường hợp train/04MHB/i;
- có nhật ký RESEARCH_FINDINGS.md và STAGE02_FIGURE_INDEX.md cần tiếp tục tích lũy.

2. KIỂM TRA ĐẦU VÀO TRƯỚC HUẤN LUYỆN

Tìm và đọc STAGE02_PREPROCESSING_MFCC_REPORT.md hoặc báo cáo Stage02 tương đương, source/config/cache index/run log. Báo cáo này có thể tồn tại local dù chưa được gửi lại ChatGPT. Không làm lại toàn bộ Stage02; xác minh những bất biến quan trọng:
- framing 400 mẫu/hop 160, Hamming, FFT 512 có đúng như tài liệu, không bị n_fft âm thầm đổi độ dài khung;
- D13/26/39 đúng block và chronology, finite, dtype, timestamps, không delta xuyên WAV;
- hiểu rõ delta-delta là hồi quy nối tiếp hay derivative bậc 2 trực tiếp và quy tắc biên;
- cache key/config/source hash hợp lệ; full_speech/stable_third không bị trộn;
- nhận diện đủ sample_id, label, speaker và provenance, bảo toàn WAV.

Đặc biệt xem lại endpoint sau khi cap ngưỡng: phát hiện được 140/140 không đồng nghĩa biên đúng. Kiểm tra ít nhất các trường hợp train/04MHB/i, tỷ lệ speech/raw cực thấp/cao và một số mẫu đủ 5 nhãn. Xem waveform/RMS/biên thực tế, nêu có nguy cơ cắt mất đuôi tiếng nói hay không. Kiểm tra hành vi đoạn im lặng/âm nền tĩnh tổng hợp: cap ngưỡng có khiến noise luôn được coi là speech không? Nếu có, ghi lỗi/giới hạn và sửa tối thiểu bằng quy tắc chung nếu cần; không tinh chỉnh riêng một file.

Nếu phải đổi feature/endpoint làm cache cũ không còn đúng, tăng phiên bản, sinh lại phần train liên quan và đối chiếu summary; giữ run cũ, ghi nguyên nhân. Không dùng lại cache khác semantics. Nếu đầu vào có blocker không thể giải quyết trong phạm vi cho phép, báo cụ thể, không giả kết quả train thành công.

3. TẠO FOLD THEO NGƯỜI NÓI

Lập/lấy fold manifest 4-fold của 28 speaker train, mỗi fold 7 speaker validation/21 speaker fit, tương ứng 35/105 WAV và 7/21 chuỗi mỗi lớp. Dùng mapping đã thống nhất nếu có và hợp lệ; nếu chưa có, tạo deterministically từ sorted speaker IDs, seed 42, lưu manifest đầy đủ. Chưa chạy cả 4 folds trong Stage03; dùng fold 0 cố định để smoke test baseline. Không lựa fold theo accuracy.

Kiểm tra speaker overlap bằng 0, validation mỗi người đủ 5 file, mỗi file xuất hiện validation đúng 1 fold trên manifest toàn bộ. Không chia ngẫu nhiên từng frame/file bỏ qua speaker.

4. BASELINE NĂM GMM-HMM

Cấu hình kiểm tra chính: full_speech, MFCC13, 3 state, 1 Gaussian/state, covariance diag, không CMN/scaler. Chọn full_speech để kiểm tra kỹ thuật ban đầu vì chuỗi dài hơn; chưa kết luận nó tối ưu so với stable_third.

Mỗi nguyên âm có model riêng, fit 21 chuỗi của lớp trong train-fold. Dùng hmmlearn.GMMHMM, xác định n_components là số state và n_mix là số Gaussian/state. Đọc docs/source đúng phiên bản cài tại môi trường nếu cần; không suy từ GaussianHMM hoặc snippets cũ.

Topology baseline left-to-right:
- startprob tập trung state đầu, cố định;
- transition chỉ self-loop hoặc state kế, state cuối self-loop;
- gán startprob_/transmat_ thật và cấu hình init_params/params để không bị khởi tạo lại ngoài ý muốn; không nhầm prior với xác suất;
- khởi điểm self-loop 0,7/next 0,3 ở state chưa cuối; học transition trên cạnh được phép nếu thư viện hỗ trợ đúng; kiểm tra mask giữ nguyên sau fit;
- dùng quy ước score chuẩn của thư viện cho phép kết thúc ở các state khả dĩ; không tuyên bố mọi chuỗi đã đi qua hết state.

Khởi tạo mean/covariance theo phân đoạn thời gian của các chuỗi train-fold khi khả thi; giải thích nếu dùng cách khác. GMM nhiều mixture có thể K-means nội bộ từng state, không dùng validation để khởi tạo. Fit dữ liệu nối với lengths chính xác, reset chuỗi ở mỗi WAV; không tạo transition giữa 2 file.

EM khởi điểm n_iter 100, tol 0,01, seed 42, tính toán ổn định số theo lựa chọn được ghi rõ. Nếu có vấn đề scale/regularization, phân tích trên train và ghi thay đổi. Đừng chọn hyperparameter dựa trên test; chưa tối ưu rộng theo validation.

5. THEO DÕI EM VÀ CHẨN ĐOÁN

Ghi mỗi iteration cho từng model: stage/run/config/fold/label/seed, log-likelihood và delta. Xác minh history của phiên bản thư viện lưu đủ hay không; nếu không đủ, dùng monitor/hook nhỏ để lưu toàn bộ ngay lúc fit.

Ghi lý do dừng riêng: tolerance/max_iter/numerical_failure/likelihood_decrease. Không dùng converged=True làm bằng chứng hội tụ duy nhất. Ghi giảm likelihood và cảnh báo số học, không xóa hoặc làm mượt để che lỗi. Lưu final score trên train để kiểm tra model sau vòng cập nhật cuối; nói rõ likelihood log ở trước/sau bước cập nhật nếu khác nhau.

Kiểm tra:
- startprob, từng hàng transition và mixture weights hợp lệ, tổng 1 trong sai số;
- các transition bị cấm vẫn 0;
- mean/covariance finite, variance > 0 và mức variance nhỏ nhất;
- state occupancy từ posterior và chẩn đoán mixture occupancy nếu khả thi;
- score/decode finite, không có model thiếu lớp hoặc hàng transition không hợp lệ.

Nếu dùng variance floor/prior/min_covar, kiểm tra hiệu lực trong bước cập nhật của phiên bản thực tế; không giả định tham số constructor tự chặn mọi suy biến. Không âm thầm sửa NaN bằng số 0 hoặc biến transition thành full matrix để fit đi tiếp. Cấu hình lỗi cần lưu trạng thái và nguyên nhân.

Nếu dễ bổ sung snapshot thật ở khởi tạo/một vài iteration/cuối cho 1 model đại diện thì lưu để dùng báo cáo sau này. Không gọi fit khởi tạo lại nhiều lần để giả snapshot hội tụ; không để phần mở rộng này chặn baseline chính.

6. NHẬN DẠNG VÀ VITERBI TRÊN VALIDATION

Với mỗi trong 35 WAV validation, cùng feature pipeline, tính Forward log-likelihood của 5 model, lấy argmax với prior lớp bằng nhau. Lưu 35 dòng prediction gồm sample_id/speaker/true/pred/correct/status/T và đủ 5 scores. Không đưa nhãn thật vào chọn model. Score/frame có thể thêm để chẩn đoán; nó không đổi argmax của cùng 1 file.

Tính accuracy đúng/35, confusion matrix5×5 và per-class recall. File lỗi vẫn nằm trong mẫu số và bảng; không chỉ báo kết quả trên file thành công. Đây là kết quả validation của 1 fold baseline, không phải test accuracy, CV 4-fold đầy đủ hoặc cấu hình tối ưu.

Lấy 5 validation WAV không lặp, ngẫu nhiên seed 42 từ danh sách sorted, lưu lựa chọn trước khi xem đúng/sai. Decode bằng Viterbi trên model đã dự đoán, kể cả sai. Không thay mẫu để đủ mỗi nguyên âm hoặc để toàn đúng. Hình gồm waveform/MFCC/state path, trục thời gian về WAV nguồn, nhãn thật/dự đoán/status. Kiểm tra path dàiT và transition hợp lệ. Forward score khác Viterbi path score; không gắn nhãn chúng như cùng một đại lượng. Các state là biến ẩn, không tự gọi S1=lặng/S2=nguyên âm/S3=lặng.

7. KIỂM TRA CẤU HÌNH LỚN VÀ ĐO THỜI GIAN

Sau baseline chạy được, smoke test riêng trên cùng fold 0: full_speech, D39/S5/M3. Mục đích là kiểm tra code nhiều mixture, covariance, initialization, EM và khả năng fit, không chọn mô hình tối ưu giữa hai run.

Nếu cấu hình lớn lỗi, lưu chẩn đoán và xử lý lỗi cài đặt trong phạm vi này. Phân biệt lỗi thuật toán, thiếu dữ liệu, khởi tạo kém và chạm giới hạn vòng. Không đổi feature/scaler/seed tùy từng lớp để đạt accuracy đẹp. Không chạy grid 27 hoặc pilot tiền xử lý mở rộng ở đây.

Ghi runtime/iteration/memory nếu đo được, theo lớp và toàn hệ thống; nói rõ CPU/process/thread thực tế. Dựa trên số đo để ước lượng ngân sách 540 fit cho grid 4-fold 1 khởi tạo hoặc 1.080 fit cho 2 khởi tạo, nhấn mạnh cấu hình lớn/nhỏ có thời gian khác nhau. Không dùng GPU làm điều kiện cho hmmlearn.

8. TÁI LẬP, LƯU MODEL VÀ KIỂM TRA QUAN TRỌNG

Lưu model bundle baseline kèm label order, feature/endpoint config hoặc hash, region, fold manifest, seed, phiên bản thư viện và code revision. Nạp lại và xác minh score/prediction/path tái tạo trong tolerance phù hợp.

Chạy kiểm tra có ý nghĩa cho: speaker separation, boundaries/lengths của multi-sequence fit, topology mask sau fit, scores/decode, số prediction, save/load. Khi khả thi đối chiếu score ghép cùng lengths bằng tổng score từng chuỗi để phát hiện nối sai. Thêm fixture nhỏ nếu cần, không viết bộ test lớn chỉ mirror implementation.

Dùng entry point riêng BT3 phù hợp repo, ví dụ python -m assignments.bt3.stage03.run --project-root . --fold 0. Thực sự chạy bằng interpreter trong venv đã kiểm tra. Chạy lại phần cần thiết để xác minh; tránh lặp toàn bộ train nhiều lần khi không có thay đổi hay nghi vấn mới.

Output mỗi run gồm config nguồn/hiệu lực, folds, environment, fit status, EM history, models, diagnostics, validation predictions/scores/metrics/confusion matrix, Viterbi selections/paths, timing và figures. Không ghi đè run cũ, không cache scaler học trên validation.

9. LƯU PHÁT HIỆN VÀ BÁO CÁO

Tiếp tục RESEARCH_FINDINGS.md, giữ nguyên ID cũ và bổ sung bằng chứng/trạng thái mới; mục mới dùng BT3-S03-xx. Ghi quan sát đáng chú ý, thử nghiệm không cải thiện, lỗi numerical/occupancy, diễn biến EM và khác biệt giữa fit thành công với nhận dạng tốt. Không gán ý nghĩa khoa học khi chưa có bằng chứng.

Mỗi phát hiện phải có phạm vi train/validation, sample/config, số liệu, run_id, đường dẫn bảng/hình, giải thích/giới hạn và câu có thể dùng cho báo cáo. Lưu vài hình/tables chọn lọc trong docs/assets được phép theo dõi của BT3, có caption tiếng Việt và chỉ nguồn run; không thay gitignore hoặc chép toàn bộ model/cache vào Git.

Tạo STAGE03_GMMHMM_BASELINE_REPORT.md ở vùng BT3 phù hợp và cập nhật README. Báo cáo gồm:
- kết quả kiểm tra lại Stage02, đặc biệt framing/delta/endpoint; phần chưa xác minh;
- mapping code nền/module mới và môi trường;
- fold 0 speakers/file counts, cấu hình và topology/init/EM thực tế;
- kết quả baseline thật, 5 EM curves, diagnostics, 35 prediction và confusion matrix;
- 5 Viterbi validation và xác minh save/load;
- kết quả smoke test 39/5/3, lỗi/cảnh báo, runtime và ước lượng grid;
- phát hiện đáng đưa vào báo cáo, file tạo/sửa, lệnh chạy và đường dẫn artifact;
- kết luận sẵn sàng Stage04 pilot hay còn blocker. Chưa chốt cấu hình tối ưu hoặc test accuracy.

Kết thúc bằng tóm tắt ngắn và liệt kê file tôi cần gửi lại ChatGPT: báo cáo Stage03, nhật ký phát hiện, bảng fit/diagnostics/metrics và khoảng 3–5 hình EM/Viterbi quan trọng. Nếu báo cáo Stage02 chưa được gửi trước thì liệt kê nó nữa. Không dán toàn bộ log/cache vào câu trả lời.

Tự xử lý các lựa chọn nhỏ trong phạm vi được giao; không hỏi xác nhận liên tục. Dừng ở Stage03 sau khi đã chạy và báo cáo kết quả thật, không tự chuyển sang pilot/grid/test chính thức.
```
