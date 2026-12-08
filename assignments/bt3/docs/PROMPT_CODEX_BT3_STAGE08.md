# Prompt Codex — BT3 Stage08: Khảo sát cơ chế, nghịch lý và lỗi nhận dạng

Dán khối dưới vào Codex tại root Speech-Recognition-Final. Đây là nghiên cứu bổ sung sau khi kết quả chính đã khóa, không thay thế kết quả Stage05–06.

```text
Tiếp tục BT3/XLTN. Người dùng muốn giải thích sâu có bằng chứng: vì sao 26/5/1 đứng đầu, vì sao model lớn có thể kém hơn, vì sao ba test sai và các nghịch lý thú vị khác. Hãy thực sự chạy một đợt nghiên cứu có đối chứng, không chỉ viết các lý do chung như “overfitting” rồi coi là đã chứng minh.

1. PHẠM VI VÀ NGUYÊN TẮC

Đọc AGENTS.md, git status, README, báo cáo/config/source Stage03–07 và RESEARCH_FINDINGS.md. Sửa trong assignments/bt3/ theo ownership; runtime artifacts ở results/bt3/stage08/<run_id>/. Bảo toàn thay đổi hiện hữu. Không sửa BT1/BT2/BT4, dataset/split/foundation/gitignore ngoài phạm vi; không reset/checkout/commit/push. Dùng venv hiện có, không nâng dependency hàng loạt.

Kết quả chính đã khóa ở results/bt3/stage05_06/final_20261208/: P0 full_speech, MFCC26, S5/M1, diag neutral ML, deterministic temporal/C0 initialization, 4-fold speaker, CV 133/140, test 67/70. Năm HMM tổng 1.320 tham số; 264/HMM. Giữ nguyên MODEL_SELECTION_LOCK, final_bundle, FINAL_RUN_MANIFEST, bảng grid/test/prediction gốc và hash của chúng trước/sau nghiên cứu.

Tất cả model/phương pháp/khởi tạo mới CHỈ được fit và so sánh trên TRAIN/CV. Kết quả mới mang nhãn exploratory_post_selection/post_test_research; không gọi là đánh giá độc lập hoặc âm thầm thay model cuối. Test chỉ được phân tích bằng bundle cũ đã khóa để giải thích. Không chấm model GMM/init mới hoặc một cấu hình thay thế trên 70 test, không tuning từ test.

Nghiên cứu không phải tìm model thắng mới. Nếu một đối chứng tốt hơn trên CV, báo trung thực như kết quả khám phá; score test chính 67/70 và quyết định đã khóa giữ nguyên. Không tự mở tiếp một vòng grid mới.

Lưu protocol trước chạy, gồm câu hỏi/giả thuyết, đối chứng, biến giữ cố định, phép đo và dấu hiệu có thể củng cố hoặc bác bỏ từng giả thuyết. Chấp nhận kết quả không như kỳ vọng; không ép tạo ra câu chuyện hấp dẫn.

2. PHÂN TÍCH LẠI GRID/CHECKPOINT ĐÃ CÓ — ƯU TIÊN REUSE

Đọc 27 cấu hình, 108 fold, OOF prediction, 540 model checkpoints và diagnostics đã lưu; không chạy lại toàn grid.

Các đối chứng kiểm soát chính:
- Đặc trưng:13/5/1 vs26/5/1 vs39/5/1, cùng S/M.
- Số state:26/3/1 vs26/4/1 vs26/5/1, cùng D/M.
- Mixture:26/5/1 vs26/5/2 vs26/5/3, cùng D/S.
- Runner:26/4/3 và39/4/2; model phức tạp39/5/3.

Ghi per-fold/per-speaker/per-class paired errors, true-label rank, margin top1-top2, occupancy, min variance và thời gian. Với các model CÙNG D, so train own-class likelihood/frame, validation own-class likelihood/frame và classification accuracy/margin để xem có dấu hiệu fit train tốt nhưng tổng quát hóa kém không. Không so raw likelihood giữa D13/26/39 hoặc giữa scaler khác đơn vị. Margin magnitude giữa các D cũng không phải thước đo chuẩn hóa trực tiếp; dùng số dự đoán đổi/rank/dấu margin và paired errors cho so sánh D.

Không kết luận “overfit” chỉ từ nhiều tham số hoặc min covariance nhỏ. Cần đối chiếu train–validation, độ nhạy theo dữ liệu và initialization. Các frame liên tiếp tương quan; hàng trăm frame không tương đương hàng trăm speaker độc lập.

Kiểm tra độ ổn định thứ hạng bằng cách loại tạm từng speaker khỏi BẢNG OOF đã lưu và tính lại số đúng/135 cho27 cấu hình. Báo bao nhiêu lần26/5/1 vẫn thuộc nhóm đúng nhiều nhất, thắng/thua tập trung speaker nào. Đây chỉ là độ nhạy của OOF cố định, KHÔNG là LOSO retraining hoặc kiểm định ý nghĩa thống kê. Không chọn lại model từ phép này.

3. MODEL BÉ THẮNG DO THIẾU DỮ LIỆU HAY DO KHỞI TẠO?

A. Learning curves có đối chứng:
- Hai cấu hình26/5/1 và26/5/3, cùng endpoint/feature/init/neutral policy/EM cap300/tol0,01.
- Giữ nguyên7 speaker validation mỗi fold. Trong21 speaker fit, tạo các tập lồng nhau 7/14/21 speaker bằng một phép shuffle seed 42 đã lưu; mọi speaker giữ đủ 5 WAV. Không đổi người validation theo kích thước train.
- Chạy 4 folds, tính accuracy train/validation, own-class likelihood/frame trong CÙNG D, occupancy, variance, warning/failure. Điểm 21 speaker có thể reuse checkpoint gốc khi provenance và semantics khớp; nếu không chắc thì fit riêng và báo rõ.
- Tổng 120 fit nếu làm mới tất cả; dự kiến 80 fit mới khi reuse điểm 21 speaker. Giữ nguyên các thất bại của tập nhỏ như bằng chứng, không bỏ chúng để vẽ đường đẹp.
- Nếu model lớn có lợi thế train nhưng bất lợi validation, và khoảng cách đổi theo số speaker, đó là bằng chứng phù hợp giả thuyết hạn chế dữ liệu, chưa phải chứng minh nguyên nhân duy nhất. Nếu mẫu hình khác, sửa lập luận.

B. Đối chứng initialization:
- Hai cấu hình26/5/3 và39/5/3. Baseline cũ chia mixture theo C0; thử khởi tạo K-means TRONG TỪNG state sau cùng bước chia thời gian trên train-fold.
- Dùng 3 seed cố định 17/42/2026, mỗi seed KMeans init k-means++, n_init=1 để theo dõi lần khởi tạo cụ thể; cùng dữ liệu/feature gốc, không thêm scaler/regularization ngoài protocol.
- Means/covariance/weights lấy từ cluster train-state, xử lý cluster thiếu/variance không hợp lệ bằng policy cấu hình chung và ghi lại. Không dùng validation khi khởi tạo.
- Tối đa 2 configs×3 seeds×4 folds×5 lớp=120 fit HMM mới. Ghi kết quả mọi seed, không chỉ seed có validation cao nhất; best-of-restarts nếu báo phải chọn bằng train objective trong cùng fold/class/config, không chọn bằng validation/test.
- Kiểm tra seed có thực sự tạo mật độ khác nhau. Hoán vị nhãn mixture là đối xứng, không tính thành một nghiệm khác; canonicalize hoặc so emission log density trên cùng train probe. Nếu nhiều seed trùng, báo số initialization thực sự khác, không ép chúng phải khác.
- Nếu model lớn được cải thiện đáng kể và ổn định khi đổi init, bằng chứng nghiêng về optimization/initialization. Nếu không cải thiện, chưa được kết luận “không thể tốt hơn”; chỉ mô tả trong ngân sách đã thử.

4. HMM ĐANG HƯỞNG LỢI TỪ THỜI GIAN HAY CHỈ TỪ NHIỀU GAUSSIAN?

A. Đối chứng cùng số tham số:
- HMM26/S5/M1 có 5 Gaussian 26 chiều diag và 4 transition tự do:5×52+4=264 tham số/nguyên âm.
- Fit một GMM độc lập theo từng nguyên âm với K=5, covariance diag:5×52+4 mixture weights=264 tham số/nguyên âm. Cả hai hệ có 5 class models; số Gaussian và tham số bằng nhau nhưng cơ chế khác.
- GMM coi frame độc lập; score chuỗi là tổng log density từng frame. Dùng cùng full_speech MFCC26 và4 fold speaker, không lấy trung bình MFCC làm input.
- Khởi tạo GMM bằng 5 nhóm thời gian train như HMM, gán mean/covariance/weights/precisions đúng API sklearn1.5.2 đang cài; kiểm tra tham số có bị API khởi tạo lại không. Một init, tối đa 300 vòng; tol sklearn tính theo average likelihood nên quy đổi tiêu chí theo N frame nếu so với HMM tolerance tổng 0,01. Ghi cách tính thật.
- Chỉ định reg_covar rõ, ưu tiên 0 nếu numerical hợp lệ để gần neutral HMM; nếu cần floor/regularization thì nêu confound hoặc dùng quy tắc tương thích trên train, không giấu khác biệt. Báo convergence/failure.
- Có 20 fit GMM mới. So OOF/pair errors/margins trong cùng D26 với HMM đã lưu. Đây không tách mọi yếu tố vì optimizer/constraint khác nhau; phối hợp với probe thứ tự dưới đây để diễn giải.

B. Probe thứ tự trên model CV đã khóa, không refit:
- Dùng các HMM CV13/5/1 và26/5/1. Trên từng validation X, so nguyên thứ tự, đảo hàng X[::-1] và shuffle hàng bằng 3 seed 17/42/2026.
- Giữ nguyên T và toàn bộ vector mỗi frame; KHÔNG tính lại delta sau hoán vị. Đây là phép phá thứ tự các vector đã có, không giả thành âm thanh mới. D26 vẫn chứa thông tin động cục bộ trong delta, nên probe D13 rất quan trọng khi diễn giải.
- Với GMM26/K5, hoán vị cùng các hàng phải giữ score trong sai số, dùng như kiểm tra implementation.
- Ghi accuracy, số nhãn đổi, likelihood/frame, signed true-vs-best-other margin trong cùng D và số lỗi số học. Mọi bản shuffle của cùng file là repeated measures, không phải mẫu độc lập.
- Nếu likelihood giảm mà accuracy gần giữ nguyên, không kết luận model không dùng thời gian. Nếu GMM tương đương HMM hoặc đảo thứ tự ít hại, đó là kết quả đáng báo, không che đi để bảo vệ HMM.

5. GIẢI THÍCH CHÍNH XÁC BA LỖI TEST BẰNG MODEL CŨ

Ba lỗi đã xác minh từ test_predictions.csv:
35MMQ/a -> o: nhãn thật xếp 2, gap pred-true 104,277038, T 38;
42FQT/e -> o: nhãn thật xếp 2, gap 35,722756, T 49;
42FQT/i -> u: nhãn thật xếp 2, gap 123,483340, T 46.
Cả 70 file có nhãn thật trong top 2 của bundle cũ. Đây là thống kê mô tả bổ sung sau test, KHÔNG thay accuracy chính 67/70 bằng “100%”, không dùng nó chọn ngưỡng/reject rule.

Giữ nguyên bundle/endpoint/feature. Với mỗi mẫu sai, phân tích hai model đã có: model dự đoán và model nhãn thật, không train model mới. Chọn1 mẫu đúng cùng nguyên âm có T gần nhất theo quy tắc deterministic, hòa thì sample_id, để làm đối chứng trình bày; kiểm tra thêm tín hiệu cùng speaker khi hữu ích nhưng không cherry-pick rồi suy rộng.

A. Forward score theo thời gian:
- Tính prefix log likelihood Lc(t)=log p(X[1:t]|lambda_c) bằng forward logsumexp hoặc score prefix của chính thư viện.
- Vẽ Delta(t)=L_pred(t)-L_true(t); sai phân Delta(t)-Delta(t-1) cho biết frame nào tạo lợi thế điểm cho model dự đoán. Kiểm tra Delta(T) khớp gap trong CSV trong tolerance.
- Dùng waveform/endpoint/MFCC/timestamp gốc đã kiểm tra Stage07, ba panel cùng pixel-x. Chỉ ra điểm vượt, đoạn đầu/giữa/cuối đóng góp ra sao theo một quy tắc phân đoạn mô tả đã ghi.

B. Phân rã score có kiểm tra tổng:
- Model cuối M=1 và covariance diag cho phép cộng Gaussian log density theo chiều trên một state path.
- Decode Viterbi cho CẢ HAI model với cùng X. Tách path log joint thành start + transitions + emission static13 + emission delta13.
- Chênh Viterbi pred-true bằng tổng chênh các phần trên. Forward KHÔNG bằng Viterbi; thêm residual:
  DeltaForward = DeltaViterbi + [(Forward_pred-Viterbi_pred) - (Forward_true-Viterbi_true)].
- Vẽ waterfall/stacked contributions: static, delta, transition/start, gain từ marginalization. Kiểm tra tổng khớp gap104,277/35,723/123,483 từ CSV; báo sai số.
- Forward-Viterbi là gain so với đường MAP, KHÔNG gọi nó là Shannon entropy. Các path khác nhau giữa model nên decomposition là giải thích điểm của model đã fit, không phải causal feature importance hoặc chứng minh bỏ delta sẽ sửa lỗi.
- Có thể trình bày vài hệ số đóng góp mạnh trong path, nhưng không chọn lại feature/model từ test.

C. Kiểm tra các giải thích thay thế:
- Xem RMS, clipping, endpoint, C0/static/delta và mức lệch so phân bố TRAIN của lớp thật/lớp dự đoán. Khi fit PCA/scaler chỉ để minh họa, fit từ TRAIN và ghi rõ; không dùng nó trong inference.
- Nếu dùng Gaussian ellipse 2D/mean để minh họa, chọn cặp chiều từ train, ghi số chiều bỏ qua và không coi ellipse là ranh giới quyết định HMM.
- Không kết luận nhãn gốc sai, người đọc sai âm hoặc nhiễu là nguyên nhân nếu chỉ có hình MFCC/score. Nếu không đủ bằng chứng âm học, ghi “chưa xác định nguyên nhân vật lý; đã xác định phần điểm model dẫn đến quyết định”.

6. NGÂN SÁCH VÀ KIỂM SOÁT CHẤT LƯỢNG

Ngân sách fit mới dự kiến 220 (80 learning+120 init+20 GMM), tối đa 260 nếu không reuse được điểm 21 speaker. Không nhân toàn bộ 27 configs với nhiều seed. Reuse artifacts cũ cho retrospective/order probe/forensics. Lưu checkpoint để resume, fingerprint gồm nguồn train/folds/config/init/feature/source/môi trường; không dùng test trong fingerprint chọn model mới.

Nếu một thí nghiệm thiếu dữ liệu/numerical invalid, lưu failure/coverage và giới hạn, không âm thầm bỏ sample/fold. Không thực hiện thêm nhiều biến khi kết quả chưa đẹp. Model mới không được ghi vào vị trí bundle cuối hoặc MODEL_SELECTION_LOCK.

Kiểm tra cần thiết: speaker separation/subset nesting, GMM/HMM parameter counts, sample denominator, permutation preserves rows/T, GMM order invariance, init thật sự khác ngoài hoán vị, forward recurrence khớp library.score, decomposition sum khớp Forward gap, source hashes và artifact gốc không đổi. Dùng log ổn định số; không viết lại training algorithm.

7. SẢN PHẨM VÀ LẬP LUẬN TRẢ LẠI

Tạo STAGE08_EXPLANATORY_STUDY_REPORT.md và BT3_EXPLANATORY_STORIES.md trong docs BT3. Báo cáo đủ protocol, lệnh đã chạy, bảng/CSV/hình, convergence/failure, runtime, scope và hashes. Tách thí nghiệm CV mới khỏi phân tích test của model cũ.

Mỗi câu chuyện trong file stories cần 5 phần: câu hỏi/nghịch lý -> giả thuyết -> đối chứng giữ/đổi biến gì -> kết quả thực tế -> kết luận mạnh đến đâu/còn giải thích nào khác. Phân loại “đã quan sát”, “bằng chứng phù hợp giả thuyết”, “đã bác bỏ trong phạm vi thử”, “chưa giải thích được”. Không gọi các khảo sát này là tìm ra nguyên nhân duy nhất.

Ưu tiên chọn 3–4 câu chuyện đủ bằng chứng để thầy theo dõi trong thời lượng ngắn; phần còn lại để phụ lục/Q&A. Cập nhật RESEARCH_FINDINGS.md với BT3-S08-xx, giữ lịch sử; lưu cả kết quả phản trực giác và thí nghiệm không cải thiện. Không sửa kết luận chính 95,71% hoặc báo cáo cũ để làm như các nghiên cứu mới đã được định trước.

Hình/bảng chính: controlled-grid contrasts, speaker sensitivity, learning curves, initialization distributions, HMM-vs-GMM equal-budget, order sensitivity, ba cumulative Forward plots và score decomposition. Có thể ghép panel, dùng danh mục hình/caption tiếng Việt, ghi train/CV/test và nguồn rõ. Giữ hình chọn lọc trong docs/assets theo chính sách repo, artifacts đầy đủ trong results.

Kết thúc bằng tóm tắt có câu trả lời cho: vì sao 26/5/1 thắng trong thí nghiệm hiện tại; model lớn thua có bằng chứng do yếu tố nào/chưa biết gì; ba lỗi test do phần điểm nào/đoạn nào; nghịch lý nào thực sự được kiểm chứng. Nếu câu trả lời chưa rõ, nói thẳng thay vì bịa nguyên nhân.

Liệt kê file gửi lại ChatGPT: report, stories, RESEARCH_FINDINGS, bảng contrasts/learning/init/equal_budget/order/error_decomposition và khoảng 4–6 hình trọng tâm. Thực hiện các khảo sát được mô tả, không chỉ lập kế hoạch; không chấm model mới trên test, không thay model đã chốt, không tự mở thêm vòng tối ưu hoặc nộp/chia sẻ ra ngoài.
```

## Nguồn kỹ thuật đã đối chiếu

- [hmmlearn tutorial](https://hmmlearn.readthedocs.io/en/stable/tutorial.html): initialization, multiple sequences, scoring/decoding và giới hạn hội tụ.
- [GaussianMixture, scikit-learn 1.5.2](https://scikit-learn.org/1.5/modules/generated/sklearn.mixture.GaussianMixture.html): diag covariance, khởi tạo, regularization, convergence và score theo frame. Kiểm tra source/API của môi trường thật trước áp dụng.
- [KMeans, scikit-learn 1.5.2](https://scikit-learn.org/1.5/modules/generated/sklearn.cluster.KMeans.html): random initialization và n_init.
