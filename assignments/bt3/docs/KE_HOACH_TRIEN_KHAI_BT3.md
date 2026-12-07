# Kế hoạch triển khai BT3 — MFCC và GMM-HMM

Ngày lập: 07/12/2026. Cập nhật: đã chuẩn bị prompt Codex Stage02 và bổ sung lưu phát hiện phục vụ báo cáo; chưa có kết quả triển khai Stage02 hoặc huấn luyện BT3 tại máy người dùng.

## 1. Căn cứ và nguyên tắc

Đề DOCX `K23KTMT_Yêu cầu bài thi CK_Phân tích phổ và nhận dạng tiếng nói(1).docx` là căn cứ chính. Các báo cáo phân tích yêu cầu, tài liệu tham khảo, ý tưởng triển khai và cấu trúc dự án được dùng để hiểu hiện trạng và xây dựng giả thuyết. Những lựa chọn trong các báo cáo này có thể thay đổi khi chưa hợp lý hoặc khi thực nghiệm cho thấy phương án tốt hơn.

Kế hoạch cũng tiếp nối các trao đổi XLTN: triển khai theo vòng nghiên cứu → cài đặt → thực nghiệm → đánh giá; người dùng chạy Codex trên máy cá nhân, gửi lại báo cáo để quyết định bước tiếp theo; BT3 có thực nghiệm và sản phẩm riêng, không làm ảnh hưởng BT1/BT2/BT4.

Các thông tin sau được lấy từ báo cáo hiện có, chưa được kiểm tra lại trực tiếp trên repository ở máy người dùng trong lượt này:

| Hạng mục | Hiện trạng được báo cáo | Hệ quả |
|---|---|---|
| Dataset | 140 train/28 speaker, 70 test/14 speaker; mono PCM16, 16 kHz | Dùng split cập nhật này làm mốc, không ép về 105/105 trong bản đề cũ |
| Stage01 | Đã kiểm kê 210 WAV, kiểm tra hash, speaker và tín hiệu thô | Tiếp tục từ Stage02; chỉ kiểm tra nhanh thay đổi, không làm lại EDA toàn bộ |
| Rò rỉ | Không giao speaker ID, không trùng hash/PCM giữa hai tập | Bảo toàn split; validation tiếp tục chia theo speaker |
| Mô hình BT3 | Chưa có MFCC/GMM-HMM riêng hoặc kết quả train | Không coi config dự kiến là mô hình đã chạy |
| Repo | Có foundation `src/speechlab`, dependency dự kiến và branch `feature/bt3-Tai` | Đọc code/môi trường thực tế trước khi chọn cách tái sử dụng |
| Phạm vi | Báo cáo nói vùng sửa chính là `assignments/bt3/` | Codex đọc AGENTS.md thực tế; không tự mở rộng phạm vi hoặc ghi đè thay đổi có sẵn |

Thông tin 140/70 được Stage01 và báo cáo cấu trúc ghi là cập nhật chính thức ngày 03/12. Nếu repository hiện tại khác, đối chiếu manifest và tài liệu cập nhật trước khi chạy; không tự sửa WAV hay chia lại dữ liệu.

Hai quyết định người dùng đã xác nhận: (1) trước mắt dùng hmmlearn, tập trung pipeline và thực nghiệm; chỉ tự cài thuật toán sau này nếu thấy cần thiết; (2) được dùng chung các hàm nền khi phù hợp, nhưng không bắt buộc, có thể viết riêng trong BT3. Vì vậy không cần tạo một lõi EM/Viterbi riêng trong đợt triển khai đầu tiên hoặc ép dùng foundation khi không đáp ứng yêu cầu.

## 2. Đích hoàn thành theo đề

| Yêu cầu | Sản phẩm nghiệm thu |
|---|---|
| Phân loại năm nguyên âm bằng MFCC và GMM-HMM | Năm model, pipeline nhận dạng từ WAV |
| N_MFCC = 13/26/39 | 13 tĩnh; 13 tĩnh + 13 delta; thêm 13 delta-delta |
| nStates = 3/4/5, nMixes = 1/2/3 | Bảng đầy đủ 27 bộ tham số và kết quả validation |
| Lựa chọn bằng validation hoặc k-fold | Fold manifest theo speaker, dự đoán validation và quy tắc chọn đã ghi trước |
| Biến thiên log-likelihood của EM cho mỗi nguyên âm | CSV đầy đủ lịch sử và biểu đồ của ít nhất năm model cuối |
| Retrain trên toàn train | Bộ model mới học từ toàn bộ 140 WAV train sau khi khóa cấu hình |
| Test và confusion matrix | 70 dòng prediction, năm score/file, accuracy, ma trận 5×5 và highlight |
| Viterbi trên năm mẫu test ngẫu nhiên | Danh sách mẫu, chuỗi state và năm hình trực quan |
| Báo cáo và khả năng chạy lại | Hướng dẫn, config, môi trường, kết quả và hình có nguồn từ run thật |

Đề DOCX hiện có khuyến khích trực quan hóa. Không thấy quy định bắt buộc diagonal covariance trong bản DOCX này, dù báo cáo tham khảo có ghi một cập nhật về nó. Kế hoạch chọn diagonal covariance vì là thiết kế phù hợp dữ liệu nhỏ; không gán lựa chọn đó thành yêu cầu bắt buộc của bản đề đang đọc.

Các biểu đồ phân bố MFCC 2D và tham số GMM qua EM là phần bổ sung có ích. Không đặt chúng trước các sản phẩm chính còn thiếu. Không yêu cầu BT3 phải đạt một ngưỡng accuracy định trước hoặc chắc chắn vượt BT2.

## 3. Kiến trúc dự kiến

Mỗi WAV được chuyển thành một chuỗi đặc trưng `X[T,D]`; T thay đổi theo thời lượng phát âm. Không lấy trung bình MFCC thành một vector để đưa vào HMM.

Trong huấn luyện, nhóm các chuỗi theo nhãn a/e/i/o/u và học năm GMM-HMM riêng. Khi ghép chuỗi để gọi thư viện, giữ danh sách `lengths`; không học transition giữa hai WAV.

Trong nhận dạng, dùng cùng pipeline tiền xử lý, tính Forward log-likelihood với cả năm model, lấy nhãn có điểm lớn nhất. Viterbi giải mã đường state trên model đã dự đoán, kể cả khi nhãn dự đoán sai. Nhãn thật chỉ xuất hiện trong đánh giá, không tham gia chọn model khi inference.

Dùng `hmmlearn.GMMHMM` cho phần lõi theo xác nhận của người dùng; tự xây các phần dữ liệu, kiểm tra, lựa chọn mô hình, báo cáo và trực quan. Kiểm tra hàm nền chung trước khi dùng; nếu chưa phù hợp, viết adapter hoặc module riêng trong BT3. Tự cài EM/Viterbi là khả năng mở rộng sau này khi có nhu cầu cụ thể, không nằm trên đường hoàn thành đợt đầu.

## 4. Thiết kế kỹ thuật khởi điểm

| Thành phần | Giá trị/thiết kế dự kiến | Cách quyết định |
|---|---|---|
| Audio | 16 kHz, mono; chuyển PCM sang float nhất quán | Kiểm tra metadata, không chuyển đổi âm thầm |
| Vùng phát âm | Endpoint bằng STE/RMS thích nghi; toàn vùng hoặc 1/3 giữa | Kiểm tra hình trên train, sau đó pilot validation |
| Frame/hop | 25/10 ms: 400/160 mẫu | Làm rõ framing thực tế, không nhầm FFT512 với khung512 mẫu |
| Window/FFT/Mel | Hamming/512/40 filters | Cấu hình khởi điểm, thay đổi chỉ khi có lý do từ train |
| Static MFCC | C0–C12 | Ghi rõ C0 không đồng nhất với log-energy |
| Đặc trưng động | Delta và delta-delta theo từng WAV; khởi điểm cửa sổ 5 frame | Ghi quy tắc biên; không tính xuyên ranh giới WAV |
| Chuẩn hóa | Không CMN từng file trong baseline; thử global scaler train-fold | Kiểm chứng trên pilot, giữ cùng phép biến đổi cho cả năm lớp |
| Covariance | Diagonal | Giảm độ phức tạp; chưa mở rộng sang full covariance |
| Topology | Left-to-right, bắt đầu state đầu, self-loop hoặc sang state kế | Baseline có kiểm tra transition mask sau fit |
| Điểm kết thúc | Forward chuẩn cho phép kết thúc ở các state được mô hình cho phép | Không tuyên bố mọi chuỗi phải đi qua hết state |
| Khởi tạo | Chia tương đối theo thời gian, khởi tạo Gaussian trên dữ liệu train theo state | Kiểm tra đủ dữ liệu; tránh state chết do khởi tạo kém |
| Baseline D/S/M | 13/3/1 | Kiểm tra kỹ thuật, không coi là tối ưu |
| EM | Khởi điểm tối đa 100 vòng, tolerance ghi rõ | Pilot quyết định ngưỡng, giới hạn vòng và regularization trước grid |
| Nhận dạng | Forward score lớn nhất, prior lớp bằng nhau | Dùng thống nhất trên validation và test |

Mỗi WAV có thể có năng lượng/phổ khác nhau; không mặc định trừ mean riêng từng utterance sẽ tốt cho nguyên âm. Global scaler, nếu dùng, phải fit trên train-fold rồi áp dụng nguyên trạng cho validation. Khi retrain, fit lại bằng toàn train. Không dùng scaler khác nhau cho từng lớp để so likelihood.

Các cờ thời lượng/RMS của Stage01 không tự động làm mẫu bị loại. Nếu endpoint thất bại, chuỗi quá ngắn hoặc đặc trưng có NaN/Inf, ghi đúng sample_id và nguyên nhân; sửa thuật toán trên train, không âm thầm bỏ mẫu hoặc kéo dài chuỗi bằng lặp frame để đủ state.

## 5. Các giai đoạn triển khai và điều kiện chuyển bước

### Stage02 — Phân đoạn và trích đặc trưng

Mục tiêu: chứng minh WAV được chuyển thành chuỗi có nghĩa trước khi huấn luyện.

1. Đọc AGENTS.md, kiểm tra branch, thay đổi có sẵn, môi trường và những module nền có thể dùng. Chỉ kiểm tra delta so với Stage01.
2. Tách train/test theo manifest chính thức. Khóa test khỏi các lệnh pilot/CV.
3. Cài hoặc kiểm tra endpoint trên train, chọn mẫu có hệ thống: đủ năm nhãn, nhiều speaker, các mức thời lượng và RMS, cùng các trường hợp có cờ Stage01.
4. Sinh hai ứng viên: toàn vùng phát âm sau loại lặng và 1/3 giữa của vùng đó. Giữ nhất quán cách crop, padding, thời điểm frame và cách tính delta trong từng ứng viên.
5. Trích MFCC13/26/39; lưu số frame, hình waveform có biên cắt, spectrogram/MFCC và offset so với WAV gốc.
6. Kiểm tra shape, giá trị hữu hạn, delta theo thời gian, ranh giới chuỗi và cache key gồm cấu hình cùng định danh nội dung nguồn.

Đầu ra: báo cáo Stage02, bảng endpoint/frame của 140 file train, hình train đại diện, config hiệu lực, kết quả kiểm tra kỹ thuật. Chưa chọn pipeline theo accuracy khi HMM chưa sẵn sàng.

Điều kiện chuyển bước: tất cả file train được theo dõi, không có lỗi chưa giải thích; biên cắt có bằng chứng hợp lý; đặc trưng có shape đúng và đủ thông tin thời gian. Không yêu cầu chuỗi luôn dài hơn số state như một điều kiện toán học chung, nhưng phải kiểm tra tình trạng quá ngắn và occupancy trong mô hình dự kiến.

### Stage03 — Baseline GMM-HMM và giám sát huấn luyện

Mục tiêu: có một hệ thống đúng kỹ thuật từ feature đến prediction và Viterbi.

1. Tạo năm model 13/3/1 trên một train/validation fold theo speaker.
2. Thực hiện fit nhiều chuỗi đúng ranh giới; ghi toàn bộ likelihood theo iteration ngay từ đầu.
3. Kiểm tra start/transition/mixture probability, covariance dương hữu hạn, state/mixture occupancy, score hữu hạn và đường Viterbi hợp lệ.
4. Xác minh lưu/nạp lại model tái tạo cùng score và nhãn trong sai số cho phép.
5. Chạy thử thêm cấu hình 39/5/3 để phát hiện sớm lỗi nhiều Gaussian, nhiều chiều hoặc ít frame.
6. Đo thời gian fit thực tế, số vòng, bộ nhớ và khả năng chạy trên CPU; không lấy GPU làm điều kiện bắt buộc cho kế hoạch.

Không coi `converged=True` là đủ bằng chứng: cần phân biệt đạt tolerance, chạm giới hạn vòng, likelihood giảm đáng kể và lỗi số học. Nếu cần variance floor/prior, xác minh nó có hiệu lực trong các bước cập nhật của phiên bản thư viện đang dùng.

Đầu ra: báo cáo baseline, lịch sử EM, điểm validation, hình Viterbi validation, trạng thái model và ước lượng thời gian grid. Chưa chạy test chính thức.

### Stage04 — Pilot chọn tiền xử lý và khóa protocol

Mục tiêu: quyết định những lựa chọn chưa được đề ấn định với ngân sách hữu hạn.

| Yếu tố | Ứng viên |
|---|---|
| Vùng tín hiệu | Toàn vùng phát âm / 1/3 giữa |
| Chuẩn hóa | Không scaler / global scaler fit từ train-fold |
| Cấu hình neo | D=13 hoặc 39; S=3; M=1 hoặc2 |

Pilot mặc định có 4 pipeline × 4 cấu hình neo × 4 folds × 5 lớp = 320 lượt fit với một khởi tạo mỗi model. Có thể chia thành hai lượt: trước so vùng tín hiệu với normalization cố định, sau so scaler trên vùng đã chọn, để giảm ngân sách. Phạm vi và thứ tự được ghi trước khi xem kết quả pilot; không bổ sung nhiều biến mỗi khi accuracy chưa đẹp.

Chọn pipeline bằng accuracy out-of-fold gộp và tính ổn định; xem riêng file lỗi và occupancy. Với nguyên âm kéo dài, left-to-right chỉ là giả thuyết hợp lý. Nếu baseline có bằng chứng state chết hoặc phân bố không phù hợp, thực hiện một đối chứng topology nhỏ trên train/CV trước khi grid; không nhân toàn bộ grid cho mọi topology ngay.

Nếu giữ toàn vùng phát âm tốt hơn, dùng nó làm pipeline chính và trình bày 1/3 giữa như đối chứng với hướng kế thừa BT2. Bản DOCX BT3 kế thừa BT2 nhưng chuyển sang mô hình chuỗi; vì vậy mô tả rõ lý do thay đổi. Nếu giảng viên có yêu cầu trực tiếp buộc giữ 1/3 giữa, kết quả chính sẽ dùng quy tắc đó.

Đầu ra: bảng pilot, config tiền xử lý/topology/EM đã khóa, fold manifest, quy tắc chọn model và kế hoạch chạy grid. Không gọi accuracy pilot là test accuracy hoặc ước lượng độc lập sau tuning.

### Stage05 — Grid 27 cấu hình và lựa chọn mô hình

Chọn **4-fold theo speaker** trên 28 speaker train: mỗi fold 21 speaker học/7 speaker validation, tương ứng 105/35 WAV và 21/7 file mỗi nguyên âm nếu dữ liệu giữ nguyên.

Mọi file của một speaker nằm cùng phía; mọi cấu hình dùng cùng fold manifest. Mỗi file train xuất hiện trong validation đúng một lần ở mỗi lượt khởi tạo hoàn chỉnh.

Lưới: D ∈ {13,26,39}; S ∈ {3,4,5}; M ∈ {1,2,3}.

Ngân sách: 27 × 4 × 5 = **540 lượt fit cho một khởi tạo/model**. Đề xuất hai khởi tạo cố định (seed 42 và 2026), chọn model có training likelihood tốt hơn trong cùng fold/lớp/cấu hình, tổng 1.080 lượt fit. Nếu thời gian đo tại Stage03 quá lớn, khóa một khởi tạo cho toàn grid trước khi chạy. Không đổi số lần thử riêng cho cấu hình đang được ưa thích sau khi nhìn validation.

Không so likelihood tuyệt đối giữa các D để chọn số chiều. Tiêu chí chính là accuracy validation gộp: tổng số dự đoán đúng trên 140. Ghi thêm mean/std giữa bốn folds, accuracy theo lớp, thời gian, số iteration, cảnh báo và fit status.

Quy tắc chọn được khóa trước: cấu hình hoàn thành hợp lệ tất cả folds → accuracy OOF cao nhất → nếu hòa, độ phân tán fold thấp hơn → ít tham số hơn → thứ tự cấu hình cố định. State/mixture occupancy nhỏ là chẩn đoán cần xem xét, không tự động trở thành một ngưỡng loại tùy ý sau khi thấy kết quả.

File fit lỗi không bị xóa khỏi bảng. Một cấu hình thiếu folds không được tính trung bình trên phần còn lại rồi gọi là hoàn thành. Nếu sửa lỗi chung ảnh hưởng các run, chạy lại nhóm liên quan bằng cùng protocol.

Đầu ra: 27 dòng tổng hợp, kết quả từng fold,140 dự đoán OOF cho mỗi cấu hình hoàn tất, ba heatmap S×M theo D, cấu hình được chọn và bằng chứng lựa chọn.

### Stage06 — Retrain, test và giải mã cuối

1. Lưu cấu hình đã chọn, các quyết định tiền xử lý, seed, label order và code revision trước khi test.
2. Khởi tạo năm model mới; fit scaler nếu có trên toàn train; train mỗi nguyên âm bằng 28 chuỗi. Dùng cùng chính sách khởi tạo đã khóa, không lấy model của fold tốt nhất làm model cuối.
3. Lưu model bundle, cấu hình, lịch sử EM và kiểm tra nạp lại.
4. Nhận dạng đủ 70 file test, lưu năm score và một dự đoán/file. Tính accuracy bằng số đúng/70.
5. Xuất confusion matrix 5×5, hàng thật/cột dự đoán. Highlight lớp có số đúng cao nhất, lớp có tổng sai cao nhất và cặp nhầm lẫn có hướng lớn nhất; ghi đồng hạng, không tạo lỗi giả khi toàn bộ đúng.
6. Chọn ngẫu nhiên năm file không lặp từ manifest test đã sắp xếp, seed cố định, trước khi xem đúng/sai. Dùng model dự đoán để vẽ Viterbi cùng waveform và MFCC; giữ timestamp/offset chính xác.
7. Phân tích lỗi để giải thích giới hạn. Không dùng lỗi test để đổi model rồi báo test mới như đánh giá độc lập.

Nếu một file lỗi, giữ dòng và tính vào mẫu số; phải báo lỗi và khắc phục khả năng chạy đầy đủ trước nghiệm thu. Không đổi mẫu Viterbi âm thầm để có hình đẹp hơn. Việc Stage01 đã kiểm kê metadata test không đồng nghĩa được dùng kết quả nhận dạng test để tuning.

Đầu ra: bộ model cuối,70 prediction, accuracy đúng/tổng, confusion matrix, năm lịch sử EM, năm đường Viterbi và báo cáo cuối.

### Stage07 — Hoàn thiện trình bày và bàn giao

Hình chính: pipeline, minh họa chuỗi MFCC, bảng/heatmap 27 cấu hình, EM năm nguyên âm, confusion matrix và Viterbi. Hình bổ sung ưu tiên: scatter trực tiếp hai hệ số MFCC trên train, sau đó snapshot mean/variance/weight của GMM ở một số iteration.

Chọn hai chiều MFCC từ train và giữ cố định khi trình bày; không tối ưu phép chiếu bằng test. Snapshot GMM phải thuộc cùng một lần EM, không gọi fit khởi tạo lại nhiều lần để giả quá trình hội tụ. State là biến ẩn, không tự gán tên “lặng đầu/nguyên âm/lặng cuối” khi chưa có bằng chứng.

So sánh BT1/BT2 chỉ khi cùng split và có số liệu gốc đáng tin. Nếu cách chọn cấu hình BT2 từng dùng test, ghi khác biệt protocol; không diễn giải chênh lệch accuracy như bằng chứng riêng về lợi ích HMM khi preprocessing cũng khác.

README cần hướng dẫn chạy audit nhẹ, features, pilot, CV, retrain, inference và sinh hình; có lệnh chạy lại từ model đã lưu mà không cần train. Kiểm tra được từ terminal mới trên Windows bằng môi trường đã khóa.

## 6. Tổ chức mã nguồn và đầu ra

Giữ Stage01 đã có. Tổ chức tiếp theo có thể dùng stage02, stage03 và module nội bộ BT3 dùng chung cho các giai đoạn; không tạo nhiều bản sao pipeline cho từng script. Cấu trúc chính thức chỉ chốt sau khi đọc repo hiện tại.

| Vùng | Nội dung |
|---|---|
| `assignments/bt3/` | Logic BT3, config, kiểm tra quan trọng, README, worklog và tài liệu |
| `results/bt3/<stage>/<run_id>/` | Artifact tự sinh theo chính sách repo; không ghi đè run cũ |
| `assignments/bt3/docs/` | Báo cáo từng stage và hình chọn lọc nếu repo cho phép |
| Model bundle | Năm model + preprocessing + label order + config + phiên bản thư viện |

Mỗi run lưu tối thiểu: run_id, thời gian, revision mã, effective config/hash, split/folds, môi trường, seed, runtime, warning/error, metrics và đường dẫn artifact. Cache không chứa scaler học từ toàn dữ liệu trước CV.

Không sửa dependency/foundation/manifest hoặc tài liệu cấp dự án vượt quyền branch. Nếu cần thay đổi chung, ghi thay đổi cụ thể để người dùng/người tích hợp xử lý; tiếp tục phần độc lập trong BT3 nếu khả thi.

Đề yêu cầu GitHub chứa README, dataset và mã nguồn. Báo cáo cấu trúc hiện cho biết dataset và phần lớn results bị Git bỏ qua. Trước bàn giao, phải kiểm tra người nhận có thể truy cập đúng dữ liệu và tái tạo kết quả, đồng thời đối chiếu yêu cầu này với nhóm; không mặc định repo đang đáp ứng chỉ vì chạy được trên laptop. Không tự sửa gitignore hoặc đẩy dataset lên remote trong bước lập kế hoạch.

## 7. Cách làm việc với Codex qua từng vòng

Mỗi vòng sau khi thống nhất kế hoạch sẽ có một prompt cho một mục tiêu và điều kiện nghiệm thu cụ thể. Codex cài đặt, chạy và trả về báo cáo Markdown; người dùng gửi báo cáo cùng hình/bảng quan trọng để phân tích và khóa bước tiếp theo.

Một báo cáo stage cần có:

- Mục tiêu và phạm vi thực hiện; các quyết định mới.
- File tạo/sửa, thay đổi có sẵn được bảo toàn, dependency dùng thực tế.
- Lệnh đã chạy và trạng thái thành công/thất bại.
- Bảng số liệu, hình quan trọng, cảnh báo, lỗi và cách xử lý.
- Đường dẫn artifact; kết quả kiểm tra các bất biến quan trọng.
- Điểm chưa giải quyết và đề xuất bước tiếp theo.

### Lưu phát hiện và tư liệu báo cáo trong suốt quá trình

Theo yêu cầu bổ sung của người dùng, mỗi giai đoạn phải giữ lại các quan sát đáng chú ý ngay khi khảo sát, gồm cả kết quả không như dự đoán, trường hợp khó và thử nghiệm không cải thiện. Không chỉ lưu hình đẹp hoặc kết quả tốt.

Duy trì một nhật ký tích lũy `assignments/bt3/docs/RESEARCH_FINDINGS.md` (hoặc vị trí tương đương phù hợp repo), không ghi đè các phát hiện cũ. Mỗi phát hiện có ID ổn định, stage/ngày, câu mô tả ngắn, trạng thái quan sát/giả thuyết/đã kiểm chứng/bị bác bỏ, phạm vi train/validation/test, số mẫu và sample_id, số liệu, đường dẫn bảng/hình, run_id/cấu hình/revision, giải thích có thể có, giới hạn và hướng kiểm chứng tiếp theo. Nếu giả thuyết đổi trạng thái, ghi bằng chứng mới và giữ lịch sử.

Tạo danh mục hình chọn lọc trong vùng tài liệu BT3 với caption tiếng Việt và một câu “hình này giúp giải thích điều gì”. Số liệu gốc, hình đầy đủ và config ở thư mục run; sao chép có chọn lọc các bằng chứng cần thiết vào vùng được Git theo dõi theo quy định repo để không chỉ còn đường dẫn tới results bị ignore. Không tự sửa gitignore.

Ở Stage02, các hướng quan sát có thể gồm tỷ lệ khoảng lặng/phát âm, thay đổi số frame khi lấy 1/3 giữa, khác biệt cùng nguyên âm giữa speaker, delta ở vùng ổn định so với biên và sự chồng lấp trên hai chiều MFCC. Đây là câu hỏi khảo sát, không phải kết luận có sẵn. Không suy ra accuracy hoặc lợi ích HMM trước khi có thực nghiệm mô hình. Nếu chưa có phát hiện đủ bằng chứng, ghi trung thực điều đó.

Không gửi một prompt bao trùm toàn bộ tối ưu ngay từ đầu. Stage02 tập trung vào đặc trưng; Stage03 dùng backend hmmlearn đã thống nhất. Quyết định dùng chung hay viết riêng từng hàm được đưa ra sau khi kiểm tra code, trong phạm vi chỉnh sửa cho phép. Không cần xin xác nhận các lựa chọn kỹ thuật nhỏ đã nằm trong phạm vi được giao; chỉ hỏi khi có thông tin thiếu làm thay đổi mục tiêu, quyền sửa hoặc nghiệm thu.

## 8. Lịch dự kiến và thứ tự ưu tiên

Mốc theo đề DOCX: nộp từ 20h ngày 11/12/2026 và đóng sau 5 phút; chia sẻ mã nguồn với giảng viên trong 7h–17h cùng ngày. Các mốc này được hiểu theo giờ Việt Nam. Việc chia sẻ/nộp do người dùng/nhóm thực hiện, không phải hành động đã được ủy quyền trong kế hoạch này.

| Ngày dự kiến | Mục tiêu |
|---|---|
| Tối 07/12–08/12 | Stage02 và baseline Stage03; có chuỗi MFCC và EM/Viterbi validation chạy đúng |
| 08–09/12 | Pilot, khóa protocol, chạy grid và hoàn thành bảng 27 cấu hình |
| 09–10/12 | Retrain/test, hình chính, báo cáo/README và kiểm tra chạy lại |
| 10–11/12 | Tổng hợp nhóm, hình bổ sung nếu còn thời gian, chừa thời gian cho PDF/in/nộp |

Đây là ngân sách dự kiến, chưa phải cam kết runtime; thời gian fit thực tế quyết định tại Stage03. Nếu thiếu thời gian, giảm các mở rộng ngoài đề trước: snapshot GMM, nhiều topology, nhiều phép chuẩn hóa, khảo sát lifter/pre-emphasis/delta width. Bảo toàn 27 cấu hình, validation theo speaker, retrain, EM history, test/confusion matrix và năm Viterbi.

Báo cáo PDF toàn nhóm không quá 20 trang; phần BT3 tập trung vào cách làm, các quyết định có bằng chứng, bảng và hình. Thời lượng thuyết trình toàn nhóm là 15 phút nếu làm BT1–3, 20 phút nếu làm cả bốn bài theo DOCX.

## 9. Nguồn đã đối chiếu

1. DOCX đề thi đính kèm — căn cứ yêu cầu và thời hạn.
2. `STAGE01_DATASET_ANALYSIS.md`, `PROJECT_STRUCTURE_REPORT.md`, `README(1).md` — hiện trạng được báo cáo.
3. `BT3_01_Phan_tich_yeu_cau(1).md`, `BT3_02_Phan_tich_tai_lieu_tham_khao(1).md`, `BAO_CAO_Y_TUONG_BT3(1).md` — tham khảo thiết kế, không ràng buộc các lựa chọn ngoài đề.
4. Trao đổi XLTN liên quan BT3 được truy xuất để phân biệt quyết định của người dùng với đề xuất trước đây.
5. Tài liệu chính thức hmmlearn: https://hmmlearn.readthedocs.io/en/stable/tutorial.html và https://hmmlearn.readthedocs.io/en/stable/api.html — đối chiếu khả năng GMMHMM, xử lý nhiều chuỗi, scoring/decoding và theo dõi huấn luyện. Phiên bản chạy thực tế vẫn cần kiểm tra tại máy người dùng.

Kế hoạch này không phải báo cáo thực nghiệm. Không có accuracy BT3, cấu hình tối ưu hoặc kết luận tiền xử lý nào được giả định là đã chứng minh.
