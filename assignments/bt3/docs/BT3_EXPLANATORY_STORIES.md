# Bốn câu chuyện có bằng chứng cho phần BT3

Đây là **nghiên cứu giải thích sau khi đã khóa model và xem test** (`exploratory_post_selection/post_test_research`), không thay quyết định D26/S5/M1 hoặc test 67/70. Bảng, giới hạn và lệnh nằm trong [báo cáo Stage08](STAGE08_EXPLANATORY_STUDY_REPORT.md). Gợi ý dùng 3–4 câu chuyện tùy thời lượng; hình còn lại để phụ lục/Q&A.

## 1. Vì sao chính D26/S5/M1 đứng đầu?

1. **Câu hỏi/nghịch lý:** Thêm delta-delta lên D39 hoặc thêm mixture lên M3 tưởng có thể giúp, nhưng cấu hình vừa phải D26/S5/M1 thắng.
2. **Giả thuyết:** Trong vùng dữ liệu và protocol này, thêm chiều/mixture làm tăng độ linh hoạt nhưng không tạo thêm dự đoán đúng đủ để bù các nhãn bị đổi sai.
3. **Đối chứng:** D13/26/39 với cùng S5/M1; S3/4/5 với cùng D26/M1; M1/2/3 với cùng D26/S5. Giữ cùng 140 OOF file và bốn fold speaker; ghép từng file, không so độ lớn likelihood giữa D khác nhau. Bỏ tạm một speaker khỏi **bảng OOF** để đo độ nhạy, không retrain.
4. **Kết quả thực tế:** D13/26/39 đúng 130/**133**/127; S3/4/5 đúng 126/129/**133**; M1/2/3 đúng **133**/128/128. Hai runner đạt 131, chỉ kém hai WAV; từng runner có 4 file winner đúng riêng và 2 file runner đúng riêng. Bỏ từng speaker, winner vẫn đứng riêng đầu 28/28 lần trên 135 file. [Bảng đối chứng](../../../results/bt3/stage08/study_20261208/contrasts.csv), [speaker sensitivity](../../../results/bt3/stage08/study_20261208/speaker_sensitivity.csv), [hình](assets/stage08_controlled_grid.png).
5. **Kết luận mạnh đến đâu:** **Đã quan sát** cấu hình thắng ổn định theo phép bỏ speaker trên OOF cố định. Chênh hai file với runner nhỏ; phép bỏ speaker không mô phỏng retraining và không chứng minh D26/S5/M1 tối ưu cho mọi tập người nói. Không suy delta-delta luôn vô ích.

## 2. M3 thua vì ít dữ liệu hay khởi tạo chưa tốt?

1. **Câu hỏi/nghịch lý:** D26/S5/M3 có 794 tham số/HMM, hơn nhiều so với 264 của M1, nhưng OOF chỉ 128/140. Liệu M3 chỉ cần thêm speaker hoặc seed tốt hơn?
2. **Giả thuyết:** Nếu thiếu dữ liệu là yếu tố chính, M3 có thể fit train rất tốt nhưng tổng quát hóa kém ở cỡ nhỏ, và khoảng cách validation thay đổi theo số speaker. Nếu init là nút thắt chính, ba khởi tạo K-means khác nhau có thể cải thiện ổn định.
3. **Đối chứng:** Trong cùng D26/S5, fit M1/M3 với 7/14/21 speaker lồng nhau, cùng 7 speaker validation/fold. Điểm 21 tái dùng checkpoint gốc. Với M3, thay riêng init C0 bằng K-means theo state, ba seed 17/42/2026; giữ feature, covariance, EM và fold. Mọi seed được báo, không chọn seed theo validation.
4. **Kết quả thực tế:** Train M3 đạt 100,00/98,93/98,33%, cao hơn M1 98,57/97,86/97,86%; validation M3 đạt 121/128/128, M1 125/126/133. Ở **14 speaker M3 hơn M1 hai file**, rồi ở 21 speaker M1 hơn năm file, nên đường học không đơn điệu theo giả thuyết đơn giản. Cùng D26, M3 own-class log likelihood/frame train cao hơn (−32,940 so −35,928) nhưng validation thấp hơn (−38,577 so −38,054). Ba seed K-means tạo mật độ ban đầu khác thật ở 40/40 tổ hợp D×fold×lớp, nhưng D26/M3 chỉ đạt 128/127/127, không vượt baseline C0 128. [Learning](../../../results/bt3/stage08/study_20261208/learning_curves.csv), [likelihood](../../../results/bt3/stage08/study_20261208/same_D_train_validation_likelihood.csv), [init](../../../results/bt3/stage08/study_20261208/initialization.csv), [hình learning](assets/stage08_learning_curves.png), [hình init](assets/stage08_initialization.png).
5. **Kết luận mạnh đến đâu:** **Bằng chứng phù hợp giả thuyết** M3 kém tổng quát hóa ở cỡ 21 speaker/fold: train lợi hơn, validation không lợi. Giả thuyết “M3 luôn thua khi ít speaker” **bị bác bỏ trong phạm vi thử** vì điểm 14 speaker đảo chiều. “Chỉ cần ba seed K-means này là cứu được M3” cũng **bị bác bỏ trong phạm vi thử**; không loại trừ init/regularization khác. Min covariance nhỏ không tự là bằng chứng overfit.

## 3. HMM có dùng trật tự thời gian hay chỉ là năm Gaussian?

1. **Câu hỏi/nghịch lý:** M1 nghĩa là một Gaussian/state; vậy năm state HMM có thể chỉ tương đương một GMM năm thành phần?
2. **Giả thuyết:** Nếu transition/thứ tự có vai trò trong hệ đã fit, HMM sẽ phản ứng khi đổi hàng frame trong khi GMM frame độc lập giữ nguyên score; HMM có thể hơn GMM trên cùng ngân sách tham số.
3. **Đối chứng:** Cùng MFCC D26, năm Gaussian diag và 264 tham số/model, so HMM S5/M1 với GMM K5 trên cùng bốn fold speaker. Với checkpoint HMM D13 và D26, đảo/xáo hàng X mà không thay vector, T hoặc tính lại delta. Kiểm tra GMM bất biến theo hoán vị như phép thử implementation.
4. **Kết quả thực tế:** HMM 133/140, GMM 130/140; 5 file chỉ HMM đúng, 2 chỉ GMM đúng. GMM đổi thứ tự làm score lệch tối đa (1,37×10^{-12}). HMM D13 từ 130 xuống 124 khi đảo, shuffle còn 125/125/126; HMM D26 từ 133 xuống 115 khi đảo, shuffle còn 116/119/122. [Paired GMM](../../../results/bt3/stage08/study_20261208/equal_budget_paired.csv), [order](../../../results/bt3/stage08/study_20261208/order_sensitivity.csv), [hình GMM](assets/stage08_equal_budget.png), [hình order](assets/stage08_order_sensitivity.png).
5. **Kết luận mạnh đến đâu:** **Đã quan sát** HMM dùng thông tin thứ tự vector trong protocol hiện tại và nhỉnh hơn GMM đối chứng ba file. So HMM/GMM còn khác optimizer và ràng buộc cấu trúc; không quy trọn ba file cho riêng transition, không nói HMM luôn hơn GMM. Delta D26 giữ động học cục bộ ngay cả khi xáo hàng, nên D13 là đối chứng quan trọng.

## 4. Ba lỗi test “sai ở đâu” trong score?

1. **Câu hỏi/nghịch lý:** Cả ba nhãn thật của file sai đều đứng hạng 2. Đặc biệt /e/→/o/ có lúc model /e/ dẫn điểm, còn /i/→/u/ có phần delta chống lại /u/.
2. **Giả thuyết:** Lỗi không nhất thiết tích lũy đồng đều; một đoạn hoặc một block emission có thể lấn át phần còn lại trong quyết định Forward.
3. **Đối chứng:** Chỉ dùng bundle D26/S5/M1 đã khóa. Với từng file sai, so Forward prefix của model dự đoán và model thật; giải mã Viterbi cho cả hai rồi tách static13, delta13, start/transition và phần `Forward−Viterbi`. Ba đoạn thời gian là ba phần frame bằng nhau theo thứ tự, chốt trước. Mẫu đúng cùng nhãn được chọn bằng T gần nhất, hòa theo sample ID. Không fit hoặc chấm model khác trên test.
4. **Kết quả thực tế:** Gap /a/→/o/ là +104,277, trong đó static +95,924; ba đoạn đều cộng lợi thế cho /o/. /e/→/o/ là +35,723: hai đoạn đầu/giữa −10,503/−24,332, đoạn cuối +70,557 đảo quyết định. /i/→/u/ là +123,483: static +197,540 nhưng delta −71,059; start/transition và phần đường khác cũng âm nhỏ. Tổng phân rã khớp Forward gap trong sai số tối đa (1,14×10^{-12}). [Decomposition](../../../results/bt3/stage08/study_20261208/error_decomposition.csv), [đoạn thời gian](../../../results/bt3/stage08/study_20261208/error_time_segments.csv), [hình](assets/stage08_three_errors.png).
5. **Kết luận mạnh đến đâu:** **Đã quan sát** cơ chế điểm model dẫn đến ba nhãn sai. **Chưa giải thích được** nguyên nhân âm học/vật lý: waveform, endpoint, RMS, C0/delta so train và không clipping không chứng minh người đọc sai hay nhãn gốc sai. Hai Viterbi path khác nhau; phân rã không cho phép kết luận bỏ delta sẽ sửa lỗi. “70/70 true top-2” chỉ là mô tả sau test, không đổi accuracy 67/70 hay tạo reject rule.

## Phụ lục/Q&A ngắn

- **Vì sao không khẳng định overfit?** Train–validation gap của M3 phù hợp, nhưng dữ liệu nhỏ, learning curve không đơn điệu và còn khác local optimum. Cần thí nghiệm khác ngoài ngân sách Stage08 mới phân tách chắc hơn.
- **Vì sao không chọn seed tốt nhất?** Seed/khởi tạo là đối chứng sau chọn model. Chọn bằng validation lúc này tạo thêm vòng tuning; test bị cấm dùng.
- **Vì sao không gọi 70/70 top-2 là 100%?** Hệ trả đúng một nhãn; ba nhãn đầu sai. Top-2 không phải output/metric chính thức.
