# Prompt Codex — BT3 Stage02: Phân đoạn, MFCC và lưu phát hiện

Dán toàn bộ khối dưới đây vào Codex đang mở tại root repository Speech-Recognition-Final trên máy của tôi.

```text
Bạn đang triển khai BT3 của dự án XLTN: nhận dạng năm nguyên âm a/e/i/o/u không phụ thuộc người nói bằng MFCC và GMM-HMM.

Hãy thực sự đọc repo, cài đặt, chạy kiểm tra, chạy khảo sát Stage02 và tạo báo cáo bằng kết quả thật. Không chỉ lập kế hoạch hoặc đưa code minh họa. Chỉ hoàn thành Stage02 trong lượt này.

1. BỐI CẢNH VÀ PHẠM VI

- Đọc AGENTS.md và các hướng dẫn áp dụng trong repo; kiểm tra branch, git status và thay đổi có sẵn. Bảo toàn công việc của người khác, không reset/checkout hoặc ghi đè thay đổi hiện hữu.
- Đề DOCX “K23KTMT_Yêu cầu bài thi CK_Phân tích phổ và nhận dạng tiếng nói” là căn cứ chính. Tìm bản thực tế trong repo. Những báo cáo phân tích/ý tưởng là tham khảo, có thể điều chỉnh kỹ thuật nếu có lý do rõ ràng. Đề cho phép dùng thư viện; không cần biến đề xuất cũ thành ràng buộc.
- Đọc D:\HocTap\XLTN\CK\Speech-Recognition-Final\assignments\bt3\docs\KE_HOACH_TRIEN_KHAI_BT3.md, README BT3 , STAGE01_DATASET_ANALYSIS.md, báo cáo cấu trúc nếu có, configs/vowel_split.csv và các module nền liên quan. Không cần đọc tài liệu không liên quan.
- Stage01 đã báo cáo 140 train/28 speaker, 70 test/14 speaker, mono PCM16 16 kHz; không giao speaker ID hoặc hash/PCM. Đây là split cập nhật; không ép về 105/105 theo số cũ trong đề. Chỉ kiểm tra nhanh thay đổi so với Stage01, không làm lại toàn bộ EDA.
- Hướng đã thống nhất: trước mắt dùng hmmlearn cho GMM-HMM ở giai đoạn sau. Có thể dùng hàm trong src/speechlab nếu kiểm tra thấy phù hợp; không bắt buộc dùng chung, được viết adapter/module riêng trong BT3 khi cần.
- Phạm vi code/tài liệu chỉnh sửa chính là assignments/bt3/. Giữ Stage01 và BT1/BT2/BT4. Không sửa foundation, manifest chung, dataset gốc, gitignore hoặc dependency cấp repo ngoài phạm vi được phép. Runtime artifacts ghi theo chính sách repo trong results/bt3/.
- Dùng môi trường Python hiện có phù hợp repo trên Windows; kiểm tra interpreter và phiên bản thực tế. Không cài lại môi trường đang hoạt động hoặc nâng dependency hàng loạt. Nếu thiếu package, xử lý trong venv/phạm vi cho phép và ghi rõ.
- Không huấn luyện HMM/GMM, không grid search, không chạy recognition/accuracy trong Stage02. Không tự commit/push trong lượt này.

2. MỤC TIÊU STAGE02

Xây pipeline chuyển WAV thành chuỗi MFCC T×D, chuẩn bị hai vùng tín hiệu cho pilot sau này:
  A. full_speech: toàn vùng phát âm sau loại khoảng lặng hai đầu;
  B. stable_third: 1/3 giữa của cùng vùng phát âm đó.

Thực nghiệm, hình và thống kê Stage02 chỉ dùng 140 file TRAIN. Có thể đọc split metadata để xác minh separation; không trích feature, xem waveform test hoặc dùng test để chọn thuật toán/tham số.

Đầu ra HMM tương lai là chuỗi theo thời gian, không phải vector MFCC trung bình. Giữ cả hai phương án; chưa chọn phương án có accuracy tốt hơn khi chưa có mô hình.

3. PHÂN ĐOẠN TÍN HIỆU

- Đọc PCM sang float theo quy ước nhất quán; kiểm tra sr/channels/giá trị hữu hạn. Không sửa hay lưu đè WAV gốc, không âm thầm resample/normalize.
- Kiểm tra hàm endpoint hiện có và các giá trị tham chiếu. Dùng STE/RMS thích nghi làm khởi điểm; ZCR chỉ bổ trợ nếu cần. Tham số phải ở config, không hard-code riêng theo speaker/nhãn/file.
- Không mặc định 15% hai đầu luôn là nhiễu thuần; kiểm tra giả định trên train. Tránh một điểm nhiễu peak làm biên cắt sai hoặc nối mất một phần nguyên âm.
- Ghi biên phát âm gốc, padding nếu có và vùng 1/3 giữa. Định nghĩa rõ 1/3 tính trên vùng nào; nên tính trên vùng phát âm chưa thêm đệm, tránh để padding thay đổi ý nghĩa vùng ổn định.
- Lưu endpoint ở sample index và giây, duration, tỷ lệ thời gian giữ lại, ngưỡng thực tế và trạng thái từng file. Không tự loại những file có cờ RMS/duration ở Stage01.
- Chọn mẫu kiểm tra có hệ thống, seed cố định: đủ năm nguyên âm, nhiều speaker, có mẫu ngắn/dài, RMS thấp/cao và trường hợp bị cảnh báo. Lưu danh sách mẫu cùng lý do chọn trước khi lựa hình đẹp.
- Sinh hình waveform + năng lượng/ngưỡng + biên phát âm + hai vùng trích đặc trưng. Kiểm tra hình đã sinh và sửa lỗi biểu diễn nếu có. Không có nhãn endpoint thủ công thì chỉ kết luận mức hợp lý qua kiểm tra, không tự báo precision/recall phân đoạn.
- Nếu thuật toán chưa hợp lý, thử số ít điều chỉnh có lý do trên train và lưu lịch sử. Nếu thất bại vẫn còn, giữ dòng lỗi, nêu rõ; không âm thầm dùng toàn file hoặc bỏ mẫu.

4. MFCC VÀ ĐẶC TRƯNG ĐỘNG

Cấu hình khởi điểm:
- sr=16000; frame=25 ms (400 mẫu), hop=10 ms (160 mẫu), Hamming;
- zero-pad FFT lên 512 điểm, 40 Mel filters, dải 0–8000 Hz;
- 13 hệ số tĩnh C0–C12; C0 không được gọi đồng nhất với log-energy;
- D13=static; D26=[static, delta]; D39=[static, delta, delta-delta];
- không CMN/CMVN theo file, không fit global scaler ở Stage02; không thêm pre-emphasis/lifter mặc định nếu không có lý do được ghi rõ.

Kiểm tra code/thư viện thực tế trước khi chốt chi tiết. Ghi rõ power spectrum, chuẩn Mel/normalization, log và floor, DCT type/normalization, dạng Hamming, frame alignment và tail-padding policy. Nếu kế thừa quy ước khác thì giải thích và cấu hình tường minh, không âm thầm đổi.

Lưu ý quan trọng: win_length=400 và n_fft=512 trong một số API không đồng nghĩa chia khung 400 mẫu. Bảo đảm framing thực sự 25 ms; có thể chia frame400 rồi window và zero-pad FFT512. Thêm kiểm tra số frame theo các độ dài tín hiệu đã biết. Không dùng padding center không khai báo.

Delta dùng hồi quy theo thời gian với cửa sổ5 frame làm mốc, ghi rõ cách tính bậc2 và xử lý biên. Tính riêng mỗi WAV/vùng, tuyệt đối không tính xuyên hai utterance. Với chuỗi ngắn, dùng quy tắc biên đã định nghĩa, ghi cảnh báo mức tin cậy; không lặp audio hoặc kéo dài chuỗi chỉ để đủ số state.

Áp dụng cùng phương pháp feature cho A/B; ghi rõ crop trước hay sau tính đặc trưng động. Khởi điểm crop waveform theo từng vùng rồi tính static/delta trong vùng đó để mỗi ứng viên có ranh giới minh bạch. Chú thích rằng độ dài và ngữ cảnh delta cùng thay đổi giữa hai vùng.

Giữ shape[T,D], dtype, timestamps quy về WAV gốc, region offsets, sample_id và thứ tự frame. Các file khác nhau có thể có T khác nhau. Không lấy trung bình theo thời gian cho đầu vào HMM.

Có thể cache static/delta một lần rồi ghép D13/26/39; cache key phải nhận diện nội dung WAV, region, toàn bộ tham số feature và phiên bản thuật toán, tránh dùng lại cache sai. Không tạo nhiều bản sao code pipeline cho các script.

5. KHẢO SÁT VÀ HÌNH PHỤC VỤ BÁO CÁO

Tạo bảng cho từng file train và từng vùng, kèm summary theo nhãn/toàn train:
- raw duration, speech duration, speech/raw ratio, số frame A/B;
- min/median/mean/max và các quantile có ích;
- số chuỗi rất ngắn, bao gồm T<5 và T<9 như các cờ chẩn đoán, không gọi đây là điều kiện HMM bắt buộc;
- số lỗi endpoint/feature, NaN/Inf và những mẫu cần xem lại.

Hình ưu tiên, có thể gộp panel để tránh quá nhiều ảnh lặp:
- waveform/endpoint đại diện và các trường hợp khó;
- phân bố speech/raw ratio và số frame full_speech vs stable_third;
- heatmap static/delta/delta-delta của cùng file, thang màu được chú thích rõ;
- scatter hai chiều MFCC trực tiếp (C1,C2, ghi chỉ số) màu theo nguyên âm trên train. Lấy mẫu cân bằng có seed để một file dài không chi phối; lưu cách chọn điểm. Có thể thêm so sánh cùng nguyên âm ở một vài speaker nếu hữu ích.

Scatter là minh họa hai chiều; không dùng mức tách cụm nhìn bằng mắt để khẳng định accuracy, chọn tham số hoặc kết luận HMM sẽ tốt hơn. Hình trung bình theo file nếu có chỉ để minh họa, không thay input chuỗi.

6. NHẬT KÝ PHÁT HIỆN — YÊU CẦU CỦA NGƯỜI DÙNG

Trong lúc khảo sát hãy ghi ngay các quan sát thú vị, trường hợp bất thường, giả thuyết, thử nghiệm không cải thiện và quyết định kỹ thuật để sau này viết báo cáo. Không đợi đến cuối rồi chỉ chọn kết quả đẹp.

Duy trì assignments/bt3/docs/RESEARCH_FINDINGS.md hoặc vị trí tương đương đã có. Mỗi mục gồm:
- ID ổn định, stage, ngày, tiêu đề và câu mô tả;
- trạng thái: quan sát / giả thuyết / đã kiểm chứng / bị bác bỏ;
- phạm vi dữ liệu, số mẫu, sample_id cụ thể;
- số liệu và đường dẫn CSV/hình nguồn, run_id, config/revision;
- ý nghĩa có thể có, giải thích khác/giới hạn, cách kiểm chứng tiếp;
- một câu gợi ý trình bày trong báo cáo và mức phù hợp đưa vào slide.

Không gọi một giả thuyết là đã kiểm chứng chỉ vì có một hình minh họa; không suy ra tác động lên nhận dạng ở Stage02. Không bịa phát hiện để đủ số lượng. Nếu chưa có điều đáng kể, ghi trung thực.

Tạo/cập nhật danh mục hình chọn lọc với tên hình, caption tiếng Việt, hình giải thích điều gì, phạm vi train và đường dẫn kết quả gốc. Dùng nhãn đơn vị/trục rõ, độ phân giải đủ in; giữ dữ liệu gốc và script sinh lại hình.

Nếu results bị Git ignore, lưu một số ít hình/bảng bằng chứng cần thiết trong vùng docs/assets được phép theo dõi của BT3 và dùng link tương đối. Không thay gitignore, không chép cả cache vào Git. Giữ lịch sử phát hiện khi các stage sau bổ sung hoặc bác bỏ chúng.

7. KIỂM TRA, TÁI LẬP VÀ NGHIỆM THU

Chạy những kiểm tra có ý nghĩa cho phần vừa thay đổi:
- frame-count/window/FFT đúng quy ước, không bị thay bởi n_fft;
- các block static/delta của D13/26/39 nhất quán, số frame/timestamp đúng;
- delta không xuyên ranh giới file, hành vi chuỗi ngắn được xác định;
- im lặng/chuỗi quá ngắn được báo lỗi/cảnh báo rõ, không bị bỏ im lặng;
- chỉ 140 file train dự kiến được đưa vào khảo sát, không có test;
- tất cả sample_id/vùng có dòng trạng thái, kể cả lỗi;
- WAV gốc không thay đổi; dùng hash Stage01 để đối chiếu nếu sẵn có;
- chạy lại cùng config cho kết quả tương đương và không ghi đè run trước.

Không viết bộ test lớn chỉ để kiểm tra từng dòng code. Tập trung các bất biến có thể làm sai thực nghiệm. Nếu chỉ có vấn đề phạm vi Git từ thay đổi cũ, báo rõ phần cũ/phần mới, không sửa hộ ngoài nhiệm vụ.

Đề xuất CLI: python -m assignments.bt3.stage02.run --project-root .
Điều chỉnh theo cấu trúc thực tế nếu cần, rồi thực sự chạy lệnh tương ứng trong môi trường repo. Output dùng results/bt3/stage02/<run_id>/ theo chính sách hiện có, gồm config hiệu lực, metadata/summary, cache index, sample selection, environment, log, thời gian và figures. Không khẳng định đã chạy nếu bị thiếu môi trường hoặc dữ liệu.

8. BÁO CÁO TRẢ LẠI

Tạo báo cáo Markdown “STAGE02_PREPROCESSING_MFCC_REPORT.md” ở vùng BT3 phù hợp và cập nhật README BT3. Báo cáo cần có:
- hiện trạng đã kiểm tra; hàm dùng chung/hàm viết mới và lý do;
- thuật toán/định nghĩa region, cấu hình feature đầy đủ;
- bảng kết quả thật đủ hai vùng, lỗi/cảnh báo và hình quan trọng;
- kết quả kiểm tra kỹ thuật và lệnh chạy lại;
- mục “Phát hiện đáng chú ý” liên kết nhật ký và bằng chứng;
- file tạo/sửa, đường dẫn artifacts và phần bị chặn nếu có;
- kết luận đã sẵn sàng Stage03 hay chưa, việc còn mở và ứng viên cần pilot.

Kết thúc bằng tóm tắt ngắn cùng danh sách file tôi nên gửi lại ChatGPT: báo cáo Stage02, RESEARCH_FINDINGS.md, summary CSV và khoảng 3–5 hình tiêu biểu/trường hợp khó. Liệt kê đường dẫn chính xác. Không gửi toàn bộ cache hoặc hàng trăm log vào câu trả lời.

Thực hiện đến khi Stage02 có kết quả thật và báo cáo, hoặc xác định rõ blocker không thể tự giải quyết trong phạm vi được phép. Tự xử lý các lựa chọn kỹ thuật nhỏ có thể kiểm chứng, không dừng xin xác nhận liên tục. Chưa chuyển sang Stage03.
```
