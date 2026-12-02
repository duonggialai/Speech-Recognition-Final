# Reference Notes - Stage 0

Ngày đọc: 02/12/2026. Tám PDF trong `Tai lieu tham khao/` đã được kiểm kê. Các ghi chú dưới đây phân biệt nội dung tài liệu với tham số bắt buộc của đề.

## Bảng ánh xạ tài liệu sang module

| Tài liệu | Trang/slide đã kiểm tra | Nội dung dùng được | Ảnh hưởng đến thiết kế |
|---|---|---|---|
| `Chapter6_SPEECH SIGNAL PROCESSING_NKDuy.pdf` | Slide 13; 17-25; 29-31; 49-54 | Xử lý short-time; speech/silence bằng STE hoặc magnitude average và threshold; ZCR cho voiced/unvoiced; FFT theo frame | Endpoint baseline dựa energy/MA, lưu biên; không dùng ZCR một mình để cắt toàn bộ speech |
| `Hands-on lab on Speech Processing-Time-domain processing_2021.pdf` | Trang 1-10 | STE, ZCR, Hamming window và ví dụ V/U/S classification | Dùng làm tài liệu kiểm thử đặc trưng thời gian; không coi code/threshold ví dụ là yêu cầu đề |
| `Hands-on lab on Speech Processing-Frequency-domain processing_2021.pdf` | Trang 1-6 | STFT/spectrogram, windowed analysis, Hamming và magnitude FFT; ví dụ dùng 1024 điểm | Hỗ trợ BT1 và kiểm thử FFT; không suy ra `N_FFT=1024` là cấu hình duy nhất |
| `Short-Term Frequency Domain Processing of Speech_IIT GUWAHATI Virtual Lab.pdf` | Trang 1-18, trọng tâm 5 và 9-15 | Khung phân tích ngắn khoảng 10-30 ms, dịch 5-10 ms; ảnh hưởng window và độ dài khung đến phổ | 25 ms/10 ms + Hamming là baseline hợp lý nhưng vẫn là đề xuất cần ghi config |
| `Spectrogram-Cepstrum-and Mel-Frequency Analysis_CMU.pdf` | Slide 4-15; 16-39; 40-49 | Spectrogram; spectral envelope/cepstrum; Mel filters; pipeline MFCC | Chốt pipeline khái niệm FFT -> Mel filters -> log -> cepstral coefficients; mọi tham số thư viện phải khai báo rõ |
| `CITA_SoSanhPhuongPhapDuongBaoPhovaPhuongPhapAnhPhoTrongTimKiemAmNhac_NKDuy_2021.pdf` | Trang 2-5 | Kiến trúc trích đặc trưng và so khớp; MFCC codebook bằng K-means; Euclidean | Hỗ trợ mô hình BT1/BT2. Tham số 30 ms/20 ms, MFCC 64 và K của bài tìm kiếm nhạc không phải yêu cầu của bài thi |
| `Paper_2017_CITA_Hoa_ĐiềuKhiểnBằngGiọngNói.pdf` | Trang 2-4 và 7 | Continuous HMM; ba bài toán đánh giá/giải mã/huấn luyện; Forward, Viterbi, Baum-Welch; `nStates`, `nMixes`; thực nghiệm MFCC 39 | Hỗ trợ BT3/BT4. Bài báo dùng 12 MFCC + energy rồi delta/delta-delta, diagonal covariance, states 3-7, mixes 1-5; chỉ dùng làm tham khảo |
| `Luận văn_PHÂN TÍCH FORMANT CÁC NGUYÊN ÂM_PĐThiện_2021.pdf` | Mục lục; trang PDF 31-44 và phần thực nghiệm 45-68 | Formant và đặc trưng nguyên âm; FFT/LPC/Cepstrum trong phân tích formant | Tài liệu hỗ trợ diễn giải lỗi/nguyên âm, không thay đặc trưng bắt buộc FFT/MFCC của đề |

## Kết luận kỹ thuật có thể dùng

### Endpoint detection

- Tài liệu Chapter 6 mô tả speech/silence discrimination bằng đặc trưng mức tín hiệu theo frame và threshold.
- STE nhấn mạnh mẫu biên độ lớn; magnitude average ít nhạy với đỉnh lớn hơn.
- Threshold phải liên quan phân bố đặc trưng hoặc thống kê noise/training, không nên là số tùy ý không có log.
- ZCR hữu ích cho voiced/unvoiced nhưng âm vô thanh có thể mang năng lượng thấp; BT4 không được loại mọi đoạn năng lượng thấp như silence.
- Tài liệu chưa cung cấp một bộ ngưỡng duy nhất bắt buộc cho dataset này. Stage 1 phải triển khai baseline cấu hình được và kiểm tra waveform thật.

### FFT và short-time processing

- Phân tích phổ tiếng nói cần window theo frame vì tín hiệu chỉ gần dừng trong khoảng ngắn.
- Hamming là lựa chọn khởi đầu có căn cứ; 25 ms frame và 10 ms hop nằm trong dải tham khảo nhưng không phải con số bắt buộc của đề.
- Đề BT1 gọi số chiều vector bằng `N_FFT`. Baseline thiết kế dùng `abs(fft(frame, n=N_FFT))` đủ `N_FFT` phần tử để bám chữ của đề; cần xác nhận với video/code giảng viên trước khi khóa báo cáo.

### MFCC

- Pipeline được xác minh: windowed spectrum -> Mel filter bank -> log Mel spectrum -> cepstral transform.
- BT2 yêu cầu 13 chiều. Việc dùng C0 hay thay bằng log-energy chưa được đề nói rõ.
- BT3/BT4 hiểu 26 và 39 là 13 static + 13 delta (+13 delta-delta), phù hợp mô tả đặc trưng động trong đề.
- Bài báo HMM dùng biến thể 12 hệ số + energy. Không tự áp biến thể này cho BT2 nếu chưa xác nhận.

### K-means và Euclidean

- Bài báo tìm kiếm âm thanh hỗ trợ mô hình codebook: gom vector đặc trưng bằng K-means và so khớp theo khoảng cách.
- Đề BT2 cụ thể hơn bài báo: cluster riêng từng nguyên âm trên toàn bộ frame thuộc vùng ổn định, rồi chọn nhãn của centroid gần nhất.

### GMM-HMM

- Một model riêng cho mỗi lớp là phù hợp mô hình isolated-word/sound recognition.
- Đánh giá lớp phải dùng likelihood chuỗi quan sát; Viterbi dùng giải mã đường trạng thái, không tự động thay cho Forward likelihood khi phân loại maximum likelihood.
- Baum-Welch/EM phải lưu history và trạng thái hội tụ.
- Diagonal covariance và left-to-right topology là các baseline hợp lý cho dữ liệu nhỏ, nhưng đề không bắt buộc; ưu tiên code mẫu của giảng viên nếu được cung cấp.

## Tài nguyên liên quan chưa có

- Slide `Nhận dạng tiếng nói rời rạc với HMM_NKDuy` và link GitHub cuối slide.
- `Luận văn_Nhận dạng tiếng nói_LNHuy_2018`.
- Video hướng dẫn hoặc transcript.
- Mẫu quyển báo cáo.
- Nội dung post Teams về GitHub.
- Dataset BT4 và `TextLabels`.

Không tuyên bố đã đọc các tài nguyên trên cho đến khi chúng xuất hiện trong workspace.
