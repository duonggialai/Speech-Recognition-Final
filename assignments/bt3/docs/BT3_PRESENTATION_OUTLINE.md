# Dàn ý thuyết trình BT3 (khoảng 3–4 phút)

Nhóm điều chỉnh số slide và thời lượng theo bố cục chung. Các hình dưới đây lấy từ [danh mục hình cuối](BT3_FINAL_FIGURE_INDEX.md).

## Slide 1 — Bài toán và protocol (25–35 giây)

**Hình:** sơ đồ đơn giản `WAV → endpoint → chuỗi MFCC → 5 Forward score → nhãn`.

- Năm nhãn nguyên âm /a,e,i,o,u/, một HMM cho mỗi nhãn.
- 28 speaker/140 WAV train và 14 speaker/70 WAV test theo manifest vật lý.
- Chọn model bằng bốn fold chia theo speaker; khóa xong mới dùng test.

## Slide 2 — Quyết định vùng tiếng nói và đặc trưng (30–40 giây)

**Hình:** [ví dụ endpoint Stage02](assets/stage02_endpoint_04MHB_i.png) hoặc hình MFCC Stage02.

- Guard v2 bảo vệ âm yếu ở mép; pilot so vùng full speech với một phần ba giữa.
- Full speech thắng ở bốn cấu hình neo; scaler theo fold không đổi nhãn trong pilot.
- D26 cuối gồm 13 MFCC tĩnh + 13 delta; giữ chuỗi frame theo thời gian.

## Slide 3 — Grid và khóa cấu hình (40–45 giây)

**Hình:** [heatmap 27 cấu hình](assets/stage07_grid_heatmaps_eligible.png); [trade-off](assets/stage07_tradeoff_per_hmm.png) nếu còn chỗ.

- Grid D13/26/39 × S3/4/5 × M1/2/3: 27/27 hợp lệ, 108 fold job, 540 fit.
- D26/S5/M1 đạt 133/140 OOF (95,00%); hai cấu hình sau đều 131/140.
- Một Gaussian/state đủ thắng grid này; 264 tham số/HMM, tổng 1.320 cho năm HMM.
- OOF là train validation để chọn, chưa phải kết quả test độc lập.

## Slide 4 — Fit cuối và kiểm tra bundle (25–35 giây)

**Hình:** [năm đường EM](assets/stage07_em_captioned.png).

- Fit mới năm model, 28 WAV train/lớp; không warm-start từ fold.
- EM dừng sau 12/20/44/28/26 vòng theo thứ tự a/e/i/o/u; không warning.
- Bundle nạp lại đã đối chiếu trên train; trục y riêng nên không so likelihood giữa lớp.

## Slide 5 — Kết quả test và lỗi (40–50 giây)

**Hình:** [confusion test](assets/stage07_confusion_captioned.png).

- 70/70 file xử lý được; 67/70 đúng = 95,71%.
- /a,e,i/ mỗi lớp một lỗi; /o,u/ recall 14/14 nhưng precision không đạt 100%.
- Ba nhầm: a→o, e→o, i→u; chưa có bằng chứng xác định nguyên nhân.

## Slide 6 — Viterbi và kết luận (30–40 giây)

**Hình:** [Viterbi /e/→/o/](assets/stage07_viterbi_aligned_42FQT_e.png).

- Năm mẫu được chọn trước bằng seed 42; giữ cả mẫu sai để minh họa.
- Với mẫu e→o, đường state thuộc HMM /o/ đã dự đoán; trục thời gian ba panel thẳng hàng.
- State 0–4 là trạng thái ẩn; không gán chúng trực tiếp thành nguyên âm/âm vị.
- Test nhỏ; không tuning lại model từ ba lỗi.

## Trả lời ngắn khi hỏi

- **Vì sao không lấy vector MFCC trung bình?** Trung bình làm mất thứ tự và độ dài chuỗi; HMM dùng biến thiên theo thời gian.
- **Vì sao D26/S5/M1?** Quy tắc chọn đã khóa trên bốn fold train; cấu hình này đúng 133/140 OOF, cao nhất grid.
- **State và nhãn nguyên âm khác nhau?** Có năm model tương ứng năm nhãn; mỗi model có năm state ẩn nội bộ.
- **Forward và Viterbi?** Forward cộng xác suất trên mọi đường state để chấm nhãn; Viterbi lấy một đường state có xác suất cao nhất để minh họa.
- **M=1 có hợp lệ?** Có. Nó là trường hợp một Gaussian/state trong họ GMM-HMM đã tìm kiếm; không có weight mixture tự do.
- **Vì sao CV 95,00% và test 95,71% khác?** Chúng dùng hai tập speaker và vai trò khác nhau; chênh lệch không chứng minh riêng tác dụng retrain.
