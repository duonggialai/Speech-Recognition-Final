# Prompt Codex — BT3 Stage07: Hoàn thiện hình, báo cáo và bàn giao

Dán khối dưới vào Codex tại root repository Speech-Recognition-Final. Đây là bước hoàn thiện sản phẩm, không phải một vòng tối ưu model mới.

```text
Tiếp tục BT3/XLTN sau Stage05–06. Hãy thực hiện phần hoàn thiện hình, tài liệu và đóng gói để nhóm dùng kết quả vào báo cáo/thuyết trình. Giữ nguyên toàn bộ quyết định mô hình và số liệu thực nghiệm đã khóa.

1. HIỆN TRẠNG VÀ PHẠM VI

Đọc AGENTS.md áp dụng, git status, README BT3, ba báo cáo Stage05/06/tổng hợp, RESEARCH_FINDINGS.md và artifact run results/bt3/stage05_06/final_20261208/. Bảo toàn thay đổi có sẵn. Code/tài liệu trong assignments/bt3/ theo ownership; sản phẩm tự sinh trong results/bt3/ theo chính sách repo. Không reset/checkout/commit/push, không sửa BT1/BT2/BT4, dataset, split, foundation hoặc gitignore vượt phạm vi.

Kết quả đã được đối chiếu từ CSV gửi ChatGPT:
- 27 cấu hình, 108 fold job, 540 fit CV; toàn bộ complete/eligible, 0 warning/failure/max_iter theo bảng tổng hợp.
- P0 full_speech không scaler, feature bt3-stage02-v2, covariance diag neutral ML, temporal/C0 initialization deterministic, EM log/tol 0,01/cap 300.
- Chọn D26/S5/M1 bằng 133/140=95,00% OOF; fold 31/34/34/34. Hai hàng tiếp theo D26/S4/M3 và D39/S4/M2 đều 131/140.
- Năm model retrain mới, 28 WAV/lớp. EM iterations a/e/i/o/u=12/20/44/28/26, không warning theo báo cáo.
- Test 70 file, 0 lỗi xử lý, 67 đúng=95,71%. Ba lỗi: test/35MMQ/a->o; test/42FQT/e->o; test/42FQT/i->u.
- Năm mẫu Viterbi đã chọn trước: test/42FQT/e, test/38MDS/a, test/40MHS/u, test/33MHP/a, test/45MDV/u.

Xác minh bằng file local trước khi viết tài liệu. Không fit model, không chạy lại grid, không score model khác trên test, không đổi D/S/M/endpoint/prior/seed từ ba lỗi test. Không cần chạy lại toàn pipeline để sửa hình.

Trước chỉnh trình bày, ghi SHA-256 các file số liệu gốc quan trọng, MODEL_SELECTION_LOCK.json, final_bundle.joblib và FINAL_RUN_MANIFEST.json. Giữ nguyên chúng. Ghi sản phẩm trình bày vào thư mục/version riêng để còn bằng chứng hình cũ; không sửa lịch sử lock/manifests nhằm khớp tài liệu mới.

2. SỬA CĂN TRỤC THỜI GIAN HÌNH VITERBI

Hình viterbi_test_42FQT_e hiện có panel MFCC hẹp hơn waveform/state path vì colorbar chiếm diện tích riêng của panel đó. Mặc dù timestamp có thể đúng, cùng một thời điểm không thẳng hàng theo chiều dọc trên trang. Sửa layout cho cả 5 hình Viterbi test:
- waveform, MFCC và state path có CÙNG tọa độ trái, CÙNG chiều rộng vùng dữ liệu, CÙNG xlim và đơn vị giây theo WAV gốc;
- dành một cột colorbar riêng bằng GridSpec 3x2 hoặc cách tương đương; không để colorbar chỉ co panel MFCC;
- sharex và ghi nhãn trục dưới rõ ràng, title sample/true/pred/status/D/S/M; không kéo giãn dữ liệu hay sửa state/timestamp để làm hình khớp;
- MFCC D26 đúng static13+delta13, chú thích biên hai block nếu hữu ích, colorbar có tên/đơn vị giá trị; state0–4 là state ẩn, không tự gán âm vị/khoảng lặng;
- giữ đúng model dự đoán ở mẫu sai 42FQT/e: đường thuộc model /o/, không đổi sang model /e/.

Dùng viterbi_paths/selection/status, feature cache và WAV nguồn để vẽ lại. Nếu thiếu ma trận MFCC đã lưu, được trích lại bằng đúng config đã khóa chỉ để hiển thị; không tính lại nhãn/score, không fit hoặc thay endpoint. Lấy true/pred/status từ prediction CSV gốc.

Trường hợp 42FQT/e có full_start 3520 samples, sr 16000, T 49, frame 400/hop 160: tâm frame đầu 0,2325 s, cuối 0,7125 s. Kiểm tra lại từ file local thay vì hard-code cho mọi hình. Sau layout/canvas draw, kiểm tra cùng một t (đầu/giữa/cuối) ánh xạ ra cùng pixel-x trên cả 3 axes dữ liệu trong sai số nhỏ, ví dụ 1 px; kiểm tra trực quan PNG mới. Phân biệt frame centers với các cạnh ô imshow; không làm lệch nửa hop vì extent.

Không thay danh sách 5 mẫu đã chọn để có hình đẹp hơn hoặc toàn dự đoán đúng. Giữ các hình cũ như lịch sử và chỉ rõ bản trình bày mới.

3. LÀM RÕ ĐƠN VỊ THAM SỐ VÀ CÁC NHÃN HÌNH

Grid dùng công thức tham số S*(2*D*M+M-1)+(S-1). Đây là số tham số tự do của MỘT HMM nguyên âm.
- D26/S5/M1 có 264 tham số/HMM, 5 HMM tổng 1.320 tham số. Cụ thể mỗi HMM 260 emission + 4 transition; start cố định, một mixture có weight cố định 1 nên không thêm bậc tự do.
- Sửa trục trade-off thành “Tham số tự do / HMM” hoặc nhãn tương đương; caption ghi hệ có 5 HMM, tổng gấp 5. Không sửa giá trị 264 trong grid/lock thành 1320 vì đó là đơn vị đúng của bảng hiện tại.
- Nêu model cuối dùng 1 Gaussian/state, là trường hợp một mixture của họ GMM-HMM đã khảo sát, không mô tả thành 3 Gaussian/state. D26 là 13 static + 13 delta, không có delta-delta trong model cuối.
- Heatmap hiện có chú thích “* ineligible” dù tất cả 27 candidate eligible. Có thể bỏ chú thích này hoặc thay bằng ghi chú 27/27 hợp lệ nếu kiểm tra CSV xác nhận; không để tiêu đề gây hiểu rằng toàn D13/D26/D39 không hợp lệ.
- Confusion test giữ nguyên số liệu, tô đủ đồng hạng: o/u đúng 14/14; a/e/i cùng 1 lỗi; ba ô nhầm đều 1. Caption nói rõ rows=true, columns=predicted, tổng 70/diagonal 67.
- EM cuối có 28 chuỗi/lớp, các subplot có thang y riêng; không so độ cao likelihood giữa lớp như chất lượng phân loại. Không làm mượt đường hoặc bỏ iteration.

4. BIÊN TẬP PHẦN BT3 DÙNG GHÉP BÁO CÁO

Tạo BT3_REPORT_READY.md hoặc tên tương đương trong docs BT3, nội dung cô đọng dự kiến khoảng 3–4 trang khi dàn trang, để ghép vào báo cáo TOÀN NHÓM tối đa 20 trang theo đề. Chưa xuất PDF/PPTX khi chưa có bố cục toàn nhóm. Văn phong tiếng Việt tự nhiên, tập trung step-by-step, hình và số liệu, không chép lý thuyết dài.

Nội dung cần có:
- Mục tiêu/input/output: một WAV nguyên âm -> chuỗi MFCC -> 5 model score -> nhãn; nhận dạng không phụ thuộc speaker theo protocol đã dùng.
- Dataset 28/140 train, 14/70 test, 4-fold theo speaker, không overlap; quy trình lựa chọn trước retrain/test.
- Từ khảo sát đến thiết kế: endpoint mép không luôn là nhiễu, guard v2; full_speech vs 1/3 giữa; scaler không đổi nhãn trong pilot; giữ nguyên giới hạn bằng chứng.
- Grid 27: D13/26/39,S3/4/5,M1/2/3; bảng/hình và tiêu chí chọn. Nêu95,00% OOF là validation dùng lựa chọn, không phải test; chênh 2 file với nhóm sau không chứng minh ưu thế chắc chắn.
- Cấu hình cuối 26/5/1, 5 model mới × 28 chuỗi, EM/reload;264 tham số/HMM,1.320 toàn hệ.
- Test 67/70=95,71%, confusion/per-class errors; 5 Viterbi ngẫu nhiên, có ví dụ sai vẫn decode model dự đoán.
- Phát hiện: nhiều mixture/state không luôn tốt hơn; D26 thắng grid này nhưng không suy delta-delta luôn vô ích; nguyên nhân lỗi test chưa được chứng minh và không tuning sau test.
- Giới hạn và tái lập, link tương đối tới artifact/config/source.

Không cộng 4 anchor thành 560 mẫu độc lập, không gọi 3.780 OOF rows là 3.780 WAV độc lập. Không nói test cao hơn CV chứng minh retrain tăng accuracy; đây là hai tập speaker khác nhau. Precision/recall phải đúng: o/u recall 100% nhưng precision lần lượt 87,50%/93,33%; không gọi chúng hoàn hảo theo mọi chỉ số.

Nếu nhắc kết quả BT1/BT2, chỉ dùng số liệu gốc có nguồn và cùng split; ghi khác preprocessing/model-selection protocol. Không gán chênh lệch là lợi ích riêng của HMM. Mỗi claim định lượng phải có CSV/run/figure nguồn, không bịa số liệu hoặc trích dẫn.

Tạo BT3_PRESENTATION_OUTLINE.md gồm khoảng 5–6 slide với tiêu đề, hình nên dùng, 3–4 ý nói ngắn/slide và gợi ý thời lượng phần BT3 khoảng 3–4 phút để nhóm điều chỉnh. Tập trung quyết định và kết quả; có vài câu trả lời ngắn cho: vì sao không dùng vector MFCC trung bình; vì sao chọn 26/5/1; state khác nhãn nguyên âm thế nào; Forward khác Viterbi thế nào; vì sao một mixture là hợp lệ; vì sao CV và test khác nhau. Không tạo lý thuyết dài hoặc soạn PPTX ngoài yêu cầu.

5. NHẬT KÝ PHÁT HIỆN, HÌNH CHỌN LỌC VÀ README

Cập nhật RESEARCH_FINDINGS.md, giữ lịch sử/ID, thêm phát hiện layout và làm rõ đơn vị tham số nếu cần. Các quan sát từ test chỉ dùng thảo luận, không quay lại tối ưu. Tạo/cập nhật danh mục hình cuối với caption tiếng Việt, hình giải thích gì, nguồn CSV/run, trạng thái train/CV/test, bản cũ/mới và link tương đối.

Chọn ít hình đủ dùng trong docs/assets được phép theo dõi; có thể giữ panel tổng hợp cho 5 EM và 5 Viterbi để đỡ chiếm trang, nhưng vẫn giữ 5 hình riêng đúng yêu cầu. Không dùng file test chưa chọn thay cho 5 mẫu đã khóa.

README nêu rõ:
- môi trường/phiên bản đã kiểm thử và lệnh điều phối CV->retrain->test;
- lệnh inference 1 WAV với bundle đã lưu, không cần train data/không fit;
- vị trí dữ liệu, bundle, run/checkpoints, file nhỏ cần bàn giao và file nào bị Git ignore;
- cách tái tạo nếu clone không có results/model; dataset lấy ở đâu theo cấu trúc thật;
- các việc cần người tích hợp xử lý nếu .gitignore/scope hoặc cách bàn giao dataset chưa đáp ứng đề. Không tự sửa ownership cấp dự án.

Kiểm tra read-only các link/path quan trọng, presence 5 model/5 EM/70 predictions/5 Viterbi và số liệu tài liệu. Không chạy lại toàn grid hoặc test khi các verification hiện có đã đủ và chỉ sửa docs/plots. Nếu muốn chạy smoke CLI thì dùng WAV train, cùng bundle, không fit. Không gửi/nộp/chia sẻ email hay tạo PR trong lượt này.

6. NGHIỆM THU VÀ TRẢ KẾT QUẢ

Tạo STAGE07_HANDOFF_REPORT.md gồm file tạo/sửa, các hình đã sửa, bằng chứng pixel-x alignment, tham số mỗi model/toàn hệ, kiểm tra các hash số liệu/lock/bundle/manifest gốc không đổi, đường dẫn các bản report/outline/figure index và những việc ngoài phạm vi BT3 còn mở.

Có thể lưu HANDOFF_MANIFEST.json riêng liên kết các sản phẩm trình bày mới với run/lock/bundle/source plot hashes; không thay FINAL_RUN_MANIFEST của lần thực nghiệm.

Hoàn thành công việc được phép, không chỉ đề xuất kế hoạch. Câu trả lời cuối ngắn, liệt kê file tôi gửi lại ChatGPT: STAGE07_HANDOFF_REPORT.md, BT3_REPORT_READY.md, BT3_PRESENTATION_OUTLINE.md, figure index, một hình Viterbi đã căn đúng trục và trade-off đã rõ đơn vị. Báo rõ nếu có blocker hoặc sản phẩm chưa đủ; không tuyên bố hoàn tất việc nộp báo cáo toàn nhóm.
```
