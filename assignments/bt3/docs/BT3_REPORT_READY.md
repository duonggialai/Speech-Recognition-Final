# BT3 — Nhận dạng năm nguyên âm bằng MFCC và GMM-HMM

## Bài toán và dữ liệu

Đầu vào là một WAV phát âm riêng lẻ /a/, /e/, /i/, /o/ hoặc /u/. Hệ thống xác định vùng tiếng nói, trích chuỗi MFCC theo thời gian, tính Forward log likelihood trên năm HMM và trả về nhãn có score lớn nhất. Mỗi nguyên âm có một model; các state bên trong model là trạng thái ẩn, không phải năm nhãn nguyên âm. Thiết kế hướng tới nhận dạng speaker chưa gặp trong train theo [manifest split cố định](../../../configs/vowel_split.csv).

Dataset gồm 28 speaker × 5 WAV = 140 WAV train ở `Dataset_vowels/NguyenAmHuanLuyen-16k/` và 14 speaker × 5 WAV = 70 WAV test ở `Dataset_vowels/NguyenAmKiemThu-16k/`. Bốn fold validation được tách theo `speaker_id`, không có speaker chung giữa fit và validation. Toàn bộ khảo sát pipeline và chọn cấu hình diễn ra trên train; sau khi khóa cấu hình mới fit lại năm model bằng cả 140 WAV và đánh giá một lần trên 70 test. Nguồn: [fold manifest](../../../results/bt3/stage05_06/final_20261208/cv/fold_manifest.csv), [lock](../../../results/bt3/stage05_06/final_20261208/cv/MODEL_SELECTION_LOCK.json), [test metrics](../../../results/bt3/stage05_06/final_20261208/test/test_metrics.json).

## Từ khảo sát đến đặc trưng

Khảo sát Stage02 cho thấy mép tín hiệu có thể chứa nguyên âm yếu; cắt theo năng lượng đơn giản có nguy cơ mất tiếng nói. Endpoint guard `bt3-stage02-v2` giữ vùng `full_speech` có đệm và kiểm tra tương phản năng lượng. Pilot Stage04 so `full_speech` với `stable_third` (một phần ba giữa) trên bốn cấu hình neo: `full_speech` đạt 125/128/130/127 trên 140 OOF, còn `stable_third` đạt 122/118/119/119. StandardScaler fit trong từng train fold không đổi nhãn ở các cặp pipeline tương ứng của pilot; đây là quan sát trên bốn neo, không phải định lý chung. Vì vậy chọn P0 `full_speech`, không scaler cho grid. Nguồn: [báo cáo Stage02](../STAGE02_PREPROCESSING_MFCC_REPORT.md), [báo cáo pilot](../STAGE04_PREPROCESSING_PILOT_REPORT.md), [pilot summary](../../../results/bt3/stage04/pilot_20261208/pilot_summary.csv).

Đặc trưng thử ba độ dài D13, D26, D39. Cấu hình cuối D26 gồm 13 hệ số MFCC tĩnh và 13 delta; không chứa delta-delta. Chuỗi có độ dài T theo từng WAV, do đó giữ thông tin thứ tự frame thay vì gom thành một vector trung bình. Cấu hình MFCC và endpoint của run nằm trong [stage02_config.yaml](../../../results/bt3/stage05_06/final_20261208/cv/stage02_config.yaml).

## Grid trên train và quyết định khóa

Grid xét 3 số chiều D={13,26,39}, 3 số state S={3,4,5}, 3 số mixture/state M={1,2,3}: tổng 27 cấu hình, mỗi cấu hình qua bốn fold speaker. Có 108 fold job, 540 lượt fit HMM; 27/27 candidate hoàn chỉnh và hợp lệ, không warning, failure hoặc chạm cap EM. Mỗi candidate tạo 140 dự đoán OOF trên **cùng** tập train, vì vậy 3.780 dòng prediction không phải 3.780 WAV độc lập. Tiêu chí chọn là số OOF đúng, sau đó độ lệch chuẩn fold, số tham số, rồi thứ tự D/S/M. Nguồn: [protocol](../stage05_06/protocol.yaml), [grid summary](../../../results/bt3/stage05_06/final_20261208/cv/grid_summary.csv), [fit status](../../../results/bt3/stage05_06/final_20261208/cv/grid_fit_status.csv).

| Cấu hình | OOF đúng / 140 | Ghi chú |
| --- | ---: | --- |
| **D26/S5/M1** | **133 (95,00%)** | Fold 31/34/34/34; được khóa |
| D26/S4/M3 | 131 (93,57%) | Đồng hạng tiếp theo |
| D39/S4/M2 | 131 (93,57%) | Đồng hạng tiếp theo |

![Grid 27 cấu hình](assets/stage07_grid_heatmaps_eligible.png)

*Hình 1. Số WAV OOF đúng trên 140 theo D/S/M; 27/27 cấu hình hợp lệ. Nguồn: `cv/grid_summary.csv` của run cuối.*

Tăng mixture/state không luôn tăng accuracy: chẳng hạn D13/S5/M1 đạt 130/140, D13/S5/M2 đạt 121/140. D26 thắng trong grid này; không suy rằng delta-delta luôn vô ích. Chênh hai WAV so nhóm đứng sau cũng chưa chứng minh ưu thế chắc chắn ngoài protocol hiện tại. Số tham số của **một** HMM là `S × (2DM + M − 1) + (S − 1)`; D26/S5/M1 có 264 tham số/HMM (260 emission + 4 transition). Năm model có tổng 1.320 tham số; start cố định và weight của một Gaussian bằng 1. Một Gaussian/state là trường hợp M=1 hợp lệ của họ GMM-HMM được khảo sát. Nguồn: [grid summary](../../../results/bt3/stage05_06/final_20261208/cv/grid_summary.csv), [trade-off](assets/stage07_tradeoff_per_hmm.png).

## Fit cuối và test

Sau lock, năm HMM được fit **mới** từ 28 WAV train/lớp, không dùng checkpoint fold. Số vòng EM /a,e,i,o,u/ lần lượt 12/20/44/28/26; không warning/failure. Bundle đã lưu được nạp lại và đối chiếu score/path trên train. Các đường EM là raw train likelihood với thang y riêng từng lớp; không so độ cao giữa lớp như chất lượng nhận dạng. Nguồn: [fit status](../../../results/bt3/stage05_06/final_20261208/retrain/fit_status.csv), [EM history](../../../results/bt3/stage05_06/final_20261208/retrain/em_history.csv), [verification](../../../results/bt3/stage05_06/final_20261208/retrain/verification.json), [hình EM](assets/stage07_em_captioned.png).

Trên 70 test, 70 file xử lý thành công, 67 đúng, **95,71%**. /o/ và /u/ có recall 14/14 nhưng precision lần lượt 87,50% và 93,33%; /a/, /e/, /i/ đều đúng 13/14. Ba lỗi là `test/35MMQ/a → o`, `test/42FQT/e → o`, `test/42FQT/i → u`. Chính sách mẫu số tính mọi WAV lỗi xử lý là sai; lượt này có 0 lỗi. Đây là kết quả của tập test speaker khác CV, không phải chứng cứ rằng retrain tự nó nâng accuracy. Nguồn: [metrics](../../../results/bt3/stage05_06/final_20261208/test/test_metrics.json), [predictions](../../../results/bt3/stage05_06/final_20261208/test/test_predictions.csv), [confusion](../../../results/bt3/stage05_06/final_20261208/test/confusion_matrix.csv).

![Confusion test](assets/stage07_confusion_captioned.png)

*Hình 2. Hàng là nhãn thật, cột là nhãn dự đoán; tổng 70, đường chéo 67. Ba ô nhầm cùng một file; /a,e,i/ cùng một lỗi, /o,u/ cùng 14/14 recall.*

Năm Viterbi test được chọn bằng seed 42 từ danh sách sample ID trước khi xem prediction. Ví dụ `test/42FQT/e` có nhãn thật /e/ nhưng hệ dự đoán /o/; state path được giải mã từ model /o/ đã dự đoán. Trục thời gian của waveform, MFCC D26 và state dùng chung tọa độ giây theo WAV gốc. State 0–4 chỉ là state ẩn, không diễn giải trực tiếp thành âm vị hay khoảng lặng. Nguồn: [selection](../../../results/bt3/stage05_06/final_20261208/test/viterbi_selection.csv), [paths](../../../results/bt3/stage05_06/final_20261208/test/viterbi_paths.csv), [hình đã căn trục](assets/stage07_viterbi_aligned_42FQT_e.png).

## Giới hạn và tái lập

Test chỉ có 14 WAV/lớp; một lỗi làm recall lớp đổi 7,14 điểm phần trăm. Ba lỗi chưa đủ xác định nguyên nhân theo speaker, endpoint hay state. Không tinh chỉnh từ test và không quy chênh lệch với BT1/BT2 cho riêng HMM khi preprocessing/protocol chọn model khác nhau. Mã, cấu hình và lệnh tái lập nằm trong [README BT3](../README.md); [manifest run](../../../results/bt3/stage05_06/final_20261208/FINAL_RUN_MANIFEST.json) nối CV, lock, bundle và test. `results/` và dataset được Git ignore nên khi bàn giao phải chuyển riêng dữ liệu/model theo quy định nhóm.
