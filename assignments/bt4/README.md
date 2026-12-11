# BT4 — GMM-HMM cho 52 từ

- [Notebook có kết quả](BAI4_NHAN_DANG_TU.ipynb)
- [Số liệu và hình](docs/KET_QUA_BT4_CHO_BAO_CAO.md)
- [Nhật ký kỹ thuật](docs/NGU_CANH_VA_NHAT_KY_BT4.md)

## Kiểm thử tại buổi thi

Từ thư mục gốc của repo, dùng Python 3.11 trở lên. Cài thư viện một lần trước buổi thi.

```powershell
python -m pip install -r assignments/bt4/requirements-bt4.txt
```

Giải nén tập test của GV, giữ tên WAV và thư mục người nói. Trong [notebook](BAI4_NHAN_DANG_TU.ipynb), đến ô cuối **9. Test từ dữ liệu của giảng viên**, đặt `TEST_DIR = Path(r"D:\DeThi\BT4_test")` rồi chạy riêng ô đó. Ô này tự nạp model, hiển thị báo cáo và hình, kể cả khi vừa mở kernel.

Có thể chạy cùng quy trình từ PowerShell bằng một lệnh.

```powershell
python assignments/bt4/run_test_bt4.py "D:\DeThi\BT4_test"
```

Script nạp `model_bt4.npz` và `manifest_train.csv` của cấu hình chốt (STE + MA 40 ms, MFCC39, GMM-HMM 7 × 2). Lần chạy chỉ cần thư mục WAV test, bộ model đã lưu và các thư viện đã cài.

Terminal in số đúng, tổng số WAV, accuracy và số lỗi. Mở `BAO_CAO_TEST_BT4.md` ở đường dẫn được in cuối lệnh để xem giải thích cách chấm điểm, các cặp từ bị nhầm nhiều nhất, ma trận và hình Viterbi. Cùng thư mục có `predictions.csv`, `metrics.json`, ma trận nhầm lẫn PNG/CSV và chuỗi state theo frame. Kết quả mặc định ở `results_bt4/test_runs/test_<thời điểm>/` tính từ thư mục BT4.

Accuracy tính cả WAV lỗi trong mẫu số. Viterbi dùng seed 42 để lấy tối đa 5 mẫu trong các WAV có dự đoán. Nếu báo mã người nói trùng, đối chiếu với GV xem tập test có dùng lại ký hiệu hay trùng người. Nếu phát hiện WAV có nội dung trùng train, kiểm tra lại đường dẫn tập test trước khi chạy lại.

## Chạy lại

Từ thư mục gốc của repo nhóm:

```powershell
cd assignments/bt4
python -m pip install -r requirements-bt4.txt
```

Đặt bộ dữ liệu giảng viên cấp vào `data/words/train/A` đến `data/words/train/T` và bảng nhãn vào `data/words/TextLabels.docx` tính từ thư mục này. [Nguồn bộ huấn luyện](https://drive.google.com/drive/folders/1cI1Osib9oFyVJT878WEDKrw-AWsg-YIc?usp=sharing)

Mở notebook bằng kernel Python đã cài thư viện và đặt thư mục làm việc ở `assignments/bt4`. Notebook có sẵn biểu đồ và đầu ra của lần chạy. Với bước nới biên STE bằng MA trong 40 ms, kết quả validation theo 5 fold là 877/1.040 (84,33%). Khi có tập test chính thức, đặt `TEST_DIR` trong ô test. Bộ mô hình và manifest đã lưu trong `results_bt4/ste_ma_endpoint_20261209/`.
