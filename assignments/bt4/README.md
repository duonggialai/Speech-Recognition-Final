# BT4 — GMM-HMM cho 52 từ

- [Notebook có kết quả](BAI4_NHAN_DANG_TU.ipynb)
- [Số liệu và hình](docs/KET_QUA_BT4_CHO_BAO_CAO.md)
- [Nhật ký kỹ thuật](docs/NGU_CANH_VA_NHAT_KY_BT4.md)

## Chạy lại

Từ thư mục gốc của repo nhóm:

```powershell
cd assignments/bt4
python -m pip install -r requirements-bt4.txt
```

Đặt bộ dữ liệu giảng viên cấp vào `data/words/train/A` đến `data/words/train/T` và bảng nhãn vào `data/words/TextLabels.docx` tính từ thư mục này. [Nguồn bộ huấn luyện](https://drive.google.com/drive/folders/1cI1Osib9oFyVJT878WEDKrw-AWsg-YIc?usp=sharing)

Mở notebook bằng kernel Python đã cài thư viện và đặt thư mục làm việc ở `assignments/bt4`. Notebook có sẵn biểu đồ và đầu ra của lần chạy. Kết quả validation theo 5 fold là 871/1.040 (83,75%). Khi có tập test chính thức, đặt `TEST_DIR` trong ô test. Bộ mô hình và manifest đã lưu trong `results_bt4/cepstral_centering_20261209/`.
