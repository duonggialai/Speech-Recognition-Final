# BT1 - FFT và prototype trung bình

Phạm vi riêng của thành viên BT1. Mọi code, test, lệnh chạy và ghi chép BT1 phải nằm trong thư mục này.

## Trạng thái

- Scaffold: hoàn thành.
- Baseline BT1: đã triển khai và chạy đủ FFT 512/1024/2048.
- Dataset: dùng chung manifest 28 speaker/140 WAV train và 14 speaker/70 WAV test.
- Baseline run kiểm chứng: `baseline_v1`, accuracy 56/70 = 80%, không có file lỗi.
- L2 candidate run: `l2_v1`, accuracy 61/70 = 87.14%; lựa chọn được chứng minh trước bằng train-only GroupKFold.
- Log1p + L2 candidate: `log_l2_v1`, accuracy 63/70 = 90.00%; validation train-only đạt 92.00%.
- Pre-emphasis 0.95/0.97: validation 87.73%, không thắng candidate và không chạy test.
- Frequency smoothing 3/5 bin: validation mean không tăng; 5 bin đạt tối đa 90% test nhưng không sửa lỗi `/i/`.

## Cấu trúc

```text
bt1/
├── config.yaml
├── pipeline.py
├── run.py
├── results/              # mỗi lần chạy tạo một thư mục run_id mới
├── tests/
└── docs/
    ├── WORKLOG.md
    ├── ERRORS.md
    └── DECISIONS.md
```

Chạy đầy đủ ba kích thước FFT:

```powershell
.\.venv\Scripts\python.exe assignments\bt1\run.py
```

Chạy một kích thước để debug:

```powershell
.\.venv\Scripts\python.exe assignments\bt1\run.py --n-fft 512
```

Chạy test BT1:

```powershell
.\.venv\Scripts\python.exe -m pytest assignments\bt1\tests -q
```

Tạo hình theo phong cách slide từ các run đã lưu, không huấn luyện lại:

```powershell
.\.venv\Scripts\python.exe assignments\bt1\plot_results.py
```

Mỗi run test có `slide_figures/slide_overview.png` (năm prototype FFT, accuracy theo N_FFT, ma trận nhầm lẫn và đúng/sai theo người nói). Mỗi run validation có `slide_figures/validation_by_fold.png`. `results/version_comparison.png` và `results/validation_comparison.png` so sánh các phiên bản nhưng tách riêng test với validation. Với run mới, dùng `--run-id <tên_run_mới>` để chỉ tạo hình cho run đó.

Vẽ minh họa 2D từ 140 vector train của candidate FFT512 `log1p + L2`:

```powershell
.\.venv\Scripts\python.exe assignments\bt1\visualize_2d.py
```

Hình và tọa độ CSV nằm trong `docs/assets/train_2d_log_l2_v1_fft512_bins16_48.*`. Hai bin 16 (500 Hz) và 48 (1500 Hz) được cố định để minh họa; nhận dạng vẫn dùng đủ 512 chiều.

So sánh normalization chỉ bằng 5-fold validation trên train:

```powershell
.\.venv\Scripts\python.exe assignments\bt1\validation.py --n-fft 512
```

Chạy đối chứng log magnitude không dùng L2:

```powershell
.\.venv\Scripts\python.exe assignments\bt1\validation.py --n-fft 512 --magnitude-transform log1p --normalization none
```

Chạy thí nghiệm L2 riêng, không thay đổi cấu hình baseline mặc định:

```powershell
.\.venv\Scripts\python.exe assignments\bt1\run.py --normalization l2
```

Chạy candidate tốt nhất hiện tại (`log1p + L2`):

```powershell
.\.venv\Scripts\python.exe assignments\bt1\run.py --magnitude-transform log1p --normalization l2
```

Tái lập một thử nghiệm pre-emphasis trên train-only validation:

```powershell
.\.venv\Scripts\python.exe assignments\bt1\validation.py --n-fft 512 --pre-emphasis 0.95 --magnitude-transform log1p --normalization l2
```

Tái lập frequency smoothing 5 bin:

```powershell
.\.venv\Scripts\python.exe assignments\bt1\validation.py --n-fft 512 --magnitude-transform log1p --frequency-smoothing-bins 5 --normalization l2
```

Mỗi run mới được lưu tại `assignments/bt1/results/<run_id>/` với config, environment, manifest, prediction, 5 khoảng cách cho mỗi file, metrics, prototype và confusion matrix. File test lỗi vẫn nằm trong prediction và được tính là sai. Không truyền `--run-id` sẽ tự tạo tên theo thời gian; nếu đặt tên thủ công, dùng tên mới cho mỗi lần chạy. Chương trình không ghi đè thư mục đã tồn tại.

Tất cả kết quả BT1 phải nằm trong một cây duy nhất:

```text
assignments/bt1/results/
├── baseline_v1/
├── l2_v1/
├── log_l2_v1/
├── validation_log_none_512/
├── validation_log_l2_512/
├── validation_preemphasis_095_log_l2_512/
├── validation_smoothing_5_log_l2_512/
├── smoothing5_log_l2_v1/
└── validation_l2_comparison_512/
```

Các run cũ có cùng dự đoán được ghi trong `results/README.md` của BT1 và không sao chép lặp lại.

Các lệnh lịch sử trong `docs/` có thể ghi `--run-id` đã tồn tại. Khi chạy lại, bỏ cờ này để tạo tên tự động hoặc đặt một `run_id` mới.

Kết quả baseline đã chọn lọc nằm trong `docs/BASELINE_RESULTS.md` và `docs/assets/`.
Kết quả thử L2 nằm trong `docs/L2_EXPERIMENT.md`; config mặc định vẫn là `normalization: none` để không ghi đè baseline.
Kết quả `log1p + none` nằm trong `docs/LOG_MAGNITUDE_EXPERIMENT.md`; phương án này không được chạy test vì validation thấp hơn L2.
Kết quả pre-emphasis nằm trong `docs/PREEMPHASIS_EXPERIMENT.md`; cấu hình mặc định vẫn là `pre_emphasis: 0.0`.
Kết quả smoothing nằm trong `docs/SPECTRAL_SMOOTHING_EXPERIMENT.md`; mặc định `frequency_smoothing_bins: 1`.
