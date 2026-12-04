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

So sánh normalization chỉ bằng 5-fold validation trên train:

```powershell
.\.venv\Scripts\python.exe assignments\bt1\validation.py --n-fft 512
```

Chạy đối chứng log magnitude không dùng L2:

```powershell
.\.venv\Scripts\python.exe assignments\bt1\validation.py --n-fft 512 --magnitude-transform log1p --normalization none --run-id validation_log_none_512
```

Chạy thí nghiệm L2 riêng, không thay đổi cấu hình baseline mặc định:

```powershell
.\.venv\Scripts\python.exe assignments\bt1\run.py --normalization l2
```

Chạy candidate tốt nhất hiện tại (`log1p + L2`):

```powershell
.\.venv\Scripts\python.exe assignments\bt1\run.py --magnitude-transform log1p --normalization l2 --run-id log_l2_v1
```

Tái lập một thử nghiệm pre-emphasis trên train-only validation:

```powershell
.\.venv\Scripts\python.exe assignments\bt1\validation.py --n-fft 512 --pre-emphasis 0.95 --magnitude-transform log1p --normalization l2 --run-id validation_preemphasis_095_log_l2_512
```

Tái lập frequency smoothing 5 bin:

```powershell
.\.venv\Scripts\python.exe assignments\bt1\validation.py --n-fft 512 --magnitude-transform log1p --frequency-smoothing-bins 5 --normalization l2 --run-id validation_smoothing_5_log_l2_512
```

Mỗi run được lưu tại `results/bt1/<run_id>/` với config, environment, manifest, prediction, 5 khoảng cách cho mỗi file, metrics, prototype và confusion matrix. File test lỗi vẫn nằm trong prediction và được tính là sai.

Tất cả kết quả BT1 phải nằm trong một cây duy nhất:

```text
results/bt1/
├── baseline_v1/
├── l2_v1/
├── log_l2_v1/
├── validation_log_none_512/
├── validation_log_l2_512/
├── validation_preemphasis_000_log_l2_512/
├── validation_preemphasis_095_log_l2_512/
├── validation_preemphasis_097_log_l2_512/
├── validation_smoothing_1_log_l2_512/
├── validation_smoothing_3_log_l2_512/
├── validation_smoothing_5_log_l2_512/
├── smoothing5_log_l2_v1/
├── validation_l2_comparison_512/
└── reproducibility_512/
```

Không tạo `results/bt1_validation` hoặc thư mục BT1 nào khác ngang hàng với `results/bt1`.

Kết quả baseline đã chọn lọc nằm trong `docs/BASELINE_RESULTS.md` và `docs/assets/`.
Kết quả thử L2 nằm trong `docs/L2_EXPERIMENT.md`; config mặc định vẫn là `normalization: none` để không ghi đè baseline.
Kết quả `log1p + none` nằm trong `docs/LOG_MAGNITUDE_EXPERIMENT.md`; phương án này không được chạy test vì validation thấp hơn L2.
Kết quả pre-emphasis nằm trong `docs/PREEMPHASIS_EXPERIMENT.md`; cấu hình mặc định vẫn là `pre_emphasis: 0.0`.
Kết quả smoothing nằm trong `docs/SPECTRAL_SMOOTHING_EXPERIMENT.md`; mặc định `frequency_smoothing_bins: 1`.
