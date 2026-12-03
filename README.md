# Speech Recognition Lab - K23KTMT

Dự án hướng tới bốn bài nhận dạng tiếng nói không phụ thuộc người nói bằng FFT, MFCC, K-means và GMM-HMM. Stage 1 foundation đã hoàn thành; chưa chạy thực nghiệm hoặc tạo kết quả BT1-BT4.

## Trạng thái hiện tại

- Đề Word và tám PDF tham khảo đã được kiểm kê.
- Dataset nguyên âm đã được audit chỉ-đọc.
- Chưa có dataset BT4, `TextLabels`, test BT4, mẫu báo cáo, nội dung post Teams, video hướng dẫn hoặc slide/code HMM mẫu riêng.
- Repository Git đã được khởi tạo và đồng bộ với `origin/main`.
- Windows CPython 3.11.9 và `.venv` đã được thiết lập; dependency được khóa trong `requirements-lock.txt`.
- Theo cập nhật chính thức ngày 03/12/2026, split là 28 speaker/140 WAV train và 14 speaker/70 WAV test; `configs/vowel_split.csv` phản ánh đúng hai thư mục vật lý.
- Foundation Stage 1 đã được triển khai; vùng code riêng BT1-BT4 đã được tách để các thành viên làm song song.

Chi tiết xem `docs/PROJECT_STATUS.md` và `docs/DATASET_AUDIT.md`.

## Tài nguyên local

```text
Dataset_vowels/
├── NguyenAmHuanLuyen-16k/   # thực tế: 28 speaker, 140 WAV
└── NguyenAmKiemThu-16k/     # thực tế: 14 speaker, 70 WAV

Tai lieu tham khao/          # 8 PDF
K23KTMT_Yêu cầu bài thi CK_Phân tích phổ và nhận dạng tiếng nói.docx
configs/                    # common.yaml, bt1.yaml ... bt4.yaml
src/speechlab/              # foundation dùng chung và vùng tasks/bt1..bt4
tests/                      # unit/integration tests Stage 1
experiments/                # orchestration từ Stage 2
data/raw/words/             # vị trí dự kiến dataset BT4
checkpoints/                # model bundle sinh từ run thật
results/bt1..bt4/           # artifact theo run_id
reports/                    # báo cáo, slide và asset chọn lọc
app/                        # giao diện tùy chọn, làm sau pipeline
docs/                       # audit, requirements, design, status
```

Các đường dẫn dữ liệu phải được cấu hình tương đối với project root. Không hardcode `D:\XLTN\THICK` trong source code.

## Trình tự phát triển

1. Stage 0: audit và thiết kế - hoàn thành.
2. Stage 1: loader, manifest, endpoint, framing, FFT/MFCC/delta, evaluation và test - hoàn thành.
3. Stage 2: BT1.
4. Stage 3: BT2.
5. Stage 4: BT3.
6. Stage 5: BT4.
7. Stage 6: tối ưu có đối chứng, báo cáo và slide.

Không bắt đầu Stage 2 trước khi đọc `AGENTS.md`, `docs/PROJECT_STATUS.md` và `docs/TEAM_WORKFLOW.md`.

Có thể chạy lại audit chỉ-đọc bằng Python standard library:

```powershell
python tools/audit_vowels.py Dataset_vowels
```

## Môi trường Stage 1

Môi trường đã xác minh dùng Windows CPython 3.11.9:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe -m pip install . --no-deps
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\speechlab.exe --project-root . audit --config configs/common.yaml
.\.venv\Scripts\python.exe tools/stage1_smoke.py .
```

`requirements-lock.txt` là environment đã test; `requirements.txt` giữ danh sách dependency trực tiếp để phát triển.

## Điều kiện bắt đầu Stage 2

- Dùng nguyên foundation/config đã kiểm thử; không thay split hoặc tune trên test.
- BT1 phải triển khai hai tầng trung bình và đủ `N_FFT=512/1024/2048`.
- Chạy smoke test trước, sau đó mới chạy đủ 140 train/70 test.
- Khởi tạo Git khi người dùng muốn theo dõi lịch sử; chưa commit/push tự động.

## Bảo vệ dữ liệu

`.gitignore` loại trừ dataset, tài liệu tham khảo, đề Word, cache, kết quả và checkpoint. Trước khi publish GitHub vẫn phải kiểm tra lại `git status` để tránh đưa dữ liệu giọng nói hoặc tài liệu có bản quyền lên public.
