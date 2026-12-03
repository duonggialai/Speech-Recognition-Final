# Quy trình làm việc song song BT1-BT4

## Mục tiêu

Bốn thành viên làm việc độc lập trên bốn bài, cùng đọc một dataset và một foundation đã kiểm thử. Không thành viên nào cần sao chép WAV hoặc sửa code của bài khác.

## Phạm vi được phép sửa

| Bài | Branch | Phạm vi riêng |
|---|---|---|
| BT1 | `feature/bt1-<ten>` | `assignments/bt1/` |
| BT2 | `feature/bt2-<ten>` | `assignments/bt2/` |
| BT3 | `feature/bt3-<ten>` | `assignments/bt3/` |
| BT4 | `feature/bt4-<ten>` | `assignments/bt4/` |

Các vùng `src/speechlab/data/`, `preprocessing/`, `features/`, `evaluation/`, `configs/common.yaml`, `configs/vowel_split.csv`, dependency, CLI và tài liệu cấp dự án thuộc người tích hợp. Nếu một bài cần thay đổi foundation, thành viên mô tả yêu cầu trong Pull Request để người tích hợp thực hiện riêng.

## Dataset dùng chung

BT1-BT3 phải gọi `load_vowel_manifest(project_root)` rồi lọc theo `row.split`; không tự quét tên thư mục và không tạo split riêng. Manifest chính thức có 28 speaker/140 file train và 14 speaker/70 file test. Dataset vẫn nằm local và bị Git ignore.

```python
from speechlab.data.manifest import load_vowel_manifest

rows = load_vowel_manifest(project_root)
train_rows = [row for row in rows if row.split == "train"]
test_rows = [row for row in rows if row.split == "test"]
```

BT4 dùng dataset/TextLabels riêng khi được cung cấp, nhưng vẫn đặt cấu hình, loader, pipeline, test và ghi chép trong `assignments/bt4/`.

## Quy trình Git

```powershell
git switch main
git pull
git switch -c feature/bt1-ten-thanh-vien
```

Trước Pull Request, thay `bt1` bằng bài đang làm và chạy:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe tools\check_task_scope.py --task bt1 --base origin/main
```

Scope checker trả exit code khác 0 nếu branch chạm foundation hoặc vùng của thành viên khác. Không merge trực tiếp vào `main`; người tích hợp review và merge Pull Request.
