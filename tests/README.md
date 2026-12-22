# Bộ kiểm thử của đồ án

Mỗi lần push, GitHub Actions chạy [ci.yml](../.github/workflows/ci.yml). Trang của lượt chạy có bảng tổng hợp số test đạt và các số đo được. Các test gọi mã nguồn thật của từng bài.

Lượt chạy báo đỏ khi có test hỏng, có test bị bỏ qua, hoặc có tệp `test_*.py` không được chạy. Khi thêm tệp test mới, hãy thêm đường dẫn của nó vào `ci.yml`.

| Tệp | Kiểm tra |
|---|---|
| `test_p01_riemann.py` | Phân kỳ Bregman, tái lập đủ 978 dòng của `paper01_checks.csv` theo từng ô, số bước dừng ở Bảng 3 |
| `test_p03_tang_toc.py` | Gradient, thế năng Lyapunov và bất đẳng thức Q7 trên 120 ca, tái lập 1.800 dòng của `results.csv` (cho phép tối đa 5 dòng lệch 1–2 bước do thư viện BLAS), tổng số gradient đã công bố |
| `test_p04_dung_hinh.py` | Các bộ `check_*.py` của `reconstruction_dca_3d`. Tệp `check_*.py` mới được chạy tự động |
| `test_p05_bundle_adjustment.py` | Biên dịch C++, đạo hàm, sai số DamagedHelmet do NumPy tự tính lại rồi so với C++, với bài và với Ceres, nhiều seed, giới hạn vòng lặp, trên Linux và Windows |
| `test_p06_dung_som.py` và `dca_studio/test_*.py` | Quy tắc dừng ở bước 2175 và các unit test của DCA Studio |
| `dca_studio/test_ui.py` | Giao diện Studio trên trình duyệt thật với bản dựng giả lập, chạy ở job riêng |
| `test_p07_hamiltonian.py` | Cơ sở trực chuẩn, trị riêng, biên Neumann, phép quay 90°, hai Gaussian có đáp án tính tay, đạo hàm theo tham số và tọa độ |
| `test_p08_box_qp.py` | Điều kiện KKT do test tự tính, đối chứng với SciPy, sàn đường chéo, chia cặp Morton, bằng chứng GPU |
| `test_p09_be_mat.py` | Đồng nhất thức E = G − H, đạo hàm so với sai phân, năng lượng giảm, bảng số trên lưới 48×48 gồm cả Joint DCA |
| `ThesisLeanAudit.lean` | Các bước đại số của khóa luận, kiểm tra bằng Lean 4.37.1 |

## Chạy tại máy

Dùng Python 3.12 và có `g++` trong PATH. Chạy từ thư mục gốc của repo.

```powershell
pip install -r tests/requirements.txt -r tests/requirements-torch.txt
python -m pytest -n 4 --dist loadfile
```

Chạy riêng một bài:

```powershell
python -m pytest tests/test_p05_bundle_adjustment.py
```

## Kiểm tra chính bộ test

`mutation.py` cài lần lượt 21 lỗi vào bản sao của mã nguồn. Mỗi lỗi phải làm hỏng đúng test đã chỉ định. GitHub chạy [mutation.yml](../.github/workflows/mutation.yml) khi test hoặc mã liên quan thay đổi.

```powershell
python tests/mutation.py
```

Khi sửa đoạn mã có trong danh sách `MUTANTS`, script báo không tìm thấy đoạn gốc và cần cập nhật danh sách. Các lỗi này được chọn trước khi hoàn thiện test, nên 21/21 không phải tỷ lệ phát hiện lỗi nói chung.

## Khi sửa kernel CUDA của Bài 08

Máy của GitHub không có GPU. Sau khi sửa `gpu_qp2_kernels.cu` hoặc `nvrtc_gpu_qp2.py`, chạy lệnh dưới trên máy có GPU rồi commit `gpu_evidence.json`. CI báo hỏng nếu mã băm trong tệp này khác mã nguồn.

```powershell
python tests/gpu_check.py
```

## Phạm vi

CI không chạy lại phần GPU mà chỉ kiểm tra bằng chứng đã lưu còn khớp mã nguồn. Ở Bài 05, từ mức 256 điểm trở lên, test không phân biệt được khi cỡ mẫu bị ghi sai.

CI không huấn luyện lại 3DGS, không chạy COLMAP và không đo lại thời gian. Các PSNR và thời gian trong bài cần GPU nên vẫn dựa vào log đã lưu. Bài 02 mới có demo HTML, nên hiện chỉ có một bước đại số được kiểm tra bằng Lean.

Khi một con số trong bài thay đổi có chủ đích, sửa giá trị trong test cùng commit với mã nguồn và ghi lý do.
