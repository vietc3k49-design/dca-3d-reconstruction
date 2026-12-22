# Bộ kiểm thử của đồ án

Mỗi lần push, GitHub Actions chạy [ci.yml](../.github/workflows/ci.yml). Trang của lượt chạy có bảng tổng hợp số test đạt và các số đo được. Các test gọi mã nguồn thật của từng bài.

| Tệp | Kiểm tra |
|---|---|
| `test_p01_riemann.py` | Phân kỳ Bregman, tái lập 978 dòng của `paper01_checks.csv`, số bước dừng ở Bảng 3 |
| `test_p03_tang_toc.py` | Gradient, thế năng Lyapunov và bất đẳng thức Q7 trên 120 ca, tổng số gradient đã công bố |
| `test_p04_dung_hinh.py` | Các bộ `check_*.py` của `reconstruction_dca_3d`. Tệp `check_*.py` mới được chạy tự động |
| `test_p05_bundle_adjustment.py` | Biên dịch C++, đạo hàm, sai số camera DamagedHelmet so với bài và với Ceres, trên Linux và Windows |
| `test_p06_dung_som.py` và `dca_studio/test_*.py` | Quy tắc dừng ở bước 2175 và các unit test của DCA Studio |
| `dca_studio/test_ui.py` | Giao diện Studio trên trình duyệt thật với bản dựng giả lập, chạy ở job riêng |
| `test_p07_hamiltonian.py` | Cơ sở trực chuẩn, trị riêng, biên Neumann, Gaussian dị hướng |
| `test_p08_box_qp.py` | Điều kiện KKT, đối chứng với SciPy, chia cặp Morton, bằng chứng GPU |
| `test_p09_be_mat.py` | Đồng nhất thức E = G − H, năng lượng giảm, bảng số trên lưới 48×48 |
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

## Khi sửa kernel CUDA của Bài 08

Máy của GitHub không có GPU. Sau khi sửa `gpu_qp2_kernels.cu` hoặc `nvrtc_gpu_qp2.py`, chạy lệnh dưới trên máy có GPU rồi commit `gpu_evidence.json`. CI báo hỏng nếu mã băm trong tệp này khác mã nguồn.

```powershell
python tests/gpu_check.py
```

## Phạm vi

CI không huấn luyện lại 3DGS, không chạy COLMAP và không đo lại thời gian. Các PSNR và thời gian trong bài cần GPU nên vẫn dựa vào log đã lưu. Bài 02 mới có demo HTML, nên hiện chỉ có một bước đại số được kiểm tra bằng Lean.

Khi một con số trong bài thay đổi có chủ đích, sửa giá trị trong test cùng commit với mã nguồn và ghi lý do.
