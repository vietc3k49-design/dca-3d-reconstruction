"""Cài từng lỗi vào bản sao của mã nguồn và kiểm tra rằng bộ test phát hiện được.

    python tests/mutation.py            # cả 21 lỗi
    python tests/mutation.py p07        # chỉ các lỗi của Bài 07

Mã nguồn thật không bị sửa. Một lỗi chỉ được tính là bị bắt khi đúng test đã chỉ định hỏng.
"""
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P1 = "01_Riemannian_Geometry_Optimization/source_code/paper01_checks.py"
P3 = "colmap_sift/output/reflected_vs_v8/benchmark.py"
P5 = "05_SIFT_Camera_Pose/source_code/colmap_sift/CPP_Stochastic_DCA/work/cpp_stochastic_dca/stochastic_dca.cpp"
P6 = "06_3DGS_DCA/results/runs/swordsman36_brush_diag_compete_20261212/phaseA/early_stop.py"
P7 = "07_Hamiltonian_Quantum_Mechanics/source_code/src/model_sdf.py"
P8 = "08_DCA_Block_Quadratic_Gaussian_Splatting/source_code/runs/lego_gpu_qp2_paper2/nvrtc_gpu_qp2.py"
P9 = "09_3D_Surface_Reconstruction_DCA/source_code/runs/stage3_dca_surface_refiner/01_verify_paper3_dca_benchmark.py"
# Tệp test và các thư mục mà nó đọc.
TESTS = {
    P1: ("test_p01_riemann.py", [P1, "01_Riemannian_Geometry_Optimization/results/paper01_checks.csv"]),
    P3: ("test_p03_tang_toc.py", [P3, "colmap_sift/output/reflected_vs_v8/results.csv"]),
    P5: ("test_p05_bundle_adjustment.py", [str(Path(P5).parent)]),
    P6: ("test_p06_dung_som.py", [str(Path(P6).parent)]),
    P7: ("test_p07_hamiltonian.py", [P7]),
    P8: ("test_p08_box_qp.py", [str(Path(P8).parent)]),
    P9: ("test_p09_be_mat.py", [P9, "09_3D_Surface_Reconstruction_DCA/results/runs/stage3_dca_surface_refiner"]),
}
DIFF = "diff = x[:, None, :] - self.mu[None, :, :]"
# (mô tả, tệp, đoạn gốc, đoạn lỗi, test phải hỏng)
MUTANTS = [
    ("Dùng A thay cho A chuyển vị", P1, "obs = b if A is None else A @ b", "obs = b if A is None else A.T @ b", "test_tai_lap_978_dong"),
    ("Nhân 7 tọa độ của E3", P1, "                    float(x[0]),\n                    float(x[1]),", "                    float(x[0])*7,\n                    float(x[1])*7,", "test_tai_lap_978_dong"),
    ("Ghi gap tại điểm ngoại suy", P3, "hits[target] = (iteration, value.calls, fnext / initial_value,", "hits[target] = (iteration, value.calls, fy / initial_value,", "test_lyapunov_va_tai_lap_1800_dong"),
    ("Ghi số gradient vào cột số lần tính hàm", P3, "objective_calls=nf, gap=gap", "objective_calls=n, gap=gap", "test_lyapunov_va_tai_lap_1800_dong"),
    ("--full-reuse vẫn lấy mẫu", P5, "opt.full_only=true;", "opt.full_only=false;", "test_dung_so_lieu_trong_bai"),
    ("Ghi tâm camera bằng 0", P5, "for(const auto&v:s.C)writev(f,v.data(),3);", "for(size_t q=0;q<s.C.size();q++){double o[3]={0,0,0};writev(f,o,3);}", "test_dung_so_lieu_trong_bai"),
    ("Bỏ qua --seed", P5, "std::mt19937 gen(seed);", "std::mt19937 gen(11);", "test_hat_giong_khac_cung_nghiem"),
    ("Thừa một vòng lặp", P5, "for(int it=0;it<opt.max_iterations;it++){", "for(int it=0;it<=opt.max_iterations;it++){", "test_gioi_han_vong_lap"),
    ("RMSE chỉ lấy ảnh đầu", P6, "return total / EXPECTED_VIEWS", "return 255.0 * (10.0 ** (-float(views[0]['foreground_psnr_db']) / 20.0))", "test_rmse"),
    ("Làm tròn PSNR", P6, 'psnr = float(view["foreground_psnr_db"])', 'psnr = float(round(view["foreground_psnr_db"]))', "test_rmse"),
    ("Chỉ dừng khi chuỗi đúng bằng ngưỡng", P6, "streak >= STREAK_REQUIRED", "streak == STREAK_REQUIRED", "test_can_du_ba_moc_lien_tiep"),
    ("Quaternion luôn cho ma trận đơn vị", P7, "    q = F.normalize(q, dim=-1)\n", "    q = torch.zeros_like(q) + q.new_tensor([1., 0., 0., 0.])\n", "test_quay_90_do"),
    ("Bỏ nhánh Gaussian", P7, "return f_spec + f_aniso, f_spec, f_aniso", "return f_spec, f_spec, f_aniso", "test_tong_hai_nhanh"),
    ("Chặn gradient của phép quay", P7, "rot = quat_to_rotmat(self.quat)", "rot = quat_to_rotmat(self.quat).detach()", "test_dao_ham_theo_tham_so_va_toa_do"),
    ("Lấy trung bình thay cho tổng", P7, "return gauss @ self.weights", "return gauss @ self.weights / self.weights.numel()", "test_tong_hai_nhanh"),
    ("Mọi Gaussian chung một tâm", P7, DIFF, "diff = x[:, None, :] - self.mu[None, :1, :]", "test_tong_hai_nhanh"),
    ("Chặn gradient theo tọa độ", P7, DIFF, "diff = x.detach()[:, None, :] - self.mu[None, :, :]", "test_dao_ham_theo_tham_so_va_toa_do"),
    ("Sàn đường chéo 1e-4 thay cho 1e-8", P8, "diag_floor = np.maximum(np.diag(Q), 1e-8)", "diag_floor = np.maximum(np.diag(Q), 1e-4)", "test_san_duong_cheo"),
    ("Joint DCA đứng yên", P9, "x_next = res.x[:n]\n        z_next = res.x[n:]", "x_next = x.copy()\n        z_next = z.copy()", "test_nang_luong_giam"),
    ("RMSE vùng phẳng lấy của vùng cong", P9, '"flat_region_rmse": flat_rmse,', '"flat_region_rmse": smooth_rmse,', "test_bang_so_trong_bai"),
    ("Thiếu trọng số trong gradient bậc hai", P9, "grad = self.W_diag * r\n", "grad = r\n", "test_gradient_khop_sai_phan"),
]


def run(file, names, folder, mutant=None):
    """Chạy các test `names` trên bản sao trong `folder`. Trả về (số đạt, số hỏng, log)."""
    test_file, needed = TESTS[file]
    for item in ["pytest.ini", "tests", *needed]:
        target = folder / item
        target.parent.mkdir(parents=True, exist_ok=True)
        if (ROOT / item).is_dir():
            shutil.copytree(ROOT / item, target, ignore=shutil.ignore_patterns("__pycache__"))
        else:
            shutil.copyfile(ROOT / item, target)
    if mutant:
        path = folder / file
        text = path.read_text(encoding="utf8")
        assert text.count(mutant[2]) == 1, f"{mutant[0]}: đoạn gốc xuất hiện {text.count(mutant[2])} lần, hãy cập nhật MUTANTS"
        path.write_text(text.replace(mutant[2], mutant[3]), encoding="utf8", newline="\n")
    done = subprocess.run([sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:xdist", "--junitxml=kq.xml",
                           *(f"tests/{test_file}::{name}" for name in names)],
                          cwd=folder, capture_output=True, text=True, encoding="utf8", errors="replace")
    log = (done.stdout + done.stderr)[-1500:]
    if not (folder / "kq.xml").exists():
        return 0, 0, log
    cases = list(ET.parse(folder / "kq.xml").iter("testcase"))
    failed = sum(c.find("failure") is not None for c in cases)
    passed = sum(len(c.findall("failure") + c.findall("error") + c.findall("skipped")) == 0 for c in cases)
    return passed, failed, log if passed + failed == len(cases) else "Có lỗi ngoài test:\n" + log


def main(only):
    chosen = [m for m in MUTANTS if only in TESTS[m[1]][0]]
    assert chosen, f"Không có lỗi nào khớp với {only!r}"
    files = dict.fromkeys(m[1] for m in chosen)
    # Mã gốc phải qua chính các test này, nếu không thì "test hỏng" không chứng minh gì.
    jobs = [(f, sorted({m[4] for m in chosen if m[1] == f}), None) for f in files]
    jobs += [(m[1], [m[4]], m) for m in chosen]
    with tempfile.TemporaryDirectory() as temp, ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda i: run(jobs[i][0], jobs[i][1], Path(temp) / str(i), jobs[i][2]),
                                range(len(jobs))))
    problems = []
    for file, (passed, failed, log) in zip(files, results):
        if failed or not passed or log.startswith("Có lỗi"):
            problems.append(f"Mã gốc không qua {TESTS[file][0]}\n{log}")
    print("## Cài lỗi thử\n\n| Bài | Lỗi được cài | Test phát hiện | Kết quả |\n|---|---|---|---|")
    caught = 0
    for m, (passed, failed, log) in zip(chosen, results[len(files):]):
        ok = failed > 0 and not log.startswith("Có lỗi")
        caught += ok
        print(f"| {TESTS[m[1]][0][6:8]} | {m[0]} | `{m[4]}` | {'bắt được' if ok else '**LỌT**'} |")
        if not ok:
            problems.append(f"Không bắt được: {m[0]}\n{log}")
    print(f"\nBắt được {caught}/{len(chosen)} lỗi. Các lỗi này được chọn trước, nên đây không phải tỷ lệ bắt lỗi nói chung.")
    print("\n\n".join(problems), file=sys.stderr)
    return bool(problems)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    sys.stderr.reconfigure(encoding="utf8")
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else ""))
