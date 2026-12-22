"""Bài 09. Đồng nhất thức DC, năng lượng giảm đơn điệu và bảng số trên lưới 48x48."""
import json

import pytest

DIR = "09_3D_Surface_Reconstruction_DCA/"
SRC = DIR + "source_code/runs/stage3_dca_surface_refiner/01_verify_paper3_dca_benchmark.py"
STORED = DIR + "results/runs/stage3_dca_surface_refiner/paper3_section9_metrics.json"


@pytest.fixture(scope="module")
def run(load, tmp_path_factory):
    module, out = load(SRC), tmp_path_factory.mktemp("p09")
    patch = pytest.MonkeyPatch()
    patch.setattr(module, "OUT_DIR", str(out))  # không ghi đè kết quả đã lưu
    patch.setattr(module, "plot_section9_figure", lambda *a, **k: None)
    module.main()
    patch.undo()
    return json.loads((out / "paper3_section9_metrics.json").read_text(encoding="utf8"))


def test_dong_nhat_thuc_dc(run, record_property):
    t1 = run["test1_algebraic_dc_and_section5"]
    assert t1["max_dc_identity_error"] < 1e-12
    assert t1["max_convexity_midpoint_violation_G"] <= 1e-10
    assert t1["max_convexity_midpoint_violation_H"] <= 1e-10
    assert t1["section5_passed"]
    record_property("Sai số E = G - H", f"{t1['max_dc_identity_error']:.1e}")


def test_nang_luong_giam(run):
    for name, trace in run["test2_monotonic_descent"].items():
        energy = trace["energy_trace"]
        assert all(b <= a + 1e-10 for a, b in zip(energy, energy[1:])), name


def test_bang_so_trong_bai(run, root, record_property):
    stored = json.loads((root / STORED).read_text(encoding="utf8"))["test3_section9_benchmark"]
    new = run["test3_section9_benchmark"]
    for method in ("raw_noisy", "uniform_smoothing", "paper3_dca_fast_block", "paper3_dca_cold_start"):
        for key in ("overall_rmse", "crease_slope_jump_retention_pct", "edge_f1"):
            assert new[method][key] == pytest.approx(stored[method][key], rel=0.01), (method, key)
    dca, smooth = new["paper3_dca_fast_block"], new["uniform_smoothing"]
    assert dca["overall_rmse"] == pytest.approx(0.01470, abs=2e-4)
    assert dca["crease_slope_jump_retention_pct"] == pytest.approx(82.07, abs=.8)
    assert smooth["overall_rmse"] == pytest.approx(0.02848, abs=2e-4)
    assert dca["overall_rmse"] < smooth["overall_rmse"]
    record_property("RMSE, làm trơn đều và DCA",
                    f"{smooth['overall_rmse']:.5f} và {dca['overall_rmse']:.5f}")
    record_property("Độ sắc cạnh được giữ", f"{dca['crease_slope_jump_retention_pct']:.2f}%")
