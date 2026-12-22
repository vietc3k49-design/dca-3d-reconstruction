"""Bài 05. Biên dịch bộ giải C++ rồi giải lại DamagedHelmet (36 camera, 3.827 điểm)."""
import json
import os
import re
import shutil
import struct
import subprocess

import numpy as np
import pytest

DIR = "05_SIFT_Camera_Pose/source_code/colmap_sift/CPP_Stochastic_DCA/work/cpp_stochastic_dca"
METRICS = ("camera_center_rmse_mm_sim3", "rotation_mean_deg", "heldout_reprojection_rmse_px")


@pytest.fixture(scope="module")
def solver(root, tmp_path_factory):
    compiler = os.environ.get("CXX") or shutil.which("g++")
    assert compiler, "Cần g++ để biên dịch bộ giải"
    source, exe = root / DIR, tmp_path_factory.mktemp("cpp") / "stochastic_dca.exe"
    subprocess.run([compiler, "-O3", "-std=c++17", "-march=native", "-DEIGEN_NO_DEBUG",
                    "-DEIGEN_DONT_PARALLELIZE", "-I", str(source / "third_party/eigen"),
                    str(source / "stochastic_dca.cpp"), "-o", str(exe)], check=True)

    def run(*args):
        done = subprocess.run([str(exe), "--input", str(source / "problem.bin"), *map(str, args)],
                              capture_output=True, text=True)
        assert done.returncode == 0, done.stderr
        return done.stdout
    return run


@pytest.fixture(scope="module")
def summary(root):
    rows = json.loads((root / DIR / "summary.json").read_text())
    return {(r["method"], r["anchors"]): r for r in rows}


@pytest.mark.parametrize("anchors", [0, 1])
def test_dao_ham_va_he_tuyen_tinh(solver, anchors, record_property):
    text = solver("--self-test", "--anchors", anchors)
    value = {k: float(v) for k, v in re.findall(r"(\w+)=(\S+)", text)}
    assert "SELF_TEST_PASSED" in text
    assert value["gradient_relative_error"] < 1e-12
    assert value["finite_difference_relative_error"] < 1e-6
    assert value["linear_system_relative_residual"] < 1e-12
    record_property(f"Sai số sai phân, {8*anchors} điểm neo",
                    f"{value['finite_difference_relative_error']:.2e}")


@pytest.mark.parametrize("mode", ["cpp", "cpp_full"])
@pytest.mark.parametrize("anchors", [0, 1])
def test_dung_so_lieu_trong_bai(root, solver, summary, tmp_path, mode, anchors, record_property):
    out, state = tmp_path / "out.json", tmp_path / "state.bin"
    solver("--anchors", anchors, "--seed", 11, "--output", out, "--state", state,
           *(["--full-reuse"] if mode == "cpp_full" else []))
    result = json.loads(out.read_text())
    expected = summary[mode, 8*anchors]
    assert result["final_cost"] < result["initial_cost"]
    assert result["final_cost"] == pytest.approx(expected["final_cost"], rel=1e-7)
    # Ceres là bộ giải độc lập. DCA phải đạt giá trị không kém Ceres.
    assert result["final_cost"] <= summary["ceres", 8*anchors]["final_cost"] * (1 + 1e-7)
    for key in METRICS:
        assert result["metrics"][key] == pytest.approx(expected[key], abs=1e-4), key
    record_property(f"RMSE tâm camera, {mode}, {8*anchors} điểm neo",
                    f"{result['metrics'][METRICS[0]]:.4f} mm (trong bài {expected[METRICS[0]]:.4f})")

    raw = state.read_bytes()
    assert raw[:8] == b"SDCAOUT1"
    m, n = struct.unpack("<2I", raw[8:16])
    values = np.frombuffer(raw, "<f8", offset=16)
    R, X = values[:9*m].reshape(m, 3, 3), values[12*m:].reshape(n, 3)
    assert (m, n) == (36, 3827)
    assert np.abs(R @ R.transpose(0, 2, 1) - np.eye(3)).max() < 1e-10
    assert np.linalg.det(R) == pytest.approx(np.ones(m))
    if anchors:  # điểm neo phải đứng yên tuyệt đối
        problem = (root / DIR / "problem.bin").read_bytes()
        count = struct.unpack("<5I", problem[8:28])[4]
        xyz = np.frombuffer(problem[-8 - 24*count:-8], "<f8").reshape(count, 3)
        index = np.frombuffer(problem[-8 - 28*count:-8 - 24*count], "<u4")
        assert np.array_equal(X[index], xyz)
