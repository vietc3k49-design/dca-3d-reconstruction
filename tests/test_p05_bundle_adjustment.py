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


def independent_metrics(problem, state):
    """Tính lại số đo từ hai tệp nhị phân bằng NumPy, không dùng mã C++."""
    m, n, n_obs, n_test, n_anchor = struct.unpack("<5I", problem[8:28])
    at = 28

    def take(kind, *shape):
        nonlocal at
        out = np.frombuffer(problem, kind, int(np.prod(shape)), at).reshape(shape)
        at += out.nbytes
        return out
    take("<f8", 12*m + 3*n)
    K = take("<f8", m, 4)
    take("<u4", 2*n_obs), take("<f8", 2*n_obs)
    R_true, C_true = take("<f8", m, 3, 3), take("<f8", m, 3)
    cam, point, uv = take("<u4", n_test), take("<u4", n_test), take("<f8", n_test, 2)
    take("<u4", n_anchor), take("<f8", 3*n_anchor)
    unit = take("<f8", 1)[0]
    assert at == len(problem)
    values = np.frombuffer(state, "<f8", offset=16)
    R, C, X = values[:9*m].reshape(m, 3, 3), values[9*m:12*m].reshape(m, 3), values[12*m:].reshape(n, 3)
    q = np.einsum("nij,nj->ni", R[cam], X[point] - C[cam])
    error = K[cam, :2] * q[:, :2] / q[:, 2:] + K[cam, 2:] - uv
    a, b = C - C.mean(0), C_true - C_true.mean(0)
    U, S, Vt = np.linalg.svd(b.T @ a)
    sign = np.array([1, 1, np.linalg.det(U @ Vt)])
    Q = U * sign @ Vt
    center = (S @ sign / np.sum(a**2)) * a @ Q.T - b
    cosine = (np.einsum("nij,nij->n", R @ Q.T, R_true) - 1) / 2
    return {"camera_center_rmse_mm_sim3": np.sqrt(np.sum(center**2) / m) * unit * 1000,
            "rotation_mean_deg": np.degrees(np.arccos(np.clip(cosine, -1, 1))).mean(),
            "heldout_reprojection_rmse_px": np.sqrt(np.sum(error**2) / n_test)}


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
    own = independent_metrics((root / DIR / "problem.bin").read_bytes(), state.read_bytes())
    for key in METRICS:
        assert result["metrics"][key] == pytest.approx(expected[key], abs=1e-6), key
        assert own[key] == pytest.approx(result["metrics"][key], abs=1e-6), key
        assert own[key] == pytest.approx(summary["ceres", 8*anchors][key], abs=1e-5), key
    # Hai chế độ phải chạy khác nhau: lấy mẫu tăng dần, hoặc luôn dùng đủ 3.827 điểm.
    history = result["history"]
    full = mode == "cpp_full"
    assert result["sample_sizes"] == ([3827] if full else [32, 96, 256, 768, 2048, 3827])
    assert sorted({h["sample_points"] for h in history}) == result["sample_sizes"]
    small = [h["batch_cost"] for h in history if h["sample_points"] == 32]
    assert bool(small) != full and all(c < .1 * result["final_cost"] for c in small)
    assert result["status"] == "small_full_cost_change" and result["steps_reusing_factorization"] > 0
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


def test_hat_giong_khac_cung_nghiem(solver, summary, tmp_path):
    """Đổi seed thì mẫu đầu phải khác, nhưng nghiệm cuối vẫn như trong bài."""
    first = []
    for seed in (11, 12, 13):
        out = tmp_path / f"{seed}.json"
        solver("--anchors", 0, "--seed", seed, "--output", out)
        result = json.loads(out.read_text())
        assert result["final_cost"] == pytest.approx(summary["cpp", 0]["final_cost"], rel=1e-7)
        first.append(result["history"][0]["batch_cost"])
    assert len(set(first)) == 3


@pytest.mark.parametrize("limit", [0, 3])
def test_gioi_han_vong_lap(solver, tmp_path, limit):
    out = tmp_path / "out.json"
    solver("--anchors", 0, "--max-iterations", limit, "--output", out)
    result = json.loads(out.read_text())
    assert result["status"] == "max_iterations"
    assert result["accepted"] + result["rejected"] == limit
