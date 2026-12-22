"""Bài 08. Bộ giải QP có chặn, chia cặp Morton, và bằng chứng của lần kiểm tra GPU gần nhất."""
import json

import numpy as np
import pytest
from scipy.optimize import lsq_linear

pytest.importorskip("torch")
from gpu_check import DIR, evidence_path, source_hashes


@pytest.fixture(scope="module")
def qp(load):
    return load(DIR + "/nvrtc_gpu_qp2.py")


@pytest.mark.parametrize("size", [13, 26])
def test_kkt_va_doi_chung_scipy(qp, size, record_property):
    rng = np.random.default_rng(size)
    worst = 0.
    for _ in range(60):
        M = rng.normal(size=(size, size))
        H = M @ M.T
        g = rng.normal(size=size) * 10
        x = rng.normal(size=size)
        trust = rng.uniform(.05, .5, size)
        lower, upper = np.full(size, -1.), np.full(size, 1.)
        x = np.clip(x, lower, upper)
        lam = float(rng.choice([.25, 1., 4., 16.]))
        step, kkt, gap = qp.solve_box_qp_cpu_fp64(H, x, g, trust, lower, upper, lam)
        lo, hi = np.maximum(-trust, lower - x), np.minimum(trust, upper - x)
        assert kkt <= 1e-8 and gap < 1e-5
        assert np.all(step >= lo - 1e-6) and np.all(step <= hi + 1e-6)
        A = H + lam * np.diag(np.diag(H))
        L = np.linalg.cholesky(A)
        wide = np.maximum(hi, lo + 1e-12)
        other = lsq_linear(L.T, -np.linalg.solve(L, g), (lo, wide), tol=1e-14).x
        model = lambda d: g @ d + d @ A @ d / 2
        assert model(step) <= 0
        assert model(step) == pytest.approx(model(other), rel=1e-5)
        worst = max(worst, kkt)
    record_property(f"KKT lớn nhất, {size} biến", f"{worst:.1e}")


def test_chia_cap_morton(qp):
    rng = np.random.default_rng(8)
    params = np.zeros((400, 13), np.float32)
    params[:, :3] = rng.uniform(-1, 1, (400, 3))
    params[:, 3:6] = rng.uniform(-4, -2.5, (400, 3))
    first, second, partner = qp.build_morton_disjoint_pairs(params)
    used = np.concatenate([first, second[second >= 0]])
    assert np.array_equal(np.sort(used), np.arange(400))  # phủ đủ và rời nhau
    pair = second >= 0
    i, j = first[pair], second[pair]
    assert 0 < len(i) and np.array_equal(partner[i], j) and np.array_equal(partner[j], i)
    sigma = np.exp(params[:, 3:6].max(1))
    distance = np.linalg.norm(params[i, :3] - params[j, :3], axis=1)
    assert np.all(distance <= 4 * np.maximum(sigma[i], sigma[j]) * (1 + 1e-6))
    tree = qp.build_morton_disjoint_pairs(params, use_kdtree=True)
    assert all(np.array_equal(a, b) for a, b in zip((first, second, partner), tree))


def test_bang_chung_gpu_con_hieu_luc(record_property):
    """GitHub không có GPU. Sửa kernel thì phải chạy lại: python tests/gpu_check.py"""
    evidence = json.loads(evidence_path.read_text(encoding="utf8"))
    assert evidence["sources"] == source_hashes(), (
        "Mã GPU đã đổi sau lần kiểm tra gần nhất. Chạy: python tests/gpu_check.py")
    result = evidence["result"]
    assert result["all_checks_passed"]
    assert result["max_directional_grad_rel_err_pct"] < 3
    assert result["max_gpu_qp_kkt_residual"] <= 1e-8
    assert result["max_cpu_vs_gpu_fp32_step_diff"] < 1e-6
    record_property("GPU, chạy tại máy",
                    f"{evidence['gpu']}, {evidence['date']}, KKT {result['max_gpu_qp_kkt_residual']:.1e}")
