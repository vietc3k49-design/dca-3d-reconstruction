"""Bài 08. Bộ giải QP có chặn, chia cặp Morton, và bằng chứng của lần kiểm tra GPU gần nhất."""
import json

import numpy as np
import pytest
from scipy.optimize import lsq_linear

from gpu_check import DIR, evidence_path, source_hashes


@pytest.fixture(scope="module")
def qp(load):
    return load(DIR + "/nvrtc_gpu_qp2.py")


@pytest.mark.parametrize("scale", [1., 1e-7])  # 1e-7: đường chéo nhỏ, sát sàn 1e-8 của Hessian
@pytest.mark.parametrize("size", [13, 26])
def test_kkt_va_doi_chung_scipy(qp, size, scale, record_property):
    rng = np.random.default_rng(size)
    worst = 0.
    for _ in range(60):
        M = rng.normal(size=(size, size))
        H = scale * M @ M.T
        g = scale * rng.normal(size=size) * 10
        x = rng.normal(size=size)
        trust = rng.uniform(.05, .5, size)
        lower, upper = np.full(size, -1.), np.full(size, 1.)
        x = np.clip(x, lower, upper)
        lam = float(rng.choice([.25, 1., 4., 16.]))
        step, kkt, gap = qp.solve_box_qp_cpu_fp64(H, x, g, trust, lower, upper, lam)
        lo, hi = np.maximum(-trust, lower - x), np.minimum(trust, upper - x)
        assert kkt <= 1e-8 and gap < 1e-5
        A = H + lam * np.diag(np.maximum(np.diag(H), 1e-8))
        # KKT tính lại từ nghiệm, theo biến d/trust như trong bài. Nghiệm trả về ở float32.
        d = step.astype(float)
        weight = trust**2 * np.diag(A)
        slope = trust * (g + A @ d) / weight.max()
        at_lo, at_hi = d <= lo + 1e-6*trust, d >= hi - 1e-6*trust
        slope = np.where(at_lo, np.minimum(slope, 0), np.where(at_hi, np.maximum(slope, 0), slope))
        own = np.abs(slope).max() / (1 + np.abs(trust * g).max() / weight.max())
        assert own < 2e-7
        assert np.all(step >= lo - 1e-6) and np.all(step <= hi + 1e-6)
        L = np.linalg.cholesky(A)
        wide = np.maximum(hi, lo + 1e-12)
        reference = lsq_linear(L.T, -np.linalg.solve(L, g), (lo, wide), tol=1e-14)
        assert reference.success
        other = reference.x
        model = lambda d: g @ d + d @ A @ d / 2
        assert model(step) <= 0
        assert model(step) == pytest.approx(model(other), rel=1e-5)
        worst = max(worst, own)
    record_property(f"KKT tính lại, lớn nhất, {size} biến, tỷ lệ {scale:g}", f"{worst:.1e}")


def test_san_duong_cheo(qp):
    """Đường chéo ở hai phía của sàn 1e-8. Bài toán tách biến nên có nghiệm tính tay."""
    h, target = np.array([0, 1e-10, 1e-7, 1e-6]), np.array([.1, -.2, .3, -.9])
    for lam in (.25, 4.):
        curvature = h + lam * np.maximum(h, 1e-8)
        step, _, _ = qp.solve_box_qp_cpu_fp64(np.diag(h), np.zeros(4), -curvature * target, np.full(4, .5),
                                              np.full(4, -1.), np.full(4, 1.), lam)
        assert step == pytest.approx([.1, -.2, .3, -.5], rel=1e-5)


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
