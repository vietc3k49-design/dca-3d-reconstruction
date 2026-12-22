"""Bài 01. Tái lập 978 dòng của paper01_checks.csv và kiểm tra phân kỳ Bregman."""
import csv

import numpy as np
import pytest

SRC = "01_Riemannian_Geometry_Optimization/source_code/paper01_checks.py"
CSV = "01_Riemannian_Geometry_Optimization/results/paper01_checks.csv"


@pytest.fixture(scope="module")
def p01(load):
    return load(SRC)


@pytest.fixture(scope="module")
def stored(root):
    with (root / CSV).open(encoding="utf8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 978
    return rows


def same_gap(new, old):
    return new == pytest.approx(float(old), rel=1e-6, abs=1e-14)


@pytest.mark.parametrize("loss", ["quadratic", "KL(x,b)", "Burg"])
def test_divergence_khong_am_va_dung_bac_hai(p01, loss):
    rng = np.random.default_rng(0)
    hessian = {"quadratic": lambda x: np.ones_like(x), "KL(x,b)": lambda x: 1 / x,
               "Burg": lambda x: 1 / x**2}[loss]
    for _ in range(50):
        x, y = rng.uniform(.2, 3, (2, 8))
        assert p01.divergence(loss, x, x) == 0
        assert p01.divergence(loss, y, x) > 0
        d = 1e-4 * rng.standard_normal(8)
        assert p01.divergence(loss, x + d, x) == pytest.approx(
            0.5 * np.sum(hessian(x) * d * d), rel=2e-3)


def test_e1_quy_dao_hai_chieu(p01, stored):
    old = [r for r in stored if r["experiment"] == "E1"]
    new = [(m, *step) for m in p01.METHODS for step in p01.trajectory(
        "quadratic", m, np.array([.25, 2.]), np.array([.70, 1.60]), 1.)]
    assert len(new) == len(old)
    for (method, k, trials, _, x, gap), row in zip(new, old):
        assert (method, k, trials) == (row["method"], int(row["step"]), int(row["trials"]))
        assert x == pytest.approx([float(row["x1"]), float(row["x2"])], rel=1e-9)
        assert same_gap(gap, row["relative_gap_or_A_norm"])


def test_e2_576_lan_chay(p01, stored, record_property):
    old = {(r["experiment"], r["objective"], r["method"], int(r["shift"]), float(r["cap"])): r
           for r in stored if r["experiment"].startswith("E2")}
    b = 2.**np.linspace(-2., 2., 16)
    ratios = 2.**np.linspace(-1., 1., 16)
    mix = (3*np.eye(16) + np.roll(np.eye(16), 1, axis=0)) / 4
    count = 0
    for op, A in (("I", None), ("mix", mix)):
        for cap in (1., .75):
            for loss in p01.LOSSES:
                for method in p01.METHODS:
                    for shift in range(16):
                        for k, trials, _, _, gap in p01.trajectory(
                                loss, method, b if A is None else A @ b,
                                b * np.roll(ratios, shift), cap, A):
                            pass
                        row = old[("E2-" + op, loss, method, shift, cap)]
                        assert (k, trials) == (int(row["step"]), int(row["trials"]))
                        assert same_gap(gap, row["relative_gap_or_A_norm"])
                        count += 1
    assert count == len(old) == 576
    record_property("Số lần chạy khớp bảng đã lưu", f"{count}/576")


def test_e3_bang_3_so_buoc_dung(p01, record_property):
    last = {}
    for method, step, _, _, gap, rho in p01.curvature():
        last[method] = step
        assert rho < 1
    assert last == {"t=0": 124, "t=0.5": 67, "t=0.9": 19, "t=1": 1}
    record_property("Số bước dừng ở Bảng 3", "124, 67, 19, 1")
