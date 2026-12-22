"""Bài 01. Tái lập 978 dòng của paper01_checks.csv và kiểm tra phân kỳ Bregman."""
import csv
import subprocess
import sys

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


def test_tai_lap_978_dong(root, stored, tmp_path, record_property):
    """Chạy nguyên run() trên bản sao của mã nguồn, rồi so từng ô với bảng đã lưu."""
    script = tmp_path / "source_code" / "paper01_checks.py"
    script.parent.mkdir()
    script.write_bytes((root / SRC).read_bytes())
    subprocess.run([sys.executable, "-B", str(script)], check=True, capture_output=True)
    with (tmp_path / "results/paper01_checks.csv").open(encoding="utf8", newline="") as stream:
        new = list(csv.DictReader(stream))
    real = {"x1", "x2", "relative_gap_or_A_norm", "rho"}
    for row, old in zip(new, stored, strict=True):
        assert row.keys() == old.keys()
        for key in row:
            if key in real and old[key]:
                assert float(row[key]) == pytest.approx(float(old[key]), rel=1e-6, abs=1e-14), (key, old)
            elif key in ("cap", "last_eta") and old[key]:  # lũy thừa của 2, so chính xác
                assert float(row[key]) == float(old[key]), (key, old)
            else:
                assert row[key] == old[key], (key, old)
    steps = {r["method"]: int(r["step"]) for r in new if r["experiment"] == "E3"}
    assert steps == {"t=0": 124, "t=0.5": 67, "t=0.9": 19, "t=1": 1}
    record_property("Số dòng khớp bảng đã lưu", f"{len(new)}/978")
    record_property("Số bước dừng ở Bảng 3", "124, 67, 19, 1")
