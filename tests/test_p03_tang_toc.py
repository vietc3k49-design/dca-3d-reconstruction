"""Bài 03. V8-H và A-RDCA trên 10 họ hàm lồi, 12 điểm khởi tạo mỗi họ.

optimize(audit=True) tự kiểm tra ở từng bước: thế năng Lyapunov không tăng, bất đẳng thức Q7,
điều kiện giảm so với bước tham chiếu và phương trình của bước phản xạ.
"""
import csv

import numpy as np
import pytest

SRC = "colmap_sift/output/reflected_vs_v8/benchmark.py"
# Tổng số gradient trên 120 ca đến mốc 1e-6, theo README của benchmark.
PUBLISHED = {"V8-H": 4567, "A-RDCA adaptive matched": 4567, "A-RDCA adaptive a7": 5883,
             "A-RDCA cosh matched": 15320, "A-RDCA cosh a7": 18528}


@pytest.fixture(scope="module")
def bench(load):
    return load(SRC)


def test_gradient_khop_sai_phan(bench):
    rng = np.random.default_rng(3)
    for problem in bench.build_problems():
        x, d = rng.standard_normal((2, problem.eigenvalues.size))
        h = 1e-6
        numeric = (problem.value(x + h*d) - problem.value(x - h*d)) / (2*h)
        assert problem.gradient(x) @ d == pytest.approx(numeric, rel=1e-6, abs=1e-8), problem.name


def test_lyapunov_va_tai_lap_1800_dong(bench, root, tmp_path, monkeypatch, record_property):
    """Chạy nguyên main(), rồi so từng dòng với results.csv. main() tự bật audit=True."""
    monkeypatch.setattr("sys.argv", ["benchmark.py", "--repeats", "1", "--output", str(tmp_path)])
    bench.main()

    def read(path):
        with path.open(encoding="utf8", newline="") as stream:
            return {(r["case"], r["seed"], r["method"], float(r["target"])): r for r in csv.DictReader(stream)}
    new, old = read(tmp_path / "results.csv"), read((root / SRC).with_name("results.csv"))
    assert new.keys() == old.keys() and len(new) == 1800
    counts = ("gradient_calls", "objective_calls", "candidate_accepted", "orthogonal_probes")
    off = {}
    for key, row in new.items():
        assert row["reached"] == "True" and 0 <= float(row["gap"]) <= key[3], key
        difference = [int(row[c]) - int(old[key][c]) for c in counts]
        if any(difference):
            off[key] = difference
    # Nhân BLAS theo CPU làm lệch vài dòng trên 1800, số gradient lệch tối đa 2 bước.
    assert len(off) <= 5 and all(abs(d[0]) <= 2 for d in off.values()), off
    for name, value in PUBLISHED.items():
        total = sum(int(r["gradient_calls"]) for k, r in new.items() if k[2] == name and k[3] == 1e-6)
        assert total == pytest.approx(value, abs=10), name
        record_property(f"Tổng gradient {name}", f"{total} (đã công bố {value})")
    record_property("Số dòng lệch results.csv", f"{len(off)}/1800")
