"""Bài 03. V8-H và A-RDCA trên 10 họ hàm lồi, 12 điểm khởi tạo mỗi họ.

optimize(audit=True) tự kiểm tra ở từng bước: thế năng Lyapunov không tăng, bất đẳng thức Q7,
điều kiện giảm so với bước tham chiếu và phương trình của bước phản xạ.
"""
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


def test_lyapunov_va_tong_gradient(bench, record_property):
    total = dict.fromkeys(PUBLISHED, 0)
    for problem in bench.build_problems():
        for seed in range(20270161, 20270173):
            x0 = np.random.default_rng(seed).standard_normal(problem.eigenvalues.size)
            if problem.name == "Logcosh":
                x0 *= 4.0
            traces = {}
            for method in bench.METHODS:
                hits, _, trace = bench.optimize(problem, x0, problem.value(x0), method, audit=True)
                assert set(hits) == set(bench.TARGETS), (problem.name, seed, method.name)
                total[method.name] += hits[1e-6][0]
                traces[method.name] = trace
            assert traces["V8-H"] == traces["A-RDCA adaptive matched"]
    record_property("Tổng gradient V8-H trên 120 ca", f"{total['V8-H']} (đã công bố 4567)")
    # Phiên bản BLAS khác nhau làm vài ca lệch một, hai bước.
    for name, value in PUBLISHED.items():
        assert total[name] == pytest.approx(value, rel=0.01), name
