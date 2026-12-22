"""Phần dùng chung: đường dẫn gốc và cách nạp mã nguồn thật của từng bài."""
import os

# Một luồng BLAS cho kết quả ổn định và để pytest-xdist không tranh CPU.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
os.environ.setdefault("MPLBACKEND", "Agg")

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def root():
    return ROOT


@pytest.fixture(scope="session")
def load():
    """Nạp một tệp .py theo đường dẫn, kể cả khi tên tệp bắt đầu bằng chữ số."""
    def _load(relative):
        path = ROOT / relative
        name = "src_" + "".join(c if c.isalnum() else "_" for c in path.stem)
        if name not in sys.modules:
            spec = importlib.util.spec_from_file_location(name, path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
        return sys.modules[name]
    return _load
