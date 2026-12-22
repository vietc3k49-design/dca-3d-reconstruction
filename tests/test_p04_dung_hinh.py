"""Bài 04. Chạy các bộ check_*.py có sẵn của reconstruction_dca_3d. Tệp check mới được tự nhận."""
import os
import subprocess
import sys

import pytest
from conftest import ROOT  # tests nằm trong pythonpath

CODE = ROOT / "04_Street_Reconstruction_DCA/source_code/nghien_cuu_cu/reconstruction_dca_3d/code"
SKIP = {
    "check_contact_result.py",          # công cụ chấm kết quả, cần --root
    "check_hidden_result.py",           # công cụ chấm kết quả, cần --root và --source
    "check_generic_reconstruction.py",  # viết cho star_bidirectional, module đã bỏ
}
SCRIPTS = sorted(p.name for p in CODE.glob("check_*.py") if p.name not in SKIP)


def test_du_bo_kiem_tra():
    assert len(SCRIPTS) >= 9


@pytest.mark.parametrize("script", SCRIPTS)
def test_check(script, record_property):
    result = subprocess.run([sys.executable, "-B", script], cwd=CODE, capture_output=True,
                            text=True, encoding="utf8", errors="replace",
                            env={**os.environ, "PYTHONUTF8": "1"})
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-3000:]
    line = [s for s in result.stdout.splitlines() if s.startswith("PASS")]
    assert line, "Không có dòng PASS: " + result.stdout[-2000:]
    record_property(script, line[-1][5:])
