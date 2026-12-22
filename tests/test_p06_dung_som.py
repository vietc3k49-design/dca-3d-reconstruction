"""Bài 06. Quy tắc dừng sớm, chấm lại trên đường cong Swordsman 36 đã lưu.

Các unit test của DCA Studio nằm cạnh mã nguồn, pytest.ini gom chúng vào cùng lượt chạy.
"""
import csv

import pytest

DIR = "06_3DGS_DCA/results/runs/swordsman36_brush_diag_compete_20261212/phaseA"


@pytest.fixture(scope="module")
def rule(load):
    return load(DIR + "/early_stop.py")


def test_rmse(rule):
    view = {"foreground_psnr_db": 20.0}
    assert rule.rmse([view]*5) == pytest.approx(25.5)
    with pytest.raises(ValueError):
        rule.rmse([view]*4)
    with pytest.raises(ValueError):
        rule.rmse([view]*4 + [{"foreground_psnr_db": float("nan")}])


def test_can_du_ba_moc_lien_tiep(rule):
    assert rule.check([10.]*5) == (None, 0, False)
    assert rule.check([10.]*7) == (0., 2, False)
    assert rule.check([10.]*8) == (0., 3, True)
    assert rule.check([10.]*8 + [20.])[1:] == (0, False)


def test_dung_o_buoc_2175(root, rule, record_property):
    with (root / DIR / "epsilon02/free/curve.csv").open(encoding="utf8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    errors, stops = [], []
    for row in rows:
        errors.append(float(row["rmse255"]))
        delta, streak, stop = rule.check(errors)
        assert (streak, stop) == (int(row["streak"]), row["stop"] == "True")
        if delta is not None:
            assert delta == pytest.approx(float(row["relative_change"]))
        if stop:
            stops.append(int(row["step"]))
    assert stops == [2175]
    record_property("Bước dừng sớm", "2175")
