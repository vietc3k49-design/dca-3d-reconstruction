"""Portable stdlib replay and verification for the Swordsman DCA early-stopping curve."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

from early_stop import DELTA_THRESHOLD, LOOKBACK, STREAK_REQUIRED, check

TOL = 1e-12


def _parse_optional_float(raw: str) -> float | None:
    text = raw.strip()
    return None if not text else float(text)


def _parse_bool(raw: str) -> bool:
    val = raw.strip().lower()
    if val == "true":
        return True
    if val == "false":
        return False
    raise ValueError(f"Invalid boolean value: {raw!r}")


def _close(a: float | None, b: float | None, tol: float = TOL) -> bool:
    if a is None or b is None:
        return a is b
    return math.isclose(a, b, rel_tol=tol, abs_tol=tol)


def replay(curve_path: Path, result_path: Path) -> dict[str, object]:
    with curve_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"No rows found in {curve_path}")

    errors: list[float] = []
    stop_row: dict[str, str] | None = None

    for idx, row in enumerate(rows, start=1):
        rmse_val = float(row["rmse255"])
        errors.append(rmse_val)
        delta, streak, stop = check(errors)

        logged_delta = _parse_optional_float(row["relative_change"])
        logged_streak = int(row["streak"])
        logged_stop = _parse_bool(row["stop"])

        if not _close(delta, logged_delta):
            raise AssertionError(
                f"Row {idx} (step={row['step']}): delta mismatch {delta!r} != {logged_delta!r}"
            )
        if streak != logged_streak:
            raise AssertionError(
                f"Row {idx} (step={row['step']}): streak mismatch {streak} != {logged_streak}"
            )
        if stop != logged_stop:
            raise AssertionError(
                f"Row {idx} (step={row['step']}): stop mismatch {stop} != {logged_stop}"
            )
        if stop and stop_row is None:
            stop_row = row

    if stop_row is None:
        raise AssertionError("Early stopping was never triggered in curve.csv")
    if stop_row is not rows[-1]:
        raise AssertionError(
            f"Stopped early at step {stop_row['step']} before final row {rows[-1]['step']}"
        )

    best_row = min(rows, key=lambda r: float(r["rmse255"]))
    result = json.loads(result_path.read_text(encoding="utf-8"))

    for label, expected_row in (("best", best_row), ("last", rows[-1])):
        recorded = result[label]
        if int(expected_row["step"]) != int(recorded["step"]):
            raise AssertionError(
                f"{label}.step mismatch: {expected_row['step']} != {recorded['step']}"
            )
        if int(expected_row["N"]) != int(recorded["N"]):
            raise AssertionError(
                f"{label}.N mismatch: {expected_row['N']} != {recorded['N']}"
            )
        if not _close(float(expected_row["rmse255"]), float(recorded["rmse255"])):
            raise AssertionError(
                f"{label}.rmse255 mismatch: {expected_row['rmse255']} != {recorded['rmse255']}"
            )
        if not _close(
            _parse_optional_float(expected_row["relative_change"]),
            recorded["relative_change"],
        ):
            raise AssertionError(
                f"{label}.relative_change mismatch: "
                f"{expected_row['relative_change']} != {recorded['relative_change']}"
            )
        if int(expected_row["streak"]) != int(recorded["streak"]):
            raise AssertionError(
                f"{label}.streak mismatch: {expected_row['streak']} != {recorded['streak']}"
            )
        if _parse_bool(expected_row["stop"]) != bool(recorded["stop"]):
            raise AssertionError(
                f"{label}.stop mismatch: {expected_row['stop']} != {recorded['stop']}"
            )

    return {
        "checkpoints": len(rows),
        "threshold": DELTA_THRESHOLD,
        "lookback": LOOKBACK,
        "streak_required": STREAK_REQUIRED,
        "stop_step": int(stop_row["step"]),
        "best_step": int(best_row["step"]),
        "best_splats": int(best_row["N"]),
        "best_rmse255": float(best_row["rmse255"]),
        "best_fg_psnr_db": float(best_row["foreground_psnr_db"]),
        "best_psnr_db": float(best_row["psnr_db"]),
        "best_alpha_iou": float(best_row["alpha_iou"]),
        "relative_change": float(stop_row["relative_change"]),
        "streak": int(stop_row["streak"]),
    }


def main(argv: list[str] | None = None) -> int:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Replay early_stop.check() on curve.csv and verify against result.json."
    )
    parser.add_argument(
        "--curve",
        type=Path,
        default=here / "curve.csv",
        help="Path to curve.csv (default: alongside replay.py).",
    )
    parser.add_argument(
        "--result",
        type=Path,
        default=here / "result.json",
        help="Path to result.json (default: alongside replay.py).",
    )
    args = parser.parse_args(argv)

    summary = replay(args.curve, args.result)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
