"""Stdlib early-stopping helper based on foreground RMSE from PSNR views."""

from __future__ import annotations

import math
from typing import Mapping, Sequence

DELTA_THRESHOLD = 0.02
LOOKBACK = 5
STREAK_REQUIRED = 3
EXPECTED_VIEWS = 5


def rmse(views: Sequence[Mapping[str, object]]) -> float:
    """Return the arithmetic mean RMSE across 5 view dicts using foreground_psnr_db."""
    if len(views) != EXPECTED_VIEWS:
        raise ValueError(f"Expected {EXPECTED_VIEWS} views, got {len(views)}")

    total = 0.0
    for idx, view in enumerate(views):
        psnr = float(view["foreground_psnr_db"])
        if not math.isfinite(psnr):
            raise ValueError(f"Non-finite foreground_psnr_db at index {idx}: {psnr!r}")
        total += 255.0 * (10.0 ** (-psnr / 20.0))
    return total / EXPECTED_VIEWS


def check(errors: Sequence[float]) -> tuple[float | None, int, bool]:
    """Evaluate trailing relative RMSE change over 5 checkpoints.

    Args:
        errors: Sequence of finite positive float RMSE values.

    Returns:
        Tuple of (delta, streak, stop) where:
            delta: abs(errors[-1] / errors[-6] - 1) or None if len(errors) < 6.
            streak: Count of consecutive trailing overlapping windows with delta < 0.02.
            stop: True iff streak >= 3.
    """
    vals: list[float] = []
    for idx, err in enumerate(errors):
        v = float(err)
        if not math.isfinite(v) or v <= 0.0:
            raise ValueError(f"RMSE at index {idx} must be a finite positive float, got {err!r}")
        vals.append(v)

    n = len(vals)
    if n <= LOOKBACK:
        return None, 0, False

    delta = abs(vals[-1] / vals[-1 - LOOKBACK] - 1.0)

    streak = 0
    for i in range(n - 1, LOOKBACK - 1, -1):
        d = abs(vals[i] / vals[i - LOOKBACK] - 1.0)
        if d < DELTA_THRESHOLD:
            streak += 1
        else:
            break

    return delta, streak, streak >= STREAK_REQUIRED
