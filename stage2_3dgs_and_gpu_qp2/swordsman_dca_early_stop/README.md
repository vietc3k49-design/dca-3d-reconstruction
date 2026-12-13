# Swordsman 36-View DCA RMSE Early Stopping (`step = 2175`)

Packaged early-stopping criterion, validation curve, final metrics, offline WebGL viewer, and original experiment drivers for the Swordsman 36-view free-growth Brush/DCA run that stopped at step `2175` (`231,318` splats).

## Stopping Rule

Implemented in `early_stop.py`:

- Compute arithmetic mean foreground RMSE (0–255 scale) across the 5 validation views from `foreground_psnr_db`: `rmse_i = 255 * 10^(-psnr_i / 20)`.
- At each checkpoint (every 75 steps, starting after `LOOKBACK = 5` intervals / 375 steps), evaluate the relative change `delta = |rmse[t] / rmse[t - 5] - 1|`.
- Trigger early stop when `delta < 0.02` (`DELTA_THRESHOLD`) for `STREAK_REQUIRED = 3` consecutive overlapping checks.

## Recorded Result (`result.json` / `curve.csv`)

| Metric | Value at Stop / Best (`step = 2175`) |
|---|---|
| Splats (`N`) | `231,318` |
| Mean Foreground RMSE (`rmse255`) | `17.0185` |
| Relative Change (`delta`) | `0.019417` (`streak = 3`, `stop = true`) |
| Foreground PSNR | `23.5159 dB` |
| Full-Frame PSNR | `27.8561 dB` |
| Alpha IoU | `0.9587` |
| Foreground Edge MAE | `0.02651` |
| Wall Time | `224.85 s` |

## Packaged Files

- `early_stop.py` — pure Python stdlib RMSE and plateau-streak detector.
- `replay.py` — portable stdlib verifier that replays `early_stop.check()` over `curve.csv` and cross-checks every checkpoint and summary field against `result.json`.
- `curve.csv` — per-checkpoint validation trajectory (steps `75` to `2175`, 29 checkpoints).
- `result.json` — recorded `best`/`last` checkpoint metrics, wall elapsed time, and `best.ply` SHA-256 digest.
- `DCA_best.html` — self-contained offline WebGL 2.0 3DGS viewer for the `step = 2175` best checkpoint.
- `run_early.py` — original early-stopping experiment harness wrapper.
- `run_free.py` — original fixed-budget experiment harness base module.

## Quick Verification (Portable, Stdlib Only)

```bash
python replay.py
```

`replay.py` requires only Python 3.11+ standard library modules and verifies that `early_stop.check()` reproduces every `relative_change`, `streak`, and `stop` value in `curve.csv` as well as the `best` and `last` records in `result.json`.

## Dependencies & Original Harness Notes

- **Portable replay (`early_stop.py`, `replay.py`)**: Python 3.11+ standard library only (no third-party packages, no GPU required).
- **Interactive viewer (`DCA_best.html`)**: Any modern browser with WebGL 2.0 support; opens directly offline with no server required.
- **Original training harness (`run_early.py`, `run_free.py`)**: Included for provenance/reference only and **cannot** be run standalone from this folder without the original local training environment:
  - Requires Python with CUDA-enabled `torch` and the custom Brush experiment executable, configured via the `BRUSH_DIAG_EXE` environment variable (defaults to `brush_diag_experiment.exe`; the original run pointed to a local build path).
  - Imports local parent-directory experiment modules (`compare_three.py`, `run_swordsman_adaptive_brush.py`) and expects local benchmark/reference artifacts (`../benchmark/protocol.json`, `../benchmark/adam/step_2400.ply`, `free_long/free/timing.csv`, and the local 36-view COLMAP dataset).
