#!/usr/bin/env python3
"""
Orchestrator for Stage 3 A1 (`Brush 800x800` + `V5_DCA SH2 @1024px`) on Lowpoly City.

Executes strictly sequentially from Stage 2's completed outputs (`clean_colmap_scene/`,
`sparse_txt/0/`, and FastSAM `priority_maps/`) while keeping all external folders and
`engine/` strictly read-only:
  1. Stage 3a (`--only-brush`): `brush_app.exe` at `800x800` (3,500 steps, SH2, cap 265k)
  2. Stage 3b (`--only-v5`):    Pure `V5_DCA` (`GPU-QP2 + V5 + ABPG-g + Bregman KL`) `@1024px`
  3. Audit    (`--only-eval`):  50-view `@1024px` + `@800px` + FastSAM Small-Obj & posters
  4. Viewers  (`--only-viewer`): Two offline zero-CDN WebGL 2.0 HTML viewers (`node --check`)
  5. QA       (`--only-qa`):    Playwright Edge headless audit (`port 8794`) + Vietnamese report
"""

from __future__ import annotations

import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import argparse
import gc
import importlib
import json
import subprocess
import time
from pathlib import Path
from typing import Any

STAGE3_A1_DIR = Path(__file__).resolve().parent
if str(STAGE3_A1_DIR) not in sys.path:
    sys.path.insert(0, str(STAGE3_A1_DIR))

DEFAULT_PYTHON = Path(sys.executable)


def check_vram_idle(max_used_mb: int = 1800) -> dict[str, Any]:
    """Query `nvidia-smi` and verify used GPU VRAM is at or below `max_used_mb`."""
    cmd = [
        "nvidia-smi",
        "--query-gpu=name,memory.used,memory.total,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"nvidia-smi failed (rc={proc.returncode}): {proc.stderr.strip()}")
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    if not lines:
        raise RuntimeError("nvidia-smi returned empty output")
    parts = [p.strip() for p in lines[0].split(",")]
    name = parts[0] if len(parts) > 0 else "GPU"
    used_mb = float(parts[1]) if len(parts) > 1 else 0.0
    total_mb = float(parts[2]) if len(parts) > 2 else 0.0
    util_pct = float(parts[3]) if len(parts) > 3 else 0.0
    info = {
        "gpu_name": name,
        "used_mb": used_mb,
        "total_mb": total_mb,
        "util_pct": util_pct,
    }
    print(
        f"[GPU Check] {name}: {used_mb:.0f} / {total_mb:.0f} MiB (util={util_pct:.0f}%)",
        flush=True,
    )
    if used_mb > float(max_used_mb):
        raise RuntimeError(
            f"GPU VRAM busy ({used_mb:.0f} MiB > limit {max_used_mb} MiB). "
            "Another GPU session may be active; aborting to avoid OOM."
        )
    return info


def _find_brush_seed_ply(work_dir: Path) -> Path:
    """Resolve existing Brush 800x800 seed PLY or raise FileNotFoundError."""
    cand = work_dir / "brush_seed_800" / "seed_3500.ply"
    if cand.is_file():
        return cand
    found = sorted((work_dir / "brush_seed_800").glob("seed_*.ply"))
    if found:
        return found[-1]
    raise FileNotFoundError(f"Brush seed PLY not found under {work_dir / 'brush_seed_800'}")


def _read_brush_wall_seconds(work_dir: Path) -> float:
    """Read Brush warm-start wall time from `brush_seed_meta.json`."""
    meta_path = work_dir / "brush_seed_800" / "brush_seed_meta.json"
    if not meta_path.is_file():
        return 0.0
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        for key in ("wall_s", "brush_wall_s", "elapsed_s", "runtime_sec"):
            if key in meta and meta[key] is not None:
                return float(meta[key])
    except Exception:
        pass
    return 0.0


def _run_subprocess_script(script_path: Path, extra_args: list[str], label: str) -> float:
    """Execute a Stage 3 A1 module cleanly in a fresh Python process."""
    cmd = [str(DEFAULT_PYTHON), str(script_path), *extra_args]
    print(f"\n[Orchestrator] Running {label}: {' '.join(cmd)}", flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, check=False)
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"{label} failed with exit code {proc.returncode}")
    print(f"[Orchestrator] {label} finished in {dt:.2f}s", flush=True)
    return dt


def run_step_brush(args: argparse.Namespace) -> tuple[Path, float]:
    """Step A: Run headless Brush 800x800 topological warm-start."""
    check_vram_idle(args.max_used_mb)
    mod01 = importlib.import_module("mod_a1_01_scene_and_brush800")
    scene = mod01.load_city_stage2_scene()
    seed_ply, meta = mod01.run_brush_800_seed(
        scene=scene,
        work_dir=args.work_dir,
        force_rebuild=bool(args.force_rebuild),
        seed_steps=3500,
        growth_stop_iter=2400,
        max_splats=265000,
        seed_res=800,
    )
    wall_s = float(meta.get("wall_s", meta.get("brush_wall_s", _read_brush_wall_seconds(args.work_dir))))
    print(
        f"[Step A DONE] seed={seed_ply} ({seed_ply.stat().st_size / 1e6:.2f} MB), brush_wall_s={wall_s:.2f}s",
        flush=True,
    )
    gc.collect()
    return seed_ply, wall_s


def run_step_v5_dca(args: argparse.Namespace, seed_ply: Path | None = None, brush_wall_s: float | None = None) -> dict[str, Any]:
    """Step B: Run Pure V5_DCA SH2 refinement at 1024px."""
    check_vram_idle(args.max_used_mb)
    mod01 = importlib.import_module("mod_a1_01_scene_and_brush800")
    mod02 = importlib.import_module("mod_a1_02_v5_dca_solver")
    scene = mod01.load_city_stage2_scene()
    resolved_seed = seed_ply if seed_ply is not None else _find_brush_seed_ply(args.work_dir)
    resolved_brush_s = float(brush_wall_s) if brush_wall_s is not None else _read_brush_wall_seconds(args.work_dir)
    res = mod02.run_v5_dca_refinement(
        seed_ply_path=resolved_seed,
        scene=scene,
        brush_wall_s=resolved_brush_s,
        work_dir=args.work_dir,
        max_updates=int(args.max_updates),
        train_res=1024,
        eps=float(args.eps),
        lam_min=float(args.lam_min),
    )
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    gc.collect()
    return res


def run_step_eval(args: argparse.Namespace) -> float:
    """Step C: Evaluate 50 views @1024px & @800px + FastSAM Small-Obj + posters."""
    check_vram_idle(args.max_used_mb)
    return _run_subprocess_script(
        STAGE3_A1_DIR / "mod_a1_03_eval_and_posters.py",
        ["--out-dir", str(args.work_dir)],
        "Step C (50-View Quantitative Audit & Posters)",
    )


def run_step_viewer(args: argparse.Namespace) -> float:
    """Step D: Build offline WebGL 2.0 split-screen and 50-cam HTML viewers."""
    return _run_subprocess_script(
        STAGE3_A1_DIR / "mod_a1_04_build_a1_viewer.py",
        [
            "--seed-ply", str(args.work_dir / "city_brush800_seed_pruned.ply"),
            "--refined-ply", str(args.work_dir / "city_v5_dca_a1_refined.ply"),
            "--audit-json", str(args.work_dir / "stage3_a1_audit_report.json"),
            "--train-log", str(args.work_dir / "v5_dca_train_log.json"),
            "--out-split-html", str(args.work_dir / "lowpoly_city_a1_before_vs_after_viewer.html"),
            "--out-50cam-html", str(args.work_dir / "lowpoly_city_a1_v5_dca_50cams_viewer.html"),
        ],
        "Step D (Offline WebGL 2.0 Viewer Builder)",
    )


def run_step_qa(args: argparse.Namespace) -> float:
    """Step E: Run Playwright Edge WebGL 2.0 QA on local HTTP port and write report."""
    check_vram_idle(args.max_used_mb)
    return _run_subprocess_script(
        STAGE3_A1_DIR / "mod_a1_05_playwright_qa.py",
        ["--work-dir", str(args.work_dir), "--port", str(int(args.port))],
        "Step E (Playwright Edge QA & Markdown Report)",
    )


def run_self_test() -> None:
    """CPU-only orchestrator self-test: CLI parsing, VRAM check helper, and sibling imports."""
    t0 = time.perf_counter()
    p = build_arg_parser()
    parsed = p.parse_args(["--only-v5", "--max-updates", "36", "--port", "8794"])
    assert parsed.only_v5 is True and parsed.max_updates == 36 and parsed.port == 8794

    gpu_info = check_vram_idle(max_used_mb=6144)
    assert "used_mb" in gpu_info and gpu_info["total_mb"] >= 0.0

    for mod_name in (
        "mod_a1_01_scene_and_brush800",
        "mod_a1_02_v5_dca_solver",
        "mod_a1_03_eval_and_posters",
        "mod_a1_04_build_a1_viewer",
        "mod_a1_05_playwright_qa",
    ):
        m = importlib.import_module(mod_name)
        assert m is not None

    print(
        json.dumps(
            {
                "status": "PASS",
                "gpu_check": gpu_info,
                "imported_modules": 5,
                "elapsed_s": round(time.perf_counter() - t0, 3),
            },
            indent=2,
            ensure_ascii=False,
        ),
        flush=True,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for the Stage 3 A1 pipeline orchestrator."""
    ap = argparse.ArgumentParser(
        description="Stage 3 A1 Orchestrator: Brush 800x800 + V5_DCA SH2 @1024px on Lowpoly City"
    )
    ap.add_argument("--work-dir", type=Path, default=STAGE3_A1_DIR, help="Isolated Stage 3 A1 output dir")
    ap.add_argument("--only-brush", action="store_true", help="Run only Stage 3a Brush 800x800 seed")
    ap.add_argument("--only-v5", action="store_true", help="Run only Stage 3b V5_DCA SH2 refinement")
    ap.add_argument("--only-eval", action="store_true", help="Run only 50-view evaluation & posters")
    ap.add_argument("--only-viewer", action="store_true", help="Run only offline WebGL 2.0 viewer builder")
    ap.add_argument("--only-qa", action="store_true", help="Run only Playwright Edge QA & Markdown report")
    ap.add_argument("--force-rebuild", action="store_true", help="Force rebuild of Brush 800x800 seed")
    ap.add_argument("--max-updates", type=int, default=42, help="Max V5_DCA updates (default: 42)")
    ap.add_argument("--eps", type=float, default=1.6e-2, help="EMA relative loss epsilon (default: 1.6e-2)")
    ap.add_argument("--lam-min", type=float, default=1.85, help="LM damping lower bound (default: 1.85)")
    ap.add_argument("--port", type=int, default=8794, help="Playwright QA HTTP port (default: 8794)")
    ap.add_argument("--max-used-mb", type=int, default=1800, help="Max allowed existing GPU VRAM MiB")
    ap.add_argument("--self-test", action="store_true", help="Run CPU-only orchestrator self-test")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.self_test:
        run_self_test()
        return 0

    args.work_dir = Path(args.work_dir).resolve()
    args.work_dir.mkdir(parents=True, exist_ok=True)

    single_flags = [args.only_brush, args.only_v5, args.only_eval, args.only_viewer, args.only_qa]
    if any(single_flags):
        if args.only_brush:
            run_step_brush(args)
        if args.only_v5:
            run_step_v5_dca(args)
        if args.only_eval:
            run_step_eval(args)
        if args.only_viewer:
            run_step_viewer(args)
        if args.only_qa:
            run_step_qa(args)
        return 0

    t_all = time.perf_counter()
    seed_ply, brush_wall_s = run_step_brush(args)
    run_step_v5_dca(args, seed_ply=seed_ply, brush_wall_s=brush_wall_s)
    run_step_eval(args)
    run_step_viewer(args)
    run_step_qa(args)
    print(f"\n[Orchestrator ALL DONE] total_wall={time.perf_counter() - t_all:.2f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
