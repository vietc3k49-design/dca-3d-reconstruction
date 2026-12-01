#!/usr/bin/env python3
"""
Sequential Orchestrator for Stage 4 (`3D-First` Object Separation + Co-Mask) on Lowpoly City.

Executes the 5 Stage 4 modules strictly sequentially via `sys.executable` subprocesses
to keep CPU RAM and 6 GB GPU VRAM strictly isolated between steps:
  1. `mod_s4_01_depth_and_voting.py`       (GPU VRAM idle guard <= 1800 MiB)
  2. `mod_s4_02_3d_first_segmentation.py` (CPU 3D-First + Co-Mask + .splat export)
  3. `mod_s4_03_audit_and_posters.py`     (Geometric audit report + 2 posters)
  4. `mod_s4_04_build_s4_viewer.py`       (Offline WebGL 2.0 object viewer)
  5. `mod_s4_05_playwright_qa.py`         (GPU VRAM idle guard + Edge QA + Markdown report)
"""

from __future__ import annotations

import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import argparse
import ast
import dataclasses
import gc
import json
import py_compile
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

STAGE4_DIR = Path(__file__).resolve().parent
DEFAULT_PYTHON = Path(sys.executable)
DEFAULT_TIMING_JSON = STAGE4_DIR / "stage4_pipeline_timing.json"


@dataclasses.dataclass(frozen=True)
class Stage4StepSpec:
    """Definition of a single sequential Stage 4 pipeline step."""

    step_id: int
    script_name: str
    description: str
    requires_vram_guard: bool


STAGE4_STEPS: tuple[Stage4StepSpec, ...] = (
    Stage4StepSpec(1, "mod_s4_01_depth_and_voting.py", "Step 1 (Depth Z-Buffer & Multi-View Voting)", True),
    Stage4StepSpec(2, "mod_s4_02_3d_first_segmentation.py", "Step 2 (3D-First Segmentation + Co-Mask + .splat Export)", False),
    Stage4StepSpec(3, "mod_s4_03_audit_and_posters.py", "Step 3 (Stage 4 Geometric Audit & Posters)", False),
    Stage4StepSpec(4, "mod_s4_04_build_s4_viewer.py", "Step 4 (Offline WebGL 2.0 Object Viewer Builder)", False),
    Stage4StepSpec(5, "mod_s4_05_playwright_qa.py", "Step 5 (Playwright Edge QA & Vietnamese Markdown Report)", True),
)


def query_nvidia_smi() -> dict[str, Any]:
    """Query `nvidia-smi` for GPU name, memory used/total (MiB), and utilization."""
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
    return {
        "gpu_name": parts[0] if len(parts) > 0 else "GPU",
        "used_mb": float(parts[1]) if len(parts) > 1 else 0.0,
        "total_mb": float(parts[2]) if len(parts) > 2 else 0.0,
        "util_pct": float(parts[3]) if len(parts) > 3 else 0.0,
    }


def check_vram_idle(
    vram_limit_mb: int = 1800,
    wait_vram_sec: float = 0.0,
    *,
    query_fn: Callable[[], dict[str, Any]] = query_nvidia_smi,
    poll_interval_sec: float = 1.5,
) -> dict[str, Any]:
    """Verify GPU VRAM used is `<= vram_limit_mb`, optionally polling up to `wait_vram_sec`."""
    deadline = time.monotonic() + max(0.0, float(wait_vram_sec))
    last_info: dict[str, Any] = {}
    attempts = 0

    while True:
        attempts += 1
        info = query_fn()
        last_info = dict(info)
        used_mb = float(info["used_mb"])
        total_mb = float(info["total_mb"])
        util_pct = float(info["util_pct"])
        print(
            f"[GPU Check #{attempts}] {info['gpu_name']}: {used_mb:.0f} / {total_mb:.0f} MiB "
            f"(util={util_pct:.0f}%, limit={vram_limit_mb} MiB)",
            flush=True,
        )
        if used_mb <= float(vram_limit_mb):
            return last_info
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            raise RuntimeError(
                f"GPU VRAM busy ({used_mb:.0f} MiB > limit {vram_limit_mb} MiB) after "
                f"{max(0.0, float(wait_vram_sec)):.1f}s wait; aborting to avoid OOM."
            )
        time.sleep(min(poll_interval_sec, remaining))


def _cleanup_between_steps() -> None:
    """Release Python objects and clear CUDA cache if torch is loaded in-process."""
    gc.collect()
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        try:
            if torch_mod.cuda.is_available():
                torch_mod.cuda.empty_cache()
        except Exception:
            pass
    gc.collect()


def _load_existing_step_records(timing_path: Path) -> dict[int, dict[str, Any]]:
    """Load prior per-step timing entries if `timing_path` already exists."""
    if not timing_path.is_file():
        return {}
    try:
        data = json.loads(timing_path.read_text(encoding="utf-8"))
        steps = data.get("steps")
        if not isinstance(steps, list):
            return {}
        out: dict[int, dict[str, Any]] = {}
        for item in steps:
            if isinstance(item, dict) and isinstance(item.get("step"), int):
                out[int(item["step"])] = dict(item)
        return out
    except Exception:
        return {}


def _write_timing_json(
    timing_path: Path,
    step_records: dict[int, dict[str, Any]],
    *,
    vram_limit_mb: int,
    wait_vram_sec: float,
    overall_status: str,
) -> Path:
    """Persist per-step execution durations and status to `stage4_pipeline_timing.json`."""
    ordered_steps: list[dict[str, Any]] = []
    total_elapsed_s = 0.0
    for spec in STAGE4_STEPS:
        rec = step_records.get(spec.step_id)
        if rec is None:
            rec = {
                "step": spec.step_id,
                "name": spec.script_name,
                "description": spec.description,
                "status": "pending",
                "elapsed_s": 0.0,
            }
        ordered_steps.append(rec)
        if rec.get("status") == "completed":
            total_elapsed_s += float(rec.get("elapsed_s", 0.0))

    payload = {
        "pipeline": "stage4_object_sep",
        "status": overall_status,
        "vram_limit_mb": int(vram_limit_mb),
        "wait_vram_sec": float(wait_vram_sec),
        "total_elapsed_s": round(total_elapsed_s, 3),
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "steps": ordered_steps,
    }
    timing_path.parent.mkdir(parents=True, exist_ok=True)
    timing_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return timing_path


def _build_step_command(
    spec: Stage4StepSpec,
    *,
    work_dir: Path,
    port: int,
    timing_path: Path,
) -> list[str]:
    """Build exact subprocess command for a Stage 4 module."""
    script_path = work_dir / spec.script_name
    cmd = [str(DEFAULT_PYTHON), str(script_path)]
    if spec.step_id == 5:
        cmd.extend([
            "--html", str(work_dir / "lowpoly_city_stage4_objects_viewer.html"),
            "--audit-json", str(work_dir / "stage4_audit_report.json"),
            "--manifest", str(work_dir / "objects_manifest.json"),
            "--timing-json", str(timing_path),
            "--depth-stats", str(work_dir / "depth_zbuf" / "depth_voting_stats.json"),
            "--port", str(int(port)),
        ])
    return cmd


def _run_subprocess_step(cmd: list[str], cwd: Path, label: str) -> float:
    """Execute a Stage 4 module synchronously in a fresh subprocess."""
    print(f"\n[Orchestrator] Running {label}: {' '.join(cmd)}", flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(cwd), check=False)
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"{label} failed with exit code {proc.returncode} after {dt:.2f}s")
    print(f"[Orchestrator] {label} finished in {dt:.2f}s", flush=True)
    return dt


def _select_step_ids(resume_from: int, only_step: int | None) -> list[int]:
    """Resolve ordered step IDs to execute from `--resume-from` and `--only-step`."""
    if only_step is not None:
        return [int(only_step)]
    return list(range(int(resume_from), len(STAGE4_STEPS) + 1))


def run_dry_plan(args: argparse.Namespace) -> None:
    """Print sequential execution plan without spawning step subprocesses."""
    work_dir = Path(args.work_dir).resolve()
    timing_path = Path(args.timing_json).resolve()
    selected = set(_select_step_ids(args.resume_from, args.only_step))
    print(
        f"[DRY-RUN] Stage 4 Sequential Orchestrator | work_dir={work_dir} | "
        f"vram_limit_mb={args.vram_limit_mb} | wait_vram_sec={args.wait_vram_sec} | "
        f"timing_json={timing_path}",
        flush=True,
    )
    for spec in STAGE4_STEPS:
        action = "RUN" if spec.step_id in selected else "SKIP"
        script_path = work_dir / spec.script_name
        cmd = _build_step_command(spec, work_dir=work_dir, port=args.port, timing_path=timing_path)
        guard_tag = f"VRAM<={args.vram_limit_mb}MiB" if spec.requires_vram_guard else "CPU-only"
        print(
            f"  [{action}] Step {spec.step_id}: {spec.script_name} "
            f"(exists={script_path.is_file()}, guard={guard_tag}) -> {' '.join(cmd)}",
            flush=True,
        )


def run_pipeline(args: argparse.Namespace) -> Path:
    """Execute selected Stage 4 steps sequentially with VRAM guards and timing persistence."""
    work_dir = Path(args.work_dir).resolve()
    timing_path = Path(args.timing_json).resolve()
    selected = _select_step_ids(args.resume_from, args.only_step)
    selected_set = set(selected)

    step_records = _load_existing_step_records(timing_path)
    for spec in STAGE4_STEPS:
        if spec.step_id not in selected_set and spec.step_id not in step_records:
            step_records[spec.step_id] = {
                "step": spec.step_id,
                "name": spec.script_name,
                "description": spec.description,
                "status": "skipped",
                "elapsed_s": 0.0,
            }

    spec_map = {s.step_id: s for s in STAGE4_STEPS}
    for step_id in selected:
        spec = spec_map[step_id]
        script_path = work_dir / spec.script_name
        if not script_path.is_file():
            raise FileNotFoundError(f"Missing Stage 4 module for Step {step_id}: {script_path}")

        vram_info: dict[str, Any] | None = None
        if spec.requires_vram_guard:
            vram_info = check_vram_idle(args.vram_limit_mb, args.wait_vram_sec)

        # Ensure timing JSON exists before Step 5 reads it for report generation
        if spec.step_id == 5:
            _write_timing_json(
                timing_path,
                step_records,
                vram_limit_mb=args.vram_limit_mb,
                wait_vram_sec=args.wait_vram_sec,
                overall_status="running_step_5",
            )

        cmd = _build_step_command(spec, work_dir=work_dir, port=args.port, timing_path=timing_path)
        t_step = time.perf_counter()
        try:
            elapsed_s = _run_subprocess_step(cmd, cwd=work_dir, label=spec.description)
        except Exception as exc:
            fail_dt = time.perf_counter() - t_step
            step_records[spec.step_id] = {
                "step": spec.step_id,
                "name": spec.script_name,
                "description": spec.description,
                "status": "failed",
                "elapsed_s": round(fail_dt, 3),
                "error": str(exc),
                **({"vram_before_mb": vram_info["used_mb"]} if vram_info else {}),
            }
            _write_timing_json(
                timing_path,
                step_records,
                vram_limit_mb=args.vram_limit_mb,
                wait_vram_sec=args.wait_vram_sec,
                overall_status="failed",
            )
            raise

        step_records[spec.step_id] = {
            "step": spec.step_id,
            "name": spec.script_name,
            "description": spec.description,
            "status": "completed",
            "elapsed_s": round(elapsed_s, 3),
            **({"vram_before_mb": vram_info["used_mb"]} if vram_info else {}),
        }
        _cleanup_between_steps()
        _write_timing_json(
            timing_path,
            step_records,
            vram_limit_mb=args.vram_limit_mb,
            wait_vram_sec=args.wait_vram_sec,
            overall_status="in_progress" if step_id != selected[-1] else "completed",
        )

        # Refresh STAGE4_3D_FIRST_REPORT.md after Step 5 finalizes its own timing entry
        if spec.step_id == 5:
            refresh_cmd = [*cmd, "--report-only"]
            _run_subprocess_step(refresh_cmd, cwd=work_dir, label="Step 5 Report Timing Refresh")

    return timing_path


def run_self_test() -> None:
    """CPU-only orchestrator self-test: syntax, CLI parsing, VRAM polling guard, and timing JSON."""
    t0 = time.perf_counter()
    this_file = Path(__file__).resolve()
    py_compile.compile(str(this_file), doraise=True)
    ast.parse(this_file.read_text(encoding="utf-8"))

    parser = build_arg_parser()
    parsed = parser.parse_args(["--resume-from", "2", "--vram-limit-mb", "1800", "--wait-vram-sec", "5", "--port", "8795"])
    assert parsed.resume_from == 2 and parsed.vram_limit_mb == 1800 and parsed.wait_vram_sec == 5.0 and parsed.port == 8795
    assert _select_step_ids(parsed.resume_from, parsed.only_step) == [2, 3, 4, 5]
    assert _select_step_ids(1, 4) == [4]

    # Verify VRAM polling logic with synthetic query function (busy -> idle, and timeout failure)
    calls = {"n": 0}

    def _mock_busy_then_idle() -> dict[str, Any]:
        calls["n"] += 1
        used = 2400.0 if calls["n"] == 1 else 650.0
        return {"gpu_name": "MockGPU", "used_mb": used, "total_mb": 6144.0, "util_pct": 5.0}

    info_ok = check_vram_idle(1800, 1.0, query_fn=_mock_busy_then_idle, poll_interval_sec=0.05)
    assert calls["n"] == 2 and info_ok["used_mb"] == 650.0

    failed_busy = False
    try:
        check_vram_idle(
            1800,
            0.0,
            query_fn=lambda: {"gpu_name": "MockGPU", "used_mb": 3100.0, "total_mb": 6144.0, "util_pct": 90.0},
        )
    except RuntimeError:
        failed_busy = True
    assert failed_busy, "check_vram_idle should raise RuntimeError when VRAM exceeds limit"

    # Optional live nvidia-smi check with safe high ceiling
    live_gpu: dict[str, Any] | str = "unavailable"
    try:
        live_gpu = check_vram_idle(65536, 0.0)
    except Exception as exc:
        live_gpu = f"skipped ({exc})"

    # Verify timing JSON persistence & resume merging
    with tempfile.TemporaryDirectory(prefix="s4_orch_selftest_") as tmp_str:
        timing_p = Path(tmp_str) / "stage4_pipeline_timing.json"
        recs = {
            1: {"step": 1, "name": STAGE4_STEPS[0].script_name, "status": "completed", "elapsed_s": 10.5},
            2: {"step": 2, "name": STAGE4_STEPS[1].script_name, "status": "completed", "elapsed_s": 20.25},
        }
        _write_timing_json(timing_p, recs, vram_limit_mb=1800, wait_vram_sec=0.0, overall_status="in_progress")
        loaded = _load_existing_step_records(timing_p)
        assert loaded[1]["elapsed_s"] == 10.5 and loaded[2]["elapsed_s"] == 20.25
        raw_j = json.loads(timing_p.read_text(encoding="utf-8"))
        assert raw_j["total_elapsed_s"] == 30.75 and len(raw_j["steps"]) == 5

    _cleanup_between_steps()
    print(
        json.dumps(
            {
                "status": "PASS",
                "steps_configured": len(STAGE4_STEPS),
                "live_gpu": live_gpu,
                "elapsed_s": round(time.perf_counter() - t0, 3),
            },
            indent=2,
            ensure_ascii=False,
        ),
        flush=True,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for the Stage 4 sequential pipeline orchestrator."""
    ap = argparse.ArgumentParser(
        description="Stage 4 Sequential Orchestrator: 3D-First Object Separation + Co-Mask"
    )
    ap.add_argument("--work-dir", type=Path, default=STAGE4_DIR, help="Stage 4 working directory")
    ap.add_argument(
        "--resume-from",
        type=int,
        choices=[1, 2, 3, 4, 5],
        default=1,
        help="Start running sequentially from step N (1..5)",
    )
    ap.add_argument(
        "--only-step",
        type=int,
        choices=[1, 2, 3, 4, 5],
        default=None,
        help="Run only a single step N (1..5)",
    )
    ap.add_argument(
        "--vram-limit-mb",
        type=int,
        default=1800,
        help="Maximum allowed existing GPU VRAM usage in MiB before GPU steps (default: 1800)",
    )
    ap.add_argument(
        "--wait-vram-sec",
        type=float,
        default=0.0,
        help="Seconds to poll nvidia-smi if VRAM exceeds limit before failing (default: 0)",
    )
    ap.add_argument("--port", type=int, default=8795, help="HTTP port for Step 5 Playwright QA (default: 8795)")
    ap.add_argument("--timing-json", type=Path, default=DEFAULT_TIMING_JSON, help="Output timing JSON path")
    ap.add_argument("--dry-run", action="store_true", help="Print planned sequential steps without executing")
    ap.add_argument("--self-test", action="store_true", help="Run CPU-only orchestrator self-test")
    return ap


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for Stage 4 sequential orchestrator."""
    args = build_arg_parser().parse_args(argv)
    if args.self_test:
        run_self_test()
        return 0
    if args.dry_run:
        run_dry_plan(args)
        return 0

    t_all = time.perf_counter()
    timing_path = run_pipeline(args)
    print(
        f"\n[STAGE 4 ORCHESTRATOR DONE] wall={time.perf_counter() - t_all:.2f}s | timing={timing_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
