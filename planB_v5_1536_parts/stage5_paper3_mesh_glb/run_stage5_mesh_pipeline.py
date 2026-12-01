#!/usr/bin/env python3
"""
Master Sequential Orchestrator: Stage 5 Paper 3 DCA Mesh & 4K .GLB Pipeline (Plan B).

Runs Stages M1 -> M2 -> M3 -> M4 -> M5 strictly sequentially on RTX 3050 6 GB / 16 GB RAM,
reclaiming Python & CUDA memory between stages to prevent WDDM paging.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import torch


CUR_DIR = Path(__file__).resolve().parent
if str(CUR_DIR) not in sys.path:
    sys.path.insert(0, str(CUR_DIR))

DEFAULT_OUT_DIR = CUR_DIR


def _clear_mem() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_dry_run_check(out_dir: Path) -> int:
    import mod_m01_dca_surfel_and_depth as m1
    import mod_m02_surface_extraction as m2
    import mod_m03_paper3_3d_mesh_dca as m3
    import mod_m04_xatlas_difftex_glb as m4
    import mod_m05_audit_and_mesh_viewer as m5

    required_files = [
        m1.PLANB_PLY,
        m1.PLANB_PARTS_NPZ,
        m1.SPARSE_TXT_DIR / "cameras.txt",
        m1.SPARSE_TXT_DIR / "images.txt",
        m2.COLMAP_EXE,
        m5.PLANB_MASTER_REPORT,
    ]
    missing = [str(p) for p in required_files if not Path(p).is_file()]
    img_cnt = len(list(m1.SCENE_IMG_DIR.glob("*.png"))) if m1.SCENE_IMG_DIR.is_dir() else 0
    if missing or img_cnt < 36:
        print(f"[DRY-RUN FAIL] missing={missing} img_cnt={img_cnt}", flush=True)
        return 1

    for mod, fn in ((m1, "run_stage_m1"), (m2, "run_stage_m2"), (m3, "run_stage_m3"), (m4, "run_stage_m4"), (m5, "run_stage_m5")):
        assert hasattr(mod, fn), f"Missing {fn} in {mod.__name__}"

    print(
        f"[DRY-RUN PASS] All 5 modules imported cleanly | 36 PNGs ready | CUDA={torch.cuda.is_available()} | out_dir={out_dir}",
        flush=True,
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Sequential Stage 5 Paper 3 Mesh & 4K .GLB Orchestrator")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--target-tris", type=int, default=200_000)
    parser.add_argument("--tex-size", type=int, default=4096)
    parser.add_argument("--diff-steps", type=int, default=140)
    parser.add_argument("--only-stage", type=int, choices=[1, 2, 3, 4, 5], default=None)
    parser.add_argument("--from-stage", type=int, choices=[1, 2, 3, 4, 5], default=1)
    parser.add_argument("--dry-run-check", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.dry_run_check:
        return run_dry_run_check(out_dir)

    import mod_m01_dca_surfel_and_depth as m1
    import mod_m02_surface_extraction as m2
    import mod_m03_paper3_3d_mesh_dca as m3
    import mod_m04_xatlas_difftex_glb as m4
    import mod_m05_audit_and_mesh_viewer as m5

    stages_to_run = [args.only_stage] if args.only_stage is not None else list(range(args.from_stage, 6))
    t_all0 = time.perf_counter()
    summaries: dict[str, dict] = {}

    if 1 in stages_to_run:
        summaries["m1"] = m1.run_stage_m1(out_dir=out_dir, device=args.device)
        _clear_mem()

    if 2 in stages_to_run:
        summaries["m2"] = m2.run_stage_m2(out_dir=out_dir, device=args.device, target_tris=int(args.target_tris))
        _clear_mem()

    if 3 in stages_to_run:
        summaries["m3"] = m3.run_stage_m3(out_dir=out_dir, device=args.device)
        _clear_mem()

    if 4 in stages_to_run:
        summaries["m4"] = m4.run_stage_m4(
            out_dir=out_dir,
            device=args.device,
            tex_size=int(args.tex_size),
            diff_opt_steps=int(args.diff_steps),
        )
        _clear_mem()

    if 5 in stages_to_run:
        summaries["m5"] = m5.run_stage_m5(out_dir=out_dir, device=args.device)
        _clear_mem()

    tot_s = round(time.perf_counter() - t_all0, 3)
    print("=" * 76, flush=True)
    print(f"[STAGE 5 MESH PIPELINE COMPLETE in {tot_s:.2f}s] stages={stages_to_run}", flush=True)
    if "m5" in summaries:
        m5r = summaries["m5"]
        print(
            f"  QA={m5r.get('qa_passed')} | Mesh PSNR={m5r.get('mesh_eval_1024', {}).get('all_views', {}).get('mean_psnr_db')} dB | "
            f"Overall Max VRAM={m5r.get('peak_vram_mb', {}).get('overall_max_mb')} MB",
            flush=True,
        )
    print("=" * 76, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
