#!/usr/bin/env python3
"""
Master Sequential Orchestrator for Eastern Swordsman Plan B:
  Stage 1 : Verify & load multiscale36 Stage 1 COLMAP scene (`mod_b01`)
  Stage 2a: Fast 1536px Brush warm-start + ghost pruning (`mod_b01`)
  Stage 2b: V5 + ABPG-g + Bregman-KL native 1536px GPU-QP2 refinement (`mod_b02`)
  Stage 3 : 3D-First micro-splat parts via FastSAM-S + YOLO11n-seg (`mod_b03`)
  Stage 4 : Unclipped SH2 WebGL 2.0 offline viewers + Playwright QA (`mod_b04`)
  Stage 5 : Close-up sharpness poster, 3D parts + convergence poster, master JSON (`mod_b05`)
"""

from __future__ import annotations

import argparse
import gc
import importlib
import inspect
import json
import sys
import time
from pathlib import Path
from typing import Any


WORK_DIR = Path(r"c:\doan\colmap_sift\stage1_ryzen5_output\eastern_swordsman_planB_v5_1536_parts")
V3_DIR = Path(r"c:\doan\colmap_sift\stage1_ryzen5_output\stage2_v3_bregman_abpg_v5")

OLD36_PLY = Path(
    r"c:\doan\colmap_sift\stage1_ryzen5_output\stage1_colmap_speedup_bench\stage1b_dca_and_stage2_s3\gs_out\s3_dca_splats_4400.ply"
)
V3_HYBRID_PLY = Path(
    r"c:\doan\colmap_sift\stage1_ryzen5_output\stage2_v3_bregman_abpg_v5\out_v3_hybrid\eastern_v3_hybrid.ply"
)
PURE_DCA_REPORT = Path(
    r"c:\doan\colmap_sift\stage1_ryzen5_output\eastern_swordsman_yolo_dca_3dgs\stage4_dca_phase2\outputs\yolo11n_seg_phase2\stage4_phase2_report.json"
)
V3_SUMMARY_JSON = Path(
    r"c:\doan\colmap_sift\stage1_ryzen5_output\stage2_v3_bregman_abpg_v5\ab_v3_comparison_summary.json"
)
STAGE1_CLEAN_SCENE = Path(
    r"c:\doan\colmap_sift\stage1_ryzen5_output\stage1_colmap_speedup_bench\stage1b_dca_and_stage2_s3\clean_colmap_scene"
)
STAGE1_SPARSE_TXT = Path(
    r"c:\doan\colmap_sift\stage1_ryzen5_output\stage1_colmap_speedup_bench\stage1b_dca_and_stage2_s3\sparse_txt\0"
)

if str(WORK_DIR) not in sys.path:
    sys.path.insert(0, str(WORK_DIR))


REQUIRED_CONTRACT: dict[str, dict[str, tuple[str, ...]]] = {
    "mod_b01_scene_and_fast_densify": {
        "verify_and_load_stage1_scene": ("dataset",),
        "run_stage2a_fast_1536_densify": ("scene", "out_dir", "force_rebuild"),
    },
    "mod_b02_v5_qp2_1536_solver": {
        "load_ply_to_norm_tensors": ("ply_path", "scene", "device"),
        "run_stage2b_v5_1536_refinement": ("scene", "seed_ply_path", "out_dir"),
    },
    "mod_b03_microsplat_3dfirst_parts": {
        "run_stage3_microsplat_3dfirst": ("scene", "ply_path", "state_npz_path", "out_dir"),
    },
    "mod_b04_unclipped_webgl2_viewers": {
        "run_stage4_viewers_and_playwright_qa": (
            "scene",
            "planB_ply",
            "parts_npz_path",
            "old36_ply",
            "v3_hybrid_ply",
            "stage2b_report",
            "stage3_report",
            "out_dir",
            "total_core_s",
        ),
    },
    "mod_b05_posters_and_benchmark": {
        "render_planB_closeup_sharpness_poster": (
            "scene",
            "old36_ply",
            "v3_hybrid_ply",
            "stage2a_ply",
            "planB_ply",
            "eval_dicts",
            "out_png",
        ),
        "render_planB_parts_and_convergence_poster": (
            "scene",
            "parts_npz_path",
            "stage2b_report",
            "stage3_report",
            "master_timing",
            "out_png",
        ),
        "compile_master_report": (
            "stage1_meta",
            "stage2a_rep",
            "stage2b_rep",
            "stage3_rep",
            "stage4_rep",
            "stage5_rep",
            "subagent_authoring_s",
            "out_json",
        ),
    },
}


def _clear_gpu_cache(tag: str = "") -> None:
    """Force garbage collection and empty PyTorch CUDA cache between heavy stages."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
    except Exception:
        pass
    if tag:
        print(f"[Memory] Released GPU/CPU cache after {tag}.", flush=True)


def _read_json(path: Path) -> dict[str, Any]:
    """Read a JSON dict from disk, returning `{}` if missing."""
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def _find_cached_json(folder: Path, preferred_names: tuple[str, ...]) -> dict[str, Any]:
    """Load the first matching cached report JSON inside `folder`."""
    for nm in preferred_names:
        cand = folder / nm
        if cand.is_file():
            return _read_json(cand)
    if folder.is_dir():
        for cand in sorted(folder.glob("*.json")):
            data = _read_json(cand)
            if data:
                return data
    return {}


def _pick_float(d: dict[str, Any] | None, keys: tuple[str, ...], default: float = 0.0) -> float:
    if not isinstance(d, dict):
        return default
    for k in keys:
        v = d.get(k)
        if v is not None and not isinstance(v, bool):
            try:
                return float(v)
            except (TypeError, ValueError):
                continue
    return default


def run_dry_run_check() -> int:
    """Import all 5 modules, verify frozen API signatures, and check read-only input paths."""
    readonly_paths = [
        ("OLD36_PLY", OLD36_PLY),
        ("V3_HYBRID_PLY", V3_HYBRID_PLY),
        ("PURE_DCA_REPORT", PURE_DCA_REPORT),
        ("V3_SUMMARY_JSON", V3_SUMMARY_JSON),
        ("V3_MOD_01", V3_DIR / "mod_01_scene_loader_v3.py"),
        ("V3_MOD_02", V3_DIR / "mod_02_nvrtc_bregman_sh2_engine.py"),
        ("V3_KERNELS_CU", V3_DIR / "gpu_qp2_v3_kernels.cu"),
        ("STAGE1_CLEAN_SCENE", STAGE1_CLEAN_SCENE),
        ("STAGE1_SPARSE_TXT", STAGE1_SPARSE_TXT),
    ]
    missing_paths = [f"{lbl}: {p}" for lbl, p in readonly_paths if not p.exists()]
    if missing_paths:
        print("DRY-RUN CHECK FAILED — missing read-only paths:", flush=True)
        for item in missing_paths:
            print(f"  - {item}", flush=True)
        return 1

    verified: dict[str, list[str]] = {}
    errors: list[str] = []

    for mod_name, fn_specs in REQUIRED_CONTRACT.items():
        try:
            mod = importlib.import_module(mod_name)
        except Exception as exc:
            errors.append(f"Import failed for {mod_name}: {exc}")
            continue

        verified[mod_name] = []
        for fn_name, req_params in fn_specs.items():
            fn = getattr(mod, fn_name, None)
            if fn is None or not callable(fn):
                errors.append(f"Missing callable {mod_name}.{fn_name}")
                continue
            sig = inspect.signature(fn)
            has_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
            missing_args = [rp for rp in req_params if rp not in sig.parameters]
            if missing_args and not has_kwargs:
                errors.append(f"Signature mismatch {mod_name}.{fn_name}{sig}: missing {missing_args}")
                continue
            verified[mod_name].append(f"{fn_name}{sig}")

    if errors:
        print("DRY-RUN CHECK FAILED:", flush=True)
        for err in errors:
            print(f"  - {err}", flush=True)
        return 1

    print(
        json.dumps(
            {
                "readonly_paths_checked": len(readonly_paths),
                "verified_signatures": verified,
            },
            indent=2,
        ),
        flush=True,
    )
    print("ALL 5 MODULES PASS", flush=True)
    return 0


def _load_cached_stage2a(out_dir: Path) -> dict[str, Any]:
    rep = _find_cached_json(out_dir, ("stage2a_report.json", "stage2a_brush_1536_report.json", "report.json"))
    if rep and rep.get("pruned_ply_path") and Path(rep["pruned_ply_path"]).is_file():
        return rep
    ply_cands = sorted(out_dir.glob("*pruned*.ply")) or sorted(out_dir.glob("*.ply"))
    if not ply_cands:
        raise FileNotFoundError(f"--skip-stage2a requested but no cached PLY found in {out_dir}")
    rep.setdefault("pruned_ply_path", str(ply_cands[0]))
    rep.setdefault("raw_ply_path", str(ply_cands[0]))
    rep.setdefault("stage2a_brush_s", 0.0)
    rep.setdefault("stage2a_prune_s", 0.0)
    rep.setdefault("stage2a_total_s", 0.0)
    return rep


def _load_cached_stage2b(out_dir: Path) -> dict[str, Any]:
    rep = _find_cached_json(out_dir, ("stage2b_report.json", "stage2b_v5_1536_report.json", "report.json"))
    if rep and rep.get("ply_path") and Path(rep["ply_path"]).is_file():
        return rep
    ply_cands = sorted(out_dir.glob("*.ply"))
    npz_cands = sorted(out_dir.glob("*.npz"))
    if not ply_cands or not npz_cands:
        raise FileNotFoundError(f"--skip-stage2b requested but missing cached PLY/NPZ in {out_dir}")
    rep.setdefault("ply_path", str(ply_cands[0]))
    rep.setdefault("state_npz_path", str(npz_cands[0]))
    rep.setdefault("vram_pack_s", 0.0)
    rep.setdefault("stage2b_qp_s", 0.0)
    return rep


def _load_cached_stage3(out_dir: Path) -> dict[str, Any]:
    rep = _find_cached_json(out_dir, ("stage3_parts_report.json", "report.json"))
    outs = rep.get("outputs") if isinstance(rep.get("outputs"), dict) else {}
    npz_path = Path(rep.get("parts_npz_path") or outs.get("parts_npz") or (out_dir / "planB_v5_1536_parts.npz"))
    if not npz_path.is_file():
        raise FileNotFoundError(f"--skip-stage3 requested but missing {npz_path}")
    rep.setdefault("parts_npz_path", str(npz_path))
    timings = rep.get("timings") if isinstance(rep.get("timings"), dict) else {}
    rep.setdefault("stage3_parts_s", _pick_float(rep, ("stage3_parts_s", "elapsed_s", "total_s"), _pick_float(timings, ("total_s",), 0.0)))
    return rep


def _load_cached_stage4(out_dir: Path) -> dict[str, Any]:
    rep = _find_cached_json(
        out_dir,
        ("planB_stage4_qa_report.json", "stage4_qa_report.json", "stage4_viewers_report.json", "qa_report.json"),
    )
    if rep:
        return rep
    return {"skipped": True, "stage4_viewers_qa_s": 0.0, "qa_passed": False}


def run_full_pipeline(args: argparse.Namespace) -> int:
    """Execute Plan B stages sequentially with strict CUDA cleanup between stages."""
    t_pipe0 = time.perf_counter()

    mod_b01 = importlib.import_module("mod_b01_scene_and_fast_densify")
    mod_b02 = importlib.import_module("mod_b02_v5_qp2_1536_solver")
    mod_b03 = importlib.import_module("mod_b03_microsplat_3dfirst_parts")
    mod_b04 = importlib.import_module("mod_b04_unclipped_webgl2_viewers")
    mod_b05 = importlib.import_module("mod_b05_posters_and_benchmark")

    print("[Stage 1] Verifying & loading multiscale36 COLMAP scene...", flush=True)
    scene, stage1_meta = mod_b01.verify_and_load_stage1_scene(dataset="multiscale36")
    s1_s = _pick_float(stage1_meta, ("stage1_verify_s", "verify_s", "elapsed_s"), _pick_float(scene, ("elapsed_s",), 0.0))

    s2a_dir = WORK_DIR / "stage2a_brush_1536"
    if args.skip_stage2a:
        print(f"[Stage 2a] Skipping execution; loading cached output from {s2a_dir}...", flush=True)
        stage2a_rep = _load_cached_stage2a(s2a_dir)
    else:
        print("[Stage 2a] Running fast 1536px Brush warm-start + ghost pruning...", flush=True)
        stage2a_rep = mod_b01.run_stage2a_fast_1536_densify(
            scene,
            out_dir=s2a_dir,
            force_rebuild=bool(args.force_rebuild_2a),
        )
        _clear_gpu_cache("Stage 2a")

    stage2a_ply = Path(stage2a_rep["pruned_ply_path"])
    s2a_brush_s = _pick_float(stage2a_rep, ("stage2a_brush_s",), 0.0)
    s2a_prune_s = _pick_float(stage2a_rep, ("stage2a_prune_s",), 0.0)
    s2a_total_s = _pick_float(stage2a_rep, ("stage2a_total_s",), s2a_brush_s + s2a_prune_s)

    s2b_dir = WORK_DIR / "stage2b_v5_1536"
    if args.skip_stage2b:
        print(f"[Stage 2b] Skipping execution; loading cached output from {s2b_dir}...", flush=True)
        stage2b_rep = _load_cached_stage2b(s2b_dir)
    else:
        print("[Stage 2b] Running Paper-V5 + ABPG-g + Bregman-KL 1536px GPU-QP2 solver...", flush=True)
        stage2b_rep = mod_b02.run_stage2b_v5_1536_refinement(
            scene,
            seed_ply_path=stage2a_ply,
            out_dir=s2b_dir,
        )
        _clear_gpu_cache("Stage 2b")

    planB_ply = Path(stage2b_rep["ply_path"])
    state_npz_path = Path(stage2b_rep["state_npz_path"])
    s2b_pack_s = _pick_float(stage2b_rep, ("vram_pack_s", "stage2b_vram_pack_s"), 0.0)
    s2b_qp_s = _pick_float(stage2b_rep, ("stage2b_qp_s",), 0.0)

    s3_dir = WORK_DIR / "stage3_parts"
    if args.skip_stage3:
        print(f"[Stage 3] Skipping execution; loading cached output from {s3_dir}...", flush=True)
        stage3_rep = _load_cached_stage3(s3_dir)
    else:
        print("[Stage 3] Running 3D-First micro-splat part decomposition (FastSAM-S + YOLO11n-seg)...", flush=True)
        stage3_rep = mod_b03.run_stage3_microsplat_3dfirst(
            scene,
            ply_path=planB_ply,
            state_npz_path=state_npz_path,
            out_dir=s3_dir,
        )
        _clear_gpu_cache("Stage 3")

    s3_outs = stage3_rep.get("outputs") if isinstance(stage3_rep.get("outputs"), dict) else {}
    parts_npz_path = Path(
        stage3_rep.get("parts_npz_path")
        or s3_outs.get("parts_npz")
        or (s3_dir / "planB_v5_1536_parts.npz")
    )
    s3_timings = stage3_rep.get("timings") if isinstance(stage3_rep.get("timings"), dict) else {}
    s3_s = _pick_float(
        stage3_rep,
        ("stage3_parts_s", "elapsed_s", "total_s"),
        _pick_float(s3_timings, ("total_s", "elapsed_s"), 0.0),
    )

    core_compute_s = round(s1_s + s2a_brush_s + s2a_prune_s + s2b_pack_s + s2b_qp_s, 3)

    s4_dir = WORK_DIR / "stage4_viewers"
    if args.skip_stage4:
        print(f"[Stage 4] Skipping execution; loading cached QA from {s4_dir}...", flush=True)
        stage4_rep = _load_cached_stage4(s4_dir)
    else:
        print("[Stage 4] Building unclipped SH2 WebGL 2.0 viewers & running Playwright QA...", flush=True)
        stage4_rep = mod_b04.run_stage4_viewers_and_playwright_qa(
            scene,
            planB_ply,
            parts_npz_path,
            OLD36_PLY,
            V3_HYBRID_PLY,
            stage2b_rep,
            stage3_rep,
            out_dir=s4_dir,
            total_core_s=core_compute_s,
        )
        _clear_gpu_cache("Stage 4")

    closeup_png = WORK_DIR / "planB_closeup_sharpness_poster.png"
    parts_png = WORK_DIR / "planB_3d_parts_and_convergence_poster.png"
    master_json = WORK_DIR / "planB_master_report.json"

    t_s5 = time.perf_counter()
    if args.skip_posters:
        print("[Stage 5] Skipping poster rendering (--skip-posters).", flush=True)
        closeup_info: dict[str, Any] = {"skipped": True}
        parts_info: dict[str, Any] = {"skipped": True}
    else:
        v3_sum = _read_json(V3_SUMMARY_JSON)
        old_wall = _pick_float((v3_sum.get("references") or {}).get("old_hardcoded_36"), ("wall_seconds",), 503.74)
        v3_hyb = v3_sum.get("v3_hybrid") or {}
        v3_wall = _pick_float(v3_hyb, ("wall_seconds",), 318.248)

        eval_dicts = {
            "old36": {"time_s": old_wall},
            "v3_hybrid": {"time_s": v3_wall, **(v3_hyb.get("eval_1024") or {})},
            "stage2a": {"time_s": s2a_total_s, **(stage2b_rep.get("seed_eval_1024") or {})},
            "planB": {"time_s": core_compute_s, **(stage2b_rep.get("final_eval_1024") or {})},
        }
        master_timing = {
            "stage1_verify_s": s1_s,
            "stage2a_brush_s": s2a_brush_s,
            "stage2a_prune_s": s2a_prune_s,
            "stage2b_vram_pack_s": s2b_pack_s,
            "stage2b_qp_s": s2b_qp_s,
            "core_compute_s": core_compute_s,
            "stage3_parts_s": s3_s,
            "core_plus_parts_s": round(core_compute_s + s3_s, 3),
        }

        print(f"[Stage 5a] Rendering close-up sharpness poster -> {closeup_png.name}...", flush=True)
        closeup_info = mod_b05.render_planB_closeup_sharpness_poster(
            scene,
            OLD36_PLY,
            V3_HYBRID_PLY,
            stage2a_ply,
            planB_ply,
            eval_dicts,
            closeup_png,
        )
        _clear_gpu_cache("Stage 5a Closeup Poster")

        print(f"[Stage 5b] Rendering 3D parts & convergence poster -> {parts_png.name}...", flush=True)
        parts_info = mod_b05.render_planB_parts_and_convergence_poster(
            scene,
            parts_npz_path,
            stage2b_rep,
            stage3_rep,
            master_timing,
            parts_png,
        )
        _clear_gpu_cache("Stage 5b Parts Poster")

    stage5_rep = {
        "stage5_posters_s": round(time.perf_counter() - t_s5, 3),
        "closeup_poster_png": str(closeup_png),
        "parts_poster_png": str(parts_png),
        "closeup_poster": closeup_info,
        "parts_poster": parts_info,
    }

    print(f"[Stage 5c] Compiling master benchmark report -> {master_json.name}...", flush=True)
    master = mod_b05.compile_master_report(
        stage1_meta=stage1_meta,
        stage2a_rep=stage2a_rep,
        stage2b_rep=stage2b_rep,
        stage3_rep=stage3_rep,
        stage4_rep=stage4_rep,
        stage5_rep=stage5_rep,
        subagent_authoring_s=float(args.subagent_authoring_s),
        out_json=master_json,
    )

    wall_total = round(time.perf_counter() - t_pipe0, 3)
    tb = master["timing_breakdown_s"]
    fe = master["planB_eval"]["final_eval_1024"]
    print(
        f"\n[PLAN B COMPLETE] wall={wall_total:.2f}s | core={tb['core_compute_s']:.2f}s | "
        f"PSNR@1024={fe.get('mean_psnr_db')} dB | Ten={round(_pick_float(fe, ('tenengrad_ratio_vs_gt',)) * 100.0, 2)}% | "
        f"QA_PASS={master['qa_passed']} | report={master_json}",
        flush=True,
    )
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Eastern Swordsman Plan B Full Sequential Pipeline Runner.")
    parser.add_argument(
        "--dry-run-check",
        action="store_true",
        help="Import all 5 modules, verify frozen API signatures, and verify read-only paths.",
    )
    parser.add_argument("--skip-stage2a", action="store_true", help="Reuse cached Stage 2a pruned PLY/report.")
    parser.add_argument("--skip-stage2b", action="store_true", help="Reuse cached Stage 2b PLY/state NPZ/report.")
    parser.add_argument("--skip-stage3", action="store_true", help="Reuse cached Stage 3 parts NPZ/report.")
    parser.add_argument("--skip-stage4", action="store_true", help="Skip WebGL 2.0 viewer build & Playwright QA.")
    parser.add_argument("--skip-posters", action="store_true", help="Skip Stage 5 GPU poster renders.")
    parser.add_argument("--force-rebuild-2a", action="store_true", help="Force Stage 2a Brush rebuild.")
    parser.add_argument(
        "--subagent-authoring-s",
        type=float,
        default=0.0,
        help="Recorded subagent authoring wall time (seconds) included in master timing breakdown.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.dry_run_check:
        return run_dry_run_check()
    return run_full_pipeline(args)


if __name__ == "__main__":
    raise SystemExit(main())
