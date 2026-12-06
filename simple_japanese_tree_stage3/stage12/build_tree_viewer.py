"""Minimal offline 3DGS viewer builder for Simple Japanese Tree Stage 1-2.

Wraps stage1_ryzen5_output/lego_3dgs_direct/build_3dgs_viewer.py:build_viewer
to export simple_japanese_tree_3dgs.html, simple_japanese_tree_3dgs.splat, and
viewer_summary.json in the target run directory.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from types import ModuleType


def _load_base_builder() -> ModuleType:
    base_script = (
        Path(__file__).resolve().parents[1]
        / "lego_3dgs_direct"
        / "build_3dgs_viewer.py"
    )
    if not base_script.is_file():
        raise FileNotFoundError(f"Base viewer builder not found: {base_script}")
    spec = importlib.util.spec_from_file_location("_lego_build_3dgs_viewer", base_script)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module spec from {base_script}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_tree_viewer(
    run_dir: Path,
    ply_path: Path,
    min_opacity: float = 0.015,
    apply_yup: bool = True,
    metrics_json: Path | None = None,
) -> dict:
    run_dir = run_dir.resolve()
    ply_path = ply_path.resolve()
    if not ply_path.is_file() or ply_path.stat().st_size == 0:
        raise FileNotFoundError(f"Valid trained 3DGS PLY is required: {ply_path}")

    scene_dir = run_dir / "clean_colmap_scene"
    sparse_dir = scene_dir / "sparse" / "0"
    img_dir = scene_dir / "images"

    out_html = run_dir / "simple_japanese_tree_3dgs.html"
    out_splat = run_dir / "simple_japanese_tree_3dgs.splat"
    summary_path = run_dir / "viewer_summary.json"

    base_mod = _load_base_builder()
    res = base_mod.build_viewer(
        ply_path=ply_path,
        sparse_dir=sparse_dir if sparse_dir.is_dir() else None,
        img_dir=img_dir if img_dir.is_dir() else None,
        eval_dir=None,
        metrics_json=metrics_json.resolve() if metrics_json and metrics_json.is_file() else None,
        out_splat=out_splat,
        out_html=out_html,
        min_opacity=min_opacity,
        apply_yup=apply_yup,
        verify_psnr=False,
    )

    html = out_html.read_text(encoding="utf-8")
    html = html.replace("LEGO Technic", "Simple Japanese Tree")
    html = html.replace(' (Eval)"', '"')
    html = html.replace("Original GT vs 3DGS Eval", "Captured input views")
    html = html.replace(
        '<div class="stat"><div class="k">Novel-View Quality</div><div class="v hi" id="statQuality">--</div></div>',
        "",
    )
    out_html.write_text(html, encoding="utf-8")

    summary = {
        **res,
        "html_bytes": out_html.stat().st_size,
        "scene_title": "Simple Japanese Tree",
        "run_dir": str(run_dir),
        "sparse_dir": str(sparse_dir) if sparse_dir.is_dir() else None,
        "images_dir": str(img_dir) if img_dir.is_dir() else None,
        "min_opacity": min_opacity,
        "apply_yup": apply_yup,
        "verify_psnr": False,
        "qa_hooks": {
            "canvas": "#glcanvas",
            "stats": ["#statSplats", "#statFps", "#statMode"],
            "orbit_presets": ["#btnReset", "#btnFront", "#btnSide", "#btnTop"],
            "captured_presets": "#colmapPresetRow button",
            "runtime_functions": ["setOrbitPreset(azim, elev, dist)", "snapToColmapPreset(p)"],
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build offline Simple Japanese Tree 3DGS HTML viewer, .splat, and viewer_summary.json"
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Run root containing clean_colmap_scene/sparse/0 and clean_colmap_scene/images",
    )
    parser.add_argument(
        "--ply",
        type=Path,
        required=True,
        help="Trained 3DGS .ply file",
    )
    parser.add_argument(
        "--min-opacity",
        type=float,
        default=0.015,
        help="Filter splats below sigmoid(opacity) (default: 0.015)",
    )
    parser.add_argument(
        "--no-yup",
        action="store_true",
        help="Disable Z-up -> Y-up coordinate rotation",
    )
    parser.add_argument(
        "--metrics-json",
        type=Path,
        default=None,
        help="Optional real metrics JSON (never fabricated)",
    )
    args = parser.parse_args()

    summary = build_tree_viewer(
        run_dir=args.run_dir,
        ply_path=args.ply,
        min_opacity=args.min_opacity,
        apply_yup=not args.no_yup,
        metrics_json=args.metrics_json,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
