"""Direct A/B Comparison between Stage 1 v1 (YOLOE-11s-PF) and v2 (FastSAM-s 6-Crop)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

_THIS_FILE = Path(__file__).resolve()
_PIPELINE_DIR = _THIS_FILE.parent.parent
_V1_DIR = _PIPELINE_DIR / "stage1_detect"
_V2_DIR = _THIS_FILE.parent


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    cands = (
        [r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\arialbd.ttf"]
        if bold
        else [r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf"]
    )
    for c in cands:
        if Path(c).is_file():
            try:
                return ImageFont.truetype(c, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _seam_discontinuity_score(prio: np.ndarray, fg_mask: np.ndarray) -> float:
    """Measure average vertical/horizontal straight-line value jumps across central FG bands."""
    ys = np.flatnonzero(np.any(fg_mask, axis=1))
    xs = np.flatnonzero(np.any(fg_mask, axis=0))
    if len(ys) < 16 or len(xs) < 16:
        return 0.0
    x1, x2 = int(xs[0]), int(xs[-1]) + 1
    y1, y2 = int(ys[0]), int(ys[-1]) + 1
    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2
    w_band = max(4, (x2 - x1) // 10)
    h_band = max(4, (y2 - y1) // 10)

    # Look for sharp full-height vertical edges (max gradient column persistence) near center
    crop_v = prio[y1:y2, max(0, cx - w_band) : min(prio.shape[1], cx + w_band)].astype(np.float32)
    dx = np.abs(np.diff(crop_v, axis=1)) > 20.0
    v_persist = float(np.max(np.mean(dx, axis=0))) if dx.size > 0 else 0.0

    crop_h = prio[max(0, cy - h_band) : min(prio.shape[0], cy + h_band), x1:x2].astype(np.float32)
    dy = np.abs(np.diff(crop_h, axis=0)) > 20.0
    h_persist = float(np.max(np.mean(dy, axis=1))) if dy.size > 0 else 0.0
    return round(100.0 * max(v_persist, h_persist), 2)


def _summarize_stage(stage_dir: Path) -> dict[str, Any]:
    det = json.loads((stage_dir / "detections_2d.json").read_text(encoding="utf-8"))
    summ = json.loads((stage_dir / "stage1_summary.json").read_text(encoding="utf-8"))
    views = det["views"]
    insts = [i for v in views for i in v["instances"]]
    blobs_gt45 = sum(1 for i in insts if float(i.get("area_frac", 0.0)) > 0.45)
    views_with_blob = sum(
        1 for v in views if any(float(i.get("area_frac", 0.0)) > 0.45 for i in v["instances"])
    )
    fg_covs = [float(v.get("fg_covered_by_instances_pct", 0.0)) for v in views]

    seam_scores: list[float] = []
    for v in views:
        p_path = stage_dir / v["priority_rel_path"]
        prio = cv2.imread(str(p_path), cv2.IMREAD_GRAYSCALE)
        if prio is not None:
            seam_scores.append(_seam_discontinuity_score(prio, prio > 0))

    return {
        "model": summ["model"],
        "class_agnostic": bool(summ.get("class_agnostic", False)),
        "runtime_sec": summ["runtime_sec"],
        "peak_vram_mb": summ["peak_vram_mb"],
        "total_fused_instances": summ["total_fused_instances"],
        "avg_instances_per_view": summ["avg_instances_per_view"],
        "total_tile_only": summ["total_tile_only"],
        "zoom_tile_gain_pct": summ["zoom_tile_gain_pct"],
        "small_total": summ["small_total"],
        "small_tile_only": summ["small_tile_only"],
        "small_zoom_tile_gain_pct": summ["small_zoom_tile_gain_pct"],
        "whole_scene_blobs_gt45_count": int(blobs_gt45),
        "views_with_blob_gt45": int(views_with_blob),
        "avg_fg_coverage_pct": round(float(np.mean(fg_covs)), 2),
        "mean_center_seam_edge_pct": round(float(np.mean(seam_scores)) if seam_scores else 0.0, 2),
        "max_center_seam_edge_pct": round(float(np.max(seam_scores)) if seam_scores else 0.0, 2),
    }


def _load_tile_rgb(path: Path, size: int = 380) -> Image.Image:
    bgr = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE if path.suffix.lower() == ".png" else cv2.IMREAD_COLOR)
    if bgr is None:
        return Image.new("RGB", (size, size), (25, 25, 25))
    if bgr.ndim == 2:
        # Colorize priority map cleanly: 0=dark, 100=slate, 160=amber, 255=bright white/cyan
        rgb = np.zeros((bgr.shape[0], bgr.shape[1], 3), dtype=np.uint8)
        rgb[bgr == 0] = (14, 17, 23)
        rgb[bgr == 100] = (72, 85, 106)
        rgb[bgr == 160] = (235, 175, 52)
        rgb[bgr == 255] = (242, 250, 255)
    else:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(rgb)
    return img.resize((size, size), Image.Resampling.BILINEAR if bgr.ndim == 3 else Image.Resampling.NEAREST)


def main() -> int:
    v1_m = _summarize_stage(_V1_DIR)
    v2_m = _summarize_stage(_V2_DIR)
    comp = {
        "v1_yoloe_pf": v1_m,
        "v2_fastsam_6crop": v2_m,
        "deltas": {
            "total_instances_ratio": round(v2_m["total_fused_instances"] / max(1, v1_m["total_fused_instances"]), 2),
            "small_instances_ratio": round(v2_m["small_total"] / max(1, v1_m["small_total"]), 2),
            "whole_scene_blobs_removed": int(v1_m["whole_scene_blobs_gt45_count"] - v2_m["whole_scene_blobs_gt45_count"]),
            "seam_edge_reduction_pct": round(v1_m["mean_center_seam_edge_pct"] - v2_m["mean_center_seam_edge_pct"], 2),
        },
    }
    (_V2_DIR / "v1_vs_v2_metrics.json").write_text(json.dumps(comp, indent=2), encoding="utf-8")

    # Build 4x4 comparison poster
    target_views = [0, 43, 52, 55]
    cell = 370
    gap = 10
    left_label_w = 115
    top_h = 118
    col_hdr_h = 34
    cols = 4
    rows = len(target_views)

    W = left_label_w + cols * cell + (cols + 1) * gap
    H = top_h + col_hdr_h + rows * cell + (rows + 1) * gap + 12

    poster = Image.new("RGB", (W, H), (13, 17, 23))
    draw = ImageDraw.Draw(poster)
    f_title = _load_font(22, bold=True)
    f_sub = _load_font(14, bold=False)
    f_hdr = _load_font(14, bold=True)
    f_row = _load_font(15, bold=True)

    draw.text(
        (20, 14),
        "Stage 1 Geometry Upgrade: v1 (YOLOE-11s-PF 5-Crop) vs v2 (FastSAM-s 6-Crop + Anti-Seam)",
        fill=(240, 246, 252),
        font=f_title,
    )
    draw.text(
        (20, 48),
        f"v1: {v1_m['total_fused_instances']} inst ({v1_m['small_total']} small) | {v1_m['views_with_blob_gt45']}/56 giant blobs (>45%) | {v1_m['runtime_sec']:.1f}s | seam={v1_m['mean_center_seam_edge_pct']:.1f}%",
        fill=(255, 180, 120),
        font=f_sub,
    )
    draw.text(
        (20, 72),
        f"v2: {v2_m['total_fused_instances']} inst ({v2_m['small_total']} small, {comp['deltas']['small_instances_ratio']:.2f}x) | {v2_m['views_with_blob_gt45']}/56 giant blobs (>45%) | {v2_m['runtime_sec']:.1f}s | seam={v2_m['mean_center_seam_edge_pct']:.1f}% | Priority: White=Small, Amber=Med, Slate=FG",
        fill=(110, 235, 255),
        font=f_sub,
    )

    headers = [
        "v1 Overlay (YOLOE-11s-PF)",
        "v2 Overlay (FastSAM-s 6-Crop)",
        "v1 Priority Map",
        "v2 Priority Map (Anti-Seam)",
    ]
    for c_idx, htxt in enumerate(headers):
        x = left_label_w + gap + c_idx * (cell + gap)
        draw.rectangle((x, top_h, x + cell, top_h + col_hdr_h - 4), fill=(24, 32, 44))
        col_fill = (110, 235, 255) if c_idx in (1, 3) else (225, 232, 240)
        draw.text((x + 10, top_h + 6), htxt, fill=col_fill, font=f_hdr)

    v1_det = {v["view_index"]: v for v in json.loads((_V1_DIR / "detections_2d.json").read_text(encoding="utf-8"))["views"]}
    v2_det = {v["view_index"]: v for v in json.loads((_V2_DIR / "detections_2d.json").read_text(encoding="utf-8"))["views"]}

    for r_idx, vidx in enumerate(target_views):
        y = top_h + col_hdr_h + gap + r_idx * (cell + gap)
        draw.rectangle((10, y, left_label_w - 4, y + cell), fill=(20, 26, 36))
        v1v = v1_det[vidx]
        v2v = v2_det[vidx]
        draw.text((18, y + 18), f"View #{vidx:03d}", fill=(240, 246, 252), font=f_row)
        draw.text((18, y + 44), f"{'Full' if v2v['is_full_view'] else 'Close-up'}", fill=(155, 175, 200), font=f_sub)
        draw.text((18, y + 84), f"v1: {v1v['num_fused']}", fill=(255, 180, 120), font=f_sub)
        draw.text((18, y + 104), f"  small={v1v['num_small']}", fill=(255, 180, 120), font=f_sub)
        draw.text((18, y + 140), f"v2: {v2v['num_fused']}", fill=(110, 235, 255), font=f_sub)
        draw.text((18, y + 160), f"  small={v2v['num_small']}", fill=(110, 235, 255), font=f_sub)

        paths = [
            _V1_DIR / f"overlays/view_{vidx:03d}.jpg",
            _V2_DIR / f"overlays/view_{vidx:03d}.jpg",
            _V1_DIR / f"priority_maps/view_{vidx:03d}.png",
            _V2_DIR / f"priority_maps/view_{vidx:03d}.png",
        ]
        for c_idx, p in enumerate(paths):
            x = left_label_w + gap + c_idx * (cell + gap)
            tile_img = _load_tile_rgb(p, size=cell)
            poster.paste(tile_img, (x, y))

    out_poster = _V2_DIR / "stage1_v1_vs_v2_compare_poster.png"
    poster.save(out_poster, dpi=(180, 180))
    print(f"[OK] Saved metrics: {_V2_DIR / 'v1_vs_v2_metrics.json'}")
    print(f"[OK] Saved poster:  {out_poster}")
    print(json.dumps(comp, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
