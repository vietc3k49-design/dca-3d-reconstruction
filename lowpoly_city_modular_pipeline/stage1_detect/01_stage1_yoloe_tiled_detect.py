"""Stage 1 General-Purpose Multi-Scale Tiled YOLOE-26-Seg Detection.

Runs sequential per-view Prompt-Free (or optional text-prompted) YOLOE instance
segmentation across full-view + foreground-guided zoom tiles, fuses multi-scale
detections, and exports 2D mask NPZs, generic priority maps, inspection
overlays, per-view JSON metadata, and summary statistics.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import cv2
import numpy as np

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from mod_s1_01_tiling_fusion import (
    build_generic_priority_map,
    composite_for_inference,
    compute_fg_bbox_and_mask,
    fuse_multiscale_detections,
    generate_multiscale_tiles,
    save_view_masks_npz,
)


DEFAULT_META_JSON = (
    r"c:\doan\colmap_sift\stage1_ryzen5_output\lowpoly_city_modular_pipeline"
    r"\capture_1536\cameras_meta.json"
)
DEFAULT_OUT_DIR = (
    r"c:\doan\colmap_sift\stage1_ryzen5_output\lowpoly_city_modular_pipeline"
    r"\stage1_detect"
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Stage 1 Multi-Scale Tiled YOLOE Instance Segmentation (General-Purpose)"
    )
    parser.add_argument(
        "--meta-json",
        type=str,
        default=DEFAULT_META_JSON,
        help="Path to cameras_meta.json from capture stage.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=DEFAULT_OUT_DIR,
        help="Output directory for stage1_detect artifacts.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yoloe-11s-seg-pf.pt",
        help="Primary YOLOE model weight name or path.",
    )
    parser.add_argument(
        "--fallback-model",
        type=str,
        default="yoloe-11m-seg-pf.pt",
        help="Fallback YOLOE model weight name or path.",
    )
    parser.add_argument(
        "--prompts",
        type=str,
        default=None,
        help="Optional comma-separated class prompts. Default None uses Prompt-Free mode.",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size.")
    parser.add_argument("--conf", type=float, default=0.15, help="Confidence threshold.")
    parser.add_argument("--iou", type=float, default=0.55, help="NMS IoU threshold.")
    parser.add_argument("--tile-grid", type=int, default=2, help="Zoom tile grid size N (NxN).")
    parser.add_argument(
        "--tile-overlap", type=float, default=0.20, help="Fractional overlap between zoom tiles."
    )
    parser.add_argument(
        "--bg-rgb",
        type=str,
        default="232,236,240",
        help="Background RGB triplet for alpha compositing (comma-separated).",
    )
    parser.add_argument("--max-det", type=int, default=200, help="Max detections per crop.")
    parser.add_argument("--device", type=str, default="0", help="CUDA device id or 'cpu'.")
    parser.add_argument(
        "--auto-fallback",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Automatically retry with --fallback-model if load fails or avg dets/view < 5.0.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify paths, frame metadata, and tile geometry on frame 0 without loading GPU/model weights.",
    )
    return parser.parse_args(argv)


def parse_bg_rgb(bg_rgb_str: str) -> tuple[int, int, int]:
    """Parse 'R,G,B' string into a validated 3-tuple of ints in [0, 255]."""
    parts = [p.strip() for p in bg_rgb_str.split(",") if p.strip()]
    if len(parts) != 3:
        raise ValueError(f"--bg-rgb must have 3 comma-separated ints, got: {bg_rgb_str!r}")
    vals = tuple(int(p) for p in parts)
    for v in vals:
        if not (0 <= v <= 255):
            raise ValueError(f"--bg-rgb channel out of range [0, 255]: {vals}")
    return vals  # type: ignore[return-value]


def parse_prompts(prompts_str: str | None) -> list[str] | None:
    """Parse optional comma-separated prompts into a list of non-empty strings."""
    if prompts_str is None:
        return None
    items = [p.strip() for p in prompts_str.split(",") if p.strip()]
    return items if items else None


def resolve_model_spec(model_spec: str, prompt_free: bool) -> str:
    """Adjust model suffix if prompts are supplied against a prompt-free weight name."""
    if not prompt_free and model_spec.endswith("-seg-pf.pt"):
        return model_spec[: -len("-seg-pf.pt")] + "-seg.pt"
    return model_spec


def resolve_frame_image_path(frame: dict[str, Any], capture_dir: Path) -> Path:
    """Resolve the image path on disk for a frame entry in cameras_meta.json."""
    rel = frame.get("file_path") or ""
    if rel:
        cand = capture_dir / rel
        if cand.is_file():
            return cand
    fname = frame.get("file") or ""
    if fname:
        cand2 = capture_dir / "images" / fname
        if cand2.is_file():
            return cand2
        cand3 = capture_dir / fname
        if cand3.is_file():
            return cand3
    return capture_dir / (rel if rel else f"images/{fname}")


def ensure_weights_in_dir(model_spec: str, weights_dir: Path) -> str:
    """Ensure model weights are stored inside <out_dir>/weights/ and return local path."""
    weights_dir.mkdir(parents=True, exist_ok=True)
    spec_path = Path(model_spec)
    target_path = weights_dir / spec_path.name

    if target_path.is_file():
        return str(target_path)

    if spec_path.is_file():
        shutil.copy2(spec_path, target_path)
        return str(target_path)

    try:
        from ultralytics.utils import SETTINGS
        from ultralytics.utils.downloads import attempt_download_asset

        settings_candidate = Path(SETTINGS["weights_dir"]) / spec_path.name
        if settings_candidate.is_file():
            shutil.copy2(settings_candidate, target_path)
            return str(target_path)

        downloaded = Path(attempt_download_asset(str(target_path)))
        if target_path.is_file():
            return str(target_path)
        if downloaded.is_file():
            shutil.copy2(downloaded, target_path)
            return str(target_path)
    except Exception as exc:
        print(f"[weights] Warning: attempt_download_asset({model_spec}) failed: {exc}")

    return model_spec


def load_yoloe_model(
    model_spec: str,
    weights_dir: Path,
    prompts: list[str] | None,
) -> tuple[Any, str]:
    """Load YOLOE model from weights_dir and configure prompts if provided."""
    from ultralytics import YOLOE

    prompt_free = prompts is None
    effective_spec = resolve_model_spec(model_spec, prompt_free=prompt_free)
    resolved_path = ensure_weights_in_dir(effective_spec, weights_dir)
    print(f"[model] Loading YOLOE weights: {resolved_path} (prompt_free={prompt_free})")
    model = YOLOE(resolved_path)

    # If Ultralytics downloaded into CWD or cache while loading by name, mirror into weights_dir.
    target_path = weights_dir / Path(effective_spec).name
    if not target_path.is_file():
        ckpt_path = getattr(model, "ckpt_path", None)
        if ckpt_path and Path(ckpt_path).is_file():
            shutil.copy2(ckpt_path, target_path)
            resolved_path = str(target_path)

    if prompts:
        print(f"[model] Setting {len(prompts)} custom text prompt(s)...")
        text_pe = model.get_text_pe(prompts)
        model.set_classes(prompts, text_pe)

    return model, resolved_path


def _extract_tile_fields(
    tile: dict[str, Any],
    idx: int,
) -> tuple[str, int, tuple[int, int, int, int], tuple[bool, bool, bool, bool]]:
    """Extract normalized tile metadata from generate_multiscale_tiles() output."""
    tid = str(tile.get("tile_id", f"tile_{idx}"))
    scale = int(tile.get("scale", 0 if tid == "global" else 1))
    bbox = tile.get("crop_xyxy") or tile.get("bbox_xyxy")
    if bbox is None:
        raise KeyError(f"Tile dict missing crop_xyxy: {list(tile.keys())}")
    x1, y1, x2, y2 = (int(v) for v in bbox)
    cut_raw = tile.get("internal_cut_lrtb", (False, False, False, False))
    cut_lrtb = (bool(cut_raw[0]), bool(cut_raw[1]), bool(cut_raw[2]), bool(cut_raw[3]))
    return tid, scale, (x1, y1, x2, y2), cut_lrtb


def _color_from_id(idx: int) -> tuple[int, int, int]:
    """Generate a deterministic, visually distinct BGR color for an instance/class id."""
    hue = int((idx * 137.508) % 180)
    hsv = np.uint8([[[hue, 210, 235]]])
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def _draw_dashed_contour_or_box(
    canvas: np.ndarray,
    mask_u8: np.ndarray,
    box_scaled: tuple[int, int, int, int],
    color_bgr: tuple[int, int, int],
    thickness: int = 2,
) -> None:
    """Draw a high-visibility dashed/accent contour and corner brackets for tile-only hits."""
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        if len(cnt) < 2:
            continue
        pts = cnt.reshape(-1, 2)
        step = max(1, len(pts) // 24)
        for i in range(0, len(pts) - 1, step * 2):
            p1 = tuple(int(v) for v in pts[i])
            p2 = tuple(int(v) for v in pts[min(i + step, len(pts) - 1)])
            cv2.line(canvas, p1, p2, color_bgr, thickness, cv2.LINE_AA)

    x1, y1, x2, y2 = box_scaled
    w = max(1, x2 - x1)
    h = max(1, y2 - y1)
    blen = max(4, min(12, w // 3, h // 3))
    # Corner ticks to clearly distinguish tile_only discoveries
    for (cx, cy, dx, dy) in [
        (x1, y1, 1, 1),
        (x2, y1, -1, 1),
        (x1, y2, 1, -1),
        (x2, y2, -1, -1),
    ]:
        cv2.line(canvas, (cx, cy), (cx + dx * blen, cy), color_bgr, thickness, cv2.LINE_AA)
        cv2.line(canvas, (cx, cy), (cx, cy + dy * blen), color_bgr, thickness, cv2.LINE_AA)


def _inst_full_mask(det: dict[str, Any], H: int, W: int) -> np.ndarray | None:
    """Reconstruct a (H, W) bool mask from a fused detection dict."""
    if "mask" in det and det["mask"] is not None:
        m = np.asarray(det["mask"], dtype=bool)
        if m.shape == (H, W):
            return m
    if "mask_crop" in det and det["mask_crop"] is not None:
        mc = np.asarray(det["mask_crop"], dtype=bool)
        bx = det.get("mask_box_xyxy") or det.get("box_xyxy")
        if bx is not None:
            x1, y1, x2, y2 = [int(round(v)) for v in bx]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(W, x2), min(H, y2)
            out = np.zeros((H, W), dtype=bool)
            if x2 > x1 and y2 > y1:
                if mc.shape != (y2 - y1, x2 - x1):
                    mc = cv2.resize(
                        mc.astype(np.uint8),
                        (x2 - x1, y2 - y1),
                        interpolation=cv2.INTER_NEAREST,
                    ) > 0
                out[y1:y2, x1:x2] = mc
            return out
    return None


def render_overlay_jpg(
    out_path: Path,
    img_bgr: np.ndarray,
    fused_dets: list[dict[str, Any]],
    overlay_size: int = 768,
) -> None:
    """Render 768x768 inspection overlay with blended masks, contours, and tile-only highlights."""
    H, W = img_bgr.shape[:2]
    scale_x = overlay_size / float(W)
    scale_y = overlay_size / float(H)

    canvas = cv2.resize(img_bgr, (overlay_size, overlay_size), interpolation=cv2.INTER_AREA)
    mask_layer = canvas.copy()

    tile_only_cyan = (255, 255, 0)
    tile_only_magenta = (255, 0, 255)

    resized_masks: list[tuple[dict[str, Any], np.ndarray | None, tuple[int, int, int]]] = []
    for i, det in enumerate(fused_dets):
        cls_id = int(det.get("class_id", i))
        color = _color_from_id(cls_id * 17 + i)
        full_m = _inst_full_mask(det, H, W)
        if full_m is not None:
            m_small = cv2.resize(
                full_m.astype(np.uint8),
                (overlay_size, overlay_size),
                interpolation=cv2.INTER_NEAREST,
            )
            mask_layer[m_small > 0] = color
        else:
            m_small = None
        resized_masks.append((det, m_small, color))

    canvas = cv2.addWeighted(mask_layer, 0.36, canvas, 0.64, 0.0)

    # Pass 2: draw contours & labels (tile_only highlighted distinctly)
    placed_boxes: list[tuple[int, int, int, int]] = []
    for i, (det, m_small, color) in enumerate(resized_masks):
        source = str(det.get("source", "global_only"))
        bx = det.get("box_xyxy", [0, 0, 0, 0])
        sx1 = max(0, min(overlay_size - 1, int(round(bx[0] * scale_x))))
        sy1 = max(0, min(overlay_size - 1, int(round(bx[1] * scale_y))))
        sx2 = max(0, min(overlay_size - 1, int(round(bx[2] * scale_x))))
        sy2 = max(0, min(overlay_size - 1, int(round(bx[3] * scale_y))))

        is_tile_only = source == "tile_only"
        accent = tile_only_cyan if (i % 2 == 0) else tile_only_magenta

        if m_small is not None:
            if is_tile_only:
                _draw_dashed_contour_or_box(canvas, m_small, (sx1, sy1, sx2, sy2), accent, thickness=2)
            else:
                contours, _ = cv2.findContours(m_small, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(canvas, contours, -1, color, 1, cv2.LINE_AA)
        else:
            cv2.rectangle(canvas, (sx1, sy1), (sx2, sy2), accent if is_tile_only else color, 2 if is_tile_only else 1)

        cls_name = str(det.get("class_name", "obj"))
        score = float(det.get("score", 0.0))
        prefix = "[T] " if is_tile_only else ""
        label = f"{prefix}{cls_name} {score:.2f}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.34
        (tw, th), baseline = cv2.getTextSize(label, font, font_scale, 1)

        lx1 = max(0, min(overlay_size - tw - 4, sx1))
        ly1 = max(th + 4, sy1)
        box_rect = (lx1, ly1 - th - 3, lx1 + tw + 3, ly1 + 1)

        # Avoid extreme label pileups on dense views while always preferring tile_only labels
        overlaps = any(
            not (r[2] < box_rect[0] or r[0] > box_rect[2] or r[3] < box_rect[1] or r[1] > box_rect[3])
            for r in placed_boxes
        )
        if not overlaps or is_tile_only:
            bg_col = (25, 25, 25) if not is_tile_only else (10, 40, 55)
            txt_col = (245, 245, 245) if not is_tile_only else accent
            cv2.rectangle(canvas, (box_rect[0], box_rect[1]), (box_rect[2], box_rect[3]), bg_col, -1)
            cv2.putText(
                canvas,
                label,
                (lx1 + 1, ly1 - 1),
                font,
                font_scale,
                txt_col,
                1,
                cv2.LINE_AA,
            )
            placed_boxes.append(box_rect)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 88])


def extract_raw_detections(
    results: list[Any],
    tile_records: list[tuple[str, int, tuple[int, int, int, int], tuple[bool, bool, bool, bool]]],
    H: int,
    W: int,
) -> tuple[list[dict[str, Any]], int, int]:
    """Convert Ultralytics batch results across global + zoom tiles into full-image raw_dets."""
    raw_dets: list[dict[str, Any]] = []
    num_raw_global = 0
    num_raw_tiles = 0

    for res, (tile_id, scale, (tx1, ty1, tx2, ty2), cut_lrtb) in zip(results, tile_records):
        cw = tx2 - tx1
        ch = ty2 - ty1
        boxes = getattr(res, "boxes", None)
        if boxes is None or len(boxes) == 0:
            continue

        xyxy = boxes.xyxy.detach().cpu().numpy()
        confs = boxes.conf.detach().cpu().numpy()
        clss = boxes.cls.detach().cpu().numpy().astype(int)
        names_map = getattr(res, "names", {}) or {}

        masks_obj = getattr(res, "masks", None)
        masks_data = (
            masks_obj.data.detach().cpu().numpy()
            if (masks_obj is not None and masks_obj.data is not None)
            else None
        )

        n_det = len(xyxy)
        if scale == 0:
            num_raw_global += n_det
        else:
            num_raw_tiles += n_det

        for j in range(n_det):
            cls_id = int(clss[j])
            if isinstance(names_map, dict):
                cls_name = str(names_map.get(cls_id, f"class_{cls_id}"))
            elif isinstance(names_map, (list, tuple)) and 0 <= cls_id < len(names_map):
                cls_name = str(names_map[cls_id])
            else:
                cls_name = f"class_{cls_id}"

            if masks_data is not None and j < len(masks_data):
                m_crop = masks_data[j]
                if m_crop.shape != (ch, cw):
                    m_crop = cv2.resize(
                        m_crop.astype(np.float32),
                        (cw, ch),
                        interpolation=cv2.INTER_LINEAR,
                    )
                m_bool = m_crop > 0.5
                row_any = np.any(m_bool, axis=1)
                if not np.any(row_any):
                    continue
                ys = np.flatnonzero(row_any)
                xs = np.flatnonzero(np.any(m_bool, axis=0))
                ry1, ry2 = int(ys[0]), int(ys[-1]) + 1
                rx1, rx2 = int(xs[0]), int(xs[-1]) + 1
                mask_crop = np.ascontiguousarray(m_bool[ry1:ry2, rx1:rx2], dtype=bool)
                ox1, oy1, ox2, oy2 = tx1 + rx1, ty1 + ry1, tx1 + rx2, ty1 + ry2
            else:
                bx1, by1, bx2, by2 = xyxy[j]
                ox1 = max(0, min(W, int(np.floor(bx1 + tx1))))
                oy1 = max(0, min(H, int(np.floor(by1 + ty1))))
                ox2 = max(0, min(W, int(np.ceil(bx2 + tx1))))
                oy2 = max(0, min(H, int(np.ceil(by2 + ty1))))
                if ox2 <= ox1 or oy2 <= oy1:
                    continue
                mask_crop = np.ones((oy2 - oy1, ox2 - ox1), dtype=bool)

            raw_dets.append(
                {
                    "class_id": cls_id,
                    "class_name": cls_name,
                    "score": float(confs[j]),
                    "box_xyxy": (ox1, oy1, ox2, oy2),
                    "mask_crop": mask_crop,
                    "tile_id": tile_id,
                    "scale": scale,
                    "internal_cut_lrtb": cut_lrtb,
                    "tile_crop_xyxy": (tx1, ty1, tx2, ty2),
                }
            )

    return raw_dets, num_raw_global, num_raw_tiles


def serialize_instance(det: dict[str, Any], inst_idx: int) -> dict[str, Any]:
    """Strip pixel arrays and return clean JSON-serializable instance metadata."""
    bx = [int(round(float(v))) for v in det.get("box_xyxy", [0, 0, 0, 0])]
    tids = det.get("tile_ids")
    if tids is None and "tile_id" in det:
        tids = [str(det["tile_id"])]
    return {
        "inst_id": int(det.get("inst_id", inst_idx)),
        "class_id": int(det.get("class_id", -1)),
        "class_name": str(det.get("class_name", "unknown")),
        "score": round(float(det.get("score", 0.0)), 4),
        "box_xyxy": bx,
        "area_px": int(det.get("area_px", 0)),
        "area_frac": round(float(det.get("area_frac", 0.0)), 6),
        "size_tier": str(det.get("size_tier", "unknown")),
        "source": str(det.get("source", "unknown")),
        "tile_ids": [str(t) for t in (tids or [])],
    }


def run_dry_run(
    args: argparse.Namespace,
    meta: dict[str, Any],
    frames: list[dict[str, Any]],
    capture_dir: Path,
    out_dir: Path,
    bg_rgb: tuple[int, int, int],
    prompts: list[str] | None,
) -> int:
    """Validate paths, metadata, and tile geometry on frame 0 without loading GPU/model weights."""
    prompt_free = prompts is None
    weights_dir = out_dir / "weights"
    primary_spec = resolve_model_spec(args.model, prompt_free=prompt_free)
    fallback_spec = resolve_model_spec(args.fallback_model, prompt_free=prompt_free)

    missing_imgs = 0
    for fr in frames:
        if not resolve_frame_image_path(fr, capture_dir).is_file():
            missing_imgs += 1

    print("=" * 72)
    print("[DRY-RUN] Stage 1 YOLOE Tiled Detection Verification")
    print("=" * 72)
    print(f"  meta_json      : {Path(args.meta_json).resolve()}")
    print(f"  capture_dir    : {capture_dir}")
    print(f"  out_dir        : {out_dir}")
    print(f"  weights_dir    : {weights_dir}")
    print(f"  primary_model  : {primary_spec} (exists_in_weights={(weights_dir / Path(primary_spec).name).is_file()})")
    print(f"  fallback_model : {fallback_spec} (exists_in_weights={(weights_dir / Path(fallback_spec).name).is_file()})")
    print(f"  prompt_free    : {prompt_free} | prompts={prompts}")
    print(f"  num_frames     : {len(frames)} | missing_images={missing_imgs}")
    print(f"  imgsz={args.imgsz} conf={args.conf} iou={args.iou} max_det={args.max_det}")
    print(f"  tile_grid={args.tile_grid} overlap={args.tile_overlap:.2f} bg_rgb={bg_rgb}")

    if not frames:
        print("[DRY-RUN][ERROR] No frames found in cameras_meta.json.")
        return 1
    if missing_imgs > 0:
        print(f"[DRY-RUN][ERROR] {missing_imgs} image file(s) missing on disk.")
        return 1

    frame0 = frames[0]
    img0_path = resolve_frame_image_path(frame0, capture_dir)
    img0 = cv2.imread(str(img0_path), cv2.IMREAD_UNCHANGED)
    if img0 is None:
        print(f"[DRY-RUN][ERROR] Failed to read frame 0 image: {img0_path}")
        return 1

    H, W = img0.shape[:2]
    fg_mask, fg_bbox, has_alpha = compute_fg_bbox_and_mask(img0)
    img0_bgr = composite_for_inference(img0, bg_rgb=bg_rgb)
    tiles = generate_multiscale_tiles(
        H,
        W,
        fg_bbox,
        tile_grid=args.tile_grid,
        overlap=args.tile_overlap,
    )

    fg_px = int(np.count_nonzero(fg_mask))
    fg_pct = 100.0 * fg_px / float(max(1, H * W))
    print("-" * 72)
    print(f"  Frame 0        : {img0_path.name} shape={img0.shape} composited={img0_bgr.shape}")
    print(f"  has_alpha      : {has_alpha} | fg_pct={fg_pct:.2f}% | fg_bbox_xyxy={fg_bbox}")
    print(f"  Generated tiles: {len(tiles)}")
    for idx, t in enumerate(tiles):
        tid, scale, (tx1, ty1, tx2, ty2), cut_lrtb = _extract_tile_fields(t, idx)
        print(
            f"    tile[{idx}] id={tid} scale={scale} cuts={cut_lrtb} "
            f"bbox=({tx1}, {ty1}, {tx2}, {ty2}) crop_wh=({tx2 - tx1}x{ty2 - ty1})"
        )
    print("=" * 72)
    print("[DRY-RUN] OK (no GPU/model weights loaded).")
    return 0


def run_inference_pass(
    model: Any,
    active_model_name: str,
    args: argparse.Namespace,
    meta: dict[str, Any],
    frames: list[dict[str, Any]],
    capture_dir: Path,
    pipeline_dir: Path,
    out_dir: Path,
    bg_rgb: tuple[int, int, int],
    prompts: list[str] | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run sequential GPU inference across all views and write per-view + summary outputs."""
    import torch

    use_cuda = torch.cuda.is_available() and str(args.device).lower() != "cpu"
    # Keep FP32 during inference: ultralytics 8.4.90 ops.process_mask_native casts protos.float()
    # against Half masks_in when half=True + retina_masks=True, raising Half != float.
    use_half = False
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()

    masks_dir = out_dir / "masks_2d"
    prio_dir = out_dir / "priority_maps"
    overlays_dir = out_dir / "overlays"
    masks_dir.mkdir(parents=True, exist_ok=True)
    prio_dir.mkdir(parents=True, exist_ok=True)
    overlays_dir.mkdir(parents=True, exist_ok=True)

    views_json: list[dict[str, Any]] = []
    total_fused = 0
    total_global_or_both = 0
    total_tile_only = 0
    small_total = 0
    small_tile_only = 0
    medium_total = 0
    large_total = 0
    class_counts: dict[str, int] = defaultdict(int)
    class_small_counts: dict[str, int] = defaultdict(int)

    t0 = time.perf_counter()
    for fr in frames:
        view_idx = int(fr.get("view_index", len(views_json)))
        img_path = resolve_frame_image_path(fr, capture_dir)
        img = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise FileNotFoundError(f"Could not read view image: {img_path}")

        H, W = img.shape[:2]
        fg_mask, fg_bbox, _ = compute_fg_bbox_and_mask(img)
        img_bgr = composite_for_inference(img, bg_rgb=bg_rgb)
        tiles = generate_multiscale_tiles(
            H,
            W,
            fg_bbox,
            tile_grid=args.tile_grid,
            overlap=args.tile_overlap,
        )

        tile_records: list[tuple[str, int, tuple[int, int, int, int], tuple[bool, bool, bool, bool]]] = []
        crops: list[np.ndarray] = []
        for idx, t in enumerate(tiles):
            tid, scale, (tx1, ty1, tx2, ty2), cut_lrtb = _extract_tile_fields(t, idx)
            tile_records.append((tid, scale, (tx1, ty1, tx2, ty2), cut_lrtb))
            crops.append(img_bgr[ty1:ty2, tx1:tx2])

        results = model.predict(
            source=crops,
            imgsz=args.imgsz,
            conf=args.conf,
            iou=args.iou,
            max_det=args.max_det,
            device=args.device,
            verbose=False,
            retina_masks=True,
        )

        raw_dets, num_raw_global, num_raw_tiles = extract_raw_detections(
            results=results,
            tile_records=tile_records,
            H=H,
            W=W,
        )
        fused_dets = fuse_multiscale_detections(raw_dets, H, W, fg_mask)

        npz_rel = f"masks_2d/view_{view_idx:03d}.npz"
        prio_rel = f"priority_maps/view_{view_idx:03d}.png"
        overlay_rel = f"overlays/view_{view_idx:03d}.jpg"

        save_view_masks_npz(str(out_dir / npz_rel), H, W, fg_mask, fused_dets)
        prio_map = build_generic_priority_map(H, W, fg_mask, fused_dets)
        cv2.imwrite(str(out_dir / prio_rel), prio_map)
        render_overlay_jpg(out_dir / overlay_rel, img_bgr, fused_dets, overlay_size=768)

        # Compute per-view metrics and serialize instance entries (no pixel arrays)
        fg_px = max(1, int(np.count_nonzero(fg_mask)))
        fg_pct = 100.0 * float(np.count_nonzero(fg_mask)) / float(max(1, H * W))
        union_mask = np.zeros((H, W), dtype=bool)

        num_global_only = 0
        num_tile_only = 0
        num_both = 0
        num_small = 0
        num_medium = 0
        num_large = 0
        inst_entries: list[dict[str, Any]] = []

        for inst_i, det in enumerate(fused_dets):
            m_full = _inst_full_mask(det, H, W)
            if m_full is not None:
                union_mask |= m_full

            src = str(det.get("source", "global"))
            tier = str(det.get("size_tier", "medium"))
            cname = str(det.get("class_name", "unknown"))

            if src in ("global", "global_only"):
                num_global_only += 1
                total_global_or_both += 1
            elif src == "both":
                num_both += 1
                total_global_or_both += 1
            elif src == "tile_only":
                num_tile_only += 1
                total_tile_only += 1

            if tier == "small":
                num_small += 1
                small_total += 1
                if src == "tile_only":
                    small_tile_only += 1
                class_small_counts[cname] += 1
            elif tier == "medium":
                num_medium += 1
                medium_total += 1
            elif tier == "large":
                num_large += 1
                large_total += 1

            class_counts[cname] += 1
            inst_entries.append(serialize_instance(det, inst_i))

        num_fused = len(fused_dets)
        total_fused += num_fused
        fg_cov_pct = 100.0 * float(np.count_nonzero(union_mask & fg_mask)) / float(fg_px)

        file_rel_pipeline = os.path.relpath(img_path.resolve(), pipeline_dir.resolve()).replace("\\", "/")
        views_json.append(
            {
                "view_index": view_idx,
                "file": fr.get("file", img_path.name),
                "file_path": file_rel_pipeline,
                "group": fr.get("group", ""),
                "is_full_view": bool(fr.get("is_full_view", False)),
                "elev_deg": float(fr.get("elev_deg", 0.0)),
                "az_deg": float(fr.get("az_deg", 0.0)),
                "fg_pct": round(fg_pct, 3),
                "fg_bbox_xyxy": [int(v) for v in fg_bbox],
                "num_raw_global": int(num_raw_global),
                "num_raw_tiles": int(num_raw_tiles),
                "num_fused": int(num_fused),
                "num_global_only": int(num_global_only),
                "num_tile_only": int(num_tile_only),
                "num_both": int(num_both),
                "num_small": int(num_small),
                "num_medium": int(num_medium),
                "num_large": int(num_large),
                "fg_covered_by_instances_pct": round(fg_cov_pct, 3),
                "overlay_rel_path": overlay_rel,
                "priority_rel_path": prio_rel,
                "npz_rel_path": npz_rel,
                "instances": inst_entries,
            }
        )

        if view_idx % 10 == 0 or view_idx == len(frames) - 1:
            print(
                f"  [view {view_idx:03d}/{len(frames)-1:03d}] raw=(G:{num_raw_global}, T:{num_raw_tiles}) "
                f"-> fused={num_fused} (tile_only={num_tile_only}, small={num_small}, cov={fg_cov_pct:.1f}%)"
            )

    runtime_sec = time.perf_counter() - t0
    num_views = len(frames)
    ms_per_view = (runtime_sec * 1000.0) / float(max(1, num_views))
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0) if use_cuda else 0.0
    )

    avg_instances = float(total_fused) / float(max(1, num_views))
    small_global_or_both = max(0, small_total - small_tile_only)
    zoom_tile_gain_pct = 100.0 * float(total_tile_only) / float(max(1, total_global_or_both))
    small_zoom_tile_gain_pct = 100.0 * float(small_tile_only) / float(max(1, small_global_or_both))

    class_histogram = [
        {
            "class_name": cname,
            "count": int(cnt),
            "small_count": int(class_small_counts.get(cname, 0)),
        }
        for cname, cnt in sorted(class_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    ]

    detections_payload = {
        "meta": {
            "model": active_model_name,
            "prompt_free": prompts is None,
            "prompts": prompts,
            "meta_json": str(Path(args.meta_json).resolve()),
            "res_w": int(meta.get("res_w", frames[0].get("width", 0) if frames else 0)),
            "res_h": int(meta.get("res_h", frames[0].get("height", 0) if frames else 0)),
            "tile_grid": int(args.tile_grid),
            "tile_overlap": float(args.tile_overlap),
            "conf": float(args.conf),
            "iou": float(args.iou),
            "imgsz": int(args.imgsz),
        },
        "views": views_json,
    }

    summary_payload = {
        "model": active_model_name,
        "prompt_free": prompts is None,
        "num_views": int(num_views),
        "runtime_sec": round(runtime_sec, 3),
        "ms_per_view": round(ms_per_view, 2),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "total_fused_instances": int(total_fused),
        "avg_instances_per_view": round(avg_instances, 3),
        "total_global_or_both": int(total_global_or_both),
        "total_tile_only": int(total_tile_only),
        "zoom_tile_gain_pct": round(zoom_tile_gain_pct, 2),
        "small_total": int(small_total),
        "small_tile_only": int(small_tile_only),
        "small_zoom_tile_gain_pct": round(small_zoom_tile_gain_pct, 2),
        "medium_total": int(medium_total),
        "large_total": int(large_total),
        "unique_classes_count": len(class_histogram),
        "class_histogram": class_histogram,
    }

    return detections_payload, summary_payload


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    bg_rgb = parse_bg_rgb(args.bg_rgb)
    prompts = parse_prompts(args.prompts)

    meta_path = Path(args.meta_json).resolve()
    if not meta_path.is_file():
        print(f"[ERROR] cameras_meta.json not found: {meta_path}")
        return 1

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    frames = list(meta.get("frames", []))
    capture_dir = meta_path.parent
    out_dir = Path(args.out_dir).resolve()
    pipeline_dir = out_dir.parent

    if args.dry_run:
        return run_dry_run(args, meta, frames, capture_dir, out_dir, bg_rgb, prompts)

    out_dir.mkdir(parents=True, exist_ok=True)
    weights_dir = out_dir / "weights"

    prompt_free = prompts is None
    primary_spec = resolve_model_spec(args.model, prompt_free=prompt_free)
    fallback_spec = resolve_model_spec(args.fallback_model, prompt_free=prompt_free)

    model = None
    active_model_name = Path(primary_spec).name
    used_fallback_already = False

    try:
        model, resolved_path = load_yoloe_model(primary_spec, weights_dir, prompts)
        active_model_name = Path(resolved_path).name
    except Exception as exc:
        print(f"[WARN] Failed to load primary model {primary_spec}: {exc}")
        if not args.auto_fallback or fallback_spec == primary_spec:
            raise
        used_fallback_already = True
        model, resolved_path = load_yoloe_model(fallback_spec, weights_dir, prompts)
        active_model_name = Path(resolved_path).name

    detections_payload, summary_payload = run_inference_pass(
        model=model,
        active_model_name=active_model_name,
        args=args,
        meta=meta,
        frames=frames,
        capture_dir=capture_dir,
        pipeline_dir=pipeline_dir,
        out_dir=out_dir,
        bg_rgb=bg_rgb,
        prompts=prompts,
    )

    if (
        args.auto_fallback
        and not used_fallback_already
        and Path(fallback_spec).name != active_model_name
        and summary_payload["avg_instances_per_view"] < 5.0
    ):
        print(
            f"[WARN] Primary model {active_model_name} yielded only "
            f"{summary_payload['avg_instances_per_view']:.2f} avg instances/view (< 5.0). "
            f"Retrying cleanly with fallback model {fallback_spec}..."
        )
        del model
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

        model, resolved_path = load_yoloe_model(fallback_spec, weights_dir, prompts)
        active_model_name = Path(resolved_path).name
        detections_payload, summary_payload = run_inference_pass(
            model=model,
            active_model_name=active_model_name,
            args=args,
            meta=meta,
            frames=frames,
            capture_dir=capture_dir,
            pipeline_dir=pipeline_dir,
            out_dir=out_dir,
            bg_rgb=bg_rgb,
            prompts=prompts,
        )

    det_json_path = out_dir / "detections_2d.json"
    sum_json_path = out_dir / "stage1_summary.json"
    with open(det_json_path, "w", encoding="utf-8") as f:
        json.dump(detections_payload, f, indent=2, ensure_ascii=False)
    with open(sum_json_path, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2, ensure_ascii=False)

    print("=" * 72)
    print(f"[DONE] Model={active_model_name} | Views={summary_payload['num_views']}")
    print(
        f"  Runtime={summary_payload['runtime_sec']:.2f}s ({summary_payload['ms_per_view']:.1f} ms/view) "
        f"| Peak VRAM={summary_payload['peak_vram_mb']:.1f} MB"
    )
    print(
        f"  Total fused={summary_payload['total_fused_instances']} "
        f"(avg={summary_payload['avg_instances_per_view']:.2f}/view) | "
        f"tile_only={summary_payload['total_tile_only']} (+{summary_payload['zoom_tile_gain_pct']:.1f}%)"
    )
    print(f"  Saved: {det_json_path}")
    print(f"  Saved: {sum_json_path}")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
