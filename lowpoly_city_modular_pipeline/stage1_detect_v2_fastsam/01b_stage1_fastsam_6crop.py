"""Stage 1 v2 Class-Agnostic FastSAM-s 6-Crop Tiled Segmentation Runner.

Upgrades Stage 1 geometry segmentation by decoupling class-agnostic instance
boundaries (FastSAM-s) from semantic naming, using a 6-crop grid (1 global +
4 overlapping quadrants + 1 center crop) with core-region seam suppression and
whole-scene mask filtering (area_frac <= 0.45).
"""

from __future__ import annotations

import argparse
import colorsys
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

_THIS_FILE = Path(__file__).resolve()
_PIPELINE_DIR = _THIS_FILE.parent.parent
_MOD_S1_DIR = _PIPELINE_DIR / "stage1_detect"
if str(_MOD_S1_DIR) not in sys.path:
    sys.path.insert(0, str(_MOD_S1_DIR))

from mod_s1_01_tiling_fusion import (  # noqa: E402
    build_generic_priority_map,
    composite_for_inference,
    compute_fg_bbox_and_mask,
    fuse_multiscale_detections,
    generate_multiscale_tiles,
    save_view_masks_npz,
)

DEFAULT_META_JSON = str(_PIPELINE_DIR / "capture_1536" / "cameras_meta.json")
DEFAULT_OUT_DIR = str(_THIS_FILE.parent)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Stage 1 v2 Class-Agnostic 6-Crop FastSAM Segmentation"
    )
    parser.add_argument("--meta-json", type=str, default=DEFAULT_META_JSON)
    parser.add_argument("--out-dir", type=str, default=DEFAULT_OUT_DIR)
    parser.add_argument("--model", type=str, default="FastSAM-s.pt")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.75)
    parser.add_argument("--tile-grid", type=int, default=2)
    parser.add_argument("--tile-overlap", type=float, default=0.20)
    parser.add_argument(
        "--include-center-tile",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--max-area-frac", type=float, default=0.45)
    parser.add_argument(
        "--drop-seam-cuts",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--bg-rgb", type=str, default="232,236,240")
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument(
        "--single-view",
        type=int,
        default=None,
        help="Optional single view_index for quick sanity inspection.",
    )
    return parser.parse_args(argv)


def _parse_bg_rgb(spec: str) -> tuple[int, int, int]:
    parts = [int(x.strip()) for x in spec.split(",")]
    if len(parts) != 3:
        raise ValueError(f"Expected 3 comma-separated RGB ints, got: {spec}")
    return tuple(max(0, min(255, v)) for v in parts)  # type: ignore[return-value]


def _resolve_frame_image_path(fr: dict[str, Any], capture_dir: Path) -> Path:
    file_path_str = fr.get("file_path") or fr.get("file") or ""
    p = Path(str(file_path_str))
    if p.is_absolute() and p.is_file():
        return p
    cand = capture_dir / p
    if cand.is_file():
        return cand
    cand2 = capture_dir / "images" / p.name
    if cand2.is_file():
        return cand2
    raise FileNotFoundError(f"Cannot locate frame image for {fr.get('view_index')}: {file_path_str}")


def _ensure_fastsam_weights(model_spec: str, weights_dir: Path) -> Path:
    """Download/load FastSAM weights cleanly inside ``weights_dir``."""
    weights_dir.mkdir(parents=True, exist_ok=True)
    spec_path = Path(model_spec)
    if spec_path.is_file():
        return spec_path

    target_path = weights_dir / spec_path.name
    if target_path.is_file():
        return target_path

    # Check if already present in CWD or Ultralytics weights dir
    cwd_cand = Path.cwd() / spec_path.name
    if cwd_cand.is_file():
        shutil.move(str(cwd_cand), str(target_path))
        return target_path

    from ultralytics.utils.downloads import attempt_download_asset

    downloaded = Path(attempt_download_asset(str(target_path)))
    if downloaded.is_file() and downloaded.resolve() != target_path.resolve():
        shutil.copy2(str(downloaded), str(target_path))
    if not target_path.is_file():
        raise FileNotFoundError(f"Could not obtain FastSAM weights at {target_path}")
    return target_path


def _inst_color_bgr(idx: int) -> tuple[int, int, int]:
    hue = ((idx * 0.618033988749895) % 1.0)
    r, g, b = colorsys.hsv_to_rgb(hue, 0.78, 0.92)
    return (int(round(b * 255)), int(round(g * 255)), int(round(r * 255)))


def _render_clean_overlay_jpg(
    out_path: Path,
    img_bgr: np.ndarray,
    fused_dets: list[dict[str, Any]],
    overlay_size: int = 768,
) -> None:
    """Render clean non-stacking class-agnostic overlay without text clutter."""
    H, W = img_bgr.shape[:2]
    base = cv2.resize(img_bgr, (overlay_size, overlay_size), interpolation=cv2.INTER_AREA)
    sx = overlay_size / float(W)
    sy = overlay_size / float(H)

    color_sum = np.zeros((overlay_size, overlay_size, 3), dtype=np.float32)
    cov_cnt = np.zeros((overlay_size, overlay_size), dtype=np.float32)
    tile_only_union = np.zeros((overlay_size, overlay_size), dtype=bool)
    resized_list: list[tuple[dict[str, Any], np.ndarray, tuple[int, int, int]]] = []

    for idx, det in enumerate(fused_dets):
        x1, y1, x2, y2 = (int(v) for v in det["box_xyxy"])
        mc = np.asarray(det["mask_crop"], dtype=np.uint8)
        full_u8 = np.zeros((H, W), dtype=np.uint8)
        full_u8[y1:y2, x1:x2] = mc
        m_small = cv2.resize(full_u8, (overlay_size, overlay_size), interpolation=cv2.INTER_NEAREST) > 0
        if not np.any(m_small):
            continue

        is_tile = det.get("source") == "tile_only"
        col = (255, 245, 0) if is_tile else _inst_color_bgr(idx)
        if is_tile:
            tile_only_union |= m_small
        else:
            color_sum[m_small] += np.array(col, dtype=np.float32)
            cov_cnt[m_small] += 1.0
        resized_list.append((det, m_small, col))

    out_f = base.astype(np.float32)
    has_g = cov_cnt > 0
    if np.any(has_g):
        avg_col = color_sum[has_g] / cov_cnt[has_g, None]
        out_f[has_g] = out_f[has_g] * 0.72 + avg_col * 0.28
    if np.any(tile_only_union):
        cyan = np.array((255.0, 245.0, 0.0), dtype=np.float32)
        out_f[tile_only_union] = out_f[tile_only_union] * 0.76 + cyan * 0.24

    canvas = np.clip(out_f, 0.0, 255.0).astype(np.uint8)

    for det, m_small, col in resized_list:
        is_tile = det.get("source") == "tile_only"
        contours, _ = cv2.findContours(
            m_small.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if contours:
            cv2.drawContours(
                canvas,
                contours,
                -1,
                (255, 245, 0) if is_tile else col,
                2 if is_tile else 1,
                lineType=cv2.LINE_AA,
            )
        bx1, by1, bx2, by2 = det["box_xyxy"]
        if is_tile and det.get("size_tier") == "small":
            cv2.rectangle(
                canvas,
                (int(round(bx1 * sx)), int(round(by1 * sy))),
                (int(round(bx2 * sx)), int(round(by2 * sy))),
                (255, 245, 0),
                1,
                lineType=cv2.LINE_AA,
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 88])


def _extract_fastsam_raw_dets(
    results: list[Any],
    tiles: list[dict[str, Any]],
    H: int,
    W: int,
) -> tuple[list[dict[str, Any]], int, int]:
    raw_dets: list[dict[str, Any]] = []
    num_raw_global = 0
    num_raw_tiles = 0

    for res, t in zip(results, tiles):
        tile_id = str(t["tile_id"])
        scale = int(t["scale"])
        tx1, ty1, tx2, ty2 = (int(v) for v in t["crop_xyxy"])
        cut_lrtb = tuple(bool(x) for x in t["internal_cut_lrtb"])
        cw = tx2 - tx1
        ch = ty2 - ty1

        boxes = getattr(res, "boxes", None)
        masks_obj = getattr(res, "masks", None)
        if boxes is None or masks_obj is None or masks_obj.data is None or len(boxes) == 0:
            continue

        confs = boxes.conf.detach().cpu().numpy()
        masks_data = masks_obj.data.detach().cpu().numpy()
        n_det = min(len(confs), len(masks_data))

        if scale == 0:
            num_raw_global += n_det
        else:
            num_raw_tiles += n_det

        for j in range(n_det):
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

            raw_dets.append(
                {
                    "class_id": 0,
                    "class_name": "object",
                    "score": float(confs[j]),
                    "box_xyxy": (tx1 + rx1, ty1 + ry1, tx1 + rx2, ty1 + ry2),
                    "mask_crop": np.ascontiguousarray(m_bool[ry1:ry2, rx1:rx2], dtype=bool),
                    "tile_id": tile_id,
                    "scale": scale,
                    "internal_cut_lrtb": cut_lrtb,
                    "tile_crop_xyxy": (tx1, ty1, tx2, ty2),
                }
            )
    return raw_dets, num_raw_global, num_raw_tiles


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    bg_rgb = _parse_bg_rgb(args.bg_rgb)
    meta_path = Path(args.meta_json).resolve()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    frames = list(meta.get("frames", []))
    capture_dir = meta_path.parent
    out_dir = Path(args.out_dir).resolve()
    pipeline_dir = out_dir.parent

    if args.single_view is not None:
        frames = [fr for fr in frames if int(fr.get("view_index", -1)) == int(args.single_view)]
        if not frames:
            raise ValueError(f"View index {args.single_view} not found in {meta_path}")

    weights_path = _ensure_fastsam_weights(args.model, out_dir / "weights")
    print(f"[model] Loading FastSAM weights: {weights_path} (6-crop={args.include_center_tile}, max_area={args.max_area_frac})")

    import torch
    from ultralytics import FastSAM

    model = FastSAM(str(weights_path))
    use_cuda = torch.cuda.is_available() and str(args.device).lower() != "cpu"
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

    t0 = time.perf_counter()
    for fr in frames:
        view_idx = int(fr.get("view_index", len(views_json)))
        img_path = _resolve_frame_image_path(fr, capture_dir)
        img = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise FileNotFoundError(f"Cannot read image: {img_path}")

        H, W = img.shape[:2]
        fg_mask, fg_bbox, _ = compute_fg_bbox_and_mask(img)
        img_bgr = composite_for_inference(img, bg_rgb=bg_rgb)
        tiles = generate_multiscale_tiles(
            H=H,
            W=W,
            fg_bbox=fg_bbox,
            tile_grid=args.tile_grid,
            overlap=args.tile_overlap,
            include_center_tile=bool(args.include_center_tile),
        )
        crops = [
            img_bgr[t["crop_xyxy"][1] : t["crop_xyxy"][3], t["crop_xyxy"][0] : t["crop_xyxy"][2]]
            for t in tiles
        ]

        # Omit half= kwarg: Ultralytics 8.4.90 defaults to FP32 and avoids Half!=float crash.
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

        raw_dets, num_raw_global, num_raw_tiles = _extract_fastsam_raw_dets(results, tiles, H, W)
        fused_dets = fuse_multiscale_detections(
            raw_dets=raw_dets,
            H=H,
            W=W,
            fg_mask=fg_mask,
            max_area_frac=float(args.max_area_frac),
            drop_unrelieved_seam_cuts=bool(args.drop_seam_cuts),
        )

        npz_rel = f"masks_2d/view_{view_idx:03d}.npz"
        prio_rel = f"priority_maps/view_{view_idx:03d}.png"
        overlay_rel = f"overlays/view_{view_idx:03d}.jpg"

        save_view_masks_npz(str(out_dir / npz_rel), H, W, fg_mask, fused_dets)
        prio_map = build_generic_priority_map(H, W, fg_mask, fused_dets)
        cv2.imwrite(str(out_dir / prio_rel), prio_map)
        _render_clean_overlay_jpg(out_dir / overlay_rel, img_bgr, fused_dets, overlay_size=768)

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

        for det in fused_dets:
            x1, y1, x2, y2 = det["box_xyxy"]
            mc = det["mask_crop"]
            union_mask[y1:y2, x1:x2] |= mc
            src = str(det["source"])
            tier = str(det["size_tier"])
            if src == "global":
                num_global_only += 1
            elif src == "tile_only":
                num_tile_only += 1
            else:
                num_both += 1

            if tier == "small":
                num_small += 1
            elif tier == "medium":
                num_medium += 1
            else:
                num_large += 1

            inst_entries.append(
                {
                    "inst_id": int(det["inst_id"]),
                    "class_id": int(det["class_id"]),
                    "class_name": str(det["class_name"]),
                    "score": round(float(det["score"]), 4),
                    "box_xyxy": [int(x1), int(y1), int(x2), int(y2)],
                    "area_px": int(det["area_px"]),
                    "area_frac": round(float(det["area_frac"]), 6),
                    "size_tier": tier,
                    "source": src,
                    "tile_ids": list(det["tile_ids"]),
                }
            )

        num_fused = len(fused_dets)
        fg_cov_pct = 100.0 * float(np.count_nonzero(union_mask)) / float(fg_px)
        total_fused += num_fused
        total_tile_only += num_tile_only
        total_global_or_both += num_global_only + num_both
        small_total += num_small
        small_tile_only += sum(
            1 for d in fused_dets if d["size_tier"] == "small" and d["source"] == "tile_only"
        )
        medium_total += num_medium
        large_total += num_large

        try:
            rel_img = os.path.relpath(img_path, pipeline_dir).replace("\\", "/")
        except ValueError:
            rel_img = str(img_path).replace("\\", "/")

        views_json.append(
            {
                "view_index": view_idx,
                "file": fr.get("file") or img_path.name,
                "file_path": rel_img,
                "group": str(fr.get("group") or fr.get("tier_label") or "unknown"),
                "is_full_view": bool(fr.get("is_full_view", True)),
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

        if args.single_view is not None or view_idx % 10 == 0 or view_idx == len(meta.get("frames", [])) - 1:
            print(
                f"  [view {view_idx:03d}] raw=(G:{num_raw_global}, T:{num_raw_tiles}) "
                f"-> fused={num_fused} (tile_only={num_tile_only}, small={num_small}, cov={fg_cov_pct:.1f}%)"
            )

    runtime_sec = time.perf_counter() - t0
    num_views = len(frames)
    ms_per_view = (runtime_sec * 1000.0) / float(max(1, num_views))
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0) if use_cuda else 0.0
    )

    if args.single_view is not None:
        print(
            f"[SANITY-VIEW {args.single_view}] Runtime={runtime_sec:.2f}s | Peak VRAM={peak_vram_mb:.1f} MB"
        )
        return 0

    avg_instances = float(total_fused) / float(max(1, num_views))
    small_global_or_both = max(0, small_total - small_tile_only)
    zoom_tile_gain_pct = 100.0 * float(total_tile_only) / float(max(1, total_global_or_both))
    small_zoom_tile_gain_pct = 100.0 * float(small_tile_only) / float(max(1, small_global_or_both))

    detections_payload = {
        "meta": {
            "model": weights_path.name,
            "prompt_free": True,
            "class_agnostic": True,
            "prompts": None,
            "meta_json": str(meta_path),
            "res_w": int(meta.get("res_w", 1536)),
            "res_h": int(meta.get("res_h", 1536)),
            "tile_grid": int(args.tile_grid),
            "tile_overlap": float(args.tile_overlap),
            "include_center_tile": bool(args.include_center_tile),
            "max_area_frac": float(args.max_area_frac),
            "drop_seam_cuts": bool(args.drop_seam_cuts),
            "conf": float(args.conf),
            "iou": float(args.iou),
            "imgsz": int(args.imgsz),
        },
        "views": views_json,
    }

    summary_payload = {
        "model": weights_path.name,
        "prompt_free": True,
        "class_agnostic": True,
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
        "unique_classes_count": 1,
        "class_histogram": [
            {
                "class_name": "object",
                "count": int(total_fused),
                "small_count": int(small_total),
            }
        ],
    }

    (out_dir / "detections_2d.json").write_text(
        json.dumps(detections_payload, indent=2), encoding="utf-8"
    )
    (out_dir / "stage1_summary.json").write_text(
        json.dumps(summary_payload, indent=2), encoding="utf-8"
    )

    print("=" * 72)
    print(f"[DONE] Model={weights_path.name} | Views={num_views}")
    print(f"  Runtime={runtime_sec:.2f}s ({ms_per_view:.1f} ms/view) | Peak VRAM={peak_vram_mb:.1f} MB")
    print(
        f"  Total fused={total_fused} (avg={avg_instances:.2f}/view) "
        f"| tile_only={total_tile_only} (+{zoom_tile_gain_pct:.1f}%)"
    )
    print(f"  Saved: {out_dir / 'detections_2d.json'}")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
