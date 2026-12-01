"""
Generic multi-scale tiling, mask fusion, priority-map generation, and bit-packed
NPZ I/O for Stage-1 instance detection.

Designed to be 100% scene-agnostic (no hardcoded class names or scene assumptions).
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import tempfile
from typing import Any

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def compute_fg_bbox_and_mask(
    img: np.ndarray,
    alpha_thresh: int = 127,
) -> tuple[np.ndarray, tuple[int, int, int, int], bool]:
    """Compute boolean foreground mask and tight exclusive XYXY bounding box.

    Supports 4-channel BGRA (foreground where ``alpha > alpha_thresh``) and
    3-channel BGR (all pixels foreground). If the alpha mask is empty,
    ``fg_bbox_xyxy`` falls back to ``(0, 0, W, H)``.
    """
    if img.ndim != 3 or img.shape[2] not in (3, 4):
        raise ValueError(
            f"Expected (H, W, 3) BGR or (H, W, 4) BGRA image, got shape {img.shape}"
        )

    H, W = int(img.shape[0]), int(img.shape[1])
    if img.shape[2] == 4:
        has_alpha = True
        fg_mask = np.ascontiguousarray(img[:, :, 3] > alpha_thresh, dtype=bool)
    else:
        has_alpha = False
        fg_mask = np.ones((H, W), dtype=bool)

    row_any = np.any(fg_mask, axis=1)
    if np.any(row_any):
        ys = np.flatnonzero(row_any)
        xs = np.flatnonzero(np.any(fg_mask, axis=0))
        fg_bbox_xyxy = (int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1)
    else:
        fg_bbox_xyxy = (0, 0, W, H)

    return fg_mask, fg_bbox_xyxy, has_alpha


def composite_for_inference(
    img: np.ndarray,
    bg_rgb: tuple[int, int, int] = (232, 236, 240),
) -> np.ndarray:
    """Composite BGRA onto neutral RGB background and return uint8 BGR (H, W, 3).

    For 3-channel BGR inputs, returns a contiguous uint8 BGR copy.
    """
    if img.ndim != 3 or img.shape[2] not in (3, 4):
        raise ValueError(
            f"Expected (H, W, 3) BGR or (H, W, 4) BGRA image, got shape {img.shape}"
        )

    if img.shape[2] == 3:
        return np.ascontiguousarray(img[:, :, :3], dtype=np.uint8)

    # OpenCV image channel order is BGR while bg_rgb is RGB.
    bg_bgr = np.array([bg_rgb[2], bg_rgb[1], bg_rgb[0]], dtype=np.float32)
    alpha = np.clip(img[:, :, 3:4].astype(np.float32) / 255.0, 0.0, 1.0)
    fg_bgr = img[:, :, :3].astype(np.float32)
    blended = fg_bgr * alpha + bg_bgr * (1.0 - alpha)
    return np.ascontiguousarray(np.clip(np.rint(blended), 0, 255).astype(np.uint8))


def _compute_1d_tile_intervals(
    span_start: int,
    span_end: int,
    total_len: int,
    tile_grid: int,
    overlap: float,
    min_tile_px: int,
) -> list[tuple[int, int]]:
    """Compute ``tile_grid`` overlapping 1D intervals covering ``[span_start, span_end]``."""
    if total_len <= 0:
        return [(0, 0)] * max(1, tile_grid)

    s = max(0, min(int(span_start), total_len))
    e = max(0, min(int(span_end), total_len))
    if e <= s:
        s, e = 0, total_len

    grid_n = max(1, int(tile_grid))
    ov = max(0.0, min(float(overlap), 0.95))
    min_len = max(1, int(min_tile_px))
    span_len = e - s

    if grid_n == 1:
        tile_len = min(total_len, max(span_len, min_len))
        pad = tile_len - span_len
        a = s - pad // 2
        b = a + tile_len
        if a < 0:
            a, b = 0, tile_len
        if b > total_len:
            b = total_len
            a = max(0, b - tile_len)
        return [(int(a), int(b))]

    denom = 1.0 + (grid_n - 1) * (1.0 - ov)
    raw_tile_len = int(math.ceil(span_len / denom))
    tile_len = min(total_len, max(raw_tile_len, min_len))

    if span_len >= tile_len:
        eff_start, eff_end = s, e
    else:
        pad = tile_len - span_len
        eff_start = s - pad // 2
        eff_end = eff_start + tile_len
        if eff_start < 0:
            eff_start = 0
            eff_end = min(total_len, tile_len)
        if eff_end > total_len:
            eff_end = total_len
            eff_start = max(0, eff_end - tile_len)

    eff_span = eff_end - eff_start
    if eff_span <= tile_len:
        return [(int(eff_start), int(eff_end)) for _ in range(grid_n)]

    stride = (eff_span - tile_len) / float(grid_n - 1)
    intervals: list[tuple[int, int]] = []
    for idx in range(grid_n):
        if idx == grid_n - 1:
            a = eff_end - tile_len
        else:
            a = eff_start + int(round(idx * stride))
        a = max(0, min(a, total_len - tile_len))
        b = a + tile_len
        intervals.append((int(a), int(b)))
    return intervals


def generate_multiscale_tiles(
    H: int,
    W: int,
    fg_bbox: tuple[int, int, int, int],
    tile_grid: int = 2,
    overlap: float = 0.20,
    min_tile_px: int = 256,
    include_center_tile: bool = False,
) -> list[dict[str, Any]]:
    """Generate Scale-0 global tile and Scale-1 overlapping grid tiles covering ``fg_bbox``."""
    H_i, W_i = int(H), int(W)
    tiles: list[dict[str, Any]] = [
        {
            "tile_id": "global",
            "scale": 0,
            "crop_xyxy": (0, 0, W_i, H_i),
            "internal_cut_lrtb": (False, False, False, False),
        }
    ]

    fx1, fy1, fx2, fy2 = (int(v) for v in fg_bbox)
    x_intervals = _compute_1d_tile_intervals(fx1, fx2, W_i, tile_grid, overlap, min_tile_px)
    y_intervals = _compute_1d_tile_intervals(fy1, fy2, H_i, tile_grid, overlap, min_tile_px)

    grid_n = max(1, int(tile_grid))
    for r in range(grid_n):
        ty1, ty2 = y_intervals[r]
        for c in range(grid_n):
            tx1, tx2 = x_intervals[c]
            tiles.append(
                {
                    "tile_id": f"tile_r{r}_c{c}",
                    "scale": 1,
                    "crop_xyxy": (tx1, ty1, tx2, ty2),
                    "internal_cut_lrtb": (
                        c > 0,
                        c < grid_n - 1,
                        r > 0,
                        r < grid_n - 1,
                    ),
                }
            )

    if include_center_tile and grid_n >= 2:
        tile_w = x_intervals[0][1] - x_intervals[0][0]
        tile_h = y_intervals[0][1] - y_intervals[0][0]
        fcx = (fx1 + fx2) // 2
        fcy = (fy1 + fy2) // 2
        cx1 = max(0, min(W_i - tile_w, fcx - tile_w // 2))
        cy1 = max(0, min(H_i - tile_h, fcy - tile_h // 2))
        cx2 = min(W_i, cx1 + tile_w)
        cy2 = min(H_i, cy1 + tile_h)
        tiles.append(
            {
                "tile_id": "tile_center",
                "scale": 1,
                "crop_xyxy": (int(cx1), int(cy1), int(cx2), int(cy2)),
                "internal_cut_lrtb": (
                    cx1 > fx1,
                    cx2 < fx2,
                    cy1 > fy1,
                    cy2 < fy2,
                ),
            }
        )
    return tiles


def _mask_iou_ios(
    box_a: tuple[int, int, int, int],
    mask_a: np.ndarray,
    area_a: int,
    box_b: tuple[int, int, int, int],
    mask_b: np.ndarray,
    area_b: int,
) -> tuple[float, float]:
    """Compute exact tight-bbox Mask-IoU and Mask-IoS (intersection over smaller)."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0, 0.0

    sub_a = mask_a[iy1 - ay1 : iy2 - ay1, ix1 - ax1 : ix2 - ax1]
    sub_b = mask_b[iy1 - by1 : iy2 - by1, ix1 - bx1 : ix2 - bx1]
    inter = int(np.count_nonzero(sub_a & sub_b))
    if inter == 0:
        return 0.0, 0.0

    union = area_a + area_b - inter
    iou = inter / float(union) if union > 0 else 0.0
    smaller = min(area_a, area_b)
    ios = inter / float(smaller) if smaller > 0 else 0.0
    return iou, ios


def _touches_internal_cuts(
    box_xyxy: tuple[int, int, int, int],
    tile_crop_xyxy: tuple[int, int, int, int] | None,
    internal_cut_lrtb: tuple[bool, bool, bool, bool],
    margin: int,
) -> tuple[bool, bool, bool, bool]:
    """Return per-side booleans indicating whether ``box_xyxy`` touches an internal cut seam."""
    if tile_crop_xyxy is None:
        return (False, False, False, False)

    bx1, by1, bx2, by2 = box_xyxy
    tx1, ty1, tx2, ty2 = tile_crop_xyxy
    cut_l, cut_r, cut_t, cut_b = (bool(x) for x in internal_cut_lrtb)
    return (
        bool(cut_l and (bx1 - tx1 <= margin)),
        bool(cut_r and (tx2 - bx2 <= margin)),
        bool(cut_t and (by1 - ty1 <= margin)),
        bool(cut_b and (ty2 - by2 <= margin)),
    )


def _is_tile_cut_sliver_pair(
    sliver: dict[str, Any],
    complete: dict[str, Any],
    iou: float,
    ios: float,
    ios_same_thresh: float,
    border_sliver_margin: int,
) -> bool:
    """Check whether ``sliver`` is a tile-cut fragment of a more complete ``complete`` detection."""
    if sliver["scale"] <= 0:
        return False
    if sliver["tile_id"] == complete["tile_id"]:
        return False
    if ios < ios_same_thresh and iou < 0.35:
        return False

    # Never let a huge (>4x) different-class background mask swallow a foreground object
    # merely because the foreground object happens to sit near an internal tile seam.
    area_ratio = complete["area_px"] / float(max(1, sliver["area_px"]))
    if sliver["class_id"] != complete["class_id"] and area_ratio > 4.0:
        return False

    s_box = sliver["box_xyxy"]
    c_box = complete["box_xyxy"]
    s_touch = sliver["touch_cut_lrtb"]
    c_touch = complete["touch_cut_lrtb"]

    if any(s_touch):
        # Exact tile-bound seam check: ``complete`` must be global, untouching on a cut side,
        # or larger while extending past at least one touched seam side.
        relieved_side = any(s_touch[d] and not c_touch[d] for d in range(4))
        more_complete = (
            complete["scale"] == 0
            or relieved_side
            or complete["area_px"] > sliver["area_px"]
        )
        if not more_complete:
            return False
        if complete["scale"] == 0 or relieved_side:
            return True
        # Both touch seams: ensure ``complete`` extends across at least one touched cut edge.
        extends_across = (
            (s_touch[0] and c_box[0] < s_box[0])
            or (s_touch[1] and c_box[2] > s_box[2])
            or (s_touch[2] and c_box[1] < s_box[1])
            or (s_touch[3] and c_box[3] > s_box[3])
        )
        return extends_across

    # Fallback when ``tile_crop_xyxy`` was not supplied: only suppress same-class fragments
    # whose bbox is clipped short relative to ``complete`` on an internal_cut_lrtb side.
    if sliver["tile_crop_xyxy"] is None and any(sliver["internal_cut_lrtb"]):
        if sliver["class_id"] != complete["class_id"]:
            return False
        cut_l, cut_r, cut_t, cut_b = sliver["internal_cut_lrtb"]
        extends_on_cut_side = (
            (cut_l and (s_box[0] - c_box[0] > border_sliver_margin))
            or (cut_r and (c_box[2] - s_box[2] > border_sliver_margin))
            or (cut_t and (s_box[1] - c_box[1] > border_sliver_margin))
            or (cut_b and (c_box[3] - s_box[3] > border_sliver_margin))
        )
        return bool(
            extends_on_cut_side
            and (complete["scale"] == 0 or complete["area_px"] > sliver["area_px"])
        )

    return False


def _prepare_clipped_candidates(
    raw_dets: list[dict[str, Any]],
    H: int,
    W: int,
    fg_mask: np.ndarray,
    border_sliver_margin: int,
    tile_crops: dict[str, tuple[int, int, int, int]] | None,
) -> list[dict[str, Any]]:
    """Clip raw detections to ``fg_mask``, recompute tight boxes, and drop area < 16 px."""
    fg_bool = np.asarray(fg_mask, dtype=bool)
    prepared: list[dict[str, Any]] = []

    for det in raw_dets:
        ox1, oy1, ox2, oy2 = (int(v) for v in det["box_xyxy"])
        mc = np.asarray(det["mask_crop"], dtype=bool)
        expected_shape = (max(0, oy2 - oy1), max(0, ox2 - ox1))
        if mc.shape != expected_shape:
            raise ValueError(
                f"mask_crop shape {mc.shape} does not match box_xyxy {det['box_xyxy']}"
            )

        cx1, cy1 = max(0, ox1), max(0, oy1)
        cx2, cy2 = min(W, ox2), min(H, oy2)
        if cx2 <= cx1 or cy2 <= cy1:
            continue

        mc_clipped = (
            mc[cy1 - oy1 : cy2 - oy1, cx1 - ox1 : cx2 - ox1] & fg_bool[cy1:cy2, cx1:cx2]
        )
        area_px = int(np.count_nonzero(mc_clipped))
        if area_px < 16:
            continue

        ys = np.flatnonzero(np.any(mc_clipped, axis=1))
        xs = np.flatnonzero(np.any(mc_clipped, axis=0))
        ry1, ry2 = int(ys[0]), int(ys[-1]) + 1
        rx1, rx2 = int(xs[0]), int(xs[-1]) + 1

        tight_box = (cx1 + rx1, cy1 + ry1, cx1 + rx2, cy1 + ry2)
        tight_mask = np.ascontiguousarray(mc_clipped[ry1:ry2, rx1:rx2], dtype=bool)

        tile_id = str(det["tile_id"])
        cut_lrtb_raw = det.get("internal_cut_lrtb", (False, False, False, False))
        cut_lrtb = (
            bool(cut_lrtb_raw[0]),
            bool(cut_lrtb_raw[1]),
            bool(cut_lrtb_raw[2]),
            bool(cut_lrtb_raw[3]),
        )

        tile_crop = det.get("tile_crop_xyxy")
        if tile_crop is None and tile_crops is not None:
            tile_crop = tile_crops.get(tile_id)
        if tile_crop is not None:
            tile_crop = tuple(int(v) for v in tile_crop)  # type: ignore[assignment]

        touch_cut = _touches_internal_cuts(
            tight_box, tile_crop, cut_lrtb, border_sliver_margin
        )

        prepared.append(
            {
                "class_id": int(det["class_id"]),
                "class_name": str(det["class_name"]),
                "score": float(det["score"]),
                "box_xyxy": tight_box,
                "mask_crop": tight_mask,
                "area_px": area_px,
                "tile_id": tile_id,
                "scale": int(det["scale"]),
                "internal_cut_lrtb": cut_lrtb,
                "tile_crop_xyxy": tile_crop,
                "touch_cut_lrtb": touch_cut,
            }
        )
    return prepared


def _is_flush_internal_seam_stub(
    det: dict[str, Any],
    border_sliver_margin: int,
) -> bool:
    """Return True if a scale>0 detection is flush against an internal tile cut seam."""
    if det["scale"] <= 0 or det["tile_crop_xyxy"] is None:
        return False
    touch = det["touch_cut_lrtb"]
    if not any(touch):
        return False

    tx1, ty1, tx2, ty2 = det["tile_crop_xyxy"]
    bx1, by1, bx2, by2 = det["box_xyxy"]
    tile_w = max(1, tx2 - tx1)
    tile_h = max(1, ty2 - ty1)
    bw = max(1, bx2 - bx1)
    bh = max(1, by2 - by1)
    mc = det["mask_crop"]
    m = max(1, min(int(border_sliver_margin), bw, bh))

    # Left cut seam
    if touch[0] and bw < 0.5 * tile_w:
        edge_hits = int(np.count_nonzero(np.any(mc[:, :m], axis=1)))
        if edge_hits >= 0.20 * bh:
            return True
    # Right cut seam
    if touch[1] and bw < 0.5 * tile_w:
        edge_hits = int(np.count_nonzero(np.any(mc[:, -m:], axis=1)))
        if edge_hits >= 0.20 * bh:
            return True
    # Top cut seam
    if touch[2] and bh < 0.5 * tile_h:
        edge_hits = int(np.count_nonzero(np.any(mc[:m, :], axis=0)))
        if edge_hits >= 0.20 * bw:
            return True
    # Bottom cut seam
    if touch[3] and bh < 0.5 * tile_h:
        edge_hits = int(np.count_nonzero(np.any(mc[-m:, :], axis=0)))
        if edge_hits >= 0.20 * bw:
            return True
    return False


def fuse_multiscale_detections(
    raw_dets: list[dict[str, Any]],
    H: int,
    W: int,
    fg_mask: np.ndarray,
    iou_merge_thresh: float = 0.50,
    ios_same_thresh: float = 0.75,
    border_sliver_margin: int = 6,
    small_area_frac: float = 0.015,
    medium_area_frac: float = 0.08,
    tile_crops: dict[str, tuple[int, int, int, int]] | None = None,
    max_area_frac: float = 1.0,
    drop_unrelieved_seam_cuts: bool = False,
) -> list[dict[str, Any]]:
    """Clip raw multi-scale detections to ``fg_mask``, suppress tile-cut slivers,
    optionally drop whole-scene blobs (> ``max_area_frac``) and unrelieved seam stubs,
    deduplicate across scales/tiles while preserving small objects on huge backgrounds,
    and assign size tiers and provenance.
    """
    candidates = _prepare_clipped_candidates(
        raw_dets=raw_dets,
        H=H,
        W=W,
        fg_mask=fg_mask,
        border_sliver_margin=border_sliver_margin,
        tile_crops=tile_crops,
    )
    fg_area = max(1, int(np.count_nonzero(np.asarray(fg_mask, dtype=bool))))
    if max_area_frac < 1.0:
        max_px = float(max_area_frac) * float(fg_area)
        candidates = [c for c in candidates if float(c["area_px"]) <= max_px]

    if not candidates:
        return []

    # Step 1: Identify and suppress internal tile-cut slivers against more complete detections.
    suppressed = [False] * len(candidates)
    for i, sliver in enumerate(candidates):
        if sliver["scale"] <= 0:
            continue
        if not (any(sliver["touch_cut_lrtb"]) or (sliver["tile_crop_xyxy"] is None and any(sliver["internal_cut_lrtb"]))):
            continue
        for j, complete in enumerate(candidates):
            if i == j or suppressed[j]:
                continue
            # Quick O(1) area upper bound check before mask IoU/IoS.
            iou, ios = _mask_iou_ios(
                sliver["box_xyxy"],
                sliver["mask_crop"],
                sliver["area_px"],
                complete["box_xyxy"],
                complete["mask_crop"],
                complete["area_px"],
            )
            if _is_tile_cut_sliver_pair(
                sliver=sliver,
                complete=complete,
                iou=iou,
                ios=ios,
                ios_same_thresh=ios_same_thresh,
                border_sliver_margin=border_sliver_margin,
            ):
                suppressed[i] = True
                break

    surviving = [c for idx, c in enumerate(candidates) if not suppressed[idx]]
    surviving.sort(key=lambda d: (d["score"], d["area_px"]), reverse=True)

    # Step 2: Deduplicate across tiles and scales via greedy Mask-IoU / same-scale seam IoS.
    clusters: list[dict[str, Any]] = []
    for cand in surviving:
        matched_cluster: dict[str, Any] | None = None
        for cl in clusters:
            rep = cl["rep"]
            iou, ios = _mask_iou_ios(
                cand["box_xyxy"],
                cand["mask_crop"],
                cand["area_px"],
                rep["box_xyxy"],
                rep["mask_crop"],
                rep["area_px"],
            )
            if iou == 0.0 and ios == 0.0:
                continue

            smaller_area = max(1, min(cand["area_px"], rep["area_px"]))
            larger_area = max(cand["area_px"], rep["area_px"])
            area_ratio = larger_area / float(smaller_area)
            same_class = cand["class_id"] == rep["class_id"]

            if area_ratio > 4.0:
                # Never merge a small instance into a huge (>4x) background instance
                # unless same class AND IoU >= iou_merge_thresh.
                can_merge = same_class and (iou >= iou_merge_thresh)
            else:
                same_scale_seam = (
                    cand["scale"] == rep["scale"]
                    and cand["scale"] > 0
                    and cand["tile_id"] != rep["tile_id"]
                    and ios >= ios_same_thresh
                    and (same_class or iou >= 0.35)
                )
                can_merge = (iou >= iou_merge_thresh) or same_scale_seam

            if can_merge:
                matched_cluster = cl
                break

        if matched_cluster is None:
            clusters.append(
                {
                    "rep": cand,
                    "scales": {cand["scale"]},
                    "tile_ids": [cand["tile_id"]],
                }
            )
        else:
            matched_cluster["scales"].add(cand["scale"])
            if cand["tile_id"] not in matched_cluster["tile_ids"]:
                matched_cluster["tile_ids"].append(cand["tile_id"])

    clusters.sort(key=lambda cl: (cl["rep"]["score"], cl["rep"]["area_px"]), reverse=True)

    fused: list[dict[str, Any]] = []
    for cl in clusters:
        rep = cl["rep"]
        scales = cl["scales"]
        has_global = 0 in scales
        has_tile = any(s > 0 for s in scales)
        if has_global and has_tile:
            source = "both"
        elif has_global:
            source = "global"
        else:
            source = "tile_only"

        if drop_unrelieved_seam_cuts and source == "tile_only":
            if _is_flush_internal_seam_stub(rep, border_sliver_margin):
                continue

        area_px = int(rep["area_px"])
        area_frac = float(area_px / float(fg_area))
        if area_frac < small_area_frac:
            size_tier = "small"
        elif area_frac < medium_area_frac:
            size_tier = "medium"
        else:
            size_tier = "large"

        fused.append(
            {
                "inst_id": len(fused),
                "class_id": int(rep["class_id"]),
                "class_name": str(rep["class_name"]),
                "score": float(rep["score"]),
                "box_xyxy": tuple(int(v) for v in rep["box_xyxy"]),
                "area_px": area_px,
                "area_frac": area_frac,
                "size_tier": size_tier,
                "source": source,
                "tile_ids": list(cl["tile_ids"]),
                "mask_crop": np.ascontiguousarray(rep["mask_crop"], dtype=bool),
            }
        )
    return fused


def build_generic_priority_map(
    H: int,
    W: int,
    fg_mask: np.ndarray,
    fused_dets: list[dict[str, Any]],
) -> np.ndarray:
    """Build class-agnostic uint8 (H, W) priority map: 0=bg, 100=fg/large, 160=medium, 255=small."""
    prio = np.zeros((H, W), dtype=np.uint8)
    fg_bool = np.asarray(fg_mask, dtype=bool)
    prio[fg_bool] = 100

    for tier, val in (("medium", 160), ("small", 255)):
        for det in fused_dets:
            if det.get("size_tier") != tier:
                continue
            x1, y1, x2, y2 = (int(v) for v in det["box_xyxy"])
            if x2 <= x1 or y2 <= y1:
                continue
            mc = np.asarray(det["mask_crop"], dtype=bool)
            valid = mc & fg_bool[y1:y2, x1:x2]
            prio[y1:y2, x1:x2][valid] = val
    return prio


def save_view_masks_npz(
    path: str,
    H: int,
    W: int,
    fg_mask: np.ndarray,
    fused_dets: list[dict[str, Any]],
) -> None:
    """Save foreground and instance masks bit-packed with metadata to a compressed ``.npz`` file."""
    H_i, W_i = int(H), int(W)
    fg_u8 = np.ascontiguousarray(fg_mask, dtype=bool).astype(np.uint8)
    fg_mask_packed = np.packbits(fg_u8.reshape(-1))

    packed_len = (H_i * W_i + 7) // 8
    n_inst = len(fused_dets)

    if n_inst == 0:
        inst_masks_packed = np.zeros((0, packed_len), dtype=np.uint8)
        boxes_xyxy = np.zeros((0, 4), dtype=np.int32)
        scores = np.zeros((0,), dtype=np.float32)
        class_ids = np.zeros((0,), dtype=np.int32)
        class_names = np.zeros((0,), dtype="<U1")
        area_px = np.zeros((0,), dtype=np.int32)
        area_frac = np.zeros((0,), dtype=np.float32)
        size_tiers = np.zeros((0,), dtype="<U1")
        sources = np.zeros((0,), dtype="<U1")
    else:
        inst_rows: list[np.ndarray] = []
        boxes_list: list[tuple[int, int, int, int]] = []
        scores_list: list[float] = []
        class_ids_list: list[int] = []
        class_names_list: list[str] = []
        area_px_list: list[int] = []
        area_frac_list: list[float] = []
        tiers_list: list[str] = []
        sources_list: list[str] = []

        full_buf = np.zeros((H_i, W_i), dtype=np.uint8)
        for det in fused_dets:
            full_buf.fill(0)
            x1, y1, x2, y2 = (int(v) for v in det["box_xyxy"])
            mc = np.asarray(det["mask_crop"], dtype=bool)
            full_buf[y1:y2, x1:x2] = mc.astype(np.uint8)
            inst_rows.append(np.packbits(full_buf.reshape(-1)))

            boxes_list.append((x1, y1, x2, y2))
            scores_list.append(float(det["score"]))
            class_ids_list.append(int(det["class_id"]))
            class_names_list.append(str(det["class_name"]))
            area_px_list.append(int(det["area_px"]))
            area_frac_list.append(float(det["area_frac"]))
            tiers_list.append(str(det["size_tier"]))
            sources_list.append(str(det["source"]))

        inst_masks_packed = np.stack(inst_rows, axis=0).astype(np.uint8)
        boxes_xyxy = np.asarray(boxes_list, dtype=np.int32)
        scores = np.asarray(scores_list, dtype=np.float32)
        class_ids = np.asarray(class_ids_list, dtype=np.int32)
        class_names = np.asarray(class_names_list, dtype=str)
        area_px = np.asarray(area_px_list, dtype=np.int32)
        area_frac = np.asarray(area_frac_list, dtype=np.float32)
        size_tiers = np.asarray(tiers_list, dtype=str)
        sources = np.asarray(sources_list, dtype=str)

    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)

    np.savez_compressed(
        path,
        height=np.int32(H_i),
        width=np.int32(W_i),
        fg_mask_packed=fg_mask_packed,
        inst_masks_packed=inst_masks_packed,
        boxes_xyxy=boxes_xyxy,
        scores=scores,
        class_ids=class_ids,
        class_names=class_names,
        area_px=area_px,
        area_frac=area_frac,
        size_tiers=size_tiers,
        sources=sources,
    )


def load_view_masks_npz(path: str) -> dict[str, Any]:
    """Load and unpack bit-packed foreground and instance masks from ``.npz``."""
    with np.load(path, allow_pickle=False) as data:
        H = int(data["height"])
        W = int(data["width"])
        n_pix = H * W

        fg_bits = np.unpackbits(data["fg_mask_packed"])[:n_pix]
        fg_mask = fg_bits.reshape((H, W)).astype(bool)

        inst_packed = data["inst_masks_packed"]
        n_inst = int(inst_packed.shape[0])
        if n_inst == 0:
            inst_masks = np.zeros((0, H, W), dtype=bool)
        else:
            inst_bits = np.unpackbits(inst_packed, axis=1)[:, :n_pix]
            inst_masks = inst_bits.reshape((n_inst, H, W)).astype(bool)

        return {
            "height": H,
            "width": W,
            "fg_mask": fg_mask,
            "inst_masks": inst_masks,
            "boxes_xyxy": np.asarray(data["boxes_xyxy"], dtype=np.int32),
            "scores": np.asarray(data["scores"], dtype=np.float32),
            "class_ids": np.asarray(data["class_ids"], dtype=np.int32),
            "class_names": np.asarray(data["class_names"], dtype=str),
            "area_px": np.asarray(data["area_px"], dtype=np.int32),
            "area_frac": np.asarray(data["area_frac"], dtype=np.float32),
            "size_tiers": np.asarray(data["size_tiers"], dtype=str),
            "sources": np.asarray(data["sources"], dtype=str),
        }


def _run_self_test() -> None:
    """Run comprehensive self-tests covering all module contracts."""
    print("[self-test] Running mod_s1_01_tiling_fusion self-tests...")

    # 1. RGBA & RGB handling + neutral composite (BGR vs bg_rgb RGB check)
    H, W = 120, 160
    bgra = np.zeros((H, W, 4), dtype=np.uint8)
    # Foreground rectangle [20:100, 30:130] with alpha=255 and BGR=(10, 40, 210)
    bgra[20:100, 30:130, :3] = (10, 40, 210)
    bgra[20:100, 30:130, 3] = 255
    # Semi-transparent pixel at (10, 10): alpha=128, BGR=(0, 0, 0)
    bgra[10, 10, 3] = 128

    fg_mask, fg_bbox, has_alpha = compute_fg_bbox_and_mask(bgra, alpha_thresh=127)
    assert has_alpha is True
    assert fg_mask.dtype == bool and fg_mask.shape == (H, W)
    assert fg_mask[10, 10]  # 128 > 127
    assert fg_bbox == (10, 10, 130, 100), f"Unexpected fg_bbox: {fg_bbox}"

    # Empty alpha fallback
    empty_bgra = np.zeros((H, W, 4), dtype=np.uint8)
    fg_e, bbox_e, has_a_e = compute_fg_bbox_and_mask(empty_bgra)
    assert has_a_e is True and not np.any(fg_e) and bbox_e == (0, 0, W, H)

    # 3-channel BGR
    bgr = np.full((H, W, 3), 77, dtype=np.uint8)
    fg_rgb_m, bbox_rgb, has_a_rgb = compute_fg_bbox_and_mask(bgr)
    assert has_a_rgb is False and np.all(fg_rgb_m) and bbox_rgb == (0, 0, W, H)

    comp_bgra = composite_for_inference(bgra, bg_rgb=(232, 236, 240))
    assert comp_bgra.dtype == np.uint8 and comp_bgra.shape == (H, W, 3)
    # Neutral bg_rgb=(232, 236, 240) -> BGR=(240, 236, 232) where alpha=0
    assert tuple(int(x) for x in comp_bgra[0, 0]) == (240, 236, 232)
    # Opaque foreground retains exact BGR=(10, 40, 210)
    assert tuple(int(x) for x in comp_bgra[50, 50]) == (10, 40, 210)
    # Semi-transparent pixel blends cleanly
    expected_semi = tuple(int(round(c * (1.0 - 128.0 / 255.0))) for c in (240, 236, 232))
    assert tuple(int(x) for x in comp_bgra[10, 10]) == expected_semi

    comp_bgr = composite_for_inference(bgr)
    assert np.array_equal(comp_bgr, bgr) and comp_bgr is not bgr
    print("  [PASS] 1. RGBA/RGB compute_fg_bbox_and_mask + composite_for_inference")

    # 2. generate_multiscale_tiles
    big_H, big_W = 1536, 1536
    fg_box_big = (180, 140, 1340, 1380)
    tiles = generate_multiscale_tiles(
        big_H, big_W, fg_box_big, tile_grid=2, overlap=0.20, min_tile_px=256
    )
    assert len(tiles) == 5
    assert tiles[0] == {
        "tile_id": "global",
        "scale": 0,
        "crop_xyxy": (0, 0, big_W, big_H),
        "internal_cut_lrtb": (False, False, False, False),
    }
    scale1_tiles = tiles[1:]
    expected_cuts = {
        "tile_r0_c0": (False, True, False, True),
        "tile_r0_c1": (True, False, False, True),
        "tile_r1_c0": (False, True, True, False),
        "tile_r1_c1": (True, False, True, False),
    }
    covered = np.zeros((big_H, big_W), dtype=bool)
    for t in scale1_tiles:
        tid = t["tile_id"]
        assert t["scale"] == 1
        assert t["internal_cut_lrtb"] == expected_cuts[tid]
        x1, y1, x2, y2 = t["crop_xyxy"]
        assert 0 <= x1 < x2 <= big_W and 0 <= y1 < y2 <= big_H
        assert (x2 - x1) >= 256 and (y2 - y1) >= 256
        covered[y1:y2, x1:x2] = True
    fx1, fy1, fx2, fy2 = fg_box_big
    assert np.all(covered[fy1:fy2, fx1:fx2]), "Scale-1 tiles must fully cover fg_bbox"
    # Check overlap >= 0.20 between r0_c0 and r0_c1
    t00 = scale1_tiles[0]["crop_xyxy"]
    t01 = scale1_tiles[1]["crop_xyxy"]
    ov_x = t00[2] - t01[0]
    assert ov_x / float(t00[2] - t00[0]) >= 0.20

    # Small fg_bbox & small image < min_tile_px edge cases
    tiles_small_fg = generate_multiscale_tiles(1000, 1000, (10, 10, 90, 90), tile_grid=2, overlap=0.20, min_tile_px=256)
    for t in tiles_small_fg[1:]:
        tx1, ty1, tx2, ty2 = t["crop_xyxy"]
        assert (tx2 - tx1) >= 256 and (ty2 - ty1) >= 256
        assert 0 <= tx1 < tx2 <= 1000 and 0 <= ty1 < ty2 <= 1000
    tiles_tiny_img = generate_multiscale_tiles(180, 200, (20, 20, 150, 160), tile_grid=2, overlap=0.20, min_tile_px=256)
    for t in tiles_tiny_img[1:]:
        tx1, ty1, tx2, ty2 = t["crop_xyxy"]
        assert 0 <= tx1 < tx2 <= 200 and 0 <= ty1 < ty2 <= 180
    print("  [PASS] 2. generate_multiscale_tiles (coverage, overlap, cuts, min_tile_px)")

    # 3-6. Multi-scale fusion, sliver suppression, small-on-huge preservation, alpha clipping, priority map
    fH, fW = 600, 800
    fg_mask_f = np.zeros((fH, fW), dtype=bool)
    fg_mask_f[40:560, 60:740] = True  # fg area = 520 * 680 = 353,600 px
    tile_list = generate_multiscale_tiles(
        fH, fW, (60, 40, 740, 560), tile_grid=2, overlap=0.20, min_tile_px=256
    )
    tile_map = {t["tile_id"]: t for t in tile_list}

    def make_det(
        class_id: int,
        class_name: str,
        score: float,
        box: tuple[int, int, int, int],
        tile_id: str,
        leak_outside: bool = False,
    ) -> dict[str, Any]:
        bx1, by1, bx2, by2 = box
        mc = np.ones((by2 - by1, bx2 - bx1), dtype=bool)
        if leak_outside:
            # Extend box into alpha=0 zone intentionally to verify clipping
            pass
        t_info = tile_map[tile_id]
        return {
            "class_id": class_id,
            "class_name": class_name,
            "score": score,
            "box_xyxy": box,
            "mask_crop": mc,
            "tile_id": tile_id,
            "scale": t_info["scale"],
            "internal_cut_lrtb": t_info["internal_cut_lrtb"],
            "tile_crop_xyxy": t_info["crop_xyxy"],
        }

    t_r0c0 = tile_map["tile_r0_c0"]["crop_xyxy"]
    t_r0c1 = tile_map["tile_r0_c1"]["crop_xyxy"]
    seam_r_x2 = t_r0c0[2]  # right seam of tile_r0_c0 (438)
    seam_l_x1 = t_r0c1[0]  # left seam of tile_r0_c1 (362)

    raw_dets = [
        # Huge background instance in global (area ~ 520*680 = 353,600, leaks outside fg_mask) -> tier "large"
        make_det(0, "obj_type_bg", 0.92, (20, 20, 780, 580), "global", leak_outside=True),
        # Small foreground instance sitting INSIDE huge background (14x14 = 196 px, frac ~ 0.00055 < 0.015) -> tier "small"
        make_det(1, "obj_type_small", 0.88, (180, 160, 194, 174), "tile_r0_c0"),
        # Same small instance also in global -> should merge to source="both"
        make_det(1, "obj_type_small", 0.80, (180, 160, 194, 174), "global"),
        # Medium instance detected in tile_r0_c1 away from left seam (120x120 = 14,400 px, frac ~ 0.041) -> source="tile_only", tier="medium"
        make_det(2, "obj_type_med", 0.91, (seam_l_x1 + 18, 100, seam_l_x1 + 138, 220), "tile_r0_c1"),
        # Cut sliver of the medium instance in tile_r0_c0 touching seam_r_x2 (width 18, area_ratio=6.67 > 4.0!) -> must be suppressed
        make_det(2, "obj_type_med", 0.70, (seam_r_x2 - 18, 100, seam_r_x2, 220), "tile_r0_c0"),
        # Another small/medium instance inside overlap band [seam_l_x1, seam_r_x2] detected in BOTH tile_r0_c0 and tile_r0_c1 -> merges to tile_only
        make_det(5, "obj_type_overlap", 0.87, (seam_l_x1 + 10, 240, seam_r_x2 - 10, 340), "tile_r0_c0"),
        make_det(5, "obj_type_overlap", 0.84, (seam_l_x1 + 12, 240, seam_r_x2 - 10, 340), "tile_r0_c1"),
        # Global-only large instance (area ~ 200*180 = 36,000, frac ~ 0.102 >= 0.08) -> source="global", tier="large"
        make_det(3, "obj_type_large_b", 0.86, (100, 350, 300, 530), "global"),
        # Tiny detection (4x3 = 12 px < 16 after clipping to fg_mask) -> dropped
        make_det(4, "obj_type_noise", 0.99, (50, 30, 63, 44), "global"),
    ]

    fused = fuse_multiscale_detections(raw_dets, fH, fW, fg_mask_f)
    assert len(fused) == 5, f"Expected 5 fused instances, got {len(fused)}: {[(d['class_name'], d['source'], d['size_tier']) for d in fused]}"

    # Verify sorting by score descending and inst_id 0..N-1
    assert [d["inst_id"] for d in fused] == [0, 1, 2, 3, 4]
    scores_out = [d["score"] for d in fused]
    assert scores_out == sorted(scores_out, reverse=True)

    by_cls = {d["class_name"]: d for d in fused}
    assert by_cls["obj_type_bg"]["source"] == "global"
    assert by_cls["obj_type_bg"]["size_tier"] == "large"
    # Alpha clipping: bg leaked to (20,20,780,580), must be clipped tightly to (60,40,740,560)
    assert by_cls["obj_type_bg"]["box_xyxy"] == (60, 40, 740, 560)
    bx1, by1, bx2, by2 = by_cls["obj_type_bg"]["box_xyxy"]
    full_bg = np.zeros((fH, fW), dtype=bool)
    full_bg[by1:by2, bx1:bx2] = by_cls["obj_type_bg"]["mask_crop"]
    assert not np.any(full_bg & ~fg_mask_f), "Zero pixels may leak outside fg_mask"

    # Small object on top of huge background NOT swallowed!
    assert "obj_type_small" in by_cls
    assert by_cls["obj_type_small"]["source"] == "both"
    assert set(by_cls["obj_type_small"]["tile_ids"]) == {"tile_r0_c0", "global"}
    assert by_cls["obj_type_small"]["size_tier"] == "small"

    # Medium object detected in tile_r0_c1 with tile_r0_c0 cut sliver suppressed
    assert by_cls["obj_type_med"]["source"] == "tile_only"
    assert by_cls["obj_type_med"]["size_tier"] == "medium"
    assert by_cls["obj_type_med"]["box_xyxy"] == (seam_l_x1 + 18, 100, seam_l_x1 + 138, 220)

    # Overlapping tile-only object merged across tile_r0_c0 & tile_r0_c1
    assert by_cls["obj_type_overlap"]["source"] == "tile_only"
    assert set(by_cls["obj_type_overlap"]["tile_ids"]) == {"tile_r0_c0", "tile_r0_c1"}

    # Large second object
    assert by_cls["obj_type_large_b"]["source"] == "global"
    assert by_cls["obj_type_large_b"]["size_tier"] == "large"

    # Also verify fallback behavior when raw_dets omit tile_crop_xyxy
    raw_dets_no_crop = [
        {k: v for k, v in d.items() if k != "tile_crop_xyxy"} for d in raw_dets
    ]
    fused_no_crop = fuse_multiscale_detections(raw_dets_no_crop, fH, fW, fg_mask_f)
    assert len(fused_no_crop) == 5

    # Priority map exact values {0, 100, 160, 255}
    prio = build_generic_priority_map(fH, fW, fg_mask_f, fused)
    assert prio.dtype == np.uint8 and prio.shape == (fH, fW)
    assert set(np.unique(prio).tolist()) == {0, 100, 160, 255}
    assert prio[0, 0] == 0
    assert prio[45, 65] == 100
    assert prio[150, seam_l_x1 + 50] == 160
    assert prio[165, 185] == 255
    print("  [PASS] 3-6. Fusion (slivers, small-on-huge, clipping, provenance, priority map)")

    # 7. Lossless .npz save/load roundtrip (N > 0 and N == 0)
    expected_keys = {
        "height",
        "width",
        "fg_mask_packed",
        "inst_masks_packed",
        "boxes_xyxy",
        "scores",
        "class_ids",
        "class_names",
        "area_px",
        "area_frac",
        "size_tiers",
        "sources",
    }
    packed_len = (fH * fW + 7) // 8

    with tempfile.TemporaryDirectory() as tmpdir:
        npz_pos = os.path.join(tmpdir, "test_pos.npz")
        save_view_masks_npz(npz_pos, fH, fW, fg_mask_f, fused)
        with np.load(npz_pos, allow_pickle=False) as raw_npz:
            assert set(raw_npz.files) == expected_keys
            assert raw_npz["inst_masks_packed"].shape == (len(fused), packed_len)
            assert raw_npz["inst_masks_packed"].dtype == np.uint8

        loaded_pos = load_view_masks_npz(npz_pos)
        assert loaded_pos["height"] == fH and loaded_pos["width"] == fW
        assert loaded_pos["fg_mask"].dtype == bool and loaded_pos["fg_mask"].shape == (fH, fW)
        assert np.array_equal(loaded_pos["fg_mask"], fg_mask_f)
        assert loaded_pos["inst_masks"].dtype == bool
        assert loaded_pos["inst_masks"].shape == (len(fused), fH, fW)
        for idx, det in enumerate(fused):
            x1, y1, x2, y2 = det["box_xyxy"]
            exp_full = np.zeros((fH, fW), dtype=bool)
            exp_full[y1:y2, x1:x2] = det["mask_crop"]
            assert np.array_equal(loaded_pos["inst_masks"][idx], exp_full)
            assert tuple(int(v) for v in loaded_pos["boxes_xyxy"][idx]) == det["box_xyxy"]
            assert math.isclose(float(loaded_pos["scores"][idx]), det["score"], rel_tol=1e-6)
            assert int(loaded_pos["class_ids"][idx]) == det["class_id"]
            assert str(loaded_pos["class_names"][idx]) == det["class_name"]
            assert int(loaded_pos["area_px"][idx]) == det["area_px"]
            assert math.isclose(float(loaded_pos["area_frac"][idx]), det["area_frac"], rel_tol=1e-6)
            assert str(loaded_pos["size_tiers"][idx]) == det["size_tier"]
            assert str(loaded_pos["sources"][idx]) == det["source"]

        # N == 0 case
        npz_zero = os.path.join(tmpdir, "test_zero.npz")
        save_view_masks_npz(npz_zero, fH, fW, fg_mask_f, [])
        with np.load(npz_zero, allow_pickle=False) as raw_npz_0:
            assert set(raw_npz_0.files) == expected_keys
            assert raw_npz_0["inst_masks_packed"].shape == (0, packed_len)
            assert raw_npz_0["boxes_xyxy"].shape == (0, 4)

        loaded_zero = load_view_masks_npz(npz_zero)
        assert np.array_equal(loaded_zero["fg_mask"], fg_mask_f)
        assert loaded_zero["inst_masks"].shape == (0, fH, fW)
        assert loaded_zero["inst_masks"].dtype == bool
        assert len(loaded_zero["scores"]) == 0
    print("  [PASS] 7. Lossless .npz save/load roundtrip (N > 0 and N == 0)")

    # 8. 6-crop center tile, max_area_frac filter, and unrelieved seam-stub drop
    tiles_6 = generate_multiscale_tiles(
        fH, fW, (60, 40, 740, 560), tile_grid=2, overlap=0.20, min_tile_px=128, include_center_tile=True
    )
    assert len(tiles_6) == 6 and tiles_6[-1]["tile_id"] == "tile_center"
    t6_map = {t["tile_id"]: t for t in tiles_6}
    cx1, cy1, cx2, cy2 = t6_map["tile_center"]["crop_xyxy"]
    assert cx1 < seam_r_x2 and cx2 > seam_l_x1 and cy1 < t_r0c0[3]

    # Build a flush cut stub on tile_r0_c0 right seam (x up to seam_r_x2, width=16) without complete counterpart
    stub_box = (seam_r_x2 - 16, 120, seam_r_x2, 160)
    stub_det = {
        "class_id": 0,
        "class_name": "object",
        "score": 0.90,
        "box_xyxy": stub_box,
        "mask_crop": np.ones((40, 16), dtype=bool),
        "tile_id": "tile_r0_c0",
        "scale": 1,
        "internal_cut_lrtb": t6_map["tile_r0_c0"]["internal_cut_lrtb"],
        "tile_crop_xyxy": t6_map["tile_r0_c0"]["crop_xyxy"],
    }
    # Build an un-cut object well inside tile_center + giant >45% bg object
    center_obj_box = (seam_r_x2 - 15, 250, seam_r_x2 + 15, 280)
    center_det = {
        "class_id": 0,
        "class_name": "object",
        "score": 0.85,
        "box_xyxy": center_obj_box,
        "mask_crop": np.ones((30, 30), dtype=bool),
        "tile_id": "tile_center",
        "scale": 1,
        "internal_cut_lrtb": t6_map["tile_center"]["internal_cut_lrtb"],
        "tile_crop_xyxy": t6_map["tile_center"]["crop_xyxy"],
    }
    giant_det = {
        "class_id": 0,
        "class_name": "object",
        "score": 0.95,
        "box_xyxy": (60, 40, 740, 560),
        "mask_crop": np.ones((520, 680), dtype=bool),
        "tile_id": "global",
        "scale": 0,
        "internal_cut_lrtb": (False, False, False, False),
        "tile_crop_xyxy": (0, 0, fW, fH),
    }
    fused_v2 = fuse_multiscale_detections(
        [giant_det, stub_det, center_det],
        fH,
        fW,
        fg_mask_f,
        max_area_frac=0.45,
        drop_unrelieved_seam_cuts=True,
    )
    assert len(fused_v2) == 1, f"Expected 1 clean object, got {len(fused_v2)}"
    assert fused_v2[0]["box_xyxy"] == center_obj_box
    print("  [PASS] 8. 6-crop center tile, max_area_frac<=0.45 & drop_unrelieved_seam_cuts")
    print("[self-test] ALL TESTS PASSED!")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generic multi-scale tiling, mask fusion, and NPZ I/O module."
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run built-in unit self-tests and exit.",
    )
    args = parser.parse_args()
    if args.self_test:
        _run_self_test()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
