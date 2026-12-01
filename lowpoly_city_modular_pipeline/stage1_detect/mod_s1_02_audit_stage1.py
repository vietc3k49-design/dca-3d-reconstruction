"""
Module S1-02: General-Purpose Stage-1 Detection, Tiled-Zoom Gain & Mask Integrity Audit.

Reads Stage-1 detection outputs (`detections_2d.json`, `stage1_summary.json`,
`masks_2d/*.npz`, `priority_maps/*.png`, `overlays/*.jpg`) alongside
`cameras_meta.json` and source RGBA images, verifies strict geometric, score,
bitmask-area, and zero-alpha-leak integrity, computes global vs 2x2 tiled-zoom
discovery analytics, and renders:
  1. `stage1_audit_report.json`
  2. `detect_audit_grid.png` (6 curated views: Global-Only vs Tiled-Zoom 2x2 Fused)
  3. `stage1_metrics_report.png` (4-panel 200-DPI analytics dashboard)

100% scene-agnostic: zero hardcoded object class names or scene-specific rules.
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import json
import math
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpecFromSubplotSpec
from matplotlib.patches import Patch
from PIL import Image, ImageDraw, ImageFont


DEFAULT_OUT_DIR = Path(
    r"c:\doan\colmap_sift\stage1_ryzen5_output\lowpoly_city_modular_pipeline\stage1_detect"
)
DEFAULT_META_JSON = Path(
    r"c:\doan\colmap_sift\stage1_ryzen5_output\lowpoly_city_modular_pipeline\capture_1536\cameras_meta.json"
)

GLOBAL_SOURCES = frozenset({"global", "both"})
TILE_ONLY_SOURCE = "tile_only"
STANDARD_SIZE_TIERS = ("small", "medium", "large")

# Dark dashboard palette
BG_FIG = "#0d1117"
BG_AX = "#161b22"
GRID_COL = "#30363d"
TXT_MAIN = "#e6edf3"
TXT_MUTED = "#8b949e"
COL_GLOBAL = "#3b82f6"
COL_TILE = "#00e5ff"
COL_FULL = "#3fb950"
COL_CLOSEUP = "#f78166"
COL_WARN = "#f59e0b"
COL_FAIL = "#ff7b72"


def _load_json(path: Path) -> Any:
    """Load and parse a UTF-8 JSON file."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing required JSON file: {path}")
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _try_import_tiling_fusion(out_dir: Path) -> Any | None:
    """Attempt to import `mod_s1_01_tiling_fusion` from local or out_dir path."""
    candidates = [Path(__file__).resolve().parent, out_dir]
    for cand in candidates:
        cand_str = str(cand)
        if cand.is_dir() and cand_str not in sys.path:
            sys.path.insert(0, cand_str)
    try:
        return importlib.import_module("mod_s1_01_tiling_fusion")
    except ImportError:
        return None


def _get_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a crisp TrueType font with safe cross-platform fallbacks."""
    paths = (
        [
            "C:/Windows/Fonts/segoeuib.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
        if bold
        else [
            "C:/Windows/Fonts/segoeui.ttf",
            "C:/Windows/Fonts/arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    )
    for fp in paths:
        if Path(fp).is_file():
            try:
                return ImageFont.truetype(fp, size=size)
            except OSError:
                pass
    return ImageFont.load_default()


def _hsv_palette_rgb(idx: int) -> tuple[int, int, int]:
    """Generate deterministic distinct RGB colors without hardcoding classes."""
    hue = int(((idx * 47 + 19) % 180))
    hsv = np.uint8([[[hue, 200, 235]]])
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return (int(bgr[2]), int(bgr[1]), int(bgr[0]))


def _normalize_source(raw_src: Any) -> str:
    """Normalize detection provenance into 'global', 'both', or 'tile_only'."""
    s = str(raw_src or "global").strip().lower()
    if s in ("global", "full", "global_only"):
        return "global"
    if s in ("both", "global+tile", "fused", "matched"):
        return "both"
    if s in ("tile_only", "tile", "zoom_only", "tiled_only"):
        return TILE_ONLY_SOURCE
    return s


def _infer_size_tier(inst: dict[str, Any], area_px: int, img_w: int, img_h: int) -> str:
    """Read explicit size tier or classify dynamically from relative pixel area."""
    for key in ("size_tier", "size_bucket", "size_class", "size"):
        val = inst.get(key)
        if isinstance(val, str) and val.strip().lower() in STANDARD_SIZE_TIERS:
            return val.strip().lower()
    total_px = max(1, img_w * img_h)
    frac = float(area_px) / float(total_px)
    if frac < 0.0025:
        return "small"
    if frac < 0.025:
        return "medium"
    return "large"


def _normalize_instance(inst: dict[str, Any], idx: int, img_w: int, img_h: int) -> dict[str, Any]:
    """Normalize a single detection dictionary across compatible Stage-1 schemas."""
    raw_box = inst.get("bbox", inst.get("box", inst.get("xyxy", inst.get("box_xyxy"))))
    bbox = list(raw_box) if isinstance(raw_box, (list, tuple)) else []

    raw_score = inst.get("score", inst.get("conf", inst.get("confidence", math.nan)))
    try:
        score = float(raw_score)
    except (TypeError, ValueError):
        score = math.nan

    class_name = str(
        inst.get("class_name", inst.get("label", inst.get("name", inst.get("category", "unknown"))))
    ).strip() or "unknown"

    raw_area = inst.get("area_px", inst.get("mask_area_px", inst.get("area")))
    try:
        area_px = int(round(float(raw_area))) if raw_area is not None else -1
    except (TypeError, ValueError):
        area_px = -1

    source = _normalize_source(inst.get("source", inst.get("origin", inst.get("det_source", "global"))))
    size_tier = _infer_size_tier(inst, max(0, area_px), img_w, img_h)

    raw_midx = inst.get("mask_index", inst.get("inst_idx", inst.get("idx", idx)))
    try:
        mask_index = int(raw_midx)
    except (TypeError, ValueError):
        mask_index = idx

    return {
        "bbox": bbox,
        "score": score,
        "class_name": class_name,
        "area_px": area_px,
        "source": source,
        "size_tier": size_tier,
        "mask_index": mask_index,
    }


def _normalize_detections_views(
    det_data: Any, frames: list[dict[str, Any]]
) -> tuple[list[dict[str, Any] | None], int]:
    """Align `detections_2d.json` entries to `cameras_meta.json` frames."""
    raw_views: list[dict[str, Any]] = []
    if isinstance(det_data, list):
        raw_views = [v for v in det_data if isinstance(v, dict)]
    elif isinstance(det_data, dict):
        for key in ("views", "frames", "results", "detections"):
            val = det_data.get(key)
            if isinstance(val, list):
                raw_views = [v for v in val if isinstance(v, dict)]
                break
        if not raw_views:
            # Map keyed by view index or filename
            for k, v in det_data.items():
                if isinstance(v, dict):
                    entry = dict(v)
                    if "view_index" not in entry and str(k).isdigit():
                        entry["view_index"] = int(k)
                    if "file" not in entry and not str(k).isdigit():
                        entry["file"] = str(k)
                    raw_views.append(entry)
                elif isinstance(v, list):
                    entry = {"instances": v}
                    if str(k).isdigit():
                        entry["view_index"] = int(k)
                    else:
                        entry["file"] = str(k)
                    raw_views.append(entry)
    else:
        raise ValueError("Unsupported detections_2d.json root type.")

    by_vidx: dict[int, dict[str, Any]] = {}
    by_file: dict[str, dict[str, Any]] = {}
    for item in raw_views:
        if "view_index" in item and item["view_index"] is not None:
            try:
                by_vidx[int(item["view_index"])] = item
            except (TypeError, ValueError):
                pass
        for fkey in ("file", "image", "image_name"):
            if item.get(fkey):
                by_file[Path(str(item[fkey])).name] = item

    aligned: list[dict[str, Any] | None] = []
    for pos, fr in enumerate(frames):
        vidx = int(fr.get("view_index", pos))
        fname = Path(str(fr.get("file", fr.get("file_path", f"view_{vidx:03d}.png")))).name
        match = by_vidx.get(vidx) or by_file.get(fname)
        if match is None and pos < len(raw_views) and "view_index" not in raw_views[pos]:
            match = raw_views[pos]
        aligned.append(match)
    return aligned, len(raw_views)


def _resolve_source_image(meta_path: Path, frame: dict[str, Any]) -> Path | None:
    """Locate original capture image for a frame."""
    base = meta_path.parent
    candidates: list[Path] = []
    if frame.get("file_path"):
        fp = Path(str(frame["file_path"]))
        candidates.append(fp if fp.is_absolute() else base / fp)
    if frame.get("file"):
        fn = Path(str(frame["file"]))
        candidates.append(base / "images" / fn.name)
        candidates.append(base / fn)
    for c in candidates:
        if c.is_file():
            return c
    return None


def _resolve_view_artifact(
    out_dir: Path,
    view_det: dict[str, Any] | None,
    frame: dict[str, Any],
    explicit_keys: tuple[str, ...],
    subdir: str,
    exts: tuple[str, ...],
) -> Path | None:
    """Locate a per-view output artifact (.npz, priority_map png, or overlay jpg)."""
    if view_det is not None:
        for key in explicit_keys:
            raw = view_det.get(key)
            if raw:
                p = Path(str(raw))
                if not p.is_absolute():
                    p = out_dir / p
                if p.is_file():
                    return p

    vidx = int(frame.get("view_index", 0))
    stem = Path(str(frame.get("file", f"view_{vidx:03d}"))).stem
    folder = out_dir / subdir
    if not folder.is_dir():
        return None

    for ext in exts:
        exact = folder / f"{stem}{ext}"
        if exact.is_file():
            return exact
    for ext in exts:
        prefix = folder / f"view_{vidx:03d}{ext}"
        if prefix.is_file():
            return prefix
    for ext in exts:
        matches = sorted(folder.glob(f"view_{vidx:03d}*{ext}"))
        if matches:
            return matches[0]
    return None


def _unpack_bool_2d(
    arr: np.ndarray, hw: tuple[int, int], bitorder: str = "big"
) -> np.ndarray:
    """Decode a 2D boolean mask from unpacked or np.packbits-encoded arrays."""
    h, w = hw
    if arr.ndim == 2 and arr.shape == (h, w):
        return arr.astype(bool, copy=False)
    if arr.ndim == 2 and arr.shape[0] == h and arr.dtype == np.uint8:
        unpacked = np.unpackbits(arr, axis=1, bitorder=bitorder)[:, :w]
        if unpacked.shape == (h, w):
            return unpacked.astype(bool, copy=False)
    if arr.ndim == 1 and arr.dtype == np.uint8:
        total = h * w
        if arr.size * 8 >= total:
            unpacked = np.unpackbits(arr, bitorder=bitorder)[:total]
            return unpacked.reshape(h, w).astype(bool, copy=False)
    if arr.size == h * w:
        return arr.reshape(h, w).astype(bool, copy=False)
    raise ValueError(f"Cannot decode 2D mask of shape {arr.shape} into {(h, w)}")


def _unpack_inst_masks(
    arr: np.ndarray,
    hw: tuple[int, int],
    n_inst: int | None,
    bitorder: str = "big",
) -> np.ndarray:
    """Decode (K, H, W) boolean instance masks from unpacked or bitpacked arrays."""
    h, w = hw
    if arr.ndim == 3 and arr.shape[1:] == (h, w):
        if n_inst is not None and arr.dtype == np.uint8 and arr.shape[0] != n_inst:
            # Bitpacked along instance axis: (ceil(K/8), H, W)
            if arr.shape[0] == math.ceil(n_inst / 8):
                unpacked = np.unpackbits(arr, axis=0, bitorder=bitorder)[:n_inst]
                return unpacked.astype(bool, copy=False)
        return arr.astype(bool, copy=False)

    if arr.ndim == 3 and arr.shape[1] == h and arr.dtype == np.uint8:
        # Bitpacked along width axis: (K, H, ceil(W/8))
        unpacked = np.unpackbits(arr, axis=2, bitorder=bitorder)[:, :, :w]
        return unpacked.astype(bool, copy=False)

    if arr.ndim == 2 and arr.dtype == np.uint8:
        if n_inst is not None and arr.shape[0] == n_inst and arr.shape[1] * 8 >= h * w:
            unpacked = np.unpackbits(arr, axis=1, bitorder=bitorder)[:, : h * w]
            return unpacked.reshape(n_inst, h, w).astype(bool, copy=False)
        if arr.shape == (h, w) and (n_inst is None or n_inst == 1):
            return arr.astype(bool, copy=False)[None, :, :]

    if arr.ndim == 2 and np.issubdtype(arr.dtype, np.unsignedinteger) and arr.shape == (h, w):
        if n_inst is not None and 0 < n_inst <= arr.dtype.itemsize * 8:
            shifts = np.arange(n_inst, dtype=arr.dtype)[:, None, None]
            return ((arr[None, :, :] >> shifts) & 1).astype(bool)

    if arr.ndim == 1 and arr.dtype == np.uint8 and n_inst is not None:
        if n_inst == 0:
            return np.zeros((0, h, w), dtype=bool)
        total = n_inst * h * w
        if arr.size * 8 >= total:
            unpacked = np.unpackbits(arr, bitorder=bitorder)[:total]
            return unpacked.reshape(n_inst, h, w).astype(bool, copy=False)

    raise ValueError(
        f"Cannot decode instance masks of shape {arr.shape}, dtype={arr.dtype} "
        f"into (K={n_inst}, H={h}, W={w})"
    )


def _try_fusion_loader(
    fusion_mod: Any | None, npz_path: Path, expected_hw: tuple[int, int], expected_k: int | None
) -> tuple[np.ndarray, np.ndarray] | None:
    """Use `mod_s1_01_tiling_fusion` mask loader if available and compatible."""
    if fusion_mod is None:
        return None
    for fn_name in (
        "load_view_masks_npz",
        "load_masks_npz",
        "unpack_view_masks_npz",
        "load_bitmasks_npz",
    ):
        fn = getattr(fusion_mod, fn_name, None)
        if not callable(fn):
            continue
        try:
            res = fn(npz_path)
            if isinstance(res, dict):
                fg = np.asarray(res["fg_mask"], dtype=bool)
                inst = np.asarray(res["inst_masks"], dtype=bool)
            elif isinstance(res, tuple) and len(res) >= 2:
                fg = np.asarray(res[0], dtype=bool)
                inst = np.asarray(res[1], dtype=bool)
            else:
                continue
            if fg.shape == expected_hw and (expected_k is None or inst.shape[0] == expected_k):
                return fg, inst
        except Exception:
            continue
    return None


def load_view_npz_masks(
    npz_path: Path,
    expected_hw: tuple[int, int],
    expected_k: int | None = None,
    fusion_mod: Any | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Load `fg_mask` (H, W) and `inst_masks` (K, H, W) from a Stage-1 `.npz` archive."""
    from_fusion = _try_fusion_loader(fusion_mod, npz_path, expected_hw, expected_k)
    if from_fusion is not None:
        return from_fusion

    with np.load(npz_path, allow_pickle=False) as data:
        keys = set(data.files)
        bitorder = "big"
        if "bitorder" in keys:
            raw_bo = data["bitorder"]
            bitorder = str(raw_bo.item() if raw_bo.ndim == 0 else raw_bo[0])

        hw = expected_hw
        for shape_key in ("hw", "img_hw", "image_hw", "shape"):
            if shape_key in keys:
                s_arr = np.asarray(data[shape_key]).ravel()
                if s_arr.size >= 2:
                    hw = (int(s_arr[0]), int(s_arr[1]))
                    break

        n_inst = expected_k
        for k_key in ("n_inst", "num_instances", "k", "K"):
            if k_key in keys:
                n_inst = int(np.asarray(data[k_key]).item())
                break

        fg_arr: np.ndarray | None = None
        for fg_key in ("fg_mask", "fg_mask_packed", "fg_packed", "fg"):
            if fg_key in keys:
                fg_arr = np.asarray(data[fg_key])
                break
        if fg_arr is None:
            raise KeyError(f"{npz_path.name} missing fg_mask (keys={sorted(keys)})")
        fg_mask = _unpack_bool_2d(fg_arr, hw, bitorder=bitorder)

        inst_arr: np.ndarray | None = None
        for inst_key in (
            "inst_masks",
            "inst_masks_packed",
            "masks_packed",
            "inst_packed",
            "masks",
        ):
            if inst_key in keys:
                inst_arr = np.asarray(data[inst_key])
                break

        if inst_arr is None:
            if n_inst == 0:
                return fg_mask, np.zeros((0, hw[0], hw[1]), dtype=bool)
            raise KeyError(f"{npz_path.name} missing inst_masks (keys={sorted(keys)})")

        if inst_arr.size == 0 and (n_inst is None or n_inst == 0):
            return fg_mask, np.zeros((0, hw[0], hw[1]), dtype=bool)

        inst_masks = _unpack_inst_masks(inst_arr, hw, n_inst=n_inst, bitorder=bitorder)
        return fg_mask, inst_masks


def _verify_image_readable(img_path: Path) -> tuple[bool, tuple[int, int] | None]:
    """Confirm an image file exists, decodes cleanly, and return (W, H)."""
    try:
        with Image.open(img_path) as im:
            im.load()
            return True, im.size
    except Exception:
        return False, None


def _select_curated_views(per_view: list[dict[str, Any]], count: int = 6) -> list[dict[str, Any]]:
    """Select 3 full views and 3 close-up views with richest tile_only/small discoveries."""
    full_cands = [v for v in per_view if v["is_full_view"] and v.get("npz_path") and v.get("src_path")]
    close_cands = [v for v in per_view if (not v["is_full_view"]) and v.get("npz_path") and v.get("src_path")]

    def rank_key(v: dict[str, Any]) -> tuple[int, int, int, int]:
        return (
            int(v["tile_only_count"]),
            int(v["small_count"]),
            int(v["total_instances"]),
            -int(v["view_index"]),
        )

    full_sorted = sorted(full_cands, key=rank_key, reverse=True)
    close_sorted = sorted(close_cands, key=rank_key, reverse=True)

    half = count // 2
    chosen: list[dict[str, Any]] = full_sorted[:half] + close_sorted[: (count - half)]
    chosen_ids = {v["view_index"] for v in chosen}

    if len(chosen) < count:
        remainder = sorted(
            [v for v in per_view if v["view_index"] not in chosen_ids and v.get("npz_path") and v.get("src_path")],
            key=rank_key,
            reverse=True,
        )
        chosen.extend(remainder[: count - len(chosen)])

    return sorted(chosen, key=lambda v: (not v["is_full_view"], v["view_index"]))


def _composite_studio_bgr(src_path: Path) -> np.ndarray:
    """Load source image (RGBA or RGB) onto a clean dark studio BGR canvas."""
    with Image.open(src_path) as im:
        rgba = np.asarray(im.convert("RGBA"), dtype=np.uint8)
    rgb = rgba[:, :, :3].astype(np.float32)
    alpha = rgba[:, :, 3:4].astype(np.float32) / 255.0
    bg = np.array([18.0, 22.0, 29.0], dtype=np.float32)[None, None, :]
    comp_rgb = np.clip(rgb * alpha + bg * (1.0 - alpha), 0, 255).astype(np.uint8)
    return cv2.cvtColor(comp_rgb, cv2.COLOR_RGB2BGR)


def _render_mask_panel(
    base_bgr: np.ndarray,
    inst_masks: np.ndarray,
    instances: list[dict[str, Any]],
    mode: str,
    panel_size: int = 440,
) -> np.ndarray:
    """Render either Global-Only or Tiled-Zoom 2x2 Fused panel from `.npz` masks."""
    h, w = base_bgr.shape[:2]
    canvas = base_bgr.copy()
    overlay = canvas.copy()

    selected: list[tuple[int, dict[str, Any]]] = []
    for idx, inst in enumerate(instances):
        src = inst["source"]
        if mode == "global_only" and src not in GLOBAL_SOURCES:
            continue
        m_idx = inst["mask_index"]
        if 0 <= m_idx < inst_masks.shape[0]:
            selected.append((idx, inst))

    # Non-stacking fill buffers against base_bgr so overlapping masks never saturate opaque cyan
    ordered = sorted(selected, key=lambda pair: pair[1]["source"] == TILE_ONLY_SOURCE)
    global_color_sum = np.zeros((h, w, 3), dtype=np.float32)
    global_count = np.zeros((h, w), dtype=np.float32)
    tile_only_union = np.zeros((h, w), dtype=bool)

    for idx, inst in ordered:
        mask = inst_masks[inst["mask_index"]]
        if not np.any(mask):
            continue
        if mode == "fused" and inst["source"] == TILE_ONLY_SOURCE:
            tile_only_union |= mask
        else:
            r, g, b = _hsv_palette_rgb(idx)
            global_color_sum[mask] += np.array((b, g, r), dtype=np.float32)
            global_count[mask] += 1.0

    overlay_f = canvas.astype(np.float32)
    has_global = global_count > 0
    if np.any(has_global):
        avg_global_col = global_color_sum[has_global] / global_count[has_global, None]
        g_alpha = 0.18
        overlay_f[has_global] = (
            overlay_f[has_global] * (1.0 - g_alpha) + avg_global_col * g_alpha
        )

    if mode == "fused" and np.any(tile_only_union):
        cyan_col = np.array((255.0, 245.0, 0.0), dtype=np.float32)
        c_alpha = 0.22
        overlay_f[tile_only_union] = (
            overlay_f[tile_only_union] * (1.0 - c_alpha) + cyan_col * c_alpha
        )

    canvas = np.clip(overlay_f, 0.0, 255.0).astype(np.uint8)
    scale = float(panel_size) / float(max(h, w))
    if (h, w) != (panel_size, panel_size):
        canvas = cv2.resize(canvas, (panel_size, panel_size), interpolation=cv2.INTER_AREA)

    sx = float(panel_size) / float(w)
    sy = float(panel_size) / float(h)

    # Draw sharp contours and bounding boxes at display resolution
    for idx, inst in ordered:
        mask = inst_masks[inst["mask_index"]]
        if not np.any(mask):
            continue
        mask_u8 = mask.astype(np.uint8) * 255
        if (h, w) != (panel_size, panel_size):
            mask_u8 = cv2.resize(mask_u8, (panel_size, panel_size), interpolation=cv2.INTER_NEAREST)

        is_tile_only = mode == "fused" and inst["source"] == TILE_ONLY_SOURCE
        if is_tile_only:
            bgr_col = (255, 245, 0)  # Bright cyan
            contour_thick = 2
            box_thick = 1
        else:
            r, g, b = _hsv_palette_rgb(idx)
            bgr_col = (b, g, r)
            contour_thick = 1
            box_thick = 1

        contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            cv2.drawContours(canvas, contours, -1, bgr_col, contour_thick, lineType=cv2.LINE_AA)

        box = inst["bbox"]
        if len(box) == 4 and all(math.isfinite(float(c)) for c in box):
            x1 = int(round(float(box[0]) * sx))
            y1 = int(round(float(box[1]) * sy))
            x2 = int(round(float(box[2]) * sx))
            y2 = int(round(float(box[3]) * sy))
            cv2.rectangle(canvas, (x1, y1), (x2, y2), bgr_col, box_thick, lineType=cv2.LINE_AA)

    # Add concise labels for top tile_only or top detections without clutter
    pil_img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)
    font_tag = _get_font(11, bold=True)
    label_candidates = (
        [p for p in ordered if p[1]["source"] == TILE_ONLY_SOURCE]
        if mode == "fused"
        else list(ordered)
    )
    if mode == "fused" and len(label_candidates) < 6:
        label_candidates = list(ordered)
    label_candidates = sorted(label_candidates, key=lambda p: float(p[1]["score"]), reverse=True)[:8]

    placed_rects: list[tuple[int, int, int, int]] = []
    for _, inst in label_candidates:
        box = inst["bbox"]
        if len(box) != 4:
            continue
        x1 = max(2, min(panel_size - 70, int(round(float(box[0]) * sx))))
        y1 = max(2, min(panel_size - 16, int(round(float(box[1]) * sy)) - 15))
        tag = f"{inst['class_name'][:14]} {inst['score']:.2f}"
        tw = int(draw.textlength(tag, font=font_tag)) + 6
        th = 14
        rect = (x1, y1, x1 + tw, y1 + th)
        if any(
            not (rect[2] < pr[0] or rect[0] > pr[2] or rect[3] < pr[1] or rect[1] > pr[3])
            for pr in placed_rects
        ):
            continue
        placed_rects.append(rect)
        is_tile_only = mode == "fused" and inst["source"] == TILE_ONLY_SOURCE
        bg_pill = (0, 185, 220) if is_tile_only else (30, 38, 50)
        txt_col = (10, 14, 20) if is_tile_only else (230, 237, 243)
        draw.rectangle(rect, fill=bg_pill)
        draw.text((x1 + 3, y1 + 1), tag, font=font_tag, fill=txt_col)

    return cv2.cvtColor(np.asarray(pil_img, dtype=np.uint8), cv2.COLOR_RGB2BGR)


def render_detect_audit_grid(
    out_png: Path,
    curated_views: list[dict[str, Any]],
    fusion_mod: Any | None,
    zoom_gain: dict[str, Any],
    passed: bool,
) -> None:
    """Render `detect_audit_grid.png` comparing Global-Only vs Tiled-Zoom 2x2 Fused."""
    if not curated_views:
        raise ValueError("No curated views available to render detect_audit_grid.png")

    panel_sz = 430
    pair_gap = 10
    col_gap = 26
    row_gap = 24
    margin_x = 28
    header_h = 84
    pair_banner_h = 34
    sublabel_h = 22
    footer_pad = 24

    pair_w = panel_sz * 2 + pair_gap
    pair_h = pair_banner_h + sublabel_h + panel_sz
    cols = 2 if len(curated_views) > 1 else 1
    rows = math.ceil(len(curated_views) / cols)

    canvas_w = margin_x * 2 + cols * pair_w + max(0, cols - 1) * col_gap
    canvas_h = header_h + rows * pair_h + max(0, rows - 1) * row_gap + footer_pad

    canvas = Image.new("RGB", (canvas_w, canvas_h), (13, 17, 23))
    draw = ImageDraw.Draw(canvas)

    font_title = _get_font(23, bold=True)
    font_sub = _get_font(14, bold=False)
    font_banner = _get_font(14, bold=True)
    font_panel = _get_font(12, bold=True)

    status_txt = "PASS" if passed else "FAIL"
    status_col = (63, 185, 80) if passed else (255, 123, 114)
    draw.text(
        (margin_x, 16),
        "Stage-1 Prompt-Free Detection Audit: Global-Only vs Tiled-Zoom 2x2 Fused",
        font=font_title,
        fill=(230, 237, 243),
    )
    draw.text(
        (margin_x, 48),
        f"Global/Both: {zoom_gain['global_or_both']}  |  "
        f"Tile-Only New: +{zoom_gain['tile_only']} (+{zoom_gain['zoom_tile_gain_pct']:.1f}% gain)  |  "
        f"Small-Object Gain: +{zoom_gain['small_tile_only']} (+{zoom_gain['small_zoom_tile_gain_pct']:.1f}%)  |  "
        f"Cyan = Tile-Only Discovery",
        font=font_sub,
        fill=(139, 148, 158),
    )
    badge_w = 100
    draw.rounded_rectangle(
        (canvas_w - margin_x - badge_w, 18, canvas_w - margin_x, 54),
        radius=8,
        fill=(22, 27, 34),
        outline=status_col,
        width=2,
    )
    draw.text(
        (canvas_w - margin_x - badge_w + 26, 26),
        status_txt,
        font=font_title,
        fill=status_col,
    )

    for idx_v, v in enumerate(curated_views):
        r_idx = idx_v // cols
        c_idx = idx_v % cols
        x0 = margin_x + c_idx * (pair_w + col_gap)
        y0 = header_h + r_idx * (pair_h + row_gap)

        # Pair card border
        draw.rounded_rectangle(
            (x0 - 4, y0 - 4, x0 + pair_w + 4, y0 + pair_h + 4),
            radius=8,
            fill=(22, 27, 34),
            outline=(48, 54, 61),
            width=1,
        )

        view_tag = "Full View" if v["is_full_view"] else "Close-Up"
        banner_txt = (
            f"View #{v['view_index']:03d} | {v['group']} ({view_tag}) | "
            f"Global: {v['global_or_both_count']} -> Fused: {v['total_instances']} "
            f"(+{v['tile_only_count']} tile_only)"
        )
        draw.text((x0 + 8, y0 + 8), banner_txt, font=font_banner, fill=(230, 237, 243))

        sub_y = y0 + pair_banner_h
        draw.text(
            (x0 + 8, sub_y + 2),
            f"Global-Only ({v['global_or_both_count']} masks)",
            font=font_panel,
            fill=(88, 166, 255),
        )
        draw.text(
            (x0 + panel_sz + pair_gap + 8, sub_y + 2),
            f"Tiled-Zoom 2x2 Fused ({v['total_instances']} masks, +{v['tile_only_count']} cyan)",
            font=font_panel,
            fill=(0, 245, 255),
        )

        src_bgr = _composite_studio_bgr(Path(v["src_path"]))
        h, w = src_bgr.shape[:2]
        _, inst_masks = load_view_npz_masks(
            Path(v["npz_path"]),
            expected_hw=(h, w),
            expected_k=len(v["instances"]),
            fusion_mod=fusion_mod,
        )

        left_bgr = _render_mask_panel(
            src_bgr, inst_masks, v["instances"], mode="global_only", panel_size=panel_sz
        )
        right_bgr = _render_mask_panel(
            src_bgr, inst_masks, v["instances"], mode="fused", panel_size=panel_sz
        )

        left_pil = Image.fromarray(cv2.cvtColor(left_bgr, cv2.COLOR_BGR2RGB))
        right_pil = Image.fromarray(cv2.cvtColor(right_bgr, cv2.COLOR_BGR2RGB))

        panel_y = sub_y + sublabel_h
        canvas.paste(left_pil, (x0, panel_y))
        canvas.paste(right_pil, (x0 + panel_sz + pair_gap, panel_y))

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png, format="PNG")


def _style_axis(ax: plt.Axes) -> None:
    """Apply consistent dark theme styling to a Matplotlib Axes."""
    ax.set_facecolor(BG_AX)
    ax.tick_params(colors=TXT_MAIN, labelsize=9)
    ax.xaxis.label.set_color(TXT_MAIN)
    ax.yaxis.label.set_color(TXT_MAIN)
    ax.title.set_color(TXT_MAIN)
    for spine in ax.spines.values():
        spine.set_color(GRID_COL)
    ax.grid(True, linestyle="--", alpha=0.35, color=GRID_COL)
    ax.set_axisbelow(True)


def render_metrics_report(
    out_png: Path,
    report: dict[str, Any],
) -> None:
    """Render the 4-panel 200-DPI `stage1_metrics_report.png` figure."""
    fig = plt.figure(figsize=(18.5, 11.5), dpi=200, facecolor=BG_FIG)
    gs = fig.add_gridspec(2, 2, left=0.06, right=0.97, top=0.88, bottom=0.07, wspace=0.22, hspace=0.30)

    # Panel 1: Global vs Tiled-Zoom Discovery Breakdown by Size Tier
    ax1 = fig.add_subplot(gs[0, 0])
    _style_axis(ax1)
    size_bd = report["size_breakdown"]
    tiers = [t for t in STANDARD_SIZE_TIERS if t in size_bd] or list(size_bd.keys())
    g_vals = np.array([size_bd[t]["global_or_both"] for t in tiers], dtype=float)
    t_vals = np.array([size_bd[t]["tile_only"] for t in tiers], dtype=float)
    x = np.arange(len(tiers))

    ax1.bar(x, g_vals, width=0.52, color=COL_GLOBAL, label="Global / Both", edgecolor=BG_FIG)
    ax1.bar(
        x,
        t_vals,
        width=0.52,
        bottom=g_vals,
        color=COL_TILE,
        label="Tile-Only (2x2 Zoom Gain)",
        edgecolor=BG_FIG,
    )
    max_y1 = max(1.0, float(np.max(g_vals + t_vals)) if len(x) else 1.0)
    ax1.set_ylim(0, max_y1 * 1.24)
    for idx_t, (gv, tv) in enumerate(zip(g_vals, t_vals)):
        tot = gv + tv
        gain_pct = (tv / gv * 100.0) if gv > 0 else (100.0 if tv > 0 else 0.0)
        ax1.text(
            idx_t,
            tot + max_y1 * 0.025,
            f"{int(tot)} (+{int(tv)} / +{gain_pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color=TXT_MAIN,
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels([t.capitalize() for t in tiers], fontsize=10, fontweight="bold")
    ax1.set_ylabel("Detected Instances")
    ax1.set_title("1. Global vs Tiled-Zoom Discovery by Size Tier", fontsize=12, fontweight="bold", pad=10)
    ax1.legend(loc="upper right", facecolor=BG_FIG, edgecolor=GRID_COL, labelcolor=TXT_MAIN, fontsize=8.8)

    # Panel 2: Top 15 Prompt-Free Discovered Classes
    ax2 = fig.add_subplot(gs[0, 1])
    _style_axis(ax2)
    top_cls = report["top_discovered_classes"][:15]
    if top_cls:
        rev_cls = list(reversed(top_cls))
        names = [c["class_name"] for c in rev_cls]
        cls_g = np.array([c["global_or_both_count"] for c in rev_cls], dtype=float)
        cls_t = np.array([c["tile_only_count"] for c in rev_cls], dtype=float)
        y2 = np.arange(len(names))
        ax2.barh(y2, cls_g, color=COL_GLOBAL, label="Global / Both", height=0.68)
        ax2.barh(y2, cls_t, left=cls_g, color=COL_TILE, label="Tile-Only", height=0.68)
        max_x2 = max(1.0, float(np.max(cls_g + cls_t)))
        ax2.set_xlim(0, max_x2 * 1.18)
        for idx_c, (gv, tv) in enumerate(zip(cls_g, cls_t)):
            tot = int(gv + tv)
            ax2.text(
                tot + max_x2 * 0.015,
                idx_c,
                f"{tot}",
                va="center",
                ha="left",
                fontsize=8.2,
                color=TXT_MAIN,
            )
        ax2.set_yticks(y2)
        ax2.set_yticklabels(names, fontsize=8.8)
    else:
        ax2.text(0.5, 0.5, "No classes detected", ha="center", va="center", color=TXT_MUTED)
    ax2.set_xlabel("Instance Count")
    ax2.set_title("2. Top 15 Prompt-Free Discovered Classes", fontsize=12, fontweight="bold", pad=10)
    ax2.legend(loc="lower right", facecolor=BG_FIG, edgecolor=GRID_COL, labelcolor=TXT_MAIN, fontsize=8.5)

    # Panel 3: Instances per View (0..N-1), stacked global/both + tile_only, shaded Full vs Close-up
    ax3 = fig.add_subplot(gs[1, 0])
    _style_axis(ax3)
    per_view = report["per_view"]
    vx = np.array([v["view_index"] for v in per_view], dtype=int)
    vg = np.array([v["global_or_both_count"] for v in per_view], dtype=float)
    vt = np.array([v["tile_only_count"] for v in per_view], dtype=float)
    is_full = [bool(v["is_full_view"]) for v in per_view]

    for idx_v, full_flag in enumerate(is_full):
        xv = vx[idx_v]
        if not full_flag:
            ax3.axvspan(xv - 0.5, xv + 0.5, color=COL_CLOSEUP, alpha=0.14, zorder=0)
        else:
            ax3.axvspan(xv - 0.5, xv + 0.5, color=COL_FULL, alpha=0.05, zorder=0)

    ax3.bar(vx, vg, width=0.76, color=COL_GLOBAL, label="Global / Both", zorder=2)
    ax3.bar(vx, vt, width=0.76, bottom=vg, color=COL_TILE, label="Tile-Only", zorder=2)
    if len(vx):
        ax3.set_xlim(vx.min() - 0.8, vx.max() + 0.8)
        ax3.set_ylim(0, max(1.0, float(np.max(vg + vt)) * 1.18))
    ax3.set_xlabel("View Index")
    ax3.set_ylabel("Fused Instances")
    ax3.set_title("3. Instances per View (Shaded: Full vs Close-Up)", fontsize=12, fontweight="bold", pad=10)
    handles3 = [
        Patch(facecolor=COL_GLOBAL, label="Global / Both"),
        Patch(facecolor=COL_TILE, label="Tile-Only"),
        Patch(facecolor=COL_FULL, alpha=0.25, label="Full View"),
        Patch(facecolor=COL_CLOSEUP, alpha=0.35, label="Close-Up View"),
    ]
    ax3.legend(
        handles=handles3,
        loc="upper left",
        ncol=2,
        facecolor=BG_FIG,
        edgecolor=GRID_COL,
        labelcolor=TXT_MAIN,
        fontsize=8.2,
    )

    # Panel 4: Foreground Mask Coverage % vs Small-Instance Count scatter + marginal hist
    ax4 = fig.add_subplot(gs[1, 1])
    _style_axis(ax4)
    cov_arr = np.array([v["fg_covered_by_instances_pct"] for v in per_view], dtype=float)
    small_arr = np.array([v["small_count"] for v in per_view], dtype=float)
    full_mask = np.array(is_full, dtype=bool)

    if np.any(full_mask):
        ax4.scatter(
            cov_arr[full_mask],
            small_arr[full_mask],
            s=58,
            c=COL_FULL,
            marker="o",
            edgecolors="#0b1016",
            linewidths=0.7,
            alpha=0.9,
            label=f"Full Views (n={int(np.sum(full_mask))})",
            zorder=3,
        )
    if np.any(~full_mask):
        ax4.scatter(
            cov_arr[~full_mask],
            small_arr[~full_mask],
            s=78,
            c=COL_CLOSEUP,
            marker="D",
            edgecolors="#0b1016",
            linewidths=0.7,
            alpha=0.9,
            label=f"Close-Up Views (n={int(np.sum(~full_mask))})",
            zorder=4,
        )

    if len(cov_arr):
        med_cov = float(np.median(cov_arr))
        med_sml = float(np.median(small_arr))
        ax4.axvline(med_cov, color=TXT_MUTED, linestyle=":", linewidth=1.1, alpha=0.8)
        ax4.axhline(med_sml, color=TXT_MUTED, linestyle=":", linewidth=1.1, alpha=0.8)
        ax4.set_xlim(max(0.0, float(np.min(cov_arr)) - 5.0), min(105.0, float(np.max(cov_arr)) + 6.0))
        ax4.set_ylim(-0.5, max(2.0, float(np.max(small_arr)) * 1.32))

        # Inset histogram of FG Coverage % for compact dual scatter/hist view
        sub_ax = ax4.inset_axes([0.62, 0.62, 0.35, 0.33])
        sub_ax.set_facecolor(BG_FIG)
        sub_ax.hist(
            cov_arr,
            bins=min(12, max(5, len(cov_arr) // 3)),
            color=COL_TILE,
            alpha=0.75,
            edgecolor=BG_FIG,
        )
        sub_ax.set_title("FG Cov % Hist", fontsize=7.8, color=TXT_MAIN, pad=2)
        sub_ax.tick_params(colors=TXT_MUTED, labelsize=7)
        for sp in sub_ax.spines.values():
            sp.set_color(GRID_COL)

    ax4.set_xlabel("Foreground Covered by Instances (%)")
    ax4.set_ylabel("Small-Instance Count")
    ax4.set_title("4. FG Coverage % vs Small-Instance Count", fontsize=12, fontweight="bold", pad=10)
    ax4.legend(loc="upper left", facecolor=BG_FIG, edgecolor=GRID_COL, labelcolor=TXT_MAIN, fontsize=8.4)

    integrity = report["integrity"]
    zg = report["zoom_tile_gain"]
    status_str = "PASS" if report["passed"] else "FAIL"
    status_col = COL_FULL if report["passed"] else COL_FAIL
    fig.suptitle(
        f"Stage-1 Prompt-Free Detection & Tiled-Zoom Audit  |  "
        f"Views: {integrity['views_count']}/{integrity['expected_views']}  |  "
        f"Instances: {zg['total_instances']} (+{zg['tile_only']} tile_only, +{zg['zoom_tile_gain_pct']:.1f}% gain)  |  "
        f"Status: {status_str}",
        fontsize=14,
        fontweight="bold",
        color=TXT_MAIN,
        y=0.96,
    )
    fig.text(
        0.5,
        0.922,
        f"Alpha Leak Pixels: {integrity['alpha_leak_pixels']}  |  "
        f"OOB/Invalid Boxes: {integrity['oob_or_invalid_boxes']}  |  "
        f"Bad Scores: {integrity['nan_or_bad_scores']}  |  "
        f"Area Mismatches: {integrity['area_mismatch_count']}  |  "
        f"Discovered Classes: {len(report['top_discovered_classes'])}+",
        ha="center",
        va="center",
        fontsize=10,
        color=status_col,
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200, facecolor=BG_FIG)
    plt.close(fig)


def run_audit(out_dir: Path, meta_json: Path, render_visuals: bool = True) -> dict[str, Any]:
    """Run full Stage-1 integrity + zoom-gain audit and generate JSON & PNG reports."""
    out_dir = Path(out_dir)
    meta_json = Path(meta_json)

    meta = _load_json(meta_json)
    frames: list[dict[str, Any]] = meta.get("frames", [])
    if not isinstance(frames, list) or not frames:
        raise ValueError(f"cameras_meta.json contains no frames: {meta_json}")

    det_path = out_dir / "detections_2d.json"
    summary_path = out_dir / "stage1_summary.json"
    det_data = _load_json(det_path)

    summary_valid = False
    summary_data: dict[str, Any] = {}
    issues: list[str] = []
    if summary_path.is_file():
        try:
            loaded_summary = _load_json(summary_path)
            if isinstance(loaded_summary, dict):
                summary_data = loaded_summary
                summary_valid = True
            else:
                issues.append("stage1_summary.json is not a JSON object.")
        except Exception as exc:
            issues.append(f"Failed to read stage1_summary.json: {exc}")
    else:
        issues.append(f"Missing stage1_summary.json at {summary_path}")

    expected_views = int(len(frames))
    aligned_views, raw_det_view_count = _normalize_detections_views(det_data, frames)
    views_count = sum(1 for v in aligned_views if v is not None)
    if views_count != expected_views:
        issues.append(f"Matched views {views_count} != expected_views {expected_views}")
    if raw_det_view_count != expected_views:
        issues.append(
            f"detections_2d.json view entries ({raw_det_view_count}) != expected_views ({expected_views})"
        )
    if summary_valid:
        for s_key in ("views_count", "num_views", "total_views"):
            if s_key in summary_data and summary_data[s_key] is not None:
                if int(summary_data[s_key]) != expected_views:
                    issues.append(
                        f"stage1_summary.json {s_key}={summary_data[s_key]} != {expected_views}"
                    )
                break

    fusion_mod = _try_import_tiling_fusion(out_dir)

    missing_or_unreadable_files = 0
    oob_or_invalid_boxes = 0
    nan_or_bad_scores = 0
    alpha_leak_pixels = 0
    fg_alpha_leak_pixels = 0
    inst_alpha_leak_pixels = 0
    area_mismatch_count = 0
    mask_count_mismatch = 0

    total_instances = 0
    global_or_both_total = 0
    tile_only_total = 0
    small_total = 0
    small_global_or_both = 0
    small_tile_only = 0

    size_stats: dict[str, dict[str, int]] = {
        t: {"count": 0, "global_or_both": 0, "tile_only": 0} for t in STANDARD_SIZE_TIERS
    }
    class_stats: dict[str, dict[str, Any]] = {}
    group_acc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    view_type_acc: dict[str, list[dict[str, Any]]] = {"full_views": [], "closeup_views": []}
    per_view_records: list[dict[str, Any]] = []
    curated_payloads: list[dict[str, Any]] = []

    for pos, frame in enumerate(frames):
        vidx = int(frame.get("view_index", pos))
        group_name = str(frame.get("group", "ungrouped"))
        is_full_view = bool(frame.get("is_full_view", True))
        vdet = aligned_views[pos]

        src_path = _resolve_source_image(meta_json, frame)
        if src_path is None:
            missing_or_unreadable_files += 1
            issues.append(f"View {vidx}: missing source image for frame {frame.get('file')}")
            continue

        with Image.open(src_path) as im:
            im.load()
            arr_src = np.asarray(im)
        img_h, img_w = int(arr_src.shape[0]), int(arr_src.shape[1])
        has_alpha = arr_src.ndim == 3 and arr_src.shape[2] >= 4
        alpha_fg = (arr_src[:, :, 3] > 127) if has_alpha else None

        npz_path = _resolve_view_artifact(
            out_dir, vdet, frame, ("npz_path", "mask_path", "masks_npz"), "masks_2d", (".npz",)
        )
        pmap_path = _resolve_view_artifact(
            out_dir,
            vdet,
            frame,
            ("priority_map_path", "priority_path"),
            "priority_maps",
            (".png",),
        )
        ovl_path = _resolve_view_artifact(
            out_dir, vdet, frame, ("overlay_path",), "overlays", (".jpg", ".jpeg")
        )

        if npz_path is None:
            missing_or_unreadable_files += 1
            issues.append(f"View {vidx}: missing masks_2d .npz")
        if pmap_path is None:
            missing_or_unreadable_files += 1
            issues.append(f"View {vidx}: missing priority_maps/*.png")
        else:
            ok_pmap, _ = _verify_image_readable(pmap_path)
            if not ok_pmap:
                missing_or_unreadable_files += 1
                issues.append(f"View {vidx}: unreadable priority map {pmap_path.name}")
        if ovl_path is None:
            missing_or_unreadable_files += 1
            issues.append(f"View {vidx}: missing overlays/*.jpg")
        else:
            ok_ovl, _ = _verify_image_readable(ovl_path)
            if not ok_ovl:
                missing_or_unreadable_files += 1
                issues.append(f"View {vidx}: unreadable overlay {ovl_path.name}")

        raw_insts = (vdet.get("instances", []) if vdet is not None else []) or []
        norm_insts = [_normalize_instance(inst, i, img_w, img_h) for i, inst in enumerate(raw_insts)]

        fg_mask = np.zeros((img_h, img_w), dtype=bool)
        inst_masks = np.zeros((0, img_h, img_w), dtype=bool)
        if npz_path is not None:
            try:
                fg_mask, inst_masks = load_view_npz_masks(
                    npz_path,
                    expected_hw=(img_h, img_w),
                    expected_k=len(norm_insts),
                    fusion_mod=fusion_mod,
                )
            except Exception as exc:
                missing_or_unreadable_files += 1
                issues.append(f"View {vidx}: failed loading {npz_path.name}: {exc}")

        if fg_mask.shape != (img_h, img_w):
            mask_count_mismatch += 1
            issues.append(
                f"View {vidx}: fg_mask shape {fg_mask.shape} != image {(img_h, img_w)}"
            )
        if inst_masks.shape[0] != len(norm_insts):
            mask_count_mismatch += 1
            issues.append(
                f"View {vidx}: inst_masks count {inst_masks.shape[0]} != JSON instances {len(norm_insts)}"
            )

        if alpha_fg is not None and fg_mask.shape == alpha_fg.shape:
            v_fg_leak = int(np.count_nonzero(fg_mask & (~alpha_fg)))
            fg_alpha_leak_pixels += v_fg_leak
            alpha_leak_pixels += v_fg_leak
            if v_fg_leak > 0:
                issues.append(f"View {vidx}: fg_mask alpha leak = {v_fg_leak} px")

        v_global_both = 0
        v_tile_only = 0
        v_small = 0
        union_inst = np.zeros((img_h, img_w), dtype=bool)

        for inst in norm_insts:
            # Box validation
            box = inst["bbox"]
            if len(box) != 4:
                oob_or_invalid_boxes += 1
            else:
                try:
                    x1, y1, x2, y2 = [float(c) for c in box]
                    eps = 1e-3
                    if not (
                        all(math.isfinite(c) for c in (x1, y1, x2, y2))
                        and x1 >= -eps
                        and y1 >= -eps
                        and x2 <= float(img_w) + eps
                        and y2 <= float(img_h) + eps
                        and x2 > x1
                        and y2 > y1
                    ):
                        oob_or_invalid_boxes += 1
                except (TypeError, ValueError):
                    oob_or_invalid_boxes += 1

            # Score validation
            sc = inst["score"]
            if not (math.isfinite(sc) and 0.0 <= sc <= 1.0):
                nan_or_bad_scores += 1

            # Mask area + alpha leak check
            m_idx = inst["mask_index"]
            if 0 <= m_idx < inst_masks.shape[0]:
                m = inst_masks[m_idx]
                union_inst |= m
                mask_area = int(np.count_nonzero(m))
                if inst["area_px"] != mask_area:
                    area_mismatch_count += 1
                if alpha_fg is not None and m.shape == alpha_fg.shape:
                    m_leak = int(np.count_nonzero(m & (~alpha_fg)))
                    inst_alpha_leak_pixels += m_leak
                    alpha_leak_pixels += m_leak
            else:
                mask_count_mismatch += 1

            # Analytics accumulation
            total_instances += 1
            is_tile_only = inst["source"] == TILE_ONLY_SOURCE
            if is_tile_only:
                tile_only_total += 1
                v_tile_only += 1
            else:
                global_or_both_total += 1
                v_global_both += 1

            st = inst["size_tier"]
            if st not in size_stats:
                size_stats[st] = {"count": 0, "global_or_both": 0, "tile_only": 0}
            size_stats[st]["count"] += 1
            if is_tile_only:
                size_stats[st]["tile_only"] += 1
            else:
                size_stats[st]["global_or_both"] += 1

            if st == "small":
                small_total += 1
                v_small += 1
                if is_tile_only:
                    small_tile_only += 1
                else:
                    small_global_or_both += 1

            cname = inst["class_name"]
            if cname not in class_stats:
                class_stats[cname] = {
                    "class_name": cname,
                    "count": 0,
                    "small_count": 0,
                    "tile_only_count": 0,
                    "global_or_both_count": 0,
                }
            cs = class_stats[cname]
            cs["count"] += 1
            if st == "small":
                cs["small_count"] += 1
            if is_tile_only:
                cs["tile_only_count"] += 1
            else:
                cs["global_or_both_count"] += 1

        fg_px = int(np.count_nonzero(fg_mask))
        covered_px = int(np.count_nonzero(union_inst & fg_mask))
        fg_cov_pct = (100.0 * covered_px / fg_px) if fg_px > 0 else 0.0

        v_rec = {
            "view_index": vidx,
            "file": str(frame.get("file", "")),
            "group": group_name,
            "is_full_view": is_full_view,
            "total_instances": len(norm_insts),
            "global_or_both_count": v_global_both,
            "tile_only_count": v_tile_only,
            "small_count": v_small,
            "fg_pixels": fg_px,
            "fg_covered_pixels": covered_px,
            "fg_covered_by_instances_pct": round(fg_cov_pct, 3),
        }
        per_view_records.append(v_rec)
        group_acc[group_name].append(v_rec)
        view_type_acc["full_views" if is_full_view else "closeup_views"].append(v_rec)

        curated_payloads.append(
            {
                **v_rec,
                "src_path": str(src_path),
                "npz_path": str(npz_path) if npz_path is not None else "",
                "instances": norm_insts,
            }
        )

    def _summarize_bucket(items: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(items)
        if n == 0:
            return {
                "view_count": 0,
                "total_instances": 0,
                "avg_instances": 0.0,
                "total_tile_only": 0,
                "avg_tile_only": 0.0,
                "total_small": 0,
                "avg_small": 0.0,
                "avg_fg_covered_by_instances_pct": 0.0,
            }
        tot_i = sum(x["total_instances"] for x in items)
        tot_t = sum(x["tile_only_count"] for x in items)
        tot_s = sum(x["small_count"] for x in items)
        avg_cov = sum(x["fg_covered_by_instances_pct"] for x in items) / n
        return {
            "view_count": n,
            "total_instances": tot_i,
            "avg_instances": round(tot_i / n, 3),
            "total_tile_only": tot_t,
            "avg_tile_only": round(tot_t / n, 3),
            "total_small": tot_s,
            "avg_small": round(tot_s / n, 3),
            "avg_fg_covered_by_instances_pct": round(avg_cov, 3),
        }

    zoom_gain_pct = (
        (100.0 * tile_only_total / global_or_both_total)
        if global_or_both_total > 0
        else (100.0 if tile_only_total > 0 else 0.0)
    )
    small_gain_pct = (
        (100.0 * small_tile_only / small_global_or_both)
        if small_global_or_both > 0
        else (100.0 if small_tile_only > 0 else 0.0)
    )

    zoom_tile_gain = {
        "total_instances": total_instances,
        "global_or_both": global_or_both_total,
        "tile_only": tile_only_total,
        "zoom_tile_gain_pct": round(zoom_gain_pct, 2),
        "tile_only_share_of_total_pct": round(
            (100.0 * tile_only_total / total_instances) if total_instances > 0 else 0.0, 2
        ),
        "small_total": small_total,
        "small_global_or_both": small_global_or_both,
        "small_tile_only": small_tile_only,
        "small_zoom_tile_gain_pct": round(small_gain_pct, 2),
        "small_tile_only_share_pct": round(
            (100.0 * small_tile_only / small_total) if small_total > 0 else 0.0, 2
        ),
    }

    size_breakdown: dict[str, Any] = {}
    for st, vals in size_stats.items():
        cnt = vals["count"]
        frac = (cnt / total_instances) if total_instances > 0 else 0.0
        size_breakdown[st] = {
            "count": cnt,
            "fraction": round(frac, 4),
            "pct": round(frac * 100.0, 2),
            "global_or_both": vals["global_or_both"],
            "tile_only": vals["tile_only"],
        }

    sorted_classes = sorted(
        class_stats.values(),
        key=lambda c: (-int(c["count"]), str(c["class_name"])),
    )[:25]
    top_discovered_classes = [
        {
            "class_name": c["class_name"],
            "count": c["count"],
            "pct": round((100.0 * c["count"] / total_instances) if total_instances > 0 else 0.0, 2),
            "small_count": c["small_count"],
            "tile_only_count": c["tile_only_count"],
            "global_or_both_count": c["global_or_both_count"],
        }
        for c in sorted_classes
    ]

    passed = (
        summary_valid
        and views_count == expected_views
        and raw_det_view_count == expected_views
        and missing_or_unreadable_files == 0
        and oob_or_invalid_boxes == 0
        and nan_or_bad_scores == 0
        and alpha_leak_pixels == 0
        and area_mismatch_count == 0
        and mask_count_mismatch == 0
    )

    integrity = {
        "passed": bool(passed),
        "summary_valid": bool(summary_valid),
        "views_count": int(views_count),
        "expected_views": int(expected_views),
        "missing_or_unreadable_files": int(missing_or_unreadable_files),
        "oob_or_invalid_boxes": int(oob_or_invalid_boxes),
        "nan_or_bad_scores": int(nan_or_bad_scores),
        "alpha_leak_pixels": int(alpha_leak_pixels),
        "fg_alpha_leak_pixels": int(fg_alpha_leak_pixels),
        "inst_alpha_leak_pixels": int(inst_alpha_leak_pixels),
        "area_mismatch_count": int(area_mismatch_count),
        "mask_count_mismatch": int(mask_count_mismatch),
        "issues": issues[:50],
    }

    report: dict[str, Any] = {
        "passed": bool(passed),
        "out_dir": str(out_dir),
        "meta_json": str(meta_json),
        "integrity": integrity,
        "zoom_tile_gain": zoom_tile_gain,
        "tier_breakdown": {
            "by_group": {g: _summarize_bucket(items) for g, items in group_acc.items()},
            "by_view_type": {k: _summarize_bucket(items) for k, items in view_type_acc.items()},
        },
        "size_breakdown": size_breakdown,
        "top_discovered_classes": top_discovered_classes,
        "per_view": per_view_records,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "stage1_audit_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if render_visuals:
        curated = _select_curated_views(curated_payloads, count=6)
        grid_path = out_dir / "detect_audit_grid.png"
        metrics_path = out_dir / "stage1_metrics_report.png"
        render_detect_audit_grid(grid_path, curated, fusion_mod, zoom_tile_gain, passed)
        render_metrics_report(metrics_path, report)

    print(
        f"[mod_s1_02] Audit complete | passed={passed} | "
        f"views={views_count}/{expected_views} | alpha_leak={alpha_leak_pixels} | "
        f"area_mismatch={area_mismatch_count} | oob_boxes={oob_or_invalid_boxes}"
    )
    print(
        f"[mod_s1_02] Zoom-Tile Gain: global/both={global_or_both_total}, "
        f"tile_only={tile_only_total} (+{zoom_gain_pct:.2f}%) | "
        f"small gain: +{small_tile_only} (+{small_gain_pct:.2f}%)"
    )
    return report


def _save_synthetic_npz(
    npz_path: Path, fg_mask: np.ndarray, inst_masks: np.ndarray, fusion_mod: Any | None
) -> None:
    """Save synthetic `.npz` bitmasks via `mod_s1_01_tiling_fusion` if present, else packbits."""
    if fusion_mod is not None:
        for fn_name in (
            "save_view_masks_npz",
            "save_masks_npz",
            "pack_view_masks_npz",
            "write_view_masks_npz",
        ):
            fn = getattr(fusion_mod, fn_name, None)
            if callable(fn):
                try:
                    sig = inspect.signature(fn)
                    if len(sig.parameters) == 3:
                        fn(npz_path, fg_mask, inst_masks)
                        return
                except Exception:
                    pass

    h, w = fg_mask.shape
    k = inst_masks.shape[0]
    fg_packed = np.packbits(fg_mask.astype(np.uint8).ravel(), bitorder="big")
    inst_packed = (
        np.packbits(inst_masks.astype(np.uint8).reshape(k, -1), axis=1, bitorder="big")
        if k > 0
        else np.zeros((0, math.ceil((h * w) / 8)), dtype=np.uint8)
    )
    np.savez_compressed(
        npz_path,
        fg_mask_packed=fg_packed,
        inst_masks_packed=inst_packed,
        hw=np.array([h, w], dtype=np.int32),
        n_inst=np.array(k, dtype=np.int32),
        bitorder=np.array("big"),
    )


def run_self_test() -> None:
    """Create a 6-view synthetic Stage-1 run, execute full audit, assert gates, and clean up."""
    print("[mod_s1_02] Running --self-test ...")
    fusion_mod = _try_import_tiling_fusion(DEFAULT_OUT_DIR)
    res = 256

    with tempfile.TemporaryDirectory(prefix="stage1_audit_selftest_") as tmp_str:
        tmp_dir = Path(tmp_str)
        capture_dir = tmp_dir / "capture_test"
        images_dir = capture_dir / "images"
        stage1_dir = tmp_dir / "stage1_detect"
        masks_dir = stage1_dir / "masks_2d"
        pmap_dir = stage1_dir / "priority_maps"
        ovl_dir = stage1_dir / "overlays"
        for d in (images_dir, masks_dir, pmap_dir, ovl_dir):
            d.mkdir(parents=True, exist_ok=True)

        view_specs = [
            (0, "tier_alpha_full", True),
            (1, "tier_alpha_full", True),
            (2, "tier_beta_full", True),
            (3, "tier_gamma_close", False),
            (4, "tier_gamma_close", False),
            (5, "tier_gamma_close", False),
        ]
        synth_classes = ["item_a", "item_b", "item_c", "item_d", "item_e"]

        frames_meta: list[dict[str, Any]] = []
        det_views: list[dict[str, Any]] = []

        for vidx, grp, is_full in view_specs:
            fname = f"view_{vidx:03d}_{grp}.png"
            rgba = np.zeros((res, res, 4), dtype=np.uint8)
            # Foreground silhouette: central rounded/rectangular block + satellites
            fg_poly_boxes = [
                (40, 40, 140, 145, "item_a", "global", "large", (190, 90, 70)),
                (148, 52, 212, 118, "item_b", "both", "medium", (70, 175, 110)),
                (48, 160, 80, 186, "item_c", "tile_only", "small", (85, 145, 225)),
                (102, 168, 126, 190, "item_d", "tile_only", "small", (220, 185, 65)),
                (156, 152, 182, 174, synth_classes[vidx % len(synth_classes)], "tile_only", "small", (210, 95, 185)),
            ]
            if not is_full:
                # Extra small tile-only discovery in close-up views
                fg_poly_boxes.append(
                    (192, 176, 214, 198, "item_e", "tile_only", "small", (95, 220, 200))
                )

            inst_masks_list: list[np.ndarray] = []
            inst_entries: list[dict[str, Any]] = []
            fg_mask = np.zeros((res, res), dtype=bool)

            for m_idx, (x1, y1, x2, y2, cname, src, stier, rgb_col) in enumerate(fg_poly_boxes):
                # Slight deterministic shift per view
                dx = (vidx % 3) * 3
                dy = (vidx // 3) * 3
                bx1, by1, bx2, by2 = x1 + dx, y1 + dy, x2 + dx, y2 + dy
                rgba[by1:by2, bx1:bx2, :3] = np.array(rgb_col, dtype=np.uint8)
                rgba[by1:by2, bx1:bx2, 3] = 255
                m = np.zeros((res, res), dtype=bool)
                m[by1:by2, bx1:bx2] = True
                fg_mask |= m
                inst_masks_list.append(m)
                inst_entries.append(
                    {
                        "mask_index": m_idx,
                        "bbox": [float(bx1), float(by1), float(bx2), float(by2)],
                        "score": round(0.92 - 0.05 * m_idx, 3),
                        "class_name": cname,
                        "area_px": int(np.count_nonzero(m)),
                        "size_tier": stier,
                        "source": src,
                    }
                )

            Image.fromarray(rgba, mode="RGBA").save(images_dir / fname)

            inst_masks = np.stack(inst_masks_list, axis=0)
            npz_rel = f"masks_2d/view_{vidx:03d}.npz"
            _save_synthetic_npz(stage1_dir / npz_rel, fg_mask, inst_masks, fusion_mod)

            pmap_rel = f"priority_maps/view_{vidx:03d}.png"
            pmap_arr = (fg_mask.astype(np.uint8) * 200)
            Image.fromarray(pmap_arr, mode="L").save(stage1_dir / pmap_rel)

            ovl_rel = f"overlays/view_{vidx:03d}.jpg"
            Image.fromarray(rgba[:, :, :3], mode="RGB").save(stage1_dir / ovl_rel, quality=90)

            frames_meta.append(
                {
                    "view_index": vidx,
                    "file": fname,
                    "file_path": f"images/{fname}",
                    "group": grp,
                    "is_full_view": is_full,
                    "width": res,
                    "height": res,
                }
            )
            det_views.append(
                {
                    "view_index": vidx,
                    "file": fname,
                    "npz_path": npz_rel,
                    "priority_map_path": pmap_rel,
                    "overlay_path": ovl_rel,
                    "instances": inst_entries,
                }
            )

        meta_path = capture_dir / "cameras_meta.json"
        meta_path.write_text(json.dumps({"frames": frames_meta}, indent=2), encoding="utf-8")
        (stage1_dir / "detections_2d.json").write_text(
            json.dumps({"views": det_views}, indent=2), encoding="utf-8"
        )
        (stage1_dir / "stage1_summary.json").write_text(
            json.dumps({"views_count": len(frames_meta), "mode": "self_test"}, indent=2),
            encoding="utf-8",
        )

        report = run_audit(stage1_dir, meta_path, render_visuals=True)

        assert report["passed"] is True, f"Expected passed=True, got issues={report['integrity']['issues']}"
        assert report["integrity"]["alpha_leak_pixels"] == 0
        assert report["integrity"]["area_mismatch_count"] == 0
        assert report["integrity"]["views_count"] == 6
        assert (stage1_dir / "stage1_audit_report.json").is_file()
        assert (stage1_dir / "detect_audit_grid.png").is_file()
        assert (stage1_dir / "stage1_metrics_report.png").is_file()
        assert report["zoom_tile_gain"]["tile_only"] > 0

        # Negative gate check: inject 4 alpha-leak pixels on view 0 and assert audit catches it
        bad_npz = stage1_dir / "masks_2d/view_000.npz"
        fg0, inst0 = load_view_npz_masks(bad_npz, expected_hw=(res, res), fusion_mod=fusion_mod)
        inst0[0, 0:2, 0:2] = True  # Outside alpha > 127
        _save_synthetic_npz(bad_npz, fg0, inst0, fusion_mod)
        bad_report = run_audit(stage1_dir, meta_path, render_visuals=False)
        assert bad_report["passed"] is False, "Audit failed to reject injected alpha leak!"
        assert bad_report["integrity"]["alpha_leak_pixels"] >= 4
        assert bad_report["integrity"]["area_mismatch_count"] >= 1

    print("[mod_s1_02] --self-test PASSED (temp dir cleaned up).")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Stage-1 Prompt-Free Detection, Tiled-Zoom Gain & Integrity Audit"
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Stage-1 output directory containing detections_2d.json, masks_2d/, etc.",
    )
    parser.add_argument(
        "--meta-json",
        type=Path,
        default=DEFAULT_META_JSON,
        help="Path to capture cameras_meta.json.",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run self-contained synthetic 6-view audit test and clean up.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    args = parse_args(argv)
    if args.self_test:
        run_self_test()
        return 0
    report = run_audit(args.out_dir, args.meta_json, render_visuals=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
