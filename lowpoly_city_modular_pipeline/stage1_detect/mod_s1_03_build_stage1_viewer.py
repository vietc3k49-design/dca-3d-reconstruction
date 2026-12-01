#!/usr/bin/env python3
"""mod_s1_03_build_stage1_viewer.py

Builds a 100% offline, zero-CDN HTML inspection dashboard
(`stage1_detection_inspector.html`) from Stage 1 prompt-free 2D detection outputs
(`detections_2d.json`, optional `stage1_summary.json`, and optional
`stage1_audit_report.json`).

All discovered classes, camera groups, and filter categories are dynamically
derived from the input JSON files with zero scene-specific hardcoding.
"""

from __future__ import annotations

import argparse
import html
import json
import math
import re
import struct
import subprocess
import sys
import tempfile
import zlib
from collections import Counter
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


DEFAULT_OUT_DIR = (
    r"c:\doan\colmap_sift\stage1_ryzen5_output\lowpoly_city_modular_pipeline\stage1_detect"
)
DEFAULT_CAPTURE_DIR = "capture_1536"


def _safe_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _safe_int(val: Any, default: int | None = None) -> int | None:
    if val is None or isinstance(val, bool):
        return default
    try:
        return int(round(float(val)))
    except (TypeError, ValueError):
        return default


def _lookup_path(data: dict[str, Any], path: tuple[str, ...]) -> Any:
    cur: Any = data
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            return None
        cur = cur[key]
    return cur


def _pick_metric(
    sources: list[dict[str, Any] | None],
    candidate_paths: list[tuple[str, ...]],
) -> float | None:
    for src in sources:
        if not isinstance(src, dict):
            continue
        for path in candidate_paths:
            val = _safe_float(_lookup_path(src, path))
            if val is not None:
                return val
    return None


def _pick_str(
    sources: list[dict[str, Any] | None],
    candidate_paths: list[tuple[str, ...]],
) -> str | None:
    for src in sources:
        if not isinstance(src, dict):
            continue
        for path in candidate_paths:
            val = _lookup_path(src, path)
            if isinstance(val, str) and val.strip():
                return val.strip()
    return None


def _normalize_source(raw: Any) -> str:
    txt = str(raw or "global").strip().lower().replace("-", "_").replace(" ", "_")
    if txt in {"tile_only", "tile", "zoom", "zoom_only", "tile_zoom", "zoom_tile"}:
        return "tile_only"
    if txt in {"both", "global_and_tile", "global+tile", "fused_both", "matched"}:
        return "both"
    if txt in {"global", "global_only", "full", "base"}:
        return "global"
    if "tile" in txt and "both" not in txt and "global" not in txt:
        return "tile_only"
    if "both" in txt or ("global" in txt and "tile" in txt):
        return "both"
    return "global"


def _normalize_size_tier(raw: Any, area_frac: float) -> str:
    txt = str(raw or "").strip().lower()
    if txt in {"small", "s", "tiny"}:
        return "small"
    if txt in {"medium", "med", "m"}:
        return "medium"
    if txt in {"large", "l", "big"}:
        return "large"
    if area_frac < 0.005:
        return "small"
    if area_frac < 0.03:
        return "medium"
    return "large"


def _infer_is_closeup(view_dict: dict[str, Any], group: str, raw_file: str) -> bool:
    explicit = view_dict.get("is_closeup")
    if isinstance(explicit, bool):
        return explicit
    is_full = view_dict.get("is_full_view")
    if isinstance(is_full, bool):
        return not is_full
    cam_tier = str(
        view_dict.get("camera_tier")
        or view_dict.get("tier")
        or view_dict.get("view_type")
        or ""
    ).strip().lower()
    if cam_tier in {"closeup", "close_up", "close-up", "detail"}:
        return True
    if cam_tier in {"full", "overview", "global"}:
        return False
    combined = f"{group} {raw_file} {cam_tier}".lower()
    return any(tok in combined for tok in ("closeup", "close_up", "close-up", "zone_", "tier_e", "tiere"))


def _resolve_overlay_relpath(raw_path: Any, view_index: int) -> str:
    if isinstance(raw_path, str) and raw_path.strip():
        clean = raw_path.strip().replace("\\", "/").lstrip("./")
        idx = clean.find("overlays/")
        if idx >= 0:
            return clean[idx:]
        name = Path(clean).name
        if name:
            return f"overlays/{name}"
    return f"overlays/view_{view_index:03d}.jpg"


def _resolve_priority_relpath(raw_path: Any, view_index: int) -> str:
    if isinstance(raw_path, str) and raw_path.strip():
        clean = raw_path.strip().replace("\\", "/").lstrip("./")
        idx = clean.find("priority_maps/")
        if idx >= 0:
            return clean[idx:]
        name = Path(clean).name
        if name:
            return f"priority_maps/{name}"
    return f"priority_maps/view_{view_index:03d}.png"


def _resolve_original_relpath(raw_path: Any, view_index: int, capture_dir: str) -> str:
    if isinstance(raw_path, str) and raw_path.strip():
        clean = raw_path.strip().replace("\\", "/")
        if clean.startswith("../"):
            return clean
        m = re.search(r"(capture_[^/]+/images/[^/]+)$", clean)
        if m:
            return f"../{m.group(1)}"
        m_cap = re.search(r"(capture_[^/]+/.+)$", clean)
        if m_cap:
            return f"../{m_cap.group(1)}"
        if clean.startswith("images/"):
            return f"../{capture_dir}/{clean}"
        name = Path(clean).name
        if name:
            return f"../{capture_dir}/images/{name}"
    return f"../{capture_dir}/images/view_{view_index:03d}.png"


def _extract_bbox_xyxy(inst: dict[str, Any], width: int, height: int) -> list[float]:
    raw_xyxy = inst.get("bbox_xyxy")
    if raw_xyxy is None:
        raw_xyxy = inst.get("box_xyxy")
    if raw_xyxy is None:
        raw_xyxy = inst.get("xyxy")
    if raw_xyxy is None:
        raw_xyxy = inst.get("bbox")
    if raw_xyxy is None:
        raw_xyxy = inst.get("box")

    if isinstance(raw_xyxy, (list, tuple)) and len(raw_xyxy) >= 4:
        vals = [_safe_float(raw_xyxy[i]) for i in range(4)]
        if all(v is not None for v in vals):
            x1, y1, x2, y2 = [float(v) for v in vals]  # type: ignore[arg-type]
            if x2 < x1:
                x1, x2 = x2, x1
            if y2 < y1:
                y1, y2 = y2, y1
            x1 = max(0.0, min(float(width), x1))
            y1 = max(0.0, min(float(height), y1))
            x2 = max(0.0, min(float(width), x2))
            y2 = max(0.0, min(float(height), y2))
            return [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)]

    raw_xywh = inst.get("bbox_xywh") or inst.get("xywh")
    if isinstance(raw_xywh, (list, tuple)) and len(raw_xywh) >= 4:
        vals = [_safe_float(raw_xywh[i]) for i in range(4)]
        if all(v is not None for v in vals):
            x, y, w, h = [float(v) for v in vals]  # type: ignore[arg-type]
            x1 = max(0.0, min(float(width), x))
            y1 = max(0.0, min(float(height), y))
            x2 = max(0.0, min(float(width), x + max(0.0, w)))
            y2 = max(0.0, min(float(height), y + max(0.0, h)))
            return [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)]

    raw_norm = inst.get("bbox_norm") or inst.get("xyxy_norm")
    if isinstance(raw_norm, (list, tuple)) and len(raw_norm) >= 4:
        vals = [_safe_float(raw_norm[i]) for i in range(4)]
        if all(v is not None for v in vals):
            nx1, ny1, nx2, ny2 = [float(v) for v in vals]  # type: ignore[arg-type]
            x1 = max(0.0, min(float(width), nx1 * width))
            y1 = max(0.0, min(float(height), ny1 * height))
            x2 = max(0.0, min(float(width), nx2 * width))
            y2 = max(0.0, min(float(height), ny2 * height))
            return [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)]

    return [0.0, 0.0, 0.0, 0.0]


def _normalize_tile_ids(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, (list, tuple)):
        return [str(item) for item in raw if item is not None and str(item).strip()]
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return [str(int(raw))]
    txt = str(raw).strip()
    return [txt] if txt else []


def _extract_resolution(obj: dict[str, Any], fallback_w: int, fallback_h: int) -> tuple[int, int]:
    candidates = [obj]
    if isinstance(obj.get("meta"), dict):
        candidates.append(obj["meta"])
    for box in candidates:
        for key in ("resolution", "image_size", "size"):
            raw = box.get(key)
            if isinstance(raw, (list, tuple)) and len(raw) >= 2:
                w = _safe_int(raw[0])
                h = _safe_int(raw[1])
                if w and h and w > 0 and h > 0:
                    return w, h
            if isinstance(raw, dict):
                w = _safe_int(raw.get("width") or raw.get("w"))
                h = _safe_int(raw.get("height") or raw.get("h"))
                if w and h and w > 0 and h > 0:
                    return w, h
        w = _safe_int(box.get("width") or box.get("res_w"))
        h = _safe_int(box.get("height") or box.get("res_h"))
        if w and h and w > 0 and h > 0:
            return w, h
    return fallback_w, fallback_h


def _read_json_optional(path: Path) -> Any:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"[WARN] Could not parse optional JSON {path}: {exc}", file=sys.stderr)
        return None


def prepare_stage1_payload(
    detections_raw: Any,
    summary_raw: dict[str, Any] | None = None,
    audit_raw: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Normalize Stage 1 detection JSON + optional summary/audit into viewer payload."""
    det_dict = detections_raw if isinstance(detections_raw, dict) else {}
    meta_sources: list[dict[str, Any] | None] = [summary_raw, audit_raw, det_dict]

    capture_dir = _pick_str(
        meta_sources,
        [
            ("capture_dir",),
            ("capture_res_dir",),
            ("config", "capture_dir"),
            ("meta", "capture_dir"),
        ],
    )
    if capture_dir:
        capture_dir = Path(capture_dir.replace("\\", "/")).name or DEFAULT_CAPTURE_DIR
    else:
        capture_dir = DEFAULT_CAPTURE_DIR

    default_w, default_h = _extract_resolution(det_dict, 1536, 1536)

    raw_views: list[Any]
    if isinstance(detections_raw, list):
        raw_views = detections_raw
    else:
        raw_views = (
            det_dict.get("views")
            or det_dict.get("frames")
            or det_dict.get("images")
            or det_dict.get("results")
            or []
        )
        if not isinstance(raw_views, list):
            raw_views = []

    views: list[dict[str, Any]] = []
    global_class_counts: Counter[str] = Counter()
    group_counts: Counter[str] = Counter()
    source_totals = {"global": 0, "tile_only": 0, "both": 0}
    size_totals = {"small": 0, "medium": 0, "large": 0}
    small_tile_only_total = 0
    full_views_count = 0
    closeup_views_count = 0

    for idx, v in enumerate(raw_views):
        if not isinstance(v, dict):
            continue
        view_idx = _safe_int(
            v.get("view_index") if "view_index" in v else (v.get("index") if "index" in v else v.get("id")),
            default=idx,
        )
        assert view_idx is not None

        vw, vh = _extract_resolution(v, default_w, default_h)
        raw_file = str(
            v.get("file_path")
            or v.get("image_path")
            or v.get("original_image")
            or v.get("src_image")
            or v.get("filename")
            or v.get("image")
            or f"view_{view_idx:03d}.png"
        )
        filename = Path(raw_file.replace("\\", "/")).name or f"view_{view_idx:03d}.png"
        group = str(
            v.get("group")
            or v.get("camera_group")
            or v.get("tier")
            or v.get("tier_label")
            or "default"
        ).strip() or "default"
        is_closeup = _infer_is_closeup(v, group, raw_file)
        camera_tier = "closeup" if is_closeup else "full"
        if is_closeup:
            closeup_views_count += 1
        else:
            full_views_count += 1
        group_counts[group] += 1

        overlay_src = _resolve_overlay_relpath(
            v.get("overlay_rel_path") or v.get("overlay_path") or v.get("overlay"),
            view_idx,
        )
        priority_src = _resolve_priority_relpath(
            v.get("priority_rel_path")
            or v.get("priority_map_path")
            or v.get("priority_map")
            or v.get("priority_path"),
            view_idx,
        )
        original_src = _resolve_original_relpath(raw_file, view_idx, capture_dir)

        raw_insts = (
            v.get("instances")
            or v.get("detections")
            or v.get("fused_instances")
            or v.get("objects")
            or []
        )
        if not isinstance(raw_insts, list):
            raw_insts = []

        instances: list[dict[str, Any]] = []
        v_src_counts = {"global": 0, "tile_only": 0, "both": 0}
        v_size_counts = {"small": 0, "medium": 0, "large": 0}
        v_class_counts: Counter[str] = Counter()

        img_area = max(1.0, float(vw * vh))
        for i_idx, raw_inst in enumerate(raw_insts):
            if not isinstance(raw_inst, dict):
                continue
            inst_id = str(
                raw_inst.get("inst_id")
                or raw_inst.get("instance_id")
                or raw_inst.get("id")
                or f"v{view_idx:03d}_i{i_idx:03d}"
            )
            class_name = str(
                raw_inst.get("class_name")
                or raw_inst.get("label")
                or raw_inst.get("class")
                or raw_inst.get("category")
                or raw_inst.get("name")
                or "unknown"
            ).strip() or "unknown"

            score_val = _safe_float(
                raw_inst.get("score")
                if "score" in raw_inst
                else (raw_inst.get("confidence") if "confidence" in raw_inst else raw_inst.get("conf"))
            )
            score = round(float(score_val if score_val is not None else 0.0), 4)

            bbox = _extract_bbox_xyxy(raw_inst, vw, vh)
            box_area = max(0.0, (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]))
            area_val = _safe_float(
                raw_inst.get("area_frac")
                or raw_inst.get("area_fraction")
                or raw_inst.get("area_ratio")
            )
            area_frac = float(area_val) if area_val is not None else (box_area / img_area)
            area_frac = max(0.0, area_frac)

            size_tier = _normalize_size_tier(
                raw_inst.get("size_tier") or raw_inst.get("scale_tier") or raw_inst.get("size"),
                area_frac,
            )
            source = _normalize_source(
                raw_inst.get("source")
                or raw_inst.get("discovery_source")
                or raw_inst.get("origin")
                or raw_inst.get("det_source")
            )
            tile_ids = _normalize_tile_ids(
                raw_inst.get("tile_ids")
                if "tile_ids" in raw_inst
                else (raw_inst.get("tiles") if "tiles" in raw_inst else raw_inst.get("tile_id"))
            )

            v_src_counts[source] += 1
            v_size_counts[size_tier] += 1
            v_class_counts[class_name] += 1

            source_totals[source] += 1
            size_totals[size_tier] += 1
            global_class_counts[class_name] += 1
            if size_tier == "small" and source == "tile_only":
                small_tile_only_total += 1

            instances.append(
                {
                    "inst_id": inst_id,
                    "class_name": class_name,
                    "score": score,
                    "bbox_xyxy": bbox,
                    "area_frac": round(area_frac, 6),
                    "size_tier": size_tier,
                    "source": source,
                    "tile_ids": tile_ids,
                }
            )

        top_view_classes = [
            {"name": cls_name, "count": cnt}
            for cls_name, cnt in sorted(v_class_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:6]
        ]

        views.append(
            {
                "view_index": view_idx,
                "filename": filename,
                "width": vw,
                "height": vh,
                "group": group,
                "camera_tier": camera_tier,
                "overlay_src": overlay_src,
                "original_src": original_src,
                "priority_src": priority_src,
                "counts": {
                    "fused": len(instances),
                    "global": v_src_counts["global"],
                    "tile_only": v_src_counts["tile_only"],
                    "both": v_src_counts["both"],
                    "small": v_size_counts["small"],
                    "medium": v_size_counts["medium"],
                    "large": v_size_counts["large"],
                },
                "top_classes": top_view_classes,
                "instances": instances,
            }
        )

    views.sort(key=lambda item: item["view_index"])

    total_views = len(views)
    total_instances = sum(v["counts"]["fused"] for v in views)

    global_or_both_total = source_totals["global"] + source_totals["both"]
    small_global_or_both = max(0, size_totals["small"] - small_tile_only_total)
    computed_zoom_gain_pct = (
        (source_totals["tile_only"] / global_or_both_total) * 100.0
        if global_or_both_total > 0
        else 0.0
    )
    computed_small_gain_pct = (
        (small_tile_only_total / small_global_or_both) * 100.0
        if small_global_or_both > 0
        else 0.0
    )

    zoom_gain_pct = _pick_metric(
        meta_sources,
        [
            ("zoom_tile_gain_pct",),
            ("zoom_tile_gain", "zoom_tile_gain_pct"),
            ("tile_zoom_gain_pct",),
            ("tile_gain_pct",),
            ("zoom_gain_pct",),
            ("zoom_gain", "overall_pct"),
            ("zoom_gain", "tile_only_pct"),
            ("metrics", "zoom_tile_gain_pct"),
            ("summary", "zoom_tile_gain_pct"),
        ],
    )
    if zoom_gain_pct is None:
        zoom_gain_pct = computed_zoom_gain_pct
    elif 0.0 < zoom_gain_pct <= 1.0 and source_totals["tile_only"] > 0 and computed_zoom_gain_pct > 1.0:
        zoom_gain_pct *= 100.0

    small_zoom_gain_pct = _pick_metric(
        meta_sources,
        [
            ("small_zoom_tile_gain_pct",),
            ("zoom_tile_gain", "small_zoom_tile_gain_pct"),
            ("small_obj_zoom_gain_pct",),
            ("small_zoom_gain_pct",),
            ("small_tile_gain_pct",),
            ("zoom_gain", "small_pct"),
            ("zoom_gain", "small_obj_pct"),
            ("metrics", "small_obj_zoom_gain_pct"),
            ("summary", "small_obj_zoom_gain_pct"),
        ],
    )
    if small_zoom_gain_pct is None:
        small_zoom_gain_pct = computed_small_gain_pct
    elif (
        0.0 < small_zoom_gain_pct <= 1.0
        and small_tile_only_total > 0
        and computed_small_gain_pct > 1.0
    ):
        small_zoom_gain_pct *= 100.0

    runtime_sec = _pick_metric(
        meta_sources,
        [
            ("runtime_sec",),
            ("elapsed_sec",),
            ("total_time_sec",),
            ("total_runtime_sec",),
            ("duration_sec",),
            ("timing", "total_sec"),
            ("timing", "runtime_sec"),
            ("summary", "runtime_sec"),
        ],
    )

    peak_vram_gb = _pick_metric(
        meta_sources,
        [
            ("peak_vram_gb",),
            ("vram_peak_gb",),
            ("max_vram_gb",),
            ("resources", "peak_vram_gb"),
            ("summary", "peak_vram_gb"),
        ],
    )
    if peak_vram_gb is None:
        peak_vram_mb = _pick_metric(
            meta_sources,
            [
                ("peak_vram_mb",),
                ("vram_peak_mb",),
                ("max_vram_mb",),
                ("resources", "peak_vram_mb"),
                ("summary", "peak_vram_mb"),
            ],
        )
        if peak_vram_mb is not None:
            peak_vram_gb = peak_vram_mb / 1024.0

    sorted_classes = sorted(global_class_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    top_classes_20 = [{"name": name, "count": cnt} for name, cnt in sorted_classes[:20]]
    all_groups = [
        {"name": grp, "count": cnt}
        for grp, cnt in sorted(group_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    ]

    model_label = _pick_str(
        meta_sources,
        [("model",), ("meta", "model"), ("detector_name",), ("model_name",), ("backend",), ("config", "detector")],
    )

    return {
        "title": "Stage 1 Prompt-Free 2D Detection & Zoom-Tile Inspector",
        "detector_label": model_label or "Prompt-Free 2D + Zoom-Tile Fusion",
        "resolution": [default_w, default_h],
        "capture_dir": capture_dir,
        "kpi": {
            "total_views": total_views,
            "full_views": full_views_count,
            "closeup_views": closeup_views_count,
            "total_instances": total_instances,
            "global_instances": source_totals["global"],
            "tile_only_instances": source_totals["tile_only"],
            "both_instances": source_totals["both"],
            "small_instances": size_totals["small"],
            "medium_instances": size_totals["medium"],
            "large_instances": size_totals["large"],
            "small_tile_only": small_tile_only_total,
            "zoom_tile_gain_pct": round(zoom_gain_pct, 2),
            "small_obj_zoom_gain_pct": round(small_zoom_gain_pct, 2),
            "discovered_classes_count": len(sorted_classes),
            "runtime_sec": round(runtime_sec, 2) if runtime_sec is not None else None,
            "peak_vram_gb": round(peak_vram_gb, 3) if peak_vram_gb is not None else None,
        },
        "groups": all_groups,
        "top_classes": top_classes_20,
        "views": views,
    }


_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="icon" href="data:,">
<title>__PAGE_TITLE__</title>
<style>
  :root {
    color-scheme: dark;
    --bg: #080c13;
    --panel: #101724;
    --panel-2: #152032;
    --panel-3: #1b283f;
    --border: #24334d;
    --border-hi: #3c547c;
    --text: #e8eef7;
    --muted: #92a4bf;
    --accent: #38bdf8;
    --src-global: #38bdf8;
    --src-tile: #fbbf24;
    --src-both: #34d399;
    --sz-small: #f472b6;
    --sz-medium: #a78bfa;
    --sz-large: #60a5fa;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
    --sans: system-ui, -apple-system, "Segoe UI", Roboto, Ubuntu, Cantarell, sans-serif;
  }

  *, *::before, *::after {
    box-sizing: border-box;
  }

  [hidden] {
    display: none !important;
  }

  html, body {
    margin: 0;
    padding: 0;
    background: var(--bg);
    color: var(--text);
    font-family: var(--sans);
    line-height: 1.4;
    min-block-size: 100dvh;
  }

  button, input, select {
    font: inherit;
    color: inherit;
  }

  button {
    cursor: pointer;
  }

  .app-shell {
    max-inline-size: 1720px;
    margin-inline: auto;
    padding: 14px 18px 36px;
    display: grid;
    gap: 12px;
  }

  /* Top KPI Bar */
  .kpi-header {
    background: linear-gradient(180deg, #131c2e 0%, #0e1522 100%);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 13px 16px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
  }

  .title-block {
    display: grid;
    gap: 4px;
  }

  .title-block h1 {
    margin: 0;
    font-size: clamp(1.02rem, 1.4vw, 1.32rem);
    font-weight: 700;
    letter-spacing: -0.01em;
    color: #f8fafc;
  }

  .subtitle-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 7px;
    font-family: var(--mono);
    font-size: 0.75rem;
    color: var(--muted);
  }

  .pill {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 2px 9px;
    border-radius: 999px;
    background: rgba(56, 189, 248, 0.1);
    border: 1px solid rgba(56, 189, 248, 0.25);
    color: #bae6fd;
  }

  .kpi-grid {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
  }

  .kpi-card {
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 7px 11px;
    min-inline-size: 132px;
    display: grid;
    gap: 2px;
  }

  .kpi-label {
    font-size: 0.67rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--muted);
  }

  .kpi-val {
    font-family: var(--mono);
    font-size: 0.94rem;
    font-weight: 700;
    color: #f8fafc;
  }

  .kpi-val.accent-amber { color: var(--src-tile); }
  .kpi-val.accent-pink { color: var(--sz-small); }
  .kpi-val.accent-cyan { color: var(--src-global); }
  .kpi-val.accent-green { color: var(--src-both); }

  .kpi-sub {
    font-family: var(--mono);
    font-size: 0.68rem;
    color: var(--muted);
  }

  /* Filter Toolbar */
  .filter-toolbar {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 11px 14px;
    display: grid;
    gap: 9px;
    position: sticky;
    inset-block-start: 8px;
    z-index: 20;
    box-shadow: 0 10px 26px rgba(0, 0, 0, 0.42);
  }

  .filter-row {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
  }

  .search-wrap {
    position: relative;
    flex: 1 1 240px;
    max-inline-size: 380px;
  }

  .search-input {
    width: 100%;
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 6px 28px 6px 10px;
    font-size: 0.84rem;
    outline: none;
    transition: border-color 0.15s ease;
  }

  .search-input:focus {
    border-color: var(--accent);
  }

  .search-clear {
    position: absolute;
    inset-inline-end: 6px;
    inset-block-start: 50%;
    transform: translateY(-50%);
    background: transparent;
    border: none;
    color: var(--muted);
    font-size: 1rem;
    padding: 0 4px;
    line-height: 1;
  }

  .filter-group {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 5px;
    padding-inline-end: 6px;
  }

  .filter-label {
    font-size: 0.7rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--muted);
    margin-inline-end: 2px;
  }

  .chip-btn {
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-radius: 999px;
    padding: 4px 10px;
    font-size: 0.76rem;
    display: inline-flex;
    align-items: center;
    gap: 5px;
    transition: border-color 0.15s ease, background 0.15s ease, color 0.15s ease;
  }

  .chip-btn:hover {
    border-color: var(--border-hi);
  }

  .chip-btn.active {
    background: rgba(56, 189, 248, 0.16);
    border-color: var(--accent);
    color: #f0f9ff;
    font-weight: 600;
  }

  .chip-btn.src-tile.active {
    background: rgba(251, 191, 36, 0.18);
    border-color: var(--src-tile);
    color: #fef3c7;
  }

  .chip-btn.src-both.active {
    background: rgba(52, 211, 153, 0.18);
    border-color: var(--src-both);
    color: #d1fae5;
  }

  .chip-btn.sz-small.active {
    background: rgba(244, 114, 182, 0.18);
    border-color: var(--sz-small);
    color: #fce7f3;
  }

  .chip-count {
    font-family: var(--mono);
    font-size: 0.69rem;
    color: var(--muted);
  }

  .chip-btn.active .chip-count {
    color: inherit;
    opacity: 0.9;
  }

  .select-ctrl {
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 5px 9px;
    font-size: 0.78rem;
    outline: none;
  }

  .toolbar-meta {
    margin-inline-start: auto;
    display: flex;
    align-items: center;
    gap: 8px;
    font-family: var(--mono);
    font-size: 0.76rem;
    color: var(--muted);
  }

  .reset-btn {
    background: rgba(248, 113, 113, 0.12);
    border: 1px solid rgba(248, 113, 113, 0.35);
    color: #fecaca;
    border-radius: 7px;
    padding: 4px 9px;
    font-size: 0.74rem;
  }

  .class-chips-row {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 5px;
    padding-top: 6px;
    border-top: 1px solid rgba(36, 51, 77, 0.7);
  }

  /* Responsive Card Grid */
  .view-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(290px, 1fr));
    gap: 12px;
  }

  .view-card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 11px;
    overflow: hidden;
    display: grid;
    grid-template-rows: auto 1fr;
    cursor: pointer;
    transition: transform 0.14s ease, border-color 0.14s ease, box-shadow 0.14s ease;
  }

  .view-card:hover {
    transform: translateY(-2px);
    border-color: var(--accent);
    box-shadow: 0 10px 24px rgba(0, 0, 0, 0.36);
  }

  .card-thumb-wrap {
    position: relative;
    aspect-ratio: 1 / 1;
    background: #0a0f18;
    overflow: hidden;
    border-bottom: 1px solid var(--border);
  }

  .card-thumb-wrap img {
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
    transition: transform 0.2s ease;
  }

  .view-card:hover .card-thumb-wrap img {
    transform: scale(1.02);
  }

  .thumb-fallback {
    position: absolute;
    inset: 0;
    display: grid;
    place-items: center;
    padding: 16px;
    text-align: center;
    font-family: var(--mono);
    font-size: 0.74rem;
    color: var(--muted);
    background: repeating-linear-gradient(
      45deg,
      rgba(21, 32, 50, 0.7),
      rgba(21, 32, 50, 0.7) 10px,
      rgba(15, 23, 36, 0.7) 10px,
      rgba(15, 23, 36, 0.7) 20px
    );
  }

  .thumb-overlay-top {
    position: absolute;
    inset-block-start: 8px;
    inset-inline: 8px;
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 6px;
    pointer-events: none;
  }

  .badge {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    padding: 2px 7px;
    border-radius: 6px;
    font-family: var(--mono);
    font-size: 0.7rem;
    font-weight: 600;
    backdrop-filter: blur(6px);
  }

  .badge-view {
    background: rgba(8, 12, 19, 0.82);
    border: 1px solid rgba(148, 163, 184, 0.35);
    color: #f8fafc;
  }

  .badge-tier-full {
    background: rgba(14, 116, 144, 0.82);
    border: 1px solid rgba(56, 189, 248, 0.45);
    color: #e0f2fe;
  }

  .badge-tier-closeup {
    background: rgba(131, 24, 67, 0.84);
    border: 1px solid rgba(244, 114, 182, 0.5);
    color: #fce7f3;
  }

  .badge-tile-only {
    background: rgba(180, 83, 9, 0.88);
    border: 1px solid rgba(251, 191, 36, 0.65);
    color: #fef3c7;
  }

  .card-body {
    padding: 10px 11px 11px;
    display: grid;
    gap: 7px;
    align-content: start;
  }

  .card-title-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
  }

  .card-group {
    font-family: var(--mono);
    font-size: 0.73rem;
    color: #cbd5e1;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }

  .card-stats-row {
    display: flex;
    flex-wrap: wrap;
    gap: 5px;
    font-family: var(--mono);
    font-size: 0.71rem;
  }

  .stat-pill {
    padding: 2px 7px;
    border-radius: 5px;
    background: var(--panel-2);
    border: 1px solid var(--border);
    color: #e2e8f0;
  }

  .stat-pill.small {
    border-color: rgba(244, 114, 182, 0.38);
    color: #fbcfe8;
  }

  .stat-pill.tile {
    border-color: rgba(251, 191, 36, 0.42);
    color: #fde68a;
  }

  .card-classes {
    display: flex;
    flex-wrap: wrap;
    gap: 4px;
  }

  .cls-tag {
    padding: 1px 6px;
    border-radius: 4px;
    font-size: 0.69rem;
    font-family: var(--mono);
    background: rgba(56, 189, 248, 0.08);
    border: 1px solid rgba(56, 189, 248, 0.2);
    color: #bae6fd;
  }

  .empty-state {
    grid-column: 1 / -1;
    background: var(--panel);
    border: 1px dashed var(--border-hi);
    border-radius: 12px;
    padding: 36px 20px;
    text-align: center;
    color: var(--muted);
  }

  /* Modal Inspector */
  .modal-backdrop[hidden] {
    display: none;
  }

  .modal-backdrop {
    position: fixed;
    inset: 0;
    z-index: 100;
    background: rgba(3, 6, 12, 0.84);
    backdrop-filter: blur(5px);
    display: grid;
    place-items: center;
    padding: 14px;
  }

  .modal-panel {
    width: min(1540px, 100%);
    height: min(92vh, 960px);
    background: var(--panel);
    border: 1px solid var(--border-hi);
    border-radius: 14px;
    display: grid;
    grid-template-rows: auto 1fr;
    overflow: hidden;
    box-shadow: 0 24px 60px rgba(0, 0, 0, 0.65);
  }

  .modal-header {
    background: var(--panel-2);
    border-bottom: 1px solid var(--border);
    padding: 10px 14px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
  }

  .modal-title-group {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
  }

  .modal-title {
    font-weight: 700;
    font-size: 0.98rem;
    font-family: var(--mono);
  }

  .modal-sub {
    font-size: 0.78rem;
    color: var(--muted);
    font-family: var(--mono);
  }

  .modal-nav {
    display: flex;
    align-items: center;
    gap: 6px;
  }

  .nav-btn {
    background: var(--panel-3);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 5px 11px;
    font-size: 0.8rem;
  }

  .nav-btn:hover:not(:disabled) {
    border-color: var(--accent);
  }

  .nav-btn:disabled {
    opacity: 0.4;
    cursor: not-allowed;
  }

  .modal-body {
    display: grid;
    grid-template-columns: minmax(0, 1fr) 370px;
    min-height: 0;
  }

  @media (max-width: 1020px) {
    .modal-panel {
      height: 95vh;
    }
    .modal-body {
      grid-template-columns: 1fr;
      grid-template-rows: minmax(280px, 1fr) 260px;
    }
  }

  .canvas-pane {
    display: grid;
    grid-template-rows: auto 1fr;
    min-height: 0;
    background: #070a10;
    border-inline-end: 1px solid var(--border);
  }

  .layer-bar {
    padding: 8px 12px;
    background: #0c121d;
    border-bottom: 1px solid var(--border);
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
  }

  .layer-btns, .canvas-toggles {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 6px;
  }

  .tool-btn {
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 4px 10px;
    font-size: 0.76rem;
  }

  .tool-btn.active {
    background: rgba(56, 189, 248, 0.18);
    border-color: var(--accent);
    color: #f0f9ff;
    font-weight: 600;
  }

  .tool-btn.loupe-on.active {
    background: rgba(251, 191, 36, 0.2);
    border-color: var(--src-tile);
    color: #fef3c7;
  }

  .canvas-stage {
    position: relative;
    width: 100%;
    height: 100%;
    min-height: 0;
    display: grid;
    place-items: center;
    overflow: hidden;
    padding: 10px;
  }

  #modal-canvas {
    display: block;
    border-radius: 6px;
    border: 1px solid var(--border);
    cursor: crosshair;
    max-width: 100%;
    max-height: 100%;
  }

  .hover-tooltip {
    position: absolute;
    pointer-events: none;
    z-index: 15;
    background: rgba(8, 12, 20, 0.94);
    border: 1px solid var(--border-hi);
    border-radius: 8px;
    padding: 8px 10px;
    font-family: var(--mono);
    font-size: 0.72rem;
    line-height: 1.45;
    color: #f1f5f9;
    min-width: 210px;
    max-width: 300px;
    box-shadow: 0 10px 24px rgba(0, 0, 0, 0.55);
  }

  .hover-tooltip[hidden] {
    display: none;
  }

  .tt-row {
    display: flex;
    justify-content: space-between;
    gap: 10px;
  }

  .tt-k { color: var(--muted); }
  .tt-v { font-weight: 600; text-align: right; }

  /* Right-Hand Instance List */
  .sidebar-pane {
    display: grid;
    grid-template-rows: auto auto 1fr;
    min-height: 0;
    background: var(--panel);
  }

  .sidebar-summary {
    padding: 10px 12px;
    border-bottom: 1px solid var(--border);
    display: flex;
    flex-wrap: wrap;
    gap: 5px;
    font-family: var(--mono);
    font-size: 0.72rem;
  }

  .sidebar-controls {
    padding: 8px 12px;
    border-bottom: 1px solid var(--border);
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    background: var(--panel-2);
  }

  .inst-list {
    overflow-y: auto;
    padding: 8px;
    display: grid;
    gap: 6px;
    align-content: start;
  }

  .inst-item {
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 7px 9px;
    display: grid;
    gap: 4px;
    cursor: pointer;
    transition: border-color 0.12s ease, background 0.12s ease;
  }

  .inst-item:hover, .inst-item.hovered {
    border-color: var(--accent);
    background: var(--panel-3);
  }

  .inst-item.pinned {
    border-color: #ffffff;
    box-shadow: 0 0 0 1px rgba(255, 255, 255, 0.35);
    background: #1d2e4a;
  }

  .inst-item.dimmed {
    opacity: 0.42;
  }

  .inst-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
  }

  .inst-cls {
    font-weight: 700;
    font-size: 0.82rem;
    color: #f8fafc;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }

  .inst-score {
    font-family: var(--mono);
    font-size: 0.75rem;
    color: #e2e8f0;
  }

  .inst-meta {
    display: flex;
    flex-wrap: wrap;
    gap: 5px;
    font-family: var(--mono);
    font-size: 0.68rem;
    color: var(--muted);
  }

  .tag-src-global { color: var(--src-global); }
  .tag-src-tile_only { color: var(--src-tile); font-weight: 700; }
  .tag-src-both { color: var(--src-both); }
</style>
</head>
<body>
  <div class="app-shell">
    <header class="kpi-header">
      <div class="title-block">
        <h1 id="page-title">Stage 1 Prompt-Free 2D Detection Inspector</h1>
        <div class="subtitle-pills" id="subtitle-pills"></div>
      </div>
      <div class="kpi-grid" id="kpi-grid"></div>
    </header>

    <section class="filter-toolbar" aria-label="Detection filters">
      <div class="filter-row">
        <div class="search-wrap">
          <input
            id="search-input"
            class="search-input"
            type="text"
            placeholder="Search view #, filename, group, or discovered class..."
            autocomplete="off"
          >
          <button id="search-clear" class="search-clear" type="button" title="Clear search">&times;</button>
        </div>

        <div class="filter-group" id="camera-tier-btns"></div>
        <div class="filter-group" id="group-filter-wrap"></div>
        <div class="filter-group" id="size-tier-btns"></div>
        <div class="filter-group" id="source-btns"></div>

        <div class="toolbar-meta">
          <span id="results-counter"></span>
          <button id="reset-filters-btn" class="reset-btn" type="button" hidden>Reset Filters</button>
        </div>
      </div>

      <div class="class-chips-row" id="class-chips-row"></div>
    </section>

    <main class="view-grid" id="view-grid"></main>
  </div>

  <!-- Interactive Modal Inspector -->
  <div id="inspector-modal" class="modal-backdrop" role="dialog" aria-modal="true" hidden>
    <div class="modal-panel">
      <div class="modal-header">
        <div class="modal-title-group">
          <span class="modal-title" id="modal-view-title">View #000</span>
          <span class="modal-sub" id="modal-view-sub"></span>
        </div>
        <div class="modal-nav">
          <button id="modal-prev-btn" class="nav-btn" type="button">&larr; Prev</button>
          <button id="modal-next-btn" class="nav-btn" type="button">Next &rarr;</button>
          <button id="modal-close-btn" class="nav-btn" type="button">Close (Esc) &times;</button>
        </div>
      </div>

      <div class="modal-body">
        <div class="canvas-pane">
          <div class="layer-bar">
            <div class="layer-btns" id="layer-btns">
              <button class="tool-btn active" type="button" data-layer="overlay">Overlay</button>
              <button class="tool-btn" type="button" data-layer="original">Original RGBA</button>
              <button class="tool-btn" type="button" data-layer="priority">Priority Map (Stage 3a)</button>
            </div>
            <div class="canvas-toggles">
              <button id="toggle-boxes-btn" class="tool-btn active" type="button">Vector Boxes</button>
              <button id="toggle-labels-btn" class="tool-btn" type="button">Labels</button>
              <button id="toggle-loupe-btn" class="tool-btn loupe-on" type="button">2&times; Loupe (L)</button>
            </div>
          </div>

          <div class="canvas-stage" id="canvas-stage">
            <canvas id="modal-canvas"></canvas>
            <div id="hover-tooltip" class="hover-tooltip" hidden></div>
          </div>
        </div>

        <aside class="sidebar-pane">
          <div class="sidebar-summary" id="sidebar-summary"></div>
          <div class="sidebar-controls">
            <label style="font-size:0.74rem;color:var(--muted);display:flex;align-items:center;gap:5px;">
              Sort:
              <select id="inst-sort-select" class="select-ctrl">
                <option value="score_desc">Score &darr;</option>
                <option value="area_asc">Area &uarr; (Small First)</option>
                <option value="area_desc">Area &darr; (Large First)</option>
                <option value="tile_first">Tile-Only First</option>
                <option value="class_asc">Class A&ndash;Z</option>
              </select>
            </label>
            <label style="font-size:0.73rem;color:var(--muted);display:flex;align-items:center;gap:4px;cursor:pointer;">
              <input id="inst-match-only" type="checkbox">
              Matched only
            </label>
          </div>
          <div class="inst-list" id="inst-list"></div>
        </aside>
      </div>
    </div>
  </div>

  <script id="stage1-payload" type="application/json">__PAYLOAD_JSON__</script>
  <script>
    (() => {
      "use strict";

      const payloadEl = document.getElementById("stage1-payload");
      const PAYLOAD = JSON.parse(payloadEl.textContent || "{}");
      const VIEWS = Array.isArray(PAYLOAD.views) ? PAYLOAD.views : [];
      const KPI = PAYLOAD.kpi || {};
      const TOP_CLASSES = Array.isArray(PAYLOAD.top_classes) ? PAYLOAD.top_classes : [];
      const GROUPS = Array.isArray(PAYLOAD.groups) ? PAYLOAD.groups : [];

      const SOURCE_COLORS = {
        global: "#38bdf8",
        tile_only: "#fbbf24",
        both: "#34d399"
      };

      const SOURCE_LABELS = {
        global: "Global",
        tile_only: "Tile-Only (+Zoom)",
        both: "Both"
      };

      const state = {
        search: "",
        cameraTier: "all",
        group: "all",
        sizeTier: "all",
        source: "all",
        className: "all",
        modalOpen: false,
        modalViewIndex: null,
        activeLayer: "overlay",
        showBoxes: true,
        showLabels: false,
        loupeEnabled: false,
        sortMode: "score_desc",
        matchedOnlyInList: false,
        hoveredInstId: null,
        pinnedInstId: null
      };

      const imageCache = new Map();
      let backdropPointerDown = false;
      let pointerStageX = -1;
      let pointerStageY = -1;
      let pointerInsideCanvas = false;
      let lastDrawMetrics = null;

      function escapeHtml(str) {
        return String(str)
          .replace(/&/g, "&amp;")
          .replace(/</g, "&lt;")
          .replace(/>/g, "&gt;")
          .replace(/"/g, "&quot;")
          .replace(/'/g, "&#39;");
      }

      function fmtInt(n) {
        return Number(n || 0).toLocaleString("en-US");
      }

      function fmtPct(n) {
        if (n === null || n === undefined || !Number.isFinite(Number(n))) return "N/A";
        return `${Number(n).toFixed(1)}%`;
      }

      function fmtRuntime(sec) {
        if (sec === null || sec === undefined || !Number.isFinite(Number(sec))) return "N/A";
        const s = Number(sec);
        if (s < 60) return `${s.toFixed(1)}s`;
        const m = Math.floor(s / 60);
        const rem = s % 60;
        return `${m}m ${rem.toFixed(0)}s`;
      }

      function fmtVram(gb) {
        if (gb === null || gb === undefined || !Number.isFinite(Number(gb))) return "N/A";
        const g = Number(gb);
        return g >= 1.0 ? `${g.toFixed(2)} GB` : `${(g * 1024).toFixed(0)} MB`;
      }

      function instanceMatchesFilter(inst) {
        if (state.sizeTier !== "all" && inst.size_tier !== state.sizeTier) return false;
        if (state.source !== "all" && inst.source !== state.source) return false;
        if (state.className !== "all" && inst.class_name !== state.className) return false;
        return true;
      }

      function viewMatchesFilter(view) {
        if (state.cameraTier !== "all" && view.camera_tier !== state.cameraTier) return false;
        if (state.group !== "all" && view.group !== state.group) return false;

        const q = state.search.trim().toLowerCase();
        if (q) {
          const idxStr = String(view.view_index);
          const idxPad = idxStr.padStart(3, "0");
          const hay = `${idxStr} #${idxStr} ${idxPad} #${idxPad} ${view.filename || ""} ${view.group || ""}`.toLowerCase();
          const clsHit = (view.instances || []).some((inst) =>
            String(inst.class_name || "").toLowerCase().includes(q)
          );
          if (!hay.includes(q) && !clsHit) return false;
        }

        const hasInstFilter =
          state.sizeTier !== "all" || state.source !== "all" || state.className !== "all";
        if (hasInstFilter) {
          return (view.instances || []).some(instanceMatchesFilter);
        }
        return true;
      }

      function getFilteredViews() {
        return VIEWS.filter(viewMatchesFilter);
      }

      function renderHeaderAndKPIs() {
        const titleEl = document.getElementById("page-title");
        titleEl.textContent = PAYLOAD.title || "Stage 1 Prompt-Free 2D Detection Inspector";

        const pillsEl = document.getElementById("subtitle-pills");
        const res = Array.isArray(PAYLOAD.resolution) ? PAYLOAD.resolution : [1536, 1536];
        pillsEl.innerHTML = [
          `<span class="pill">${escapeHtml(PAYLOAD.detector_label || "Prompt-Free 2D + Zoom-Tile")}</span>`,
          `<span class="pill">${res[0]}&times;${res[1]} px</span>`,
          `<span class="pill">100% Offline &middot; Zero CDN</span>`
        ].join("");

        const kpiEl = document.getElementById("kpi-grid");
        const rtText = fmtRuntime(KPI.runtime_sec);
        const vramText = fmtVram(KPI.peak_vram_gb);
        const cards = [
          {
            label: "Views",
            val: fmtInt(KPI.total_views),
            sub: `${fmtInt(KPI.full_views)} full &middot; ${fmtInt(KPI.closeup_views)} close-up`,
            cls: ""
          },
          {
            label: "Total Instances",
            val: fmtInt(KPI.total_instances),
            sub: `${fmtInt(KPI.global_instances)} glob &middot; ${fmtInt(KPI.tile_only_instances)} tile &middot; ${fmtInt(KPI.both_instances)} both`,
            cls: "accent-cyan"
          },
          {
            label: "Zoom-Tile Gain %",
            val: `+${fmtPct(KPI.zoom_tile_gain_pct)}`,
            sub: `+${fmtInt(KPI.tile_only_instances)} tile-only instances`,
            cls: "accent-amber"
          },
          {
            label: "Small-Obj Zoom Gain %",
            val: `+${fmtPct(KPI.small_obj_zoom_gain_pct)}`,
            sub: `${fmtInt(KPI.small_tile_only)} / ${fmtInt(KPI.small_instances)} small via zoom`,
            cls: "accent-pink"
          },
          {
            label: "Discovered Classes",
            val: fmtInt(KPI.discovered_classes_count),
            sub: "Prompt-free unique labels",
            cls: "accent-green"
          },
          {
            label: "Runtime & Peak VRAM",
            val: `${rtText} &middot; ${vramText}`,
            sub: "Stage 1 inference budget",
            cls: ""
          }
        ];

        kpiEl.innerHTML = cards
          .map(
            (c) => `
              <div class="kpi-card">
                <span class="kpi-label">${c.label}</span>
                <span class="kpi-val ${c.cls}">${c.val}</span>
                <span class="kpi-sub">${c.sub}</span>
              </div>
            `
          )
          .join("");
      }

      function renderToolbarControls() {
        const camWrap = document.getElementById("camera-tier-btns");
        const camOptions = [
          { key: "all", label: "All Views", count: KPI.total_views || VIEWS.length },
          { key: "full", label: "Full Views", count: KPI.full_views || 0 },
          { key: "closeup", label: "Close-up Views", count: KPI.closeup_views || 0 }
        ];
        camWrap.innerHTML =
          `<span class="filter-label">Tier</span>` +
          camOptions
            .map(
              (o) => `
              <button
                type="button"
                class="chip-btn ${state.cameraTier === o.key ? "active" : ""}"
                data-cam-tier="${o.key}"
              >
                ${o.label} <span class="chip-count">${fmtInt(o.count)}</span>
              </button>`
            )
            .join("");

        const groupWrap = document.getElementById("group-filter-wrap");
        if (GROUPS.length > 1) {
          const opts = [`<option value="all">All Groups (${GROUPS.length})</option>`].concat(
            GROUPS.map(
              (g) =>
                `<option value="${escapeHtml(g.name)}" ${state.group === g.name ? "selected" : ""}>${escapeHtml(g.name)} (${g.count})</option>`
            )
          );
          groupWrap.innerHTML = `<span class="filter-label">Group</span><select id="group-select" class="select-ctrl">${opts.join("")}</select>`;
        } else {
          groupWrap.innerHTML = "";
        }

        const sizeWrap = document.getElementById("size-tier-btns");
        const sizeOptions = [
          { key: "all", label: "All Sizes", count: KPI.total_instances || 0, extra: "" },
          { key: "small", label: "Small", count: KPI.small_instances || 0, extra: "sz-small" },
          { key: "medium", label: "Medium", count: KPI.medium_instances || 0, extra: "" },
          { key: "large", label: "Large", count: KPI.large_instances || 0, extra: "" }
        ];
        sizeWrap.innerHTML =
          `<span class="filter-label">Size</span>` +
          sizeOptions
            .map(
              (o) => `
              <button
                type="button"
                class="chip-btn ${o.extra} ${state.sizeTier === o.key ? "active" : ""}"
                data-size-tier="${o.key}"
              >
                ${o.label} <span class="chip-count">${fmtInt(o.count)}</span>
              </button>`
            )
            .join("");

        const srcWrap = document.getElementById("source-btns");
        const srcOptions = [
          { key: "all", label: "All Sources", count: KPI.total_instances || 0, extra: "" },
          { key: "global", label: "Global", count: KPI.global_instances || 0, extra: "" },
          { key: "tile_only", label: "Tile-Only (+Zoom)", count: KPI.tile_only_instances || 0, extra: "src-tile" },
          { key: "both", label: "Both", count: KPI.both_instances || 0, extra: "src-both" }
        ];
        srcWrap.innerHTML =
          `<span class="filter-label">Source</span>` +
          srcOptions
            .map(
              (o) => `
              <button
                type="button"
                class="chip-btn ${o.extra} ${state.source === o.key ? "active" : ""}"
                data-source="${o.key}"
              >
                ${o.label} <span class="chip-count">${fmtInt(o.count)}</span>
              </button>`
            )
            .join("");

        const clsRow = document.getElementById("class-chips-row");
        const clsButtons = [
          `<span class="filter-label">Top Classes (Dynamic)</span>`,
          `<button type="button" class="chip-btn ${state.className === "all" ? "active" : ""}" data-cls="all">All Classes</button>`
        ].concat(
          TOP_CLASSES.map(
            (c) => `
              <button
                type="button"
                class="chip-btn ${state.className === c.name ? "active" : ""}"
                data-cls="${escapeHtml(c.name)}"
              >
                ${escapeHtml(c.name)} <span class="chip-count">${fmtInt(c.count)}</span>
              </button>`
          )
        );
        clsRow.innerHTML = clsButtons.join("");

        const anyFilter =
          state.search.trim() !== "" ||
          state.cameraTier !== "all" ||
          state.group !== "all" ||
          state.sizeTier !== "all" ||
          state.source !== "all" ||
          state.className !== "all";
        document.getElementById("reset-filters-btn").hidden = !anyFilter;
      }

      function renderGrid() {
        const filtered = getFilteredViews();
        const gridEl = document.getElementById("view-grid");
        const counterEl = document.getElementById("results-counter");

        const hasInstFilter =
          state.sizeTier !== "all" || state.source !== "all" || state.className !== "all";
        let matchedInstTotal = 0;
        for (const v of filtered) {
          if (hasInstFilter) {
            matchedInstTotal += (v.instances || []).filter(instanceMatchesFilter).length;
          } else {
            matchedInstTotal += v.counts ? v.counts.fused : (v.instances || []).length;
          }
        }
        counterEl.textContent = `${filtered.length} / ${VIEWS.length} views · ${fmtInt(matchedInstTotal)} inst`;

        if (filtered.length === 0) {
          gridEl.innerHTML = `
            <div class="empty-state">
              No views match the current filter combination. Try clearing search or resetting filters.
            </div>
          `;
          return;
        }

        gridEl.innerHTML = filtered
          .map((v) => {
            const idxPad = String(v.view_index).padStart(3, "0");
            const counts = v.counts || {};
            const matchedCount = hasInstFilter
              ? (v.instances || []).filter(instanceMatchesFilter).length
              : counts.fused || 0;
            const fusedLabel = hasInstFilter
              ? `${matchedCount}/${counts.fused || 0} matched`
              : `${counts.fused || 0} fused`;
            const tierCls = v.camera_tier === "closeup" ? "badge-tier-closeup" : "badge-tier-full";
            const tierTxt = v.camera_tier === "closeup" ? "Close-up" : "Full";
            const tileBadge =
              (counts.tile_only || 0) > 0
                ? `<span class="badge badge-tile-only">+${counts.tile_only} Tile-Only</span>`
                : "";
            const topClassesHtml = (v.top_classes || [])
              .slice(0, 4)
              .map((tc) => `<span class="cls-tag">${escapeHtml(tc.name)} (${tc.count})</span>`)
              .join("");

            return `
              <article class="view-card" data-view-index="${v.view_index}" tabindex="0">
                <div class="card-thumb-wrap">
                  <img
                    src="${escapeHtml(v.overlay_src)}"
                    alt="View ${idxPad}"
                    loading="lazy"
                    onerror="this.style.display='none';this.nextElementSibling.hidden=false;"
                  >
                  <div class="thumb-fallback" hidden>Overlay missing<br>${escapeHtml(v.overlay_src)}</div>
                  <div class="thumb-overlay-top">
                    <div style="display:flex;gap:4px;flex-wrap:wrap;">
                      <span class="badge badge-view">#${idxPad}</span>
                      <span class="badge ${tierCls}">${tierTxt}</span>
                    </div>
                    ${tileBadge}
                  </div>
                </div>
                <div class="card-body">
                  <div class="card-title-row">
                    <span class="card-group" title="${escapeHtml(v.filename)}">${escapeHtml(v.group)}</span>
                    <span style="font-family:var(--mono);font-size:0.68rem;color:var(--muted);">${v.width}&times;${v.height}</span>
                  </div>
                  <div class="card-stats-row">
                    <span class="stat-pill">${fusedLabel}</span>
                    <span class="stat-pill small">${counts.small || 0} small</span>
                    <span class="stat-pill tile">${counts.tile_only || 0} tile</span>
                    <span class="stat-pill">${counts.global || 0} glob &middot; ${counts.both || 0} both</span>
                  </div>
                  <div class="card-classes">${topClassesHtml}</div>
                </div>
              </article>
            `;
          })
          .join("");
      }

      function getCurrentModalView() {
        if (state.modalViewIndex === null) return null;
        return VIEWS.find((v) => v.view_index === state.modalViewIndex) || null;
      }

      function getLayerSrc(view, layer) {
        if (!view) return "";
        if (layer === "original") return view.original_src;
        if (layer === "priority") return view.priority_src;
        return view.overlay_src;
      }

      function loadImageCached(src, onReady) {
        if (!src) return;
        let rec = imageCache.get(src);
        if (!rec) {
          const img = new Image();
          rec = { img, loaded: false, failed: false, listeners: [] };
          imageCache.set(src, rec);
          img.onload = () => {
            rec.loaded = true;
            const cbs = rec.listeners.splice(0, rec.listeners.length);
            cbs.forEach((fn) => fn(rec));
          };
          img.onerror = () => {
            rec.failed = true;
            const cbs = rec.listeners.splice(0, rec.listeners.length);
            cbs.forEach((fn) => fn(rec));
          };
          img.src = src;
        }
        if (rec.loaded || rec.failed) {
          onReady(rec);
        } else {
          rec.listeners.push(onReady);
        }
      }

      function drawCheckerboard(ctx, w, h) {
        ctx.fillStyle = "#0b111c";
        ctx.fillRect(0, 0, w, h);
        const step = 16;
        ctx.fillStyle = "#121c2e";
        for (let y = 0; y < h; y += step) {
          for (let x = ((y / step) % 2) * step; x < w; x += step * 2) {
            ctx.fillRect(x, y, step, step);
          }
        }
      }

      function drawVectorBoxes(ctx, view, scaleX, scaleY, offsetX, offsetY, fontScale) {
        if (!state.showBoxes) return;
        const insts = view.instances || [];
        const hasFilter =
          state.sizeTier !== "all" || state.source !== "all" || state.className !== "all";

        // Draw non-highlighted first, then hovered/pinned on top.
        const ordered = insts.slice().sort((a, b) => {
          const aHi = a.inst_id === state.hoveredInstId || a.inst_id === state.pinnedInstId ? 1 : 0;
          const bHi = b.inst_id === state.hoveredInstId || b.inst_id === state.pinnedInstId ? 1 : 0;
          return aHi - bHi;
        });

        for (const inst of ordered) {
          const matched = !hasFilter || instanceMatchesFilter(inst);
          const isPinned = inst.inst_id === state.pinnedInstId;
          const isHovered = inst.inst_id === state.hoveredInstId;
          const [x1, y1, x2, y2] = inst.bbox_xyxy || [0, 0, 0, 0];
          const dx = offsetX + x1 * scaleX;
          const dy = offsetY + y1 * scaleY;
          const dw = Math.max(1, (x2 - x1) * scaleX);
          const dh = Math.max(1, (y2 - y1) * scaleY);

          const baseColor = SOURCE_COLORS[inst.source] || "#38bdf8";
          ctx.save();
          ctx.globalAlpha = isPinned || isHovered ? 1.0 : matched ? 0.88 : 0.16;
          ctx.strokeStyle = isPinned ? "#ffffff" : baseColor;
          ctx.lineWidth = isPinned ? 3.0 : isHovered ? 2.6 : 1.6;
          ctx.strokeRect(dx, dy, dw, dh);

          if (isPinned || isHovered) {
            ctx.fillStyle = baseColor;
            ctx.globalAlpha = 0.14;
            ctx.fillRect(dx, dy, dw, dh);
          }

          if ((state.showLabels && matched) || isPinned || isHovered) {
            ctx.globalAlpha = 0.94;
            const label = `${inst.class_name} ${(Number(inst.score || 0)).toFixed(2)}`;
            const px = Math.max(10, Math.round(11 * fontScale));
            ctx.font = `600 ${px}px ui-monospace, SFMono-Regular, Menlo, monospace`;
            const tw = ctx.measureText(label).width;
            const lh = px + 5;
            const ly = dy >= lh ? dy - lh : dy;
            ctx.fillStyle = "rgba(8, 12, 20, 0.88)";
            ctx.fillRect(dx, ly, tw + 8, lh);
            ctx.fillStyle = isPinned ? "#ffffff" : baseColor;
            ctx.fillText(label, dx + 4, ly + px);
          }
          ctx.restore();
        }
      }

      function renderModalCanvas() {
        const view = getCurrentModalView();
        if (!view) return;
        const stage = document.getElementById("canvas-stage");
        const canvas = document.getElementById("modal-canvas");
        const rect = stage.getBoundingClientRect();
        const availW = Math.max(240, Math.floor(rect.width - 20));
        const availH = Math.max(240, Math.floor(rect.height - 20));

        const natW = Math.max(1, view.width || 1536);
        const natH = Math.max(1, view.height || 1536);
        const scale = Math.min(availW / natW, availH / natH);
        const cssW = Math.max(120, Math.floor(natW * scale));
        const cssH = Math.max(120, Math.floor(natH * scale));
        const dpr = Math.min(window.devicePixelRatio || 1, 2);

        canvas.style.width = `${cssW}px`;
        canvas.style.height = `${cssH}px`;
        canvas.width = Math.round(cssW * dpr);
        canvas.height = Math.round(cssH * dpr);

        const ctx = canvas.getContext("2d");
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        drawCheckerboard(ctx, cssW, cssH);

        const src = getLayerSrc(view, state.activeLayer);
        lastDrawMetrics = { cssW, cssH, natW, natH, scaleX: cssW / natW, scaleY: cssH / natH };

        loadImageCached(src, (rec) => {
          if (!state.modalOpen || state.modalViewIndex !== view.view_index) return;
          if (getLayerSrc(view, state.activeLayer) !== src) return;

          ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
          drawCheckerboard(ctx, cssW, cssH);

          if (rec.loaded) {
            ctx.drawImage(rec.img, 0, 0, cssW, cssH);
          } else {
            ctx.fillStyle = "#94a3b8";
            ctx.font = "13px ui-monospace, monospace";
            ctx.textAlign = "center";
            ctx.fillText(`Image unavailable: ${src}`, cssW / 2, cssH / 2);
          }

          drawVectorBoxes(ctx, view, cssW / natW, cssH / natH, 0, 0, 1.0);

          // 2x Magnifying Loupe on hover
          if (
            state.loupeEnabled &&
            pointerInsideCanvas &&
            pointerStageX >= 0 &&
            pointerStageY >= 0
          ) {
            const loupeR = 96;
            const zoom = 2.0;
            const cx = pointerStageX;
            const cy = pointerStageY;
            const imgX = cx * (natW / cssW);
            const imgY = cy * (natH / cssH);
            const srcHalfW = loupeR / ((cssW / natW) * zoom);
            const srcHalfH = loupeR / ((cssH / natH) * zoom);

            let lx = cx;
            let ly = cy;
            if (lx - loupeR < 4) lx = loupeR + 4;
            if (lx + loupeR > cssW - 4) lx = cssW - loupeR - 4;
            if (ly - loupeR < 4) ly = loupeR + 4;
            if (ly + loupeR > cssH - 4) ly = cssH - loupeR - 4;

            ctx.save();
            ctx.beginPath();
            ctx.arc(lx, ly, loupeR, 0, Math.PI * 2);
            ctx.clip();
            drawCheckerboard(ctx, cssW, cssH);

            if (rec.loaded) {
              const imgNatW = rec.img.naturalWidth || natW;
              const imgNatH = rec.img.naturalHeight || natH;
              const imgScaleX = imgNatW / natW;
              const imgScaleY = imgNatH / natH;
              const sx = (imgX - srcHalfW) * imgScaleX;
              const sy = (imgY - srcHalfH) * imgScaleY;
              const sw = srcHalfW * 2 * imgScaleX;
              const sh = srcHalfH * 2 * imgScaleY;
              const dstScaleX = (loupeR * 2) / sw;
              const dstScaleY = (loupeR * 2) / sh;

              const csx = Math.max(0, sx);
              const csy = Math.max(0, sy);
              const cex = Math.min(imgNatW, sx + sw);
              const cey = Math.min(imgNatH, sy + sh);
              if (cex > csx && cey > csy) {
                ctx.drawImage(
                  rec.img,
                  csx,
                  csy,
                  cex - csx,
                  cey - csy,
                  lx - loupeR + (csx - sx) * dstScaleX,
                  ly - loupeR + (csy - sy) * dstScaleY,
                  (cex - csx) * dstScaleX,
                  (cey - csy) * dstScaleY
                );
              }
              const boxScaleX = (loupeR * 2) / (srcHalfW * 2);
              const boxScaleY = (loupeR * 2) / (srcHalfH * 2);
              const offX = lx - loupeR - (imgX - srcHalfW) * boxScaleX;
              const offY = ly - loupeR - (imgY - srcHalfH) * boxScaleY;
              drawVectorBoxes(ctx, view, boxScaleX, boxScaleY, offX, offY, 1.05);
            }

            // Crosshair inside loupe
            ctx.strokeStyle = "rgba(255,255,255,0.65)";
            ctx.lineWidth = 1;
            ctx.beginPath();
            ctx.moveTo(lx - 10, ly);
            ctx.lineTo(lx + 10, ly);
            ctx.moveTo(lx, ly - 10);
            ctx.lineTo(lx, ly + 10);
            ctx.stroke();
            ctx.restore();

            // Loupe border ring + badge
            ctx.save();
            ctx.beginPath();
            ctx.arc(lx, ly, loupeR, 0, Math.PI * 2);
            ctx.strokeStyle = "#fbbf24";
            ctx.lineWidth = 2.2;
            ctx.stroke();
            ctx.fillStyle = "rgba(8,12,20,0.9)";
            ctx.fillRect(lx - 18, ly + loupeR - 18, 36, 15);
            ctx.fillStyle = "#fde68a";
            ctx.font = "700 10px ui-monospace, monospace";
            ctx.textAlign = "center";
            ctx.fillText("2x", lx, ly + loupeR - 7);
            ctx.restore();
          }
        });
      }

      function hitTestInstance(view, canvasX, canvasY) {
        if (!view || !lastDrawMetrics) return null;
        const ix = canvasX / lastDrawMetrics.scaleX;
        const iy = canvasY / lastDrawMetrics.scaleY;
        const hasFilter =
          state.sizeTier !== "all" || state.source !== "all" || state.className !== "all";

        let best = null;
        let bestArea = Infinity;
        for (const inst of view.instances || []) {
          if (hasFilter && !instanceMatchesFilter(inst)) continue;
          const [x1, y1, x2, y2] = inst.bbox_xyxy || [0, 0, 0, 0];
          if (ix >= x1 && ix <= x2 && iy >= y1 && iy <= y2) {
            const area = Math.max(0.01, (x2 - x1) * (y2 - y1));
            if (area < bestArea) {
              bestArea = area;
              best = inst;
            }
          }
        }
        return best;
      }

      function updateTooltip(inst, stageClientX, stageClientY) {
        const tt = document.getElementById("hover-tooltip");
        if (!inst) {
          tt.hidden = true;
          return;
        }
        const tilesStr =
          Array.isArray(inst.tile_ids) && inst.tile_ids.length > 0
            ? inst.tile_ids.join(", ")
            : "—";
        const areaPct = (Number(inst.area_frac || 0) * 100).toFixed(3);
        tt.innerHTML = `
          <div class="tt-row"><span class="tt-k">inst_id</span><span class="tt-v">${escapeHtml(inst.inst_id)}</span></div>
          <div class="tt-row"><span class="tt-k">class_name</span><span class="tt-v">${escapeHtml(inst.class_name)}</span></div>
          <div class="tt-row"><span class="tt-k">score</span><span class="tt-v">${Number(inst.score || 0).toFixed(3)}</span></div>
          <div class="tt-row"><span class="tt-k">size_tier</span><span class="tt-v">${escapeHtml(inst.size_tier)}</span></div>
          <div class="tt-row"><span class="tt-k">source</span><span class="tt-v tag-src-${escapeHtml(inst.source)}">${escapeHtml(SOURCE_LABELS[inst.source] || inst.source)}</span></div>
          <div class="tt-row"><span class="tt-k">area_frac</span><span class="tt-v">${Number(inst.area_frac || 0).toFixed(5)} (${areaPct}%)</span></div>
          <div class="tt-row"><span class="tt-k">tile_ids</span><span class="tt-v">${escapeHtml(tilesStr)}</span></div>
        `;
        const stage = document.getElementById("canvas-stage");
        const sRect = stage.getBoundingClientRect();
        const left = Math.min(Math.max(8, stageClientX + 16), Math.max(8, sRect.width - 250));
        const top = Math.min(Math.max(8, stageClientY - 12), Math.max(8, sRect.height - 165));
        tt.style.left = `${left}px`;
        tt.style.top = `${top}px`;
        tt.hidden = false;
      }

      function renderSidebarInstances() {
        const view = getCurrentModalView();
        if (!view) return;
        const c = view.counts || {};
        document.getElementById("sidebar-summary").innerHTML = `
          <span class="stat-pill">${c.fused || 0} fused</span>
          <span class="stat-pill" style="color:var(--src-global)">${c.global || 0} global</span>
          <span class="stat-pill tile">${c.tile_only || 0} tile-only</span>
          <span class="stat-pill" style="color:var(--src-both)">${c.both || 0} both</span>
          <span class="stat-pill small">${c.small || 0} small</span>
        `;

        const hasFilter =
          state.sizeTier !== "all" || state.source !== "all" || state.className !== "all";
        let list = (view.instances || []).slice();
        if (state.matchedOnlyInList && hasFilter) {
          list = list.filter(instanceMatchesFilter);
        }

        const sorters = {
          score_desc: (a, b) => (b.score || 0) - (a.score || 0),
          area_asc: (a, b) => (a.area_frac || 0) - (b.area_frac || 0),
          area_desc: (a, b) => (b.area_frac || 0) - (a.area_frac || 0),
          tile_first: (a, b) => {
            const rank = { tile_only: 0, both: 1, global: 2 };
            const d = (rank[a.source] ?? 9) - (rank[b.source] ?? 9);
            return d !== 0 ? d : (b.score || 0) - (a.score || 0);
          },
          class_asc: (a, b) => String(a.class_name).localeCompare(String(b.class_name))
        };
        list.sort(sorters[state.sortMode] || sorters.score_desc);

        const listEl = document.getElementById("inst-list");
        if (list.length === 0) {
          listEl.innerHTML = `<div style="padding:18px;text-align:center;color:var(--muted);font-size:0.8rem;">No instances match in this view.</div>`;
          return;
        }

        listEl.innerHTML = list
          .map((inst) => {
            const matched = !hasFilter || instanceMatchesFilter(inst);
            const isHovered = inst.inst_id === state.hoveredInstId;
            const isPinned = inst.inst_id === state.pinnedInstId;
            const tiles =
              Array.isArray(inst.tile_ids) && inst.tile_ids.length > 0
                ? `tiles: ${inst.tile_ids.join(",")}`
                : "tiles: —";
            return `
              <div
                class="inst-item ${isHovered ? "hovered" : ""} ${isPinned ? "pinned" : ""} ${!matched ? "dimmed" : ""}"
                data-inst-id="${escapeHtml(inst.inst_id)}"
              >
                <div class="inst-top">
                  <span class="inst-cls">${escapeHtml(inst.class_name)}</span>
                  <span class="inst-score">${Number(inst.score || 0).toFixed(3)}</span>
                </div>
                <div class="inst-meta">
                  <span>${escapeHtml(inst.inst_id)}</span>
                  <span class="tag-src-${escapeHtml(inst.source)}">${escapeHtml(SOURCE_LABELS[inst.source] || inst.source)}</span>
                  <span>${escapeHtml(inst.size_tier)}</span>
                  <span>area ${(Number(inst.area_frac || 0) * 100).toFixed(2)}%</span>
                  <span>${escapeHtml(tiles)}</span>
                </div>
              </div>
            `;
          })
          .join("");
      }

      function syncModalChrome() {
        const view = getCurrentModalView();
        if (!view) return;
        const idxPad = String(view.view_index).padStart(3, "0");
        document.getElementById("modal-view-title").textContent = `View #${idxPad}`;
        document.getElementById("modal-view-sub").textContent =
          `${view.group} · ${view.camera_tier} · ${view.filename} · ${view.width}×${view.height}`;

        const filtered = getFilteredViews();
        const navList = filtered.length > 0 ? filtered : VIEWS;
        const pos = navList.findIndex((v) => v.view_index === view.view_index);
        document.getElementById("modal-prev-btn").disabled = pos <= 0;
        document.getElementById("modal-next-btn").disabled = pos < 0 || pos >= navList.length - 1;

        document.querySelectorAll("#layer-btns .tool-btn").forEach((btn) => {
          btn.classList.toggle("active", btn.getAttribute("data-layer") === state.activeLayer);
        });
        document.getElementById("toggle-boxes-btn").classList.toggle("active", state.showBoxes);
        document.getElementById("toggle-labels-btn").classList.toggle("active", state.showLabels);
        document.getElementById("toggle-loupe-btn").classList.toggle("active", state.loupeEnabled);
      }

      function openModal(viewIndex) {
        const view = VIEWS.find((v) => v.view_index === viewIndex);
        if (!view) return;
        state.modalOpen = true;
        state.modalViewIndex = viewIndex;
        state.hoveredInstId = null;
        state.pinnedInstId = null;
        document.getElementById("hover-tooltip").hidden = true;
        document.getElementById("inspector-modal").hidden = false;
        syncModalChrome();
        renderSidebarInstances();
        requestAnimationFrame(() => renderModalCanvas());
      }

      function closeModal() {
        state.modalOpen = false;
        state.hoveredInstId = null;
        state.pinnedInstId = null;
        pointerInsideCanvas = false;
        document.getElementById("hover-tooltip").hidden = true;
        document.getElementById("inspector-modal").hidden = true;
      }

      function stepModal(delta) {
        const filtered = getFilteredViews();
        const navList = filtered.length > 0 ? filtered : VIEWS;
        const curPos = navList.findIndex((v) => v.view_index === state.modalViewIndex);
        if (curPos < 0) return;
        const nextPos = curPos + delta;
        if (nextPos >= 0 && nextPos < navList.length) {
          openModal(navList[nextPos].view_index);
        }
      }

      function refreshAll() {
        renderToolbarControls();
        renderGrid();
        if (state.modalOpen) {
          syncModalChrome();
          renderSidebarInstances();
          renderModalCanvas();
        }
      }

      // Wire filter events via delegation
      document.getElementById("search-input").addEventListener("input", (e) => {
        state.search = e.target.value || "";
        refreshAll();
      });

      document.getElementById("search-clear").addEventListener("click", () => {
        state.search = "";
        document.getElementById("search-input").value = "";
        refreshAll();
      });

      document.getElementById("camera-tier-btns").addEventListener("click", (e) => {
        const btn = e.target.closest("[data-cam-tier]");
        if (!btn) return;
        state.cameraTier = btn.getAttribute("data-cam-tier") || "all";
        refreshAll();
      });

      document.getElementById("group-filter-wrap").addEventListener("change", (e) => {
        if (e.target && e.target.id === "group-select") {
          state.group = e.target.value || "all";
          refreshAll();
        }
      });

      document.getElementById("size-tier-btns").addEventListener("click", (e) => {
        const btn = e.target.closest("[data-size-tier]");
        if (!btn) return;
        state.sizeTier = btn.getAttribute("data-size-tier") || "all";
        refreshAll();
      });

      document.getElementById("source-btns").addEventListener("click", (e) => {
        const btn = e.target.closest("[data-source]");
        if (!btn) return;
        state.source = btn.getAttribute("data-source") || "all";
        refreshAll();
      });

      document.getElementById("class-chips-row").addEventListener("click", (e) => {
        const btn = e.target.closest("[data-cls]");
        if (!btn) return;
        const nextCls = btn.getAttribute("data-cls") || "all";
        state.className = state.className === nextCls && nextCls !== "all" ? "all" : nextCls;
        refreshAll();
      });

      document.getElementById("reset-filters-btn").addEventListener("click", () => {
        state.search = "";
        state.cameraTier = "all";
        state.group = "all";
        state.sizeTier = "all";
        state.source = "all";
        state.className = "all";
        document.getElementById("search-input").value = "";
        refreshAll();
      });

      // Card grid click / Enter key
      document.getElementById("view-grid").addEventListener("click", (e) => {
        const card = e.target.closest(".view-card");
        if (!card) return;
        const idx = Number(card.getAttribute("data-view-index"));
        if (Number.isFinite(idx)) {
          setTimeout(() => openModal(idx), 0);
        }
      });

      document.getElementById("view-grid").addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          const card = e.target.closest(".view-card");
          if (!card) return;
          e.preventDefault();
          const idx = Number(card.getAttribute("data-view-index"));
          if (Number.isFinite(idx)) openModal(idx);
        }
      });

      // Modal backdrop safe dismissal (requires pointerdown AND click on backdrop itself)
      const modalEl = document.getElementById("inspector-modal");
      modalEl.addEventListener("pointerdown", (e) => {
        backdropPointerDown = e.target === modalEl;
      });
      modalEl.addEventListener("click", (e) => {
        if (backdropPointerDown && e.target === modalEl) {
          closeModal();
        }
        backdropPointerDown = false;
      });

      document.getElementById("modal-close-btn").addEventListener("click", closeModal);
      document.getElementById("modal-prev-btn").addEventListener("click", () => stepModal(-1));
      document.getElementById("modal-next-btn").addEventListener("click", () => stepModal(1));

      document.getElementById("layer-btns").addEventListener("click", (e) => {
        const btn = e.target.closest("[data-layer]");
        if (!btn) return;
        state.activeLayer = btn.getAttribute("data-layer") || "overlay";
        syncModalChrome();
        renderModalCanvas();
      });

      document.getElementById("toggle-boxes-btn").addEventListener("click", () => {
        state.showBoxes = !state.showBoxes;
        syncModalChrome();
        renderModalCanvas();
      });

      document.getElementById("toggle-labels-btn").addEventListener("click", () => {
        state.showLabels = !state.showLabels;
        syncModalChrome();
        renderModalCanvas();
      });

      document.getElementById("toggle-loupe-btn").addEventListener("click", () => {
        state.loupeEnabled = !state.loupeEnabled;
        syncModalChrome();
        renderModalCanvas();
      });

      document.getElementById("inst-sort-select").addEventListener("change", (e) => {
        state.sortMode = e.target.value || "score_desc";
        renderSidebarInstances();
      });

      document.getElementById("inst-match-only").addEventListener("change", (e) => {
        state.matchedOnlyInList = Boolean(e.target.checked);
        renderSidebarInstances();
      });

      // Canvas hover hit-testing + loupe + pin
      const canvasEl = document.getElementById("modal-canvas");
      const stageEl = document.getElementById("canvas-stage");

      canvasEl.addEventListener("pointermove", (e) => {
        const view = getCurrentModalView();
        if (!view) return;
        const cRect = canvasEl.getBoundingClientRect();
        const sRect = stageEl.getBoundingClientRect();
        const cx = e.clientX - cRect.left;
        const cy = e.clientY - cRect.top;
        pointerStageX = cx;
        pointerStageY = cy;
        pointerInsideCanvas = cx >= 0 && cy >= 0 && cx <= cRect.width && cy <= cRect.height;

        const hit = hitTestInstance(view, cx, cy);
        const nextHover = hit ? hit.inst_id : null;
        if (nextHover !== state.hoveredInstId) {
          state.hoveredInstId = nextHover;
          renderSidebarInstances();
        }
        updateTooltip(hit, e.clientX - sRect.left, e.clientY - sRect.top);
        renderModalCanvas();
      });

      canvasEl.addEventListener("pointerleave", () => {
        pointerInsideCanvas = false;
        if (state.hoveredInstId !== null) {
          state.hoveredInstId = null;
          renderSidebarInstances();
        }
        document.getElementById("hover-tooltip").hidden = true;
        renderModalCanvas();
      });

      canvasEl.addEventListener("click", (e) => {
        const view = getCurrentModalView();
        if (!view) return;
        const cRect = canvasEl.getBoundingClientRect();
        const hit = hitTestInstance(view, e.clientX - cRect.left, e.clientY - cRect.top);
        state.pinnedInstId = hit ? (state.pinnedInstId === hit.inst_id ? null : hit.inst_id) : null;
        renderSidebarInstances();
        renderModalCanvas();
        if (state.pinnedInstId) {
          const item = document.querySelector(`.inst-item[data-inst-id="${CSS.escape(state.pinnedInstId)}"]`);
          if (item) item.scrollIntoView({ block: "nearest" });
        }
      });

      // Sidebar list hover / click
      const instListEl = document.getElementById("inst-list");
      instListEl.addEventListener("mouseover", (e) => {
        const row = e.target.closest(".inst-item");
        const nextId = row ? row.getAttribute("data-inst-id") : null;
        if (nextId !== state.hoveredInstId) {
          state.hoveredInstId = nextId;
          renderModalCanvas();
        }
      });

      instListEl.addEventListener("mouseleave", () => {
        if (state.hoveredInstId !== null) {
          state.hoveredInstId = null;
          renderModalCanvas();
        }
      });

      instListEl.addEventListener("click", (e) => {
        const row = e.target.closest(".inst-item");
        if (!row) return;
        const id = row.getAttribute("data-inst-id");
        state.pinnedInstId = state.pinnedInstId === id ? null : id;
        renderSidebarInstances();
        renderModalCanvas();
      });

      // Keyboard navigation
      document.addEventListener("keydown", (e) => {
        if (!state.modalOpen) return;
        if (e.key === "Escape") {
          e.preventDefault();
          closeModal();
        } else if (e.key === "ArrowLeft") {
          e.preventDefault();
          stepModal(-1);
        } else if (e.key === "ArrowRight") {
          e.preventDefault();
          stepModal(1);
        } else if (e.key === "l" || e.key === "L") {
          state.loupeEnabled = !state.loupeEnabled;
          syncModalChrome();
          renderModalCanvas();
        }
      });

      window.addEventListener("resize", () => {
        if (state.modalOpen) renderModalCanvas();
      });

      renderHeaderAndKPIs();
      refreshAll();
    })();
  </script>
</body>
</html>
"""


def build_stage1_html(payload: dict[str, Any]) -> str:
    """Render the self-contained Stage 1 HTML detection inspector."""
    json_blob = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    page_title = html.escape(str(payload.get("title") or "Stage 1 Detection Inspector"))
    return (
        _HTML_TEMPLATE.replace("__PAGE_TITLE__", page_title).replace("__PAYLOAD_JSON__", json_blob)
    )


def generate_stage1_viewer(out_dir: Path) -> tuple[Path, dict[str, Any]]:
    """Load Stage 1 artifacts from `out_dir` and write `stage1_detection_inspector.html`."""
    det_path = out_dir / "detections_2d.json"
    if not det_path.is_file():
        raise FileNotFoundError(f"Missing required detections file: {det_path}")

    detections_raw = json.loads(det_path.read_text(encoding="utf-8"))
    summary_raw = _read_json_optional(out_dir / "stage1_summary.json")
    audit_raw = _read_json_optional(out_dir / "stage1_audit_report.json")

    payload = prepare_stage1_payload(
        detections_raw,
        summary_raw if isinstance(summary_raw, dict) else None,
        audit_raw if isinstance(audit_raw, dict) else None,
    )
    html_doc = build_stage1_html(payload)

    out_dir.mkdir(parents=True, exist_ok=True)
    html_path = out_dir / "stage1_detection_inspector.html"
    html_path.write_text(html_doc, encoding="utf-8")
    return html_path, payload


def _write_synthetic_image(path: Path, size: tuple[int, int], rgb: tuple[int, int, int], fmt: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        from PIL import Image  # type: ignore

        mode = "RGBA" if fmt.upper() == "PNG" else "RGB"
        color = (*rgb, 255) if mode == "RGBA" else rgb
        img = Image.new(mode, size, color)
        img.save(path, format=fmt.upper())
        return
    except ImportError:
        pass

    # Pure-Python minimal PNG fallback if Pillow is unavailable
    w, h = size
    raw_rows = b"".join(b"\x00" + bytes(rgb) * w for _ in range(h))

    def _chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack("!I", len(data))
            + tag
            + data
            + struct.pack("!I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    ihdr = struct.pack("!IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw_rows))
        + _chunk(b"IEND", b"")
    )
    path.write_bytes(png_bytes)


def _extract_inline_scripts(html_doc: str) -> list[str]:
    """Extract executable inline <script> blocks (excluding type='application/json')."""
    scripts: list[str] = []
    pattern = re.compile(r"<script([^>]*)>(.*?)</script>", re.IGNORECASE | re.DOTALL)
    for attrs, body in pattern.findall(html_doc):
        if "application/json" in attrs.lower():
            continue
        if "src=" in attrs.lower():
            raise AssertionError(f"External script attribute disallowed in offline HTML: {attrs}")
        if body.strip():
            scripts.append(body)
    return scripts


def run_self_test() -> int:
    """Create a synthetic 4-view dataset, build HTML, and verify JS via `node --check`."""
    with tempfile.TemporaryDirectory(prefix="stage1_viewer_selftest_") as tmp_root_str:
        tmp_root = Path(tmp_root_str)
        capture_imgs = tmp_root / "capture_1536" / "images"
        stage1_dir = tmp_root / "stage1_detect"
        overlays_dir = stage1_dir / "overlays"
        priority_dir = stage1_dir / "priority_maps"

        synth_views = []
        synth_classes = ["class_alpha", "class_beta", "class_gamma", "class_delta"]
        for i in range(4):
            is_cu = i >= 2
            group = "tierA_full" if not is_cu else f"closeup_zone_{i - 2}"
            orig_name = f"view_{i:03d}_{group}.png"
            _write_synthetic_image(capture_imgs / orig_name, (128, 128), (20 + i * 30, 80, 140), "PNG")
            _write_synthetic_image(overlays_dir / f"view_{i:03d}.jpg", (128, 128), (40 + i * 25, 110, 90), "JPEG")
            _write_synthetic_image(priority_dir / f"view_{i:03d}.png", (128, 128), (180, 50 + i * 30, 40), "PNG")

            insts = [
                {
                    "inst_id": f"v{i:03d}_000",
                    "class_name": synth_classes[i % len(synth_classes)],
                    "score": 0.91 - i * 0.04,
                    "bbox_xyxy": [12.0, 14.0, 74.0, 82.0],
                    "area_frac": 0.257,
                    "size_tier": "large",
                    "source": "global",
                    "tile_ids": [],
                },
                {
                    "inst_id": f"v{i:03d}_001",
                    "class_name": synth_classes[(i + 1) % len(synth_classes)],
                    "score": 0.78,
                    "bbox_xyxy": [80.0, 84.0, 92.0, 96.0],
                    "area_frac": 0.0088,
                    "size_tier": "medium",
                    "source": "both",
                    "tile_ids": [1],
                },
                {
                    "inst_id": f"v{i:03d}_002",
                    "class_name": synth_classes[(i + 2) % len(synth_classes)],
                    "score": 0.66,
                    "bbox_xyxy": [22.0, 24.0, 28.0, 30.0],
                    "area_frac": 0.0022,
                    "size_tier": "small",
                    "source": "tile_only",
                    "tile_ids": [2, 5],
                },
            ]
            synth_views.append(
                {
                    "view_index": i,
                    "file_path": f"../capture_1536/images/{orig_name}",
                    "overlay_path": f"overlays/view_{i:03d}.jpg",
                    "priority_map_path": f"priority_maps/view_{i:03d}.png",
                    "width": 128,
                    "height": 128,
                    "group": group,
                    "is_closeup": is_cu,
                    "instances": insts,
                }
            )

        (stage1_dir / "detections_2d.json").write_text(
            json.dumps({"resolution": [128, 128], "views": synth_views}, indent=2),
            encoding="utf-8",
        )
        (stage1_dir / "stage1_summary.json").write_text(
            json.dumps(
                {
                    "detector_name": "GenericPromptFree2D",
                    "runtime_sec": 12.34,
                    "peak_vram_gb": 2.45,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        (stage1_dir / "stage1_audit_report.json").write_text(
            json.dumps(
                {
                    "zoom_tile_gain_pct": 33.33,
                    "small_obj_zoom_gain_pct": 100.0,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        html_path, payload = generate_stage1_viewer(stage1_dir)
        html_doc = html_path.read_text(encoding="utf-8")

        if "http://" in html_doc.lower() or "https://" in html_doc.lower():
            raise AssertionError("Offline HTML must not contain external http(s) URLs.")
        if payload["kpi"]["total_views"] != 4 or payload["kpi"]["total_instances"] != 12:
            raise AssertionError(f"Unexpected KPI counts in self-test: {payload['kpi']}")

        scripts = _extract_inline_scripts(html_doc)
        if not scripts:
            raise AssertionError("No inline executable <script> blocks found.")

        js_check_path = tmp_root / "extracted_check.js"
        js_check_path.write_text("\n;\n".join(scripts), encoding="utf-8")
        proc = subprocess.run(
            ["node", "--check", str(js_check_path)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if proc.returncode != 0:
            raise AssertionError(
                f"node --check failed (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
            )

        print(
            f"[SELF-TEST OK] Built {html_path.name} ({len(html_doc):,} chars), "
            f"views={payload['kpi']['total_views']}, instances={payload['kpi']['total_instances']}, "
            f"classes={payload['kpi']['discovered_classes_count']}, node --check PASSED (0 JS syntax errors)."
        )
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build 100% offline Stage 1 prompt-free 2D detection inspector HTML."
    )
    parser.add_argument(
        "--out-dir",
        default=DEFAULT_OUT_DIR,
        help=f"Stage 1 output directory containing detections_2d.json (default: {DEFAULT_OUT_DIR})",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run self-test with 4 synthetic views and validate JS syntax via `node --check`.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return run_self_test()

    out_dir = Path(args.out_dir)
    try:
        html_path, payload = generate_stage1_viewer(out_dir)
    except (FileNotFoundError, json.JSONDecodeError, OSError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    kpi = payload["kpi"]
    print(
        f"[OK] Generated Stage 1 inspector: {html_path} "
        f"(views={kpi['total_views']}, instances={kpi['total_instances']}, "
        f"classes={kpi['discovered_classes_count']}, "
        f"zoom_gain={kpi['zoom_tile_gain_pct']:.1f}%)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
