#!/usr/bin/env python3
"""mod_03_build_capture_gallery_viewer.py

Generates a 100% offline, self-contained HTML inspection dashboard
(`lowpoly_city_capture_inspector.html`) from `capture_{res}/cameras_meta.json`
and optional `capture_audit_report.json`.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


DEFAULT_OUT_DIR = r"c:\doan\colmap_sift\stage1_ryzen5_output\lowpoly_city_modular_pipeline"

TIER_DEFINITIONS = [
    ("A", "Tier A Mid +28°", "#38bdf8"),
    ("B", "Tier B Low +14°", "#34d399"),
    ("C", "Tier C High +52°/+76°", "#a78bfa"),
    ("D", "Tier D Rim -12°", "#fb923c"),
    ("E", "Tier E Close-Up", "#f472b6"),
]


def _safe_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _first_float(d: dict[str, Any], *keys: str) -> float | None:
    for key in keys:
        if key in d:
            val = _safe_float(d.get(key))
            if val is not None:
                return val
    return None


def _safe_vec3(val: Any) -> list[float] | None:
    if not isinstance(val, (list, tuple)) or len(val) < 3:
        return None
    out: list[float] = []
    for item in val[:3]:
        num = _safe_float(item)
        if num is None:
            return None
        out.append(num)
    return out


def _vec_dist(a: list[float], b: list[float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def classify_tier(frame: dict[str, Any]) -> tuple[str, str]:
    """Map a frame metadata dict to one of tiers A..E and its display label."""
    raw = str(
        frame.get("group")
        or frame.get("tier")
        or frame.get("tier_name")
        or frame.get("category")
        or ""
    ).strip()
    low = raw.lower()
    fname = str(frame.get("file_path") or frame.get("filename") or "").lower()
    combined = f"{low} {fname}"

    if "tier_a" in combined or "tier a" in combined or low == "a" or "mid" in low:
        return "A", "Tier A Mid +28°"
    if "tier_b" in combined or "tier b" in combined or low == "b" or "low" in low:
        return "B", "Tier B Low +14°"
    if "tier_c" in combined or "tier c" in combined or low == "c" or "high" in low or "zenith" in low:
        return "C", "Tier C High +52°/+76°"
    if "tier_d" in combined or "tier d" in combined or low == "d" or "rim" in low or "under" in low:
        return "D", "Tier D Rim -12°"
    if (
        "tier_e" in combined
        or "tier e" in combined
        or low == "e"
        or "close" in combined
        or "detail" in low
        or "zone_" in combined
    ):
        return "E", "Tier E Close-Up"

    zone = str(frame.get("zone") or "").strip().lower()
    if zone and zone not in {"full", "island", "global", "all", "overview", "-", "none"}:
        return "E", "Tier E Close-Up"

    elev = _safe_float(frame.get("elevation_deg") or frame.get("elev_deg") or frame.get("elev"))
    if elev is not None:
        if elev < 0.0:
            return "D", "Tier D Rim -12°"
        if elev <= 20.0:
            return "B", "Tier B Low +14°"
        if elev <= 40.0:
            return "A", "Tier A Mid +28°"
        return "C", "Tier C High +52°/+76°"
    return "A", "Tier A Mid +28°"


def extract_fg_pct(frame: dict[str, Any]) -> float | None:
    """Extract foreground percentage (0..100) from frame or nested framing stats."""
    containers = [frame]
    for sub_key in ("framing", "alpha_stats", "metrics", "stats"):
        sub = frame.get(sub_key)
        if isinstance(sub, dict):
            containers.append(sub)

    pct_keys = ("fg_pct", "foreground_pct", "fg_percent", "foreground_percent", "alpha_fg_pct")
    frac_keys = (
        "fg_frac",
        "foreground_frac",
        "foreground_fraction",
        "fg_fraction",
        "foreground_ratio",
        "fg_ratio",
        "alpha_coverage",
        "fg_coverage",
    )

    for box in containers:
        for key in pct_keys:
            val = _safe_float(box.get(key))
            if val is not None:
                return val * 100.0 if 0.0 < val <= 1.0 and "pct" not in key else val
        for key in frac_keys:
            val = _safe_float(box.get(key))
            if val is not None:
                return val * 100.0 if val <= 1.0 else val
    return None


def extract_margins_lrtb(frame: dict[str, Any]) -> list[float] | None:
    """Extract [left, right, top, bottom] margins if present."""
    containers = [frame]
    framing = frame.get("framing")
    if isinstance(framing, dict):
        containers.append(framing)

    for box in containers:
        for key in ("alpha_margins_lrtb", "margins_lrtb", "margin_lrtb", "margins", "bbox_margins_lrtb"):
            raw = box.get(key)
            if isinstance(raw, (list, tuple)) and len(raw) >= 4:
                vals = [_safe_float(raw[i]) for i in range(4)]
                if all(v is not None for v in vals):
                    return [float(v) for v in vals]  # type: ignore[arg-type]
            if isinstance(raw, dict):
                l_val = _safe_float(raw.get("left") if "left" in raw else raw.get("l"))
                r_val = _safe_float(raw.get("right") if "right" in raw else raw.get("r"))
                t_val = _safe_float(raw.get("top") if "top" in raw else raw.get("t"))
                b_val = _safe_float(raw.get("bottom") if "bottom" in raw else raw.get("b"))
                if all(v is not None for v in (l_val, r_val, t_val, b_val)):
                    return [float(l_val), float(r_val), float(t_val), float(b_val)]  # type: ignore[arg-type]
    return None


def _normalize_image_relpath(raw_path: str, view_index: int, res: int) -> str:
    clean = raw_path.replace("\\", "/").lstrip("./")
    prefix = f"capture_{res}/"
    if clean.startswith(prefix):
        return clean
    if clean.startswith("images/"):
        return f"capture_{res}/{clean}"
    name = Path(clean).name if clean else f"view_{view_index:03d}.png"
    return f"capture_{res}/images/{name}"


def _lookup_path(data: dict[str, Any], path: tuple[str, ...]) -> Any:
    cur: Any = data
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            return None
        cur = cur[key]
    return cur


def _pick_metric(
    audit: dict[str, Any] | None,
    candidate_paths: list[tuple[str, ...]],
) -> float | None:
    if not isinstance(audit, dict):
        return None
    for path in candidate_paths:
        val = _safe_float(_lookup_path(audit, path))
        if val is not None:
            return val
    return None


def extract_audit_summary(audit: dict[str, Any] | None) -> dict[str, Any]:
    """Extract coverage and density metrics from capture_audit_report.json."""
    if not isinstance(audit, dict):
        return {
            "has_audit": False,
            "min_cov_views": None,
            "mean_cov_views": None,
            "pct_ge3_dirs": None,
            "pct_4_dirs": None,
            "closeup_boost": None,
        }

    min_cov = _pick_metric(
        audit,
        [
            ("deck_coverage", "min_total_views"),
            ("min_coverage_views",),
            ("min_views",),
            ("coverage", "min_views"),
            ("coverage", "min_coverage_views"),
            ("deck_coverage", "min_views"),
            ("deck_coverage", "min_coverage_views"),
            ("summary", "min_coverage_views"),
            ("summary", "min_views"),
        ],
    )
    mean_cov = _pick_metric(
        audit,
        [
            ("deck_coverage", "mean_total_views"),
            ("mean_coverage_views",),
            ("mean_views",),
            ("avg_coverage_views",),
            ("coverage", "mean_views"),
            ("coverage", "mean_coverage_views"),
            ("deck_coverage", "mean_views"),
            ("deck_coverage", "mean_coverage_views"),
            ("summary", "mean_coverage_views"),
            ("summary", "mean_views"),
        ],
    )
    pct_ge3 = _pick_metric(
        audit,
        [
            ("deck_coverage", "pct_points_ge_3_compass_quads"),
            ("pct_ge_3_directions",),
            ("pct_ge3_directions",),
            ("compass_ge_3_pct",),
            ("pct_covered_ge_3_dirs",),
            ("deck_pct_ge_3_dirs",),
            ("coverage", "pct_ge_3_directions"),
            ("coverage", "compass_ge_3_pct"),
            ("compass_coverage", "pct_ge_3_directions"),
            ("compass_coverage", "ge_3_pct"),
            ("deck_coverage", "pct_ge_3_directions"),
            ("summary", "pct_ge_3_directions"),
        ],
    )
    pct_4 = _pick_metric(
        audit,
        [
            ("deck_coverage", "pct_points_4_compass_quads"),
            ("pct_4_directions",),
            ("pct_eq_4_directions",),
            ("compass_4_pct",),
            ("pct_covered_4_dirs",),
            ("deck_pct_4_dirs",),
            ("coverage", "pct_4_directions"),
            ("coverage", "compass_4_pct"),
            ("compass_coverage", "pct_4_directions"),
            ("compass_coverage", "eq_4_pct"),
            ("compass_coverage", "all_4_pct"),
            ("deck_coverage", "pct_4_directions"),
            ("summary", "pct_4_directions"),
        ],
    )
    boost = _pick_metric(
        audit,
        [
            ("deck_coverage", "pixel_density_boost_mean"),
            ("closeup_pixel_density_boost",),
            ("pixel_density_boost",),
            ("closeup_density_boost",),
            ("density_boost",),
            ("closeup", "pixel_density_boost"),
            ("density", "closeup_pixel_density_boost"),
            ("density", "boost"),
            ("pixel_density", "closeup_boost"),
            ("summary", "closeup_pixel_density_boost"),
        ],
    )

    if pct_ge3 is not None and 0.0 < pct_ge3 <= 1.0:
        pct_ge3 *= 100.0
    if pct_4 is not None and 0.0 < pct_4 <= 1.0:
        pct_4 *= 100.0

    return {
        "has_audit": True,
        "min_cov_views": min_cov,
        "mean_cov_views": mean_cov,
        "pct_ge3_dirs": pct_ge3,
        "pct_4_dirs": pct_4,
        "closeup_boost": boost,
    }


def prepare_viewer_payload(
    meta: dict[str, Any],
    audit: dict[str, Any] | None,
    res: int,
) -> dict[str, Any]:
    """Normalize cameras_meta.json and optional audit JSON for the HTML viewer."""
    raw_frames = meta.get("frames")
    if not isinstance(raw_frames, list):
        raw_frames = []

    raw_res = meta.get("resolution")
    if isinstance(raw_res, (list, tuple)) and len(raw_res) >= 2:
        width = int(_safe_float(raw_res[0]) or res)
        height = int(_safe_float(raw_res[1]) or res)
    else:
        width = res
        height = res

    frames: list[dict[str, Any]] = []
    overview_targets: list[list[float]] = []

    for idx, f in enumerate(raw_frames):
        if not isinstance(f, dict):
            continue
        view_idx = int(_safe_float(f.get("view_index")) if _safe_float(f.get("view_index")) is not None else idx)
        tier_code, tier_label = classify_tier(f)
        raw_group = str(f.get("group") or f.get("tier") or tier_label)
        zone = str(f.get("zone") or f.get("target_zone") or f.get("region") or "full")

        eye = _safe_vec3(f.get("eye")) or [0.0, 0.0, 0.0]
        target = _safe_vec3(f.get("target")) or [0.0, 0.0, 0.0]
        radius = _first_float(f, "radius", "orbit_radius", "distance")
        if radius is None:
            radius = _vec_dist(eye, target)

        elev = _first_float(f, "elevation_deg", "elev_deg", "elev")
        az = _first_float(f, "azimuth_deg", "azim_deg", "az")
        dx, dy, dz = eye[0] - target[0], eye[1] - target[1], eye[2] - target[2]
        horiz = math.hypot(dx, dy)
        if elev is None:
            elev = math.degrees(math.atan2(dz, max(horiz, 1e-9)))
        if az is None:
            az = math.degrees(math.atan2(dy, dx)) % 360.0

        fovy = _first_float(f, "fovy_deg", "fovy", "fov_y_deg")
        fg_pct = extract_fg_pct(f)
        margins = extract_margins_lrtb(f)
        raw_fp = str(f.get("file_path") or f.get("filename") or f.get("image") or f"view_{view_idx:03d}.png")
        rel_src = _normalize_image_relpath(raw_fp, view_idx, res)

        if tier_code != "E":
            overview_targets.append(target)

        frames.append(
            {
                "view_index": view_idx,
                "src": rel_src,
                "file_path": raw_fp,
                "tier": tier_code,
                "tier_label": tier_label,
                "group": raw_group,
                "zone": zone,
                "elev": round(elev, 2),
                "az": round(az, 2),
                "eye": [round(v, 5) for v in eye],
                "target": [round(v, 5) for v in target],
                "radius": round(radius, 5),
                "fovy": round(fovy, 3) if fovy is not None else None,
                "fg_pct": round(fg_pct, 2) if fg_pct is not None else None,
                "margins_lrtb": [round(m, 4) for m in margins] if margins is not None else None,
            }
        )

    deck_target = (
        _safe_vec3(meta.get("deck_target"))
        or _safe_vec3(_lookup_path(meta, ("rig_summary", "deck_target")))
        or _safe_vec3(_lookup_path(meta, ("island_bounds", "deck_target")))
        or _safe_vec3(_lookup_path(meta, ("initial_camera", "target")))
    )
    if deck_target is None:
        if overview_targets:
            n = len(overview_targets)
            deck_target = [
                sum(t[0] for t in overview_targets) / n,
                sum(t[1] for t in overview_targets) / n,
                sum(t[2] for t in overview_targets) / n,
            ]
        else:
            deck_target = [0.0, 0.0, 0.0]

    island_radius = (
        _safe_float(meta.get("island_radius"))
        or _safe_float(_lookup_path(meta, ("rig_summary", "island_radius")))
        or _safe_float(_lookup_path(meta, ("island_bounds", "radius")))
    )
    if island_radius is None or island_radius <= 0.0:
        max_target_offset = max(
            (math.hypot(fr["target"][0] - deck_target[0], fr["target"][1] - deck_target[1]) for fr in frames),
            default=0.0,
        )
        mean_r = (
            sum(fr["radius"] for fr in frames if fr["tier"] != "E") / max(1, sum(1 for fr in frames if fr["tier"] != "E"))
            if frames
            else 2.0
        )
        island_radius = max(max_target_offset * 1.45, mean_r * 0.35, 0.5)

    tier_counts = {code: 0 for code, _, _ in TIER_DEFINITIONS}
    for fr in frames:
        tier_counts[fr["tier"]] = tier_counts.get(fr["tier"], 0) + 1

    audit_summary = extract_audit_summary(audit)
    total_views = len(frames)
    title = (
        "Lowpoly City - 56-View Anti-Occlusion Capture"
        if total_views == 56
        else f"Lowpoly City - {total_views}-View Anti-Occlusion Capture"
    )

    return {
        "title": title,
        "resolution": [width, height],
        "capture_res_dir": f"capture_{res}",
        "total_views": total_views,
        "deck_target": [round(v, 5) for v in deck_target],
        "island_radius": round(island_radius, 5),
        "tiers": [
            {"code": code, "label": label, "color": color, "count": tier_counts.get(code, 0)}
            for code, label, color in TIER_DEFINITIONS
        ],
        "audit": audit_summary,
        "frames": frames,
    }


def _fmt_num(val: float | None, fmt: str, suffix: str = "") -> str:
    if val is None:
        return "N/A"
    return f"{val:{fmt}}{suffix}"


def build_html_document(payload: dict[str, Any]) -> str:
    """Build a 100% offline self-contained HTML inspection dashboard."""
    audit = payload["audit"]
    w, h = payload["resolution"]
    total = payload["total_views"]

    min_cov = _fmt_num(audit.get("min_cov_views"), ".0f" if (audit.get("min_cov_views") or 0) % 1 == 0 else ".1f")
    mean_cov = _fmt_num(audit.get("mean_cov_views"), ".1f")
    cov_text = f"{min_cov} / {mean_cov} views" if audit.get("has_audit") else "N/A (no audit)"
    ge3_text = _fmt_num(audit.get("pct_ge3_dirs"), ".1f", "%")
    dir4_text = _fmt_num(audit.get("pct_4_dirs"), ".1f", "%")
    boost_text = _fmt_num(audit.get("closeup_boost"), ".2f", "x")

    json_blob = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{payload["title"]}</title>
<style>
  :root {{
    color-scheme: dark;
    --bg: #090d14;
    --panel: #111826;
    --panel-2: #162033;
    --border: #24324a;
    --border-hi: #3a5075;
    --text: #e6edf7;
    --muted: #93a4bd;
    --accent: #38bdf8;
    --tier-a: #38bdf8;
    --tier-b: #34d399;
    --tier-c: #a78bfa;
    --tier-d: #fb923c;
    --tier-e: #f472b6;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
    --sans: system-ui, -apple-system, "Segoe UI", Roboto, Ubuntu, Cantarell, sans-serif;
  }}

  *, *::before, *::after {{
    box-sizing: border-box;
  }}

  html, body {{
    margin: 0;
    padding: 0;
    background: var(--bg);
    color: var(--text);
    font-family: var(--sans);
    line-height: 1.4;
    min-block-size: 100dvh;
  }}

  img, canvas, svg {{
    display: block;
  }}

  button {{
    font: inherit;
    color: inherit;
    cursor: pointer;
  }}

  .app-shell {{
    max-inline-size: 1680px;
    margin-inline: auto;
    padding: 16px 20px 36px;
    display: grid;
    gap: 14px;
  }}

  /* Top Summary Bar */
  .summary-bar {{
    background: linear-gradient(180deg, #131c2c 0%, #0f1623 100%);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 14px 18px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 14px;
  }}

  .title-block {{
    display: grid;
    gap: 4px;
  }}

  .title-block h1 {{
    margin: 0;
    font-size: clamp(1.05rem, 1.5vw, 1.35rem);
    font-weight: 700;
    letter-spacing: -0.01em;
    color: #f8fafc;
  }}

  .subtitle-pills {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    align-items: center;
    font-size: 0.78rem;
    font-family: var(--mono);
    color: var(--muted);
  }}

  .pill {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 2px 9px;
    border-radius: 999px;
    background: rgba(56, 189, 248, 0.1);
    border: 1px solid rgba(56, 189, 248, 0.25);
    color: #bae6fd;
  }}

  .metrics-row {{
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
  }}

  .metric-chip {{
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 7px 12px;
    min-inline-size: 128px;
    display: grid;
    gap: 2px;
  }}

  .metric-label {{
    font-size: 0.7rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--muted);
  }}

  .metric-value {{
    font-family: var(--mono);
    font-size: 0.92rem;
    font-weight: 700;
    color: #f1f5f9;
  }}

  /* Controls Bar */
  .controls-bar {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 10px 14px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 10px;
    position: sticky;
    inset-block-start: 8px;
    z-index: 20;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
  }}

  .tier-tabs {{
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    flex: 1 1 560px;
  }}

  .tab-btn {{
    display: inline-flex;
    align-items: center;
    gap: 7px;
    background: #161f30;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 6px 11px;
    font-size: 0.81rem;
    font-weight: 600;
    color: #cbd5e1;
    transition: border-color 0.15s ease, background-color 0.15s ease, color 0.15s ease;
  }}

  .tab-btn:hover {{
    border-color: var(--border-hi);
    background: #1c283e;
  }}

  .tab-btn[aria-pressed="true"] {{
    background: rgba(56, 189, 248, 0.16);
    border-color: var(--accent);
    color: #ffffff;
  }}

  .tier-dot {{
    inline-size: 9px;
    block-size: 9px;
    border-radius: 50%;
    flex-shrink: 0;
  }}

  .controls-right {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
    margin-inline-start: auto;
  }}

  .segmented {{
    display: inline-flex;
    background: #0c121c;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 2px;
    gap: 2px;
  }}

  .seg-btn {{
    border: none;
    background: transparent;
    color: var(--muted);
    padding: 5px 10px;
    border-radius: 6px;
    font-size: 0.78rem;
    font-weight: 600;
  }}

  .seg-btn[aria-pressed="true"] {{
    background: #23324b;
    color: #f8fafc;
  }}

  .rig-toggle-btn {{
    background: #19263c;
    border: 1px solid var(--border-hi);
    border-radius: 8px;
    padding: 6px 12px;
    font-size: 0.8rem;
    font-weight: 600;
    color: #bae6fd;
  }}

  .rig-toggle-btn[aria-expanded="false"] {{
    color: var(--muted);
    border-color: var(--border);
    background: #131c2b;
  }}

  /* 3D Camera Rig Orbit Panel */
  .rig-panel {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    overflow: hidden;
    display: grid;
    grid-template-rows: auto 1fr;
  }}

  .rig-panel[hidden] {{
    display: none;
  }}

  .rig-header {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    padding: 10px 14px;
    border-block-end: 1px solid var(--border);
    background: #101724;
  }}

  .rig-title {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 10px;
    font-size: 0.86rem;
    font-weight: 600;
  }}

  .rig-hint {{
    font-size: 0.76rem;
    color: var(--muted);
    font-family: var(--mono);
  }}

  .rig-actions {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
  }}

  .mini-btn {{
    background: #182336;
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 4px 10px;
    font-size: 0.76rem;
    color: #cbd5e1;
  }}

  .mini-btn:hover {{
    border-color: var(--border-hi);
  }}

  .rig-canvas-wrap {{
    position: relative;
    block-size: 380px;
    background: radial-gradient(circle at 50% 45%, #121c2e 0%, #090d14 78%);
    touch-action: none;
  }}

  #rig-canvas {{
    inline-size: 100%;
    block-size: 100%;
  }}

  .rig-legend {{
    position: absolute;
    inset-block-end: 10px;
    inset-inline-start: 12px;
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    padding: 5px 10px;
    border-radius: 8px;
    background: rgba(9, 13, 20, 0.8);
    border: 1px solid var(--border);
    font-size: 0.73rem;
    color: #cbd5e1;
    pointer-events: none;
  }}

  .legend-item {{
    display: inline-flex;
    align-items: center;
    gap: 5px;
  }}

  .rig-readout {{
    position: absolute;
    inset-block-start: 10px;
    inset-inline-end: 12px;
    padding: 4px 9px;
    border-radius: 6px;
    background: rgba(9, 13, 20, 0.78);
    border: 1px solid var(--border);
    font-family: var(--mono);
    font-size: 0.72rem;
    color: var(--muted);
    pointer-events: none;
  }}

  .rig-tooltip {{
    position: absolute;
    z-index: 5;
    pointer-events: none;
    background: rgba(10, 15, 24, 0.94);
    border: 1px solid var(--border-hi);
    border-radius: 8px;
    padding: 7px 10px;
    font-family: var(--mono);
    font-size: 0.75rem;
    color: #f8fafc;
    box-shadow: 0 8px 20px rgba(0, 0, 0, 0.45);
    white-space: nowrap;
  }}

  .rig-tooltip[hidden] {{
    display: none;
  }}

  /* Thumbnail Grid */
  .gallery-status {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 0.8rem;
    color: var(--muted);
    padding-inline: 2px;
  }}

  .gallery-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(235px, 1fr));
    gap: 14px;
  }}

  .view-card {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 11px;
    overflow: hidden;
    transition: transform 0.14s ease, border-color 0.14s ease, box-shadow 0.14s ease;
  }}

  .view-card:hover {{
    transform: translateY(-2px);
    border-color: var(--border-hi);
    box-shadow: 0 10px 24px rgba(0, 0, 0, 0.35);
  }}

  .view-card.is-selected {{
    border-color: var(--accent);
    box-shadow: 0 0 0 1px var(--accent);
  }}

  .card-trigger {{
    inline-size: 100%;
    padding: 0;
    border: none;
    background: transparent;
    text-align: start;
    display: grid;
  }}

  .thumb-stage {{
    position: relative;
    aspect-ratio: 1 / 1;
    inline-size: 100%;
    border-block-end: 1px solid var(--border);
  }}

  .thumb-stage img {{
    inline-size: 100%;
    block-size: 100%;
    object-fit: contain;
  }}

  .bg-checker {{
    background-color: #1e2530;
    background-image:
      linear-gradient(45deg, #2a3342 25%, transparent 25%),
      linear-gradient(-45deg, #2a3342 25%, transparent 25%),
      linear-gradient(45deg, transparent 75%, #2a3342 75%),
      linear-gradient(-45deg, transparent 75%, #2a3342 75%);
    background-size: 20px 20px;
    background-position: 0 0, 0 10px, 10px -10px, -10px 0;
  }}

  .bg-dark {{
    background: #070a10;
  }}

  .bg-light {{
    background: #eef2f6;
  }}

  .card-top-badge {{
    position: absolute;
    inset-block-start: 8px;
    inset-inline-start: 8px;
    inset-inline-end: 8px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    pointer-events: none;
  }}

  .idx-badge {{
    font-family: var(--mono);
    font-size: 0.74rem;
    font-weight: 700;
    padding: 2px 7px;
    border-radius: 6px;
    background: rgba(9, 13, 20, 0.82);
    border: 1px solid rgba(255, 255, 255, 0.14);
    color: #f8fafc;
  }}

  .tier-badge {{
    font-family: var(--mono);
    font-size: 0.71rem;
    font-weight: 700;
    padding: 2px 7px;
    border-radius: 6px;
    background: rgba(9, 13, 20, 0.84);
    border: 1px solid currentColor;
  }}

  .card-meta {{
    padding: 9px 11px;
    display: grid;
    gap: 4px;
    font-family: var(--mono);
    font-size: 0.74rem;
  }}

  .meta-line {{
    display: flex;
    justify-content: space-between;
    gap: 8px;
    color: #cbd5e1;
  }}

  .meta-muted {{
    color: var(--muted);
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }}

  /* Native Modal Inspector Dialog */
  dialog#inspector-modal {{
    border: 1px solid var(--border-hi);
    border-radius: 14px;
    background: #0e1522;
    color: var(--text);
    padding: 0;
    inline-size: min(95vw, 1340px);
    block-size: min(92dvh, 920px);
    max-inline-size: none;
    max-block-size: none;
    margin: auto;
    box-shadow: 0 24px 64px rgba(0, 0, 0, 0.7);
  }}

  dialog#inspector-modal[open] {{
    display: grid;
    grid-template-rows: auto 1fr;
  }}

  dialog#inspector-modal:modal {{
    overscroll-behavior: contain;
  }}

  dialog#inspector-modal::backdrop {{
    overflow: hidden;
    overscroll-behavior: contain;
    background: rgba(4, 7, 13, 0.82);
    backdrop-filter: blur(4px);
  }}

  .modal-header {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    padding: 11px 16px;
    border-block-end: 1px solid var(--border);
    background: #121b2b;
  }}

  .modal-title-group {{
    display: flex;
    align-items: center;
    gap: 10px;
    min-inline-size: 0;
  }}

  .modal-title-group h1 {{
    margin: 0;
    font-size: 0.98rem;
    font-weight: 700;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }}

  .modal-controls {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
  }}

  .modal-btn {{
    background: #1a263b;
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 5px 11px;
    font-size: 0.79rem;
    font-weight: 600;
    color: #e2e8f0;
  }}

  .modal-btn:hover {{
    border-color: var(--border-hi);
    background: #23334f;
  }}

  .modal-btn[aria-pressed="true"] {{
    background: rgba(56, 189, 248, 0.2);
    border-color: var(--accent);
    color: #ffffff;
  }}

  .modal-close-btn {{
    background: #2a1822;
    border: 1px solid #5b283c;
    color: #fecdd3;
    border-radius: 7px;
    padding: 5px 11px;
    font-size: 0.82rem;
    font-weight: 700;
  }}

  .modal-body {{
    display: grid;
    grid-template-columns: 1fr 330px;
    min-block-size: 0;
  }}

  .modal-viewport {{
    position: relative;
    overflow: hidden;
    display: grid;
    place-items: center;
    min-block-size: 0;
    touch-action: none;
    user-select: none;
    cursor: zoom-in;
  }}

  .modal-viewport.is-zoomed {{
    cursor: grab;
  }}

  .modal-viewport.is-dragging {{
    cursor: grabbing;
  }}

  #modal-img {{
    max-inline-size: 100%;
    max-block-size: 100%;
    object-fit: contain;
    transform-origin: center center;
    will-change: transform;
    pointer-events: none;
  }}

  .viewport-hud {{
    position: absolute;
    inset-block-end: 12px;
    inset-inline-start: 12px;
    padding: 4px 10px;
    border-radius: 7px;
    background: rgba(9, 13, 20, 0.82);
    border: 1px solid var(--border);
    font-family: var(--mono);
    font-size: 0.74rem;
    color: #cbd5e1;
    pointer-events: none;
  }}

  .modal-sidebar {{
    border-inline-start: 1px solid var(--border);
    background: #101724;
    padding: 14px 16px;
    overflow-y: auto;
    overscroll-behavior: contain;
    display: grid;
    align-content: start;
    gap: 12px;
  }}

  .kv-section {{
    background: #151f30;
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 10px 12px;
    display: grid;
    gap: 7px;
  }}

  .kv-section h2 {{
    margin: 0 0 2px;
    font-size: 0.73rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--muted);
  }}

  .kv-row {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 10px;
    font-size: 0.79rem;
  }}

  .kv-key {{
    color: var(--muted);
  }}

  .kv-val {{
    font-family: var(--mono);
    color: #f1f5f9;
    text-align: end;
    word-break: break-word;
  }}

  .margins-grid {{
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 6px;
    font-family: var(--mono);
    font-size: 0.75rem;
  }}

  .margin-cell {{
    background: #0e1522;
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 5px 8px;
    display: flex;
    justify-content: space-between;
  }}

  @media (max-width: 960px) {{
    .modal-body {{
      grid-template-columns: 1fr;
      grid-template-rows: 1fr auto;
    }}
    .modal-sidebar {{
      border-inline-start: none;
      border-block-start: 1px solid var(--border);
      max-block-size: 38dvh;
    }}
  }}
</style>
</head>
<body>
  <div class="app-shell">
    <header class="summary-bar">
      <div class="title-block">
        <h1>{payload["title"]}</h1>
        <div class="subtitle-pills">
          <span class="pill">{w}×{h} RGBA</span>
          <span class="pill">Total Views: {total}</span>
          <span class="pill">Source: {payload["capture_res_dir"]}/</span>
        </div>
      </div>
      <div class="metrics-row">
        <div class="metric-chip">
          <span class="metric-label">Coverage (Min / Mean)</span>
          <span class="metric-value">{cov_text}</span>
        </div>
        <div class="metric-chip">
          <span class="metric-label">Deck ≥3 Compass Dirs</span>
          <span class="metric-value">{ge3_text}</span>
        </div>
        <div class="metric-chip">
          <span class="metric-label">Deck 4 Compass Dirs</span>
          <span class="metric-value">{dir4_text}</span>
        </div>
        <div class="metric-chip">
          <span class="metric-label">Close-Up Density Boost</span>
          <span class="metric-value">{boost_text}</span>
        </div>
      </div>
    </header>

    <section class="controls-bar" aria-label="Gallery Controls">
      <div class="tier-tabs" id="tier-tabs" role="group" aria-label="Tier Filters"></div>
      <div class="controls-right">
        <div class="segmented" id="bg-toggle-main" role="group" aria-label="Transparency Background">
          <button type="button" class="seg-btn" data-bg="checker" aria-pressed="true">Checkerboard</button>
          <button type="button" class="seg-btn" data-bg="dark" aria-pressed="false">Dark</button>
          <button type="button" class="seg-btn" data-bg="light" aria-pressed="false">Light</button>
        </div>
        <button type="button" class="rig-toggle-btn" id="rig-toggle-btn" aria-expanded="true" aria-controls="rig-panel">
          Hide 3D Camera Rig
        </button>
      </div>
    </section>

    <section class="rig-panel" id="rig-panel" aria-label="Interactive 3D Camera Rig Orbit">
      <div class="rig-header">
        <div class="rig-title">
          <span>Interactive 3D Camera Rig Orbit (2D Canvas Projection)</span>
          <span class="rig-hint">Drag: Orbit Yaw/Pitch · Scroll: Zoom · Hover: Telemetry · Click Dot: Inspect</span>
        </div>
        <div class="rig-actions">
          <button type="button" class="mini-btn" id="rig-reset-btn">Reset Orbit</button>
          <button type="button" class="mini-btn" id="rig-top-btn">Top View</button>
        </div>
      </div>
      <div class="rig-canvas-wrap" id="rig-canvas-wrap">
        <canvas id="rig-canvas"></canvas>
        <div class="rig-readout" id="rig-readout">Yaw: 35° · Pitch: 28° · Zoom: 1.00x</div>
        <div class="rig-legend" id="rig-legend"></div>
        <div class="rig-tooltip" id="rig-tooltip" hidden></div>
      </div>
    </section>

    <div class="gallery-status">
      <span id="gallery-count-label">Showing {total} of {total} views</span>
      <span>Click any card or 3D camera dot for full-resolution {w}×{h} inspection</span>
    </div>

    <main class="gallery-grid" id="gallery-grid" aria-label="Captured Views Grid"></main>
  </div>

  <dialog id="inspector-modal" closedby="any" aria-labelledby="modal-title">
    <div class="modal-header">
      <div class="modal-title-group">
        <h1 id="modal-title">View #00</h1>
        <span class="tier-badge" id="modal-tier-badge">Tier A</span>
      </div>
      <div class="modal-controls">
        <button type="button" class="modal-btn" id="modal-prev-btn" title="Previous (ArrowLeft)">← Prev</button>
        <button type="button" class="modal-btn" id="modal-next-btn" title="Next (ArrowRight)">Next →</button>
        <div class="segmented" id="bg-toggle-modal" role="group" aria-label="Modal Background">
          <button type="button" class="seg-btn" data-bg="checker" aria-pressed="true">Checker</button>
          <button type="button" class="seg-btn" data-bg="dark" aria-pressed="false">Dark</button>
          <button type="button" class="seg-btn" data-bg="light" aria-pressed="false">Light</button>
        </div>
        <button type="button" class="modal-btn" id="zoom-1x-btn" aria-pressed="true">1x Fit</button>
        <button type="button" class="modal-btn" id="zoom-2x-btn" aria-pressed="false">2x Zoom</button>
        <button type="button" class="modal-close-btn" id="modal-close-btn" autofocus>Close (Esc)</button>
      </div>
    </div>
    <div class="modal-body">
      <div class="modal-viewport bg-checker" id="modal-viewport">
        <img id="modal-img" alt="Full resolution captured view">
        <div class="viewport-hud" id="viewport-hud">1.00x · Drag when zoomed · Double-click to toggle 1x/2x</div>
      </div>
      <aside class="modal-sidebar" id="modal-sidebar" aria-label="Camera and Framing Metadata"></aside>
    </div>
  </dialog>

  <script id="inspector-data" type="application/json">{json_blob}</script>
  <script>
    (() => {{
      const data = JSON.parse(document.getElementById("inspector-data").textContent);
      const frames = data.frames || [];
      const tiers = data.tiers || [];
      const tierColors = Object.fromEntries(tiers.map(t => [t.code, t.color]));
      const frameByIndex = new Map(frames.map(f => [f.view_index, f]));

      const state = {{
        activeTier: "ALL",
        bgMode: "checker",
        rigVisible: true,
        selectedViewIndex: null,
        modalPosInFiltered: 0,
        zoom: 1,
        panX: 0,
        panY: 0
      }};

      const tierTabsEl = document.getElementById("tier-tabs");
      const galleryGridEl = document.getElementById("gallery-grid");
      const galleryCountEl = document.getElementById("gallery-count-label");
      const rigPanelEl = document.getElementById("rig-panel");
      const rigToggleBtn = document.getElementById("rig-toggle-btn");
      const rigLegendEl = document.getElementById("rig-legend");

      const modalEl = document.getElementById("inspector-modal");
      const modalTitleEl = document.getElementById("modal-title");
      const modalTierBadgeEl = document.getElementById("modal-tier-badge");
      const modalViewportEl = document.getElementById("modal-viewport");
      const modalImgEl = document.getElementById("modal-img");
      const modalSidebarEl = document.getElementById("modal-sidebar");
      const viewportHudEl = document.getElementById("viewport-hud");
      const zoom1xBtn = document.getElementById("zoom-1x-btn");
      const zoom2xBtn = document.getElementById("zoom-2x-btn");

      function getFilteredFrames() {{
        if (state.activeTier === "ALL") return frames;
        return frames.filter(f => f.tier === state.activeTier);
      }}

      function bgClass(mode) {{
        if (mode === "dark") return "bg-dark";
        if (mode === "light") return "bg-light";
        return "bg-checker";
      }}

      function escapeHtml(str) {{
        return String(str)
          .replaceAll("&", "&amp;")
          .replaceAll("<", "&lt;")
          .replaceAll(">", "&gt;")
          .replaceAll('"', "&quot;")
          .replaceAll("'", "&#39;");
      }}

      function fmtVec(vec) {{
        if (!Array.isArray(vec) || vec.length < 3) return "N/A";
        return `[${{vec.map(v => Number(v).toFixed(4)).join(", ")}}]`;
      }}

      function renderTierTabs() {{
        const buttons = [
          {{ code: "ALL", label: `All (${{frames.length}})`, color: "#e2e8f0" }},
          ...tiers.map(t => ({{
            code: t.code,
            label: `${{t.label}} (${{t.count}})`,
            color: t.color
          }}))
        ];

        tierTabsEl.innerHTML = buttons.map(b => `
          <button type="button" class="tab-btn" data-tier="${{b.code}}" aria-pressed="${{state.activeTier === b.code}}">
            <span class="tier-dot" style="background:${{b.color}}"></span>
            <span>${{escapeHtml(b.label)}}</span>
          </button>
        `).join("");

        tierTabsEl.querySelectorAll(".tab-btn").forEach(btn => {{
          btn.addEventListener("click", () => {{
            state.activeTier = btn.dataset.tier || "ALL";
            renderTierTabs();
            renderGallery();
            rigOrbit.draw();
          }});
        }});
      }}

      function syncBgButtons() {{
        document.querySelectorAll("#bg-toggle-main .seg-btn, #bg-toggle-modal .seg-btn").forEach(btn => {{
          btn.setAttribute("aria-pressed", String(btn.dataset.bg === state.bgMode));
        }});
        document.querySelectorAll(".thumb-stage").forEach(el => {{
          el.classList.remove("bg-checker", "bg-dark", "bg-light");
          el.classList.add(bgClass(state.bgMode));
        }});
        modalViewportEl.classList.remove("bg-checker", "bg-dark", "bg-light");
        modalViewportEl.classList.add(bgClass(state.bgMode));
      }}

      document.querySelectorAll("#bg-toggle-main .seg-btn, #bg-toggle-modal .seg-btn").forEach(btn => {{
        btn.addEventListener("click", () => {{
          state.bgMode = btn.dataset.bg || "checker";
          syncBgButtons();
        }});
      }});

      rigToggleBtn.addEventListener("click", () => {{
        state.rigVisible = !state.rigVisible;
        rigPanelEl.hidden = !state.rigVisible;
        rigToggleBtn.setAttribute("aria-expanded", String(state.rigVisible));
        rigToggleBtn.textContent = state.rigVisible ? "Hide 3D Camera Rig" : "Show 3D Camera Rig";
        if (state.rigVisible) {{
          rigOrbit.resize();
          rigOrbit.draw();
        }}
      }});

      function renderGallery() {{
        const list = getFilteredFrames();
        galleryCountEl.textContent = `Showing ${{list.length}} of ${{frames.length}} views`;
        const bgCls = bgClass(state.bgMode);

        galleryGridEl.innerHTML = list.map(f => {{
          const color = tierColors[f.tier] || "#38bdf8";
          const idxStr = String(f.view_index).padStart(2, "0");
          const fgStr = f.fg_pct !== null && f.fg_pct !== undefined ? `${{f.fg_pct.toFixed(1)}}%` : "N/A";
          const selectedCls = state.selectedViewIndex === f.view_index ? " is-selected" : "";
          return `
            <article class="view-card${{selectedCls}}" data-view="${{f.view_index}}">
              <button type="button" class="card-trigger" data-view="${{f.view_index}}">
                <div class="thumb-stage ${{bgCls}}">
                  <img src="${{escapeHtml(f.src)}}" loading="lazy" decoding="async" alt="View #${{idxStr}} (${{escapeHtml(f.tier_label)}})">
                  <div class="card-top-badge">
                    <span class="idx-badge">#${{idxStr}}</span>
                    <span class="tier-badge" style="color:${{color}}">Tier ${{f.tier}}</span>
                  </div>
                </div>
                <div class="card-meta">
                  <div class="meta-line">
                    <span>el ${{f.elev.toFixed(1)}}° · az ${{f.az.toFixed(1)}}°</span>
                    <span>fg ${{fgStr}}</span>
                  </div>
                  <div class="meta-line">
                    <span class="meta-muted" title="${{escapeHtml(f.zone)}}">zone: ${{escapeHtml(f.zone)}}</span>
                    <span class="meta-muted">r=${{f.radius.toFixed(2)}}</span>
                  </div>
                </div>
              </button>
            </article>
          `;
        }}).join("");

        galleryGridEl.querySelectorAll(".card-trigger").forEach(btn => {{
          btn.addEventListener("click", () => {{
            const vIdx = Number(btn.dataset.view);
            openModalByViewIndex(vIdx);
          }});
        }});
      }}

      function updateZoomTransform() {{
        modalImgEl.style.transform = `translate(${{state.panX}}px, ${{state.panY}}px) scale(${{state.zoom}})`;
        const isZoomed = state.zoom > 1.01;
        modalViewportEl.classList.toggle("is-zoomed", isZoomed);
        zoom1xBtn.setAttribute("aria-pressed", String(!isZoomed));
        zoom2xBtn.setAttribute("aria-pressed", String(isZoomed));
        viewportHudEl.textContent = `${{state.zoom.toFixed(2)}}x · ${{isZoomed ? "Drag to pan · Double-click to reset" : "Click 2x or double-click image to zoom"}}`;
      }}

      function setZoom(newZoom) {{
        state.zoom = Math.min(4, Math.max(1, newZoom));
        if (state.zoom <= 1.01) {{
          state.zoom = 1;
          state.panX = 0;
          state.panY = 0;
        }}
        updateZoomTransform();
      }}

      function populateModal(frame) {{
        state.selectedViewIndex = frame.view_index;
        const idxStr = String(frame.view_index).padStart(2, "0");
        const color = tierColors[frame.tier] || "#38bdf8";

        modalTitleEl.textContent = `#${{idxStr}} — ${{frame.tier_label}} (${{frame.zone}})`;
        modalTierBadgeEl.textContent = `Tier ${{frame.tier}}`;
        modalTierBadgeEl.style.color = color;
        modalImgEl.src = frame.src;
        modalImgEl.alt = `Full resolution view #${{idxStr}}`;
        setZoom(1);

        const fgText = frame.fg_pct !== null && frame.fg_pct !== undefined ? `${{frame.fg_pct.toFixed(2)}}%` : "N/A";
        const fovyText = frame.fovy !== null && frame.fovy !== undefined ? `${{frame.fovy.toFixed(2)}}°` : "N/A";
        const m = frame.margins_lrtb;
        const marginsHtml = Array.isArray(m) && m.length >= 4
          ? `<div class="margins-grid">
               <div class="margin-cell"><span>L</span><span>${{Number(m[0]).toFixed(3)}}</span></div>
               <div class="margin-cell"><span>R</span><span>${{Number(m[1]).toFixed(3)}}</span></div>
               <div class="margin-cell"><span>T</span><span>${{Number(m[2]).toFixed(3)}}</span></div>
               <div class="margin-cell"><span>B</span><span>${{Number(m[3]).toFixed(3)}}</span></div>
             </div>`
          : `<div class="kv-row"><span class="kv-key">margins_lrtb</span><span class="kv-val">N/A</span></div>`;

        modalSidebarEl.innerHTML = `
          <div class="kv-section">
            <h2>Identity & Framing</h2>
            <div class="kv-row"><span class="kv-key">view_index</span><span class="kv-val">#${{idxStr}}</span></div>
            <div class="kv-row"><span class="kv-key">group</span><span class="kv-val">${{escapeHtml(frame.group)}}</span></div>
            <div class="kv-row"><span class="kv-key">zone</span><span class="kv-val">${{escapeHtml(frame.zone)}}</span></div>
            <div class="kv-row"><span class="kv-key">fg%</span><span class="kv-val">${{fgText}}</span></div>
            <div class="kv-row"><span class="kv-key">file</span><span class="kv-val">${{escapeHtml(frame.src)}}</span></div>
          </div>
          <div class="kv-section">
            <h2>Camera Pose</h2>
            <div class="kv-row"><span class="kv-key">elevation</span><span class="kv-val">${{frame.elev.toFixed(2)}}°</span></div>
            <div class="kv-row"><span class="kv-key">azimuth</span><span class="kv-val">${{frame.az.toFixed(2)}}°</span></div>
            <div class="kv-row"><span class="kv-key">radius</span><span class="kv-val">${{frame.radius.toFixed(4)}}</span></div>
            <div class="kv-row"><span class="kv-key">fovy</span><span class="kv-val">${{fovyText}}</span></div>
            <div class="kv-row"><span class="kv-key">eye</span><span class="kv-val">${{fmtVec(frame.eye)}}</span></div>
            <div class="kv-row"><span class="kv-key">target</span><span class="kv-val">${{fmtVec(frame.target)}}</span></div>
          </div>
          <div class="kv-section">
            <h2>Silhouette Margins (L / R / T / B)</h2>
            ${{marginsHtml}}
          </div>
        `;

        document.querySelectorAll(".view-card.is-selected").forEach(el => el.classList.remove("is-selected"));
        const card = galleryGridEl.querySelector(`.view-card[data-view="${{frame.view_index}}"]`);
        if (card) card.classList.add("is-selected");
        rigOrbit.draw();
      }}

      function openModalByViewIndex(viewIndex) {{
        const frame = frameByIndex.get(viewIndex);
        if (!frame) return;
        const list = getFilteredFrames();
        const pos = list.findIndex(f => f.view_index === viewIndex);
        state.modalPosInFiltered = pos >= 0 ? pos : 0;
        populateModal(frame);
        if (!modalEl.open) {{
          modalEl.showModal();
        }}
      }}

      function stepModal(delta) {{
        const list = getFilteredFrames();
        const navList = list.some(f => f.view_index === state.selectedViewIndex) ? list : frames;
        if (!navList.length) return;
        const curIdx = navList.findIndex(f => f.view_index === state.selectedViewIndex);
        const nextIdx = (Math.max(0, curIdx) + delta + navList.length) % navList.length;
        populateModal(navList[nextIdx]);
      }}

      document.getElementById("modal-prev-btn").addEventListener("click", () => stepModal(-1));
      document.getElementById("modal-next-btn").addEventListener("click", () => stepModal(1));
      document.getElementById("modal-close-btn").addEventListener("click", () => modalEl.close());
      zoom1xBtn.addEventListener("click", () => setZoom(1));
      zoom2xBtn.addEventListener("click", () => setZoom(2));

      modalEl.addEventListener("keydown", (e) => {{
        if (e.key === "ArrowLeft") {{
          e.preventDefault();
          stepModal(-1);
        }} else if (e.key === "ArrowRight") {{
          e.preventDefault();
          stepModal(1);
        }}
      }});

      // Fallback light-dismiss for browsers without <dialog closedby="any">
      if (!("closedBy" in HTMLDialogElement.prototype)) {{
        let pressedOutside = false;
        const isOutside = (e) => {{
          const r = modalEl.getBoundingClientRect();
          return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
        }};
        modalEl.addEventListener("pointerdown", (e) => {{ pressedOutside = isOutside(e); }});
        modalEl.addEventListener("pointerup", (e) => {{ if (pressedOutside && isOutside(e)) modalEl.close(); }});
      }}

      // Modal zoom & drag-to-pan
      let panDragging = false;
      let panStartX = 0;
      let panStartY = 0;
      let panOrigX = 0;
      let panOrigY = 0;

      modalViewportEl.addEventListener("dblclick", () => {{
        setZoom(state.zoom > 1.01 ? 1 : 2);
      }});

      modalViewportEl.addEventListener("wheel", (e) => {{
        e.preventDefault();
        const factor = e.deltaY < 0 ? 1.18 : 1 / 1.18;
        setZoom(state.zoom * factor);
      }}, {{ passive: false }});

      modalViewportEl.addEventListener("pointerdown", (e) => {{
        if (state.zoom <= 1.01) return;
        panDragging = true;
        panStartX = e.clientX;
        panStartY = e.clientY;
        panOrigX = state.panX;
        panOrigY = state.panY;
        modalViewportEl.classList.add("is-dragging");
        modalViewportEl.setPointerCapture(e.pointerId);
      }});

      modalViewportEl.addEventListener("pointermove", (e) => {{
        if (!panDragging) return;
        state.panX = panOrigX + (e.clientX - panStartX);
        state.panY = panOrigY + (e.clientY - panStartY);
        updateZoomTransform();
      }});

      modalViewportEl.addEventListener("pointerup", (e) => {{
        if (!panDragging) return;
        panDragging = false;
        modalViewportEl.classList.remove("is-dragging");
        if (modalViewportEl.hasPointerCapture(e.pointerId)) {{
          modalViewportEl.releasePointerCapture(e.pointerId);
        }}
      }});

      // Pure 2D Canvas 3D Projection Rig Orbit Viewer
      const rigOrbit = (() => {{
        const canvas = document.getElementById("rig-canvas");
        const wrap = document.getElementById("rig-canvas-wrap");
        const readout = document.getElementById("rig-readout");
        const tooltip = document.getElementById("rig-tooltip");
        const ctx = canvas.getContext("2d");

        const deck = data.deck_target || [0, 0, 0];
        const islandR = Math.max(0.1, Number(data.island_radius) || 1.0);
        const maxCamDist = Math.max(
          islandR * 2.4,
          ...frames.map(f => Math.hypot(f.eye[0] - deck[0], f.eye[1] - deck[1], f.eye[2] - deck[2])),
          1.0
        );
        const sceneScale = maxCamDist * 1.15;

        let yawDeg = 35;
        let pitchDeg = 28;
        let zoom = 1.0;
        let width = 800;
        let height = 380;
        let hoveredView = null;
        let projectedDots = [];

        rigLegendEl.innerHTML = tiers.map(t => `
          <span class="legend-item">
            <span class="tier-dot" style="background:${{t.color}}"></span>
            <span>${{escapeHtml(t.label)}}</span>
          </span>
        `).join("");

        function resize() {{
          const rect = wrap.getBoundingClientRect();
          if (rect.width <= 0 || rect.height <= 0) return;
          const dpr = window.devicePixelRatio || 1;
          width = rect.width;
          height = rect.height;
          canvas.width = Math.round(width * dpr);
          canvas.height = Math.round(height * dpr);
          ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        }}

        function projectPoint(pt) {{
          const yaw = (yawDeg * Math.PI) / 180;
          const pitch = (pitchDeg * Math.PI) / 180;
          const rx0 = pt[0] - deck[0];
          const ry0 = pt[1] - deck[1];
          const rz0 = pt[2] - deck[2];

          const cosY = Math.cos(yaw), sinY = Math.sin(yaw);
          const x1 = rx0 * cosY - ry0 * sinY;
          const y1 = rx0 * sinY + ry0 * cosY;
          const z1 = rz0;

          const cosP = Math.cos(pitch), sinP = Math.sin(pitch);
          const camX = x1;
          const camY = y1 * sinP + z1 * cosP;
          const camZ = y1 * cosP - z1 * sinP;

          const camDist = (sceneScale * 2.85) / zoom;
          const depth = Math.max(sceneScale * 0.08, camDist + camZ);
          const f = Math.min(width, height) * 1.05;
          return {{
            x: width * 0.5 + (camX / depth) * f,
            y: height * 0.53 - (camY / depth) * f,
            depth
          }};
        }}

        function draw() {{
          if (!state.rigVisible || !ctx) return;
          ctx.clearRect(0, 0, width, height);
          readout.textContent = `Yaw: ${{Math.round(yawDeg)}}° · Pitch: ${{Math.round(pitchDeg)}}° · Zoom: ${{zoom.toFixed(2)}}x`;

          // Subtle ground reference ring
          ctx.save();
          ctx.beginPath();
          const outerSteps = 64;
          for (let i = 0; i <= outerSteps; i++) {{
            const a = (i / outerSteps) * Math.PI * 2;
            const p = projectPoint([deck[0] + islandR * 1.45 * Math.cos(a), deck[1] + islandR * 1.45 * Math.sin(a), deck[2]]);
            if (i === 0) ctx.moveTo(p.x, p.y);
            else ctx.lineTo(p.x, p.y);
          }}
          ctx.strokeStyle = "rgba(148, 163, 184, 0.14)";
          ctx.lineWidth = 1;
          ctx.stroke();

          // Circular island disc
          ctx.beginPath();
          for (let i = 0; i <= outerSteps; i++) {{
            const a = (i / outerSteps) * Math.PI * 2;
            const p = projectPoint([deck[0] + islandR * Math.cos(a), deck[1] + islandR * Math.sin(a), deck[2]]);
            if (i === 0) ctx.moveTo(p.x, p.y);
            else ctx.lineTo(p.x, p.y);
          }}
          ctx.closePath();
          ctx.fillStyle = "rgba(56, 189, 248, 0.12)";
          ctx.fill();
          ctx.strokeStyle = "rgba(56, 189, 248, 0.55)";
          ctx.lineWidth = 1.6;
          ctx.stroke();

          // Axis crosshairs & 4 quadrant markers
          const quadrants = [
            {{ label: "E (+X)", dx: 1, dy: 0 }},
            {{ label: "N (+Y)", dx: 0, dy: 1 }},
            {{ label: "W (-X)", dx: -1, dy: 0 }},
            {{ label: "S (-Y)", dx: 0, dy: -1 }}
          ];
          const centerP = projectPoint(deck);
          ctx.font = "600 11px ui-monospace, monospace";
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";

          for (const q of quadrants) {{
            const rimPt = [deck[0] + q.dx * islandR, deck[1] + q.dy * islandR, deck[2]];
            const lblPt = [deck[0] + q.dx * islandR * 1.18, deck[1] + q.dy * islandR * 1.18, deck[2]];
            const pRim = projectPoint(rimPt);
            const pLbl = projectPoint(lblPt);

            ctx.beginPath();
            ctx.moveTo(centerP.x, centerP.y);
            ctx.lineTo(pRim.x, pRim.y);
            ctx.strokeStyle = "rgba(148, 163, 184, 0.25)";
            ctx.lineWidth = 1;
            ctx.stroke();

            ctx.beginPath();
            ctx.arc(pRim.x, pRim.y, 4, 0, Math.PI * 2);
            ctx.fillStyle = "#38bdf8";
            ctx.fill();

            ctx.fillStyle = "#cbd5e1";
            ctx.fillText(q.label, pLbl.x, pLbl.y);
          }}

          // Project cameras + look-at rays, sorted back-to-front
          const items = frames.map(f => {{
            const pEye = projectPoint(f.eye);
            const pTgt = projectPoint(f.target);
            const active = state.activeTier === "ALL" || state.activeTier === f.tier;
            return {{ frame: f, pEye, pTgt, active }};
          }});
          items.sort((a, b) => b.pEye.depth - a.pEye.depth);
          projectedDots = items;

          for (const item of items) {{
            const {{ frame, pEye, pTgt, active }} = item;
            const color = tierColors[frame.tier] || "#38bdf8";
            const isHovered = hoveredView === frame.view_index;
            const isSelected = state.selectedViewIndex === frame.view_index;

            // Look-at vector
            ctx.beginPath();
            ctx.moveTo(pEye.x, pEye.y);
            ctx.lineTo(pTgt.x, pTgt.y);
            if (isHovered || isSelected) {{
              ctx.strokeStyle = color;
              ctx.globalAlpha = 0.95;
              ctx.lineWidth = 2;
            }} else {{
              ctx.strokeStyle = color;
              ctx.globalAlpha = active ? 0.28 : 0.06;
              ctx.lineWidth = 1;
            }}
            ctx.stroke();

            // Camera dot
            const r = isHovered || isSelected ? 7.2 : (active ? 4.8 : 3.2);
            ctx.beginPath();
            ctx.arc(pEye.x, pEye.y, r, 0, Math.PI * 2);
            ctx.fillStyle = color;
            ctx.globalAlpha = active || isHovered || isSelected ? 0.95 : 0.2;
            ctx.fill();

            if (isHovered || isSelected) {{
              ctx.beginPath();
              ctx.arc(pEye.x, pEye.y, r + 4, 0, Math.PI * 2);
              ctx.strokeStyle = "#ffffff";
              ctx.globalAlpha = 0.9;
              ctx.lineWidth = 1.6;
              ctx.stroke();
            }}
          }}
          ctx.restore();
        }}

        function findNearestDot(mx, my) {{
          let best = null;
          let bestD2 = 13 * 13;
          for (let i = projectedDots.length - 1; i >= 0; i--) {{
            const item = projectedDots[i];
            const dx = item.pEye.x - mx;
            const dy = item.pEye.y - my;
            const d2 = dx * dx + dy * dy;
            if (d2 <= bestD2) {{
              bestD2 = d2;
              best = item.frame;
            }}
          }}
          return best;
        }}

        let dragging = false;
        let dragMoved = false;
        let lastX = 0;
        let lastY = 0;

        canvas.addEventListener("pointerdown", (e) => {{
          dragging = true;
          dragMoved = false;
          lastX = e.clientX;
          lastY = e.clientY;
          canvas.setPointerCapture(e.pointerId);
        }});

        canvas.addEventListener("pointermove", (e) => {{
          const rect = canvas.getBoundingClientRect();
          const mx = e.clientX - rect.left;
          const my = e.clientY - rect.top;

          if (dragging) {{
            const dx = e.clientX - lastX;
            const dy = e.clientY - lastY;
            if (Math.hypot(dx, dy) > 2) dragMoved = true;
            lastX = e.clientX;
            lastY = e.clientY;
            yawDeg = (yawDeg - dx * 0.45) % 360;
            pitchDeg = Math.max(-88, Math.min(88, pitchDeg + dy * 0.45));
            tooltip.hidden = true;
            draw();
            return;
          }}

          const hit = findNearestDot(mx, my);
          const nextHover = hit ? hit.view_index : null;
          if (nextHover !== hoveredView) {{
            hoveredView = nextHover;
            draw();
          }}
          if (hit) {{
            canvas.style.cursor = "pointer";
            const idxStr = String(hit.view_index).padStart(2, "0");
            tooltip.innerHTML = `
              <div><strong>#${{idxStr}}</strong> · ${{escapeHtml(hit.group)}}</div>
              <div>zone: ${{escapeHtml(hit.zone)}} · el ${{hit.elev.toFixed(1)}}° · az ${{hit.az.toFixed(1)}}°</div>
            `;
            tooltip.style.left = `${{Math.min(width - 210, Math.max(8, mx + 14))}}px`;
            tooltip.style.top = `${{Math.max(8, my - 46)}}px`;
            tooltip.hidden = false;
          }} else {{
            canvas.style.cursor = "grab";
            tooltip.hidden = true;
          }}
        }});

        canvas.addEventListener("pointerup", (e) => {{
          if (!dragging) return;
          dragging = false;
          if (canvas.hasPointerCapture(e.pointerId)) {{
            canvas.releasePointerCapture(e.pointerId);
          }}
          if (!dragMoved) {{
            const rect = canvas.getBoundingClientRect();
            const hit = findNearestDot(e.clientX - rect.left, e.clientY - rect.top);
            if (hit) {{
              // Defer opening until after the pointerup->click sequence finishes so <dialog closedby="any"> does not light-dismiss it.
              setTimeout(() => openModalByViewIndex(hit.view_index), 0);
            }}
          }}
        }});

        canvas.addEventListener("pointerleave", () => {{
          if (!dragging && hoveredView !== null) {{
            hoveredView = null;
            tooltip.hidden = true;
            draw();
          }}
        }});

        canvas.addEventListener("wheel", (e) => {{
          e.preventDefault();
          const factor = e.deltaY < 0 ? 1.12 : 1 / 1.12;
          zoom = Math.max(0.45, Math.min(4.0, zoom * factor));
          draw();
        }}, {{ passive: false }});

        document.getElementById("rig-reset-btn").addEventListener("click", () => {{
          yawDeg = 35;
          pitchDeg = 28;
          zoom = 1.0;
          draw();
        }});

        document.getElementById("rig-top-btn").addEventListener("click", () => {{
          yawDeg = 0;
          pitchDeg = 88;
          zoom = 1.0;
          draw();
        }});

        if ("ResizeObserver" in window) {{
          new ResizeObserver(() => {{
            resize();
            draw();
          }}).observe(wrap);
        }} else {{
          window.addEventListener("resize", () => {{
            resize();
            draw();
          }});
        }}

        resize();
        return {{ resize, draw }};
      }})();

      renderTierTabs();
      syncBgButtons();
      renderGallery();
      rigOrbit.draw();
    }})();
  </script>
</body>
</html>
"""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build offline self-contained HTML capture gallery & 3D camera rig inspector."
    )
    parser.add_argument(
        "--out-dir",
        default=DEFAULT_OUT_DIR,
        help=f"Pipeline output directory (default: {DEFAULT_OUT_DIR})",
    )
    parser.add_argument(
        "--res",
        type=int,
        default=1536,
        help="Capture resolution directory suffix capture_<res> (default: 1536)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir = Path(args.out_dir)
    res = int(args.res)
    if res <= 0:
        print(f"[ERROR] --res must be a positive integer, got {res}", file=sys.stderr)
        return 1

    meta_path = out_dir / f"capture_{res}" / "cameras_meta.json"
    audit_path = out_dir / "capture_audit_report.json"
    html_path = out_dir / "lowpoly_city_capture_inspector.html"

    if not meta_path.is_file():
        print(f"[ERROR] Missing required metadata file: {meta_path}", file=sys.stderr)
        return 1

    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"[ERROR] Failed to read {meta_path}: {exc}", file=sys.stderr)
        return 1

    if not isinstance(meta, dict) or not isinstance(meta.get("frames"), list):
        print(f"[ERROR] Invalid cameras_meta.json format (expected object with 'frames' list): {meta_path}", file=sys.stderr)
        return 1

    audit: dict[str, Any] | None = None
    if audit_path.is_file():
        try:
            loaded_audit = json.loads(audit_path.read_text(encoding="utf-8"))
            if isinstance(loaded_audit, dict):
                audit = loaded_audit
        except (OSError, json.JSONDecodeError) as exc:
            print(f"[WARN] Could not parse optional audit report {audit_path}: {exc}", file=sys.stderr)

    payload = prepare_viewer_payload(meta, audit, res)
    html_doc = build_html_document(payload)
    out_dir.mkdir(parents=True, exist_ok=True)
    html_path.write_text(html_doc, encoding="utf-8")

    print(
        f"[OK] Generated offline capture inspector: {html_path} "
        f"(views={payload['total_views']}, res={payload['resolution'][0]}x{payload['resolution'][1]}, "
        f"audit={'yes' if payload['audit']['has_audit'] else 'no'})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
