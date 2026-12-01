#!/usr/bin/env python3
"""
Stage 5 Module 3 — Shared 4K Crease-Aligned UV Atlas, Top-4 Z-Buffer Bake + Diff-4K Refinement,
Object-Isolated Crevice Inpainting, Multi-Node & Per-Object `.GLB` Export + Validator,
Quad-Dominant `.OBJ`/`.MTL` Export, and `viewer_mesh_pack.npz` Builder.

Strictly isolated to `stage5_mesh_export/` (never modifies prior stage directories).
100% general-purpose: zero hardcoded scene-specific semantic labels or meter thresholds;
all geometric tolerances scale proportionally with `D_xz` / `min_edge_len`.
"""

from __future__ import annotations

import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
import math
import shutil
import struct
import tempfile
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
import torch
import torch.nn.functional as F
import trimesh


STAGE5_DIR = Path(__file__).resolve().parent
PIPELINE_DIR = STAGE5_DIR.parent
STAGE4_DIR = PIPELINE_DIR / "stage4_object_sep"
STAGE2_SFM_DIR = PIPELINE_DIR / "stage2_sfm" / "clean_colmap_scene"

DEFAULT_STEP2_NPZ = STAGE5_DIR / "intermediate" / "modular_objects_mesh.npz"
DEFAULT_STEP2_STATS = STAGE5_DIR / "intermediate" / "step2_modular_qem_stats.json"
DEFAULT_SPLATS_NPZ = STAGE4_DIR / "city_segmented_splats.npz"
DEFAULT_OBJECTS_MANIFEST = STAGE4_DIR / "objects_manifest.json"
DEFAULT_SPARSE_DIR = STAGE2_SFM_DIR / "sparse" / "0"
DEFAULT_IMAGES_DIR = STAGE2_SFM_DIR / "images"
DEFAULT_MOD_S4_01 = STAGE4_DIR / "mod_s4_01_depth_and_voting.py"

SH_C0 = 0.28209479177387814

GLB_MAGIC = 0x46546C67
GLB_VERSION = 2
CHUNK_TYPE_JSON = 0x4E4F534A
CHUNK_TYPE_BIN = 0x004E4942
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

_COMPONENT_DTYPES: dict[int, tuple[np.dtype, int]] = {
    5120: (np.dtype("<i1"), 1),
    5121: (np.dtype("<u1"), 1),
    5122: (np.dtype("<i2"), 2),
    5123: (np.dtype("<u2"), 2),
    5125: (np.dtype("<u4"), 4),
    5126: (np.dtype("<f4"), 4),
}

_TYPE_COMPONENTS: dict[str, int] = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT2": 4,
    "MAT3": 9,
    "MAT4": 16,
}


def _load_s4_colmap_module(mod_path: Path = DEFAULT_MOD_S4_01) -> Any:
    """Import `stage4_object_sep/mod_s4_01_depth_and_voting.py` read-only for COLMAP parsers."""
    spec = importlib.util.spec_from_file_location("mod_s4_01_depth_and_voting", str(mod_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load COLMAP parser module from {mod_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 1. Crease-Split Normals & Shared 4K Per-Object-Grouped Connected UV Atlas
# ---------------------------------------------------------------------------

def compute_crease_split_normals(
    verts: np.ndarray,
    faces: np.ndarray,
    crease_deg: float = 42.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Split vertices across sharp dihedral creases (`> crease_deg`) within a single object.
    Face order `(0..F-1)` and corner order `(0, 1, 2)` are strictly preserved 1-to-1.
    """
    if len(faces) == 0:
        return (
            np.empty((0, 3), dtype=np.float32),
            np.empty((0, 3), dtype=np.float32),
            np.empty((0, 3), dtype=np.int32),
        )

    tri = verts[faces]
    fn_raw = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    fn_len = np.linalg.norm(fn_raw, axis=1, keepdims=True)
    fn_unit = fn_raw / np.maximum(fn_len, 1e-12)

    if crease_deg >= 175.0:
        vn = np.zeros_like(verts, dtype=np.float64)
        np.add.at(vn, faces[:, 0], fn_raw)
        np.add.at(vn, faces[:, 1], fn_raw)
        np.add.at(vn, faces[:, 2], fn_raw)
        vn_len = np.linalg.norm(vn, axis=1, keepdims=True)
        vn = np.where(vn_len > 1e-12, vn / np.maximum(vn_len, 1e-12), np.array([[0.0, 0.0, 1.0]]))
        return verts.astype(np.float32), vn.astype(np.float32), faces.astype(np.int32)

    n_f = len(faces)
    n_c = 3 * n_f
    c_vid = faces.reshape(-1)
    c_fn = np.repeat(fn_unit, 3, axis=0)
    c_fn_area = np.repeat(fn_raw, 3, axis=0)

    order = np.argsort(c_vid, kind="mergesort")
    sorted_vid = c_vid[order]
    splits = np.flatnonzero(np.diff(sorted_vid)) + 1
    starts = np.concatenate([[0], splits])
    ends = np.concatenate([splits, [n_c]])

    cos_thr = math.cos(math.radians(crease_deg))
    r_list: list[np.ndarray] = []
    c_list: list[np.ndarray] = []
    counts = ends - starts
    max_cnt = int(counts.max(initial=1))

    for k_sz in range(2, min(max_cnt, 24) + 1):
        m_k = np.flatnonzero(counts == k_sz)
        if len(m_k) == 0:
            continue
        st_k = starts[m_k][:, None] + np.arange(k_sz)[None, :]
        idx_k = order[st_k]
        fn_k = c_fn[idx_k]
        dots = np.einsum("mik,mjk->mij", fn_k, fn_k)
        ii, jj = np.triu_indices(k_sz, k=1)
        good = dots[:, ii, jj] >= cos_thr
        if np.any(good):
            r_list.append(np.broadcast_to(idx_k[:, ii], good.shape)[good])
            c_list.append(np.broadcast_to(idx_k[:, jj], good.shape)[good])

    for m_big in np.flatnonzero(counts > 24):
        idx_b = order[starts[m_big] : ends[m_big]]
        fn_b = c_fn[idx_b]
        dots = fn_b @ fn_b.T
        ii, jj = np.where(np.triu(dots >= cos_thr, k=1))
        if len(ii) > 0:
            r_list.append(idx_b[ii])
            c_list.append(idx_b[jj])

    if r_list:
        rr = np.concatenate(r_list)
        cc = np.concatenate(c_list)
        adj = coo_matrix(
            (np.ones(len(rr) * 2, dtype=np.uint8), (np.concatenate([rr, cc]), np.concatenate([cc, rr]))),
            shape=(n_c, n_c),
        )
        n_new, new_cid = connected_components(adj, directed=False)
    else:
        n_new = n_c
        new_cid = np.arange(n_c, dtype=np.int32)

    v_new = np.zeros((n_new, 3), dtype=np.float32)
    v_new[new_cid] = verts[c_vid]

    n_acc = np.zeros((n_new, 3), dtype=np.float64)
    np.add.at(n_acc, new_cid, c_fn_area)
    n_len = np.linalg.norm(n_acc, axis=1, keepdims=True)
    n_new_arr = np.where(
        n_len > 1e-12,
        n_acc / np.maximum(n_len, 1e-12),
        np.array([[0.0, 0.0, 1.0]]),
    ).astype(np.float32)
    f_new = new_cid.reshape(n_f, 3).astype(np.int32)
    return v_new, n_new_arr, f_new


def _shelf_pack_rects(
    rects_wh: list[tuple[int, int]],
    max_width: int,
    gutter: int,
    outer_pad: int = 0,
) -> tuple[list[tuple[int, int]] | None, int, int]:
    """Shelf-pack `(w, h)` rectangles left-to-right, top-to-bottom within `max_width`."""
    x = outer_pad
    y = outer_pad
    row_h = 0
    used_w = outer_pad
    placed: list[tuple[int, int]] = []
    for rw, rh in rects_wh:
        if rw + 2 * outer_pad > max_width:
            return None, 0, 0
        if x + rw + outer_pad > max_width:
            y += row_h + gutter
            x = outer_pad
            row_h = 0
        placed.append((x, y))
        x += rw + gutter
        if x - gutter > used_w:
            used_w = x - gutter
        if rh > row_h:
            row_h = rh
    total_h = y + row_h + outer_pad if rects_wh else outer_pad
    return placed, used_w, total_h


def build_shared_4k_atlas(
    verts_world: np.ndarray,
    faces: np.ndarray,
    tri_quad_edge_mask: np.ndarray,
    obj_ids: np.ndarray,
    obj_labels: np.ndarray,
    obj_tiers: np.ndarray,
    obj_face_offsets: np.ndarray,
    obj_bottom_capped: np.ndarray,
    D_xz: float,
    tex_size: int = 4096,
    crease_deg: float = 42.0,
    cone_deg: float = 40.0,
) -> dict[str, Any]:
    """
    Independently process each object (`oid`) with zero cross-object vertex sharing:
      1. Crease-split normals (`42°`), preserving original face indices & `tri_quad_edge_mask`.
      2. Connected normal-bucket (`~40°` cone) isometric tangent charts with `1.0` (`oid==0`)
         vs `1.35` (`oid>0`) UV scale weight.
      3. Two-level shelf-pack (charts inside disjoint per-object boxes with `4 px` gutters,
         object boxes inside `tex_size x tex_size` with `8 px` inter-object gutters) so every
         object has a tight, non-overlapping UV bbox in the shared 4K atlas.
    """
    t0 = time.perf_counter()
    cos_chart = math.cos(math.radians(cone_deg))
    min_cross = max(1e-14, (1e-6 * max(float(D_xz), 1e-4)) ** 2)

    obj_records: list[dict[str, Any]] = []
    chart_counter = 0

    for k in range(len(obj_ids)):
        oid = int(obj_ids[k])
        f0 = int(obj_face_offsets[k])
        f1 = int(obj_face_offsets[k + 1])
        f_orig_indices = np.arange(f0, f1, dtype=np.int32)
        f_obj = faces[f0:f1]
        m_obj = tri_quad_edge_mask[f0:f1]

        if len(f_obj) == 0:
            continue

        # Filter degenerate triangles cleanly while tracking original face indices & edge masks
        u_orig, inv_orig = np.unique(f_obj, return_inverse=True)
        v_local = verts_world[u_orig].astype(np.float32)
        f_local = inv_orig.reshape(-1, 3).astype(np.int32)

        distinct = (
            (f_local[:, 0] != f_local[:, 1])
            & (f_local[:, 1] != f_local[:, 2])
            & (f_local[:, 2] != f_local[:, 0])
        )
        tri = v_local[f_local]
        cross_raw = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        cross_norm = np.linalg.norm(cross_raw, axis=1)
        valid_f = distinct & (cross_norm >= min_cross)
        if not np.any(valid_f):
            continue

        f_local = f_local[valid_f]
        m_local = m_obj[valid_f].copy()
        f_orig_kept = f_orig_indices[valid_f]

        # Compact local vertices
        u2, inv2 = np.unique(f_local, return_inverse=True)
        v_local = v_local[u2]
        f_local = inv2.reshape(-1, 3).astype(np.int32)

        # Crease-split normals (preserves 1-to-1 face and corner ordering!)
        v_sp, n_sp, f_sp = compute_crease_split_normals(v_local, f_local, crease_deg=crease_deg)
        nf = len(f_sp)
        tri_sp = v_sp[f_sp]
        fn_raw = np.cross(tri_sp[:, 1] - tri_sp[:, 0], tri_sp[:, 2] - tri_sp[:, 0])
        areas = 0.5 * np.linalg.norm(fn_raw, axis=1)
        fn_u = fn_raw / np.maximum(2.0 * areas[:, None], 1e-12)

        # Quantize face normals into octahedral/cube buckets (~35-40 deg) + edge-connected components
        q_n = np.round(fn_u * 1.6).astype(np.int32)
        bucket_id = (q_n[:, 0] + 2) * 25 + (q_n[:, 1] + 2) * 5 + (q_n[:, 2] + 2)

        nv_s = len(v_sp)
        e_a = np.concatenate([f_sp[:, 0], f_sp[:, 1], f_sp[:, 2]]).astype(np.int64)
        e_b = np.concatenate([f_sp[:, 1], f_sp[:, 2], f_sp[:, 0]]).astype(np.int64)
        f_idx3 = np.tile(np.arange(nf, dtype=np.int32), 3)
        emin = np.minimum(e_a, e_b)
        emax = np.maximum(e_a, e_b)
        ekey = emin * nv_s + emax
        ord_e = np.argsort(ekey, kind="mergesort")
        ek_s = ekey[ord_e]
        same_e = np.flatnonzero(ek_s[:-1] == ek_s[1:])
        f0_e = f_idx3[ord_e[same_e]]
        f1_e = f_idx3[ord_e[same_e + 1]]
        good_pair = (
            (f0_e != f1_e)
            & (bucket_id[f0_e] == bucket_id[f1_e])
            & (np.sum(fn_u[f0_e] * fn_u[f1_e], axis=1) >= cos_chart)
        )
        f0_e, f1_e = f0_e[good_pair], f1_e[good_pair]

        if len(f0_e) > 0:
            adj = coo_matrix(
                (np.ones(len(f0_e) * 2, dtype=np.uint8), (np.concatenate([f0_e, f1_e]), np.concatenate([f1_e, f0_e]))),
                shape=(nf, nf),
            )
            _, ch_lbl = connected_components(adj, directed=False)
        else:
            ch_lbl = np.arange(nf, dtype=np.int32)

        ord_c = np.argsort(ch_lbl, kind="mergesort")
        lbl_s = ch_lbl[ord_c]
        sp_pts = np.flatnonzero(np.diff(lbl_s)) + 1
        starts = np.concatenate([[0], sp_pts])
        ends = np.concatenate([sp_pts, [nf]])

        w_scale = 1.0 if oid == 0 else 1.35
        obj_charts: list[dict[str, Any]] = []
        for s_i, e_i in zip(starts, ends):
            f_ids = ord_c[s_i:e_i]
            n_avg = (fn_u[f_ids] * areas[f_ids, None]).sum(axis=0)
            nl = float(np.linalg.norm(n_avg))
            n_avg = (n_avg / nl) if nl > 1e-9 else fn_u[f_ids[0]]
            up_ref = (
                np.array([0.0, 0.0, 1.0], dtype=np.float32)
                if abs(float(n_avg[2])) < 0.90
                else np.array([1.0, 0.0, 0.0], dtype=np.float32)
            )
            t1 = np.cross(up_ref, n_avg)
            t1 /= max(float(np.linalg.norm(t1)), 1e-9)
            t2 = np.cross(n_avg, t1)

            c_faces = f_sp[f_ids]
            u_v, inv_v = np.unique(c_faces, return_inverse=True)
            pts3 = v_sp[u_v]
            uv2 = np.column_stack([pts3 @ t1, pts3 @ t2]).astype(np.float32)
            uv2 -= uv2.min(axis=0)[None, :]
            span = np.maximum(uv2.max(axis=0), 1e-6 * max(float(D_xz), 1e-4))

            uv2 *= w_scale
            span *= w_scale

            # Rotate 90 deg CCW if taller than wide (preserving 2D orientation)
            if span[1] > span[0]:
                uv2 = np.column_stack([span[1] - uv2[:, 1], uv2[:, 0]]).astype(np.float32)
                span = np.array([span[1], span[0]], dtype=np.float32)

            obj_charts.append(
                {
                    "chart_id": chart_counter,
                    "u_v": u_v,
                    "local_faces": inv_v.reshape(-1, 3).astype(np.int32),
                    "orig_face_idx": f_orig_kept[f_ids],
                    "edge_mask": m_local[f_ids],
                    "uv_m": uv2,
                    "w_m": float(span[0]),
                    "h_m": float(span[1]),
                }
            )
            chart_counter += 1

        obj_charts.sort(key=lambda c: c["h_m"], reverse=True)
        obj_records.append(
            {
                "k_idx": k,
                "object_id": oid,
                "label": str(obj_labels[k]),
                "tier": int(obj_tiers[k]),
                "bottom_capped": int(obj_bottom_capped[k]),
                "v_sp": v_sp,
                "n_sp": n_sp,
                "charts": obj_charts,
            }
        )

    if not obj_records:
        raise RuntimeError("No valid triangles remain across any object for UV atlas generation")

    chart_gutter = 4
    obj_gutter = 8
    outer_margin = 4
    max_inner_w = tex_size - 2 * outer_margin

    all_charts_flat = [c for rec in obj_records for c in rec["charts"]]
    max_dim_m = max(max(c["w_m"], c["h_m"]) for c in all_charts_flat)
    sum_area_m2 = sum(max(c["w_m"], 1e-7) * max(c["h_m"], 1e-7) for c in all_charts_flat)

    hi_single = float(max_inner_w - 2 * chart_gutter) / max(max_dim_m, 1e-9)
    hi_area = math.sqrt((tex_size * tex_size * 0.92) / max(sum_area_m2, 1e-12)) * 1.4
    hi_s = min(hi_single, hi_area)
    lo_s = hi_s * 1e-4

    def _try_pack_two_level(scale_px: float) -> list[dict[str, Any]] | None:
        obj_boxes: list[dict[str, Any]] = []
        for rec in obj_records:
            chs = rec["charts"]
            c_wh = [
                (
                    max(2, int(math.ceil(c["w_m"] * scale_px))),
                    max(2, int(math.ceil(c["h_m"] * scale_px))),
                )
                for c in chs
            ]
            max_cw = max(w for w, _ in c_wh)
            if max_cw > max_inner_w or any(h > max_inner_w for _, h in c_wh):
                return None

            est_area = sum((w + chart_gutter) * (h + chart_gutter) for w, h in c_wh)
            target_w = max(max_cw, int(math.ceil(math.sqrt(est_area * 1.15))))
            if target_w > int(0.62 * max_inner_w):
                target_w = max_inner_w
            target_w = min(max_inner_w, target_w)

            local_xy, box_w, box_h = _shelf_pack_rects(c_wh, target_w, gutter=chart_gutter, outer_pad=0)
            if local_xy is None or box_h > max_inner_w:
                # Retry full width if square-ish target overflowed height
                local_xy, box_w, box_h = _shelf_pack_rects(c_wh, max_inner_w, gutter=chart_gutter, outer_pad=0)
                if local_xy is None or box_h > max_inner_w:
                    return None
            obj_boxes.append({"rec": rec, "c_wh": c_wh, "local_xy": local_xy, "w": box_w, "h": box_h})

        # Sort object boxes tallest-first for tight global shelf packing
        order_b = sorted(range(len(obj_boxes)), key=lambda idx: obj_boxes[idx]["h"], reverse=True)
        rects_global = [(obj_boxes[idx]["w"], obj_boxes[idx]["h"]) for idx in order_b]
        global_xy, _, total_h = _shelf_pack_rects(rects_global, tex_size, gutter=obj_gutter, outer_pad=outer_margin)
        if global_xy is None or total_h > tex_size:
            return None

        placements: list[dict[str, Any]] = [None] * len(obj_boxes)  # type: ignore[list-item]
        for rank_i, b_idx in enumerate(order_b):
            gx, gy = global_xy[rank_i]
            ob = obj_boxes[b_idx]
            placements[b_idx] = {
                "gx": gx,
                "gy": gy,
                "gw": ob["w"],
                "gh": ob["h"],
                "c_wh": ob["c_wh"],
                "local_xy": ob["local_xy"],
            }
        return placements

    # Guarantee feasible lower bound
    best_placed = _try_pack_two_level(lo_s)
    for _ in range(12):
        if best_placed is not None:
            break
        lo_s *= 0.5
        best_placed = _try_pack_two_level(lo_s)
    if best_placed is None:
        raise RuntimeError(f"Unable to shelf-pack {len(all_charts_flat)} charts into {tex_size}x{tex_size}")

    best_scale = lo_s
    for _ in range(26):
        mid = 0.5 * (lo_s + hi_s)
        res_p = _try_pack_two_level(mid)
        if res_p is not None:
            best_placed = res_p
            best_scale = mid
            lo_s = mid
        else:
            hi_s = mid

    # Assemble output arrays strictly grouped per object in `obj_records` order
    all_v: list[np.ndarray] = []
    all_n: list[np.ndarray] = []
    all_uv: list[np.ndarray] = []
    all_f: list[np.ndarray] = []
    all_f_oid: list[np.ndarray] = []
    all_f_chart: list[np.ndarray] = []
    all_f_orig: list[np.ndarray] = []
    all_f_mask: list[np.ndarray] = []

    obj_vert_offsets = [0]
    obj_face_offsets = [0]
    out_obj_ids: list[int] = []
    out_obj_labels: list[str] = []
    out_obj_tiers: list[int] = []
    out_obj_bc: list[int] = []
    obj_uv_bboxes: list[tuple[float, float, float, float]] = []

    v_off = 0
    f_off = 0
    inv_tex = 1.0 / float(tex_size)
    uv_lo = 0.5 * inv_tex
    uv_hi = 1.0 - 0.5 * inv_tex

    for rec, pl in zip(obj_records, best_placed):
        v_sp = rec["v_sp"]
        n_sp = rec["n_sp"]
        gx, gy = pl["gx"], pl["gy"]
        obj_u_list: list[np.ndarray] = []

        for ch, (lx, ly), (pw, ph) in zip(rec["charts"], pl["local_xy"], pl["c_wh"]):
            px0 = gx + lx
            py0 = gy + ly
            u_v = ch["u_v"]
            all_v.append(v_sp[u_v])
            all_n.append(n_sp[u_v])

            sx = float(max(pw - 1, 1)) / max(ch["w_m"], 1e-9)
            sy = float(max(ph - 1, 1)) / max(ch["h_m"], 1e-9)
            s_iso = min(sx, sy)
            u_px = (px0 + 0.5 + ch["uv_m"][:, 0] * s_iso) * inv_tex
            v_px = (py0 + 0.5 + ch["uv_m"][:, 1] * s_iso) * inv_tex
            uv_c = np.clip(np.column_stack([u_px, v_px]), uv_lo, uv_hi).astype(np.float32)
            all_uv.append(uv_c)
            obj_u_list.append(uv_c)

            lf = ch["local_faces"] + v_off
            nf_c = len(lf)
            all_f.append(lf)
            all_f_oid.append(np.full(nf_c, rec["object_id"], dtype=np.int32))
            all_f_chart.append(np.full(nf_c, ch["chart_id"], dtype=np.int32))
            all_f_orig.append(ch["orig_face_idx"].astype(np.int32))
            all_f_mask.append(ch["edge_mask"].astype(np.uint8))

            v_off += len(u_v)
            f_off += nf_c

        uv_obj_all = np.vstack(obj_u_list)
        obj_uv_bboxes.append(
            (
                float(uv_obj_all[:, 0].min()),
                float(uv_obj_all[:, 1].min()),
                float(uv_obj_all[:, 0].max()),
                float(uv_obj_all[:, 1].max()),
            )
        )
        obj_vert_offsets.append(v_off)
        obj_face_offsets.append(f_off)
        out_obj_ids.append(rec["object_id"])
        out_obj_labels.append(rec["label"])
        out_obj_tiers.append(rec["tier"])
        out_obj_bc.append(rec["bottom_capped"])

    out_v = np.vstack(all_v).astype(np.float32)
    out_n = np.vstack(all_n).astype(np.float32)
    n_len = np.linalg.norm(out_n, axis=1, keepdims=True)
    out_n = np.where(n_len > 1e-8, out_n / np.maximum(n_len, 1e-8), np.array([[0.0, 0.0, 1.0]], dtype=np.float32))
    out_uv = np.vstack(all_uv).astype(np.float32)
    out_f = np.vstack(all_f).astype(np.int32)
    out_f_oid = np.concatenate(all_f_oid).astype(np.int32)
    out_f_chart = np.concatenate(all_f_chart).astype(np.int32)
    out_f_orig = np.concatenate(all_f_orig).astype(np.int32)
    out_f_mask = np.vstack(all_f_mask).astype(np.uint8)

    return {
        "verts_world": out_v,
        "normals_world": out_n,
        "uvs": out_uv,
        "faces": out_f,
        "face_obj_id": out_f_oid,
        "face_chart_id": out_f_chart,
        "face_orig_idx": out_f_orig,
        "tri_quad_edge_mask": out_f_mask,
        "obj_ids": np.asarray(out_obj_ids, dtype=np.int32),
        "obj_labels": out_obj_labels,
        "obj_tiers": np.asarray(out_obj_tiers, dtype=np.int32),
        "obj_bottom_capped": np.asarray(out_obj_bc, dtype=np.uint8),
        "obj_vert_offsets": np.asarray(obj_vert_offsets, dtype=np.int32),
        "obj_face_offsets": np.asarray(obj_face_offsets, dtype=np.int32),
        "obj_uv_bboxes": obj_uv_bboxes,
        "px_per_unit": float(best_scale),
        "uv_charts": int(chart_counter),
        "uv_atlas_time_s": round(time.perf_counter() - t0, 3),
    }


# ---------------------------------------------------------------------------
# 2. GPU Z-Buffer Occlusion + Top-4 View Bake + Diff-4K Refinement + Inpaint
# ---------------------------------------------------------------------------

def _load_images_dilated_cpu(
    img_dir: Path,
    names: list[str],
    device: torch.device,
    zbuf_res: int,
    alpha_thresh: float = 0.70,
    dilate_iters: int = 3,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    """
    Load RGBA view images in parallel, dilate clean interior RGB outward on GPU in small
    batches, erode alpha by 1 px, and return CPU tensors to keep Peak VRAM < 2.0 GB:
      `rgb_dil_cpu`      : (N, 3, Hi, Wi) float16
      `alpha_eroded_cpu` : (N, 1, Hi, Wi) float16
      `gt_rgb_1k_cpu`    : (N, 3, zbuf_res, zbuf_res) float32
      `gt_alp_1k_cpu`    : (N, zbuf_res, zbuf_res) float32
    """
    def _read_rgba(name: str) -> np.ndarray:
        p = img_dir / name
        im = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if im is None:
            raise FileNotFoundError(f"Missing image {p}")
        if im.ndim == 2:
            rgb = np.repeat(im[:, :, None], 3, axis=2)
            a = np.full(im.shape[:2], 255, dtype=np.uint8)
            return np.dstack([rgb, a])
        if im.shape[2] == 3:
            rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
            a = np.full(im.shape[:2], 255, dtype=np.uint8)
            return np.dstack([rgb, a])
        return cv2.cvtColor(im, cv2.COLOR_BGRA2RGBA)

    with ThreadPoolExecutor(max_workers=8) as ex:
        rgba_list = list(ex.map(_read_rgba, names))

    stack_u8 = np.stack(rgba_list, axis=0)
    n_views, hi, wi, _ = stack_u8.shape

    rgb_dil_cpu = torch.empty((n_views, 3, hi, wi), dtype=torch.float16)
    alpha_eroded_cpu = torch.empty((n_views, 1, hi, wi), dtype=torch.float16)
    gt_rgb_1k_cpu = torch.empty((n_views, 3, zbuf_res, zbuf_res), dtype=torch.float32)
    gt_alp_1k_cpu = torch.empty((n_views, zbuf_res, zbuf_res), dtype=torch.float32)

    k3_rgb = torch.ones((3, 1, 3, 3), dtype=torch.float32, device=device)
    k3_1 = torch.ones((1, 1, 3, 3), dtype=torch.float32, device=device)

    batch = 4
    with torch.no_grad():
        for i0 in range(0, n_views, batch):
            i1 = min(i0 + batch, n_views)
            t_chunk = (
                torch.from_numpy(stack_u8[i0:i1]).to(device=device, dtype=torch.float32).permute(0, 3, 1, 2)
                * (1.0 / 255.0)
            )
            rgb = t_chunk[:, :3]
            alp = t_chunk[:, 3:4]

            valid = alp > alpha_thresh
            clean_rgb = torch.where(valid, rgb, torch.zeros_like(rgb))
            for _ in range(dilate_iters):
                sum_rgb = F.conv2d(clean_rgb, k3_rgb, padding=1, groups=3)
                cnt = F.conv2d(valid.float(), k3_1, padding=1)
                fill = (~valid) & (cnt > 0.5)
                clean_rgb = torch.where(fill, sum_rgb / cnt.clamp(min=1.0), clean_rgb)
                valid = valid | fill

            # 1-px alpha erosion prevents edge bleed without erasing thin features
            alp_er = -F.max_pool2d(-alp, kernel_size=3, stride=1, padding=1)
            clean_rgb = clean_rgb.clamp(0.0, 1.0)

            rgb_dil_cpu[i0:i1] = clean_rgb.to(torch.float16).cpu()
            alpha_eroded_cpu[i0:i1] = alp_er.clamp(0.0, 1.0).to(torch.float16).cpu()
            gt_rgb_1k_cpu[i0:i1] = F.interpolate(clean_rgb, size=(zbuf_res, zbuf_res), mode="area").cpu()
            gt_alp_1k_cpu[i0:i1] = F.interpolate(alp_er, size=(zbuf_res, zbuf_res), mode="area")[:, 0].cpu()

    return rgb_dil_cpu, alpha_eroded_cpu, gt_rgb_1k_cpu, gt_alp_1k_cpu, hi, wi


@torch.no_grad()
def _rasterize_scene_zbuf_1k_cpu(
    verts_t: torch.Tensor,
    uvs_t: torch.Tensor,
    faces_t: torch.Tensor,
    views_cam: list[dict[str, Any]],
    z_near: float,
    D_xz: float,
    zbuf_res: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    GPU triangle Z-buffer rasterizer (`(z_q << 24) | tri_id`) into `zbuf_res x zbuf_res`
    across all views, storing output buffers in CPU RAM (`< 250 MB` GPU peak).
    """
    n_f = int(len(faces_t))
    if n_f >= (1 << 24):
        raise ValueError(f"Face count {n_f} exceeds 24-bit packed tri_id limit (16,777,216)")

    n_views = len(views_cam)
    H = W = int(zbuf_res)
    depths_cpu = torch.zeros((n_views, H, W), dtype=torch.float32)
    uv_maps_cpu = torch.full((n_views, H, W, 2), -2.0, dtype=torch.float32)
    valid_fg_cpu = torch.zeros((n_views, H, W), dtype=torch.bool)

    tri_v = verts_t[faces_t]
    tri_fn = torch.cross(tri_v[:, 1] - tri_v[:, 0], tri_v[:, 2] - tri_v[:, 0], dim=-1)
    tri_fn = tri_fn / tri_fn.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    tri_fc = tri_v.mean(dim=1)

    BIG_KEY = 1 << 60
    z_q_scale = 262144.0 / max(float(D_xz), 1e-4)

    for vi, cam in enumerate(views_cam):
        R_t = torch.from_numpy(cam["R"]).to(device)
        t_t = torch.from_numpy(cam["t"]).to(device)
        C_t = torch.from_numpy(cam["C"]).to(device)
        fx, fy, cx, cy = cam["fx_zb"], cam["fy_zb"], cam["cx_zb"], cam["cy_zb"]

        vdir = C_t[None, :] - tri_fc
        vdir = vdir / vdir.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        cos_f = (tri_fn * vdir).sum(dim=-1)

        p_cam = verts_t @ R_t.T + t_t[None, :]
        zv = p_cam[:, 2]
        px_v = fx * (p_cam[:, 0] / zv.clamp(min=1e-4)) + cx
        py_v = fy * (p_cam[:, 1] / zv.clamp(min=1e-4)) + cy

        f_zv = zv[faces_t]
        f_px = px_v[faces_t]
        f_py = py_v[faces_t]

        x0 = torch.floor(f_px.min(dim=1).values).long().clamp(0, W - 1)
        x1 = torch.ceil(f_px.max(dim=1).values).long().clamp(0, W - 1)
        y0 = torch.floor(f_py.min(dim=1).values).long().clamp(0, H - 1)
        y1 = torch.ceil(f_py.max(dim=1).values).long().clamp(0, H - 1)
        bw = (x1 - x0 + 1).clamp(min=0)
        bh = (y1 - y0 + 1).clamp(min=0)
        box_cnt = bw * bh

        keep = (
            (f_zv.min(dim=1).values > z_near)
            & (cos_f > 0.02)
            & (f_px.max(dim=1).values >= 0.0)
            & (f_px.min(dim=1).values < float(W))
            & (f_py.max(dim=1).values >= 0.0)
            & (f_py.min(dim=1).values < float(H))
            & (box_cnt > 0)
            & (box_cnt <= H * W)
        )
        valid_fids = torch.nonzero(keep, as_tuple=False).squeeze(-1)
        key_buf = torch.full((H * W,), BIG_KEY, dtype=torch.int64, device=device)

        if valid_fids.numel() > 0:
            cnt_k = box_cnt[valid_fids]
            csum = torch.cumsum(cnt_k, dim=0)
            b_start = 0
            while b_start < len(valid_fids):
                base_val = 0 if b_start == 0 else int(csum[b_start - 1].item())
                b_end = int(torch.searchsorted(csum, base_val + 2_000_000, right=True).item())
                b_end = max(b_start + 1, min(b_end, len(valid_fids)))

                f_sub = valid_fids[b_start:b_end]
                c_sub = box_cnt[f_sub]
                tot_p = int(c_sub.sum().item())
                rep = torch.repeat_interleave(torch.arange(len(f_sub), device=device), c_sub)
                offs = torch.cumsum(c_sub, dim=0) - c_sub
                loc = torch.arange(tot_p, device=device) - offs[rep]
                bw_r = bw[f_sub][rep]
                px = x0[f_sub][rep] + (loc % bw_r)
                py = y0[f_sub][rep] + (loc // bw_r)

                fx_c = px.float() + 0.5
                fy_c = py.float() + 0.5
                ax, ay = f_px[f_sub, 0][rep], f_py[f_sub, 0][rep]
                bx, by = f_px[f_sub, 1][rep], f_py[f_sub, 1][rep]
                cx_t, cy_t = f_px[f_sub, 2][rep], f_py[f_sub, 2][rep]

                v0x, v0y = bx - ax, by - ay
                v1x, v1y = cx_t - ax, cy_t - ay
                v2x, v2y = fx_c - ax, fy_c - ay
                den = v0x * v1y - v1x * v0y
                inv_d = 1.0 / torch.where(den.abs() > 1e-8, den, torch.ones_like(den))
                w1 = (v2x * v1y - v1x * v2y) * inv_d
                w2 = (v0x * v2y - v2x * v0y) * inv_d
                w0 = 1.0 - w1 - w2

                inside = (den.abs() > 1e-8) & (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
                if torch.any(inside):
                    ii = torch.nonzero(inside, as_tuple=False).squeeze(-1)
                    rf = f_sub[rep[ii]]
                    iz0 = 1.0 / f_zv[rf, 0]
                    iz1 = 1.0 / f_zv[rf, 1]
                    iz2 = 1.0 / f_zv[rf, 2]
                    z_pix = 1.0 / (w0[ii] * iz0 + w1[ii] * iz1 + w2[ii] * iz2).clamp(min=1e-4)
                    z_q = (z_pix * z_q_scale).round().long().clamp(1, (1 << 36) - 1)
                    packed = (z_q << 24) | rf.long()
                    flat_idx = py[ii] * W + px[ii]
                    key_buf.scatter_reduce_(0, flat_idx, packed, reduce="amin", include_self=True)

                b_start = b_end

        hit = key_buf < BIG_KEY
        if torch.any(hit):
            hit_pix = torch.nonzero(hit, as_tuple=False).squeeze(-1)
            kv = key_buf[hit_pix]
            z_hit = (kv >> 24).float() * (1.0 / z_q_scale)
            tri_hit = (kv & 0xFFFFFF).long()

            d_view = torch.zeros((H * W,), dtype=torch.float32, device=device)
            d_view[hit_pix] = z_hit
            depths_cpu[vi] = d_view.view(H, W).cpu()

            py_h = (hit_pix // W).float() + 0.5
            px_h = (hit_pix % W).float() + 0.5
            ax, ay = f_px[tri_hit, 0], f_py[tri_hit, 0]
            bx, by = f_px[tri_hit, 1], f_py[tri_hit, 1]
            cx_t, cy_t = f_px[tri_hit, 2], f_py[tri_hit, 2]
            v0x, v0y = bx - ax, by - ay
            v1x, v1y = cx_t - ax, cy_t - ay
            v2x, v2y = px_h - ax, py_h - ay
            den = v0x * v1y - v1x * v0y
            inv_d = 1.0 / torch.where(den.abs() > 1e-8, den, torch.ones_like(den))
            w1 = ((v2x * v1y - v1x * v2y) * inv_d).clamp(0.0, 1.0)
            w2 = ((v0x * v2y - v2x * v0y) * inv_d).clamp(0.0, 1.0)
            w0 = (1.0 - w1 - w2).clamp(0.0, 1.0)

            p0 = w0 / f_zv[tri_hit, 0]
            p1 = w1 / f_zv[tri_hit, 1]
            p2 = w2 / f_zv[tri_hit, 2]
            ps = (p0 + p1 + p2).clamp(min=1e-8)
            b0, b1, b2 = p0 / ps, p1 / ps, p2 / ps

            f_vidx = faces_t[tri_hit]
            uv_interp = (
                b0[:, None] * uvs_t[f_vidx[:, 0]]
                + b1[:, None] * uvs_t[f_vidx[:, 1]]
                + b2[:, None] * uvs_t[f_vidx[:, 2]]
            )
            uv_view = torch.full((H * W, 2), -2.0, dtype=torch.float32, device=device)
            uv_view[hit_pix] = uv_interp * 2.0 - 1.0
            uv_maps_cpu[vi] = uv_view.view(H, W, 2).cpu()

            fg_view = torch.zeros((H * W,), dtype=torch.bool, device=device)
            fg_view[hit_pix] = cos_f[tri_hit] > 0.12
            valid_fg_cpu[vi] = fg_view.view(H, W).cpu()

    return depths_cpu, uv_maps_cpu, valid_fg_cpu


@torch.no_grad()
def _rasterize_4k_gbuffer_gpu(
    verts_t: torch.Tensor,
    nrms_t: torch.Tensor,
    uvs_t: torch.Tensor,
    faces_t: torch.Tensor,
    face_oid_t: torch.Tensor,
    tex_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Rasterize `tex_size x tex_size` UV G-buffer (`g_pos`, `g_nrm`, `g_oid`, `g_cov`) on GPU."""
    H = W = int(tex_size)
    g_pos = torch.zeros((H * W, 3), dtype=torch.float32, device=device)
    g_nrm = torch.zeros((H * W, 3), dtype=torch.float32, device=device)
    g_oid = torch.full((H * W,), -1, dtype=torch.int32, device=device)
    g_cov = torch.zeros(H * W, dtype=torch.bool, device=device)

    tri_uv = uvs_t[faces_t] * torch.tensor([float(W), float(H)], device=device)
    u0 = (torch.floor(tri_uv[:, :, 0].min(dim=1).values).long() - 1).clamp(0, W - 1)
    u1 = (torch.ceil(tri_uv[:, :, 0].max(dim=1).values).long() + 1).clamp(0, W - 1)
    v0 = (torch.floor(tri_uv[:, :, 1].min(dim=1).values).long() - 1).clamp(0, H - 1)
    v1 = (torch.ceil(tri_uv[:, :, 1].max(dim=1).values).long() + 1).clamp(0, H - 1)
    bw = (u1 - u0 + 1).clamp(min=1)
    bh = (v1 - v0 + 1).clamp(min=1)
    cnts = bw * bh

    def _fill_pixels(rf: torch.Tensor, px: torch.Tensor, py: torch.Tensor) -> None:
        cx = px.float() + 0.5
        cy = py.float() + 0.5
        uv_c = tri_uv[rf]
        ax, ay = uv_c[:, 0, 0], uv_c[:, 0, 1]
        bx, by = uv_c[:, 1, 0], uv_c[:, 1, 1]
        cx_v, cy_v = uv_c[:, 2, 0], uv_c[:, 2, 1]

        v0x, v0y = bx - ax, by - ay
        v1x, v1y = cx_v - ax, cy_v - ay
        v2x, v2y = cx - ax, cy - ay
        den = v0x * v1y - v1x * v0y
        inv_d = 1.0 / torch.where(den.abs() > 1e-10, den, torch.ones_like(den))
        w1 = (v2x * v1y - v1x * v2y) * inv_d
        w2 = (v0x * v2y - v2x * v0y) * inv_d
        w0 = 1.0 - w1 - w2

        inside = (den.abs() > 1e-10) & (w0 >= -0.03) & (w1 >= -0.03) & (w2 >= -0.03)
        if not torch.any(inside):
            return
        ii = torch.nonzero(inside, as_tuple=False).squeeze(-1)
        rf_i = rf[ii]
        w0_i = w0[ii].clamp(0.0, 1.0)
        w1_i = w1[ii].clamp(0.0, 1.0)
        w2_i = w2[ii].clamp(0.0, 1.0)
        ws = (w0_i + w1_i + w2_i).clamp(min=1e-8)
        w0_i, w1_i, w2_i = w0_i / ws, w1_i / ws, w2_i / ws

        fv = faces_t[rf_i]
        pos_i = (
            w0_i[:, None] * verts_t[fv[:, 0]]
            + w1_i[:, None] * verts_t[fv[:, 1]]
            + w2_i[:, None] * verts_t[fv[:, 2]]
        )
        nrm_i = (
            w0_i[:, None] * nrms_t[fv[:, 0]]
            + w1_i[:, None] * nrms_t[fv[:, 1]]
            + w2_i[:, None] * nrms_t[fv[:, 2]]
        )
        nrm_i = nrm_i / nrm_i.norm(dim=-1, keepdim=True).clamp(min=1e-8)

        flat_pix = py[ii] * W + px[ii]
        g_pos[flat_pix] = pos_i
        g_nrm[flat_pix] = nrm_i
        g_oid[flat_pix] = face_oid_t[rf_i]
        g_cov[flat_pix] = True

    f_small = torch.nonzero(cnts <= 2_000_000, as_tuple=False).squeeze(-1)
    if f_small.numel() > 0:
        c_val = cnts[f_small]
        csum = torch.cumsum(c_val, dim=0)
        b0 = 0
        while b0 < len(f_small):
            base = 0 if b0 == 0 else int(csum[b0 - 1].item())
            b1 = int(torch.searchsorted(csum, base + 2_000_000, right=True).item())
            b1 = max(b0 + 1, min(b1, len(f_small)))
            f_ids = f_small[b0:b1]
            b0 = b1

            cnt_c = cnts[f_ids]
            tot_c = int(cnt_c.sum().item())
            rep = torch.repeat_interleave(torch.arange(len(f_ids), device=device), cnt_c)
            offs = torch.cumsum(cnt_c, dim=0) - cnt_c
            loc = torch.arange(tot_c, device=device) - offs[rep]
            bw_r = bw[f_ids][rep]
            px = u0[f_ids][rep] + (loc % bw_r)
            py = v0[f_ids][rep] + (loc // bw_r)
            _fill_pixels(f_ids[rep], px, py)

    # Tiled path for exceptionally huge UV triangles (> 2M bbox pixels)
    f_huge = torch.nonzero(cnts > 2_000_000, as_tuple=False).squeeze(-1)
    for fi_t in f_huge.tolist():
        ux0, ux1 = int(u0[fi_t].item()), int(u1[fi_t].item())
        vy0, vy1 = int(v0[fi_t].item()), int(v1[fi_t].item())
        for ty0 in range(vy0, vy1 + 1, 1024):
            ty1 = min(ty0 + 1023, vy1)
            for tx0 in range(ux0, ux1 + 1, 1024):
                tx1 = min(tx0 + 1023, ux1)
                ys = torch.arange(ty0, ty1 + 1, device=device)
                xs = torch.arange(tx0, tx1 + 1, device=device)
                gy, gx = torch.meshgrid(ys, xs, indexing="ij")
                px_t = gx.reshape(-1)
                py_t = gy.reshape(-1)
                rf_t = torch.full((len(px_t),), fi_t, dtype=torch.long, device=device)
                _fill_pixels(rf_t, px_t, py_t)

    return g_pos, g_nrm, g_oid, g_cov


def _sobel_grad(img_bchw: torch.Tensor) -> torch.Tensor:
    gx = img_bchw[:, :, :, 2:] - img_bchw[:, :, :, :-2]
    gy = img_bchw[:, :, 2:, :] - img_bchw[:, :, :-2, :]
    return torch.cat([gx[:, :, 1:-1, :], gy[:, :, :, 1:-1]], dim=1)


def _compute_splat_median_colors(splats_npz_path: Path, obj_ids: np.ndarray) -> dict[int, np.ndarray]:
    """Compute per-object median sRGB color from Stage 4 3DGS splats (`f_dc`)."""
    with np.load(splats_npz_path, allow_pickle=False) as d:
        s_oid = d["object_ids"]
        f_dc = d["f_dc"]
    med_map: dict[int, np.ndarray] = {}
    for oid_val in obj_ids.tolist():
        oid = int(oid_val)
        m = s_oid == oid
        if np.any(m):
            rgb = np.clip(0.5 + SH_C0 * f_dc[m], 0.0, 1.0)
            med_map[oid] = np.median(rgb, axis=0).astype(np.float32)
        else:
            med_map[oid] = np.array([0.5, 0.5, 0.5], dtype=np.float32)
    return med_map


def bake_and_refine_4k_atlas(
    atlas: dict[str, Any],
    views_cam: list[dict[str, Any]],
    images_dir: Path,
    splat_medians: dict[int, np.ndarray],
    D_xz: float,
    min_edge_len: float,
    tex_size: int,
    diff_opt_steps: int,
    device: torch.device,
    zbuf_res: int = 1024,
) -> dict[str, Any]:
    """
    GPU Z-Buffer Occlusion + Top-4 View Bake + 60-step Differentiable 4K Texture Refinement
    + Object-Isolated Crevice Inpainting + 10 px Gutter Dilation.
    Keeps Peak VRAM strictly < 2.0 GB on 6 GB GPUs.
    """
    t0 = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.init()
        _ = torch.empty(1, device=device)
        torch.cuda.reset_peak_memory_stats(device)

    verts_t = torch.from_numpy(atlas["verts_world"]).to(device)
    nrms_t = torch.from_numpy(atlas["normals_world"]).to(device)
    uvs_t = torch.from_numpy(atlas["uvs"]).to(device)
    faces_t = torch.from_numpy(atlas["faces"]).to(device=device, dtype=torch.long)
    face_oid_t = torch.from_numpy(atlas["face_obj_id"]).to(device=device, dtype=torch.int32)

    z_near = max(1e-3, 0.02 * float(D_xz))
    occ_tol = max(0.004 * float(D_xz), 2.0 * float(min_edge_len))

    names = [v["name"] for v in views_cam]
    rgb_dil_cpu, alpha_er_cpu, gt_rgb_1k_cpu, gt_alp_1k_cpu, hi, wi = _load_images_dilated_cpu(
        images_dir, names, device=device, zbuf_res=zbuf_res, alpha_thresh=0.70, dilate_iters=3
    )
    for cam in views_cam:
        cam["fx_zb"] = cam["fx"] * (float(zbuf_res) / cam["w"])
        cam["fy_zb"] = cam["fy"] * (float(zbuf_res) / cam["h"])
        cam["cx_zb"] = cam["cx"] * (float(zbuf_res) / cam["w"])
        cam["cy_zb"] = cam["cy"] * (float(zbuf_res) / cam["h"])

    # Phase A: GPU 1K Z-Buffer + UV Maps (results stored on CPU)
    t_zb0 = time.perf_counter()
    mesh_depths_cpu, uv_maps_cpu, valid_fg_cpu = _rasterize_scene_zbuf_1k_cpu(
        verts_t, uvs_t, faces_t, views_cam, z_near=z_near, D_xz=D_xz, zbuf_res=zbuf_res, device=device
    )

    # Phase B1: GPU 4K UV G-Buffer
    g_pos, g_nrm, g_oid, g_cov = _rasterize_4k_gbuffer_gpu(
        verts_t, nrms_t, uvs_t, faces_t, face_oid_t, tex_size=tex_size, device=device
    )
    del verts_t, nrms_t, uvs_t, faces_t, face_oid_t
    if device.type == "cuda":
        torch.cuda.empty_cache()
    t_zbuf = time.perf_counter() - t_zb0

    # Save CPU copies of g_pos and g_oid for Phase D inpainting so VRAM stays minimal during Phase C
    g_pos_cpu = g_pos.cpu()
    g_oid_cpu = g_oid.cpu()
    del g_oid

    cov_idx = torch.nonzero(g_cov, as_tuple=False).squeeze(-1)
    n_cov = int(cov_idx.numel())

    # Phase B2: Top-4 Visible View Bake (streaming view-by-view in large texel chunks)
    t_bk0 = time.perf_counter()
    H = W = int(tex_size)
    tex_init = torch.zeros((H * W, 3), dtype=torch.float32, device=device)
    seen_mask = torch.zeros(H * W, dtype=torch.bool, device=device)

    R_all = [torch.from_numpy(c["R"]).to(device) for c in views_cam]
    t_all = [torch.from_numpy(c["t"]).to(device) for c in views_cam]
    C_all = [torch.from_numpy(c["C"]).to(device) for c in views_cam]

    TOP_K = 4
    chunk_sz = 1_000_000
    for c0 in range(0, n_cov, chunk_sz):
        c1 = min(c0 + chunk_sz, n_cov)
        idx_c = cov_idx[c0:c1]
        K_c = len(idx_c)
        P = g_pos[idx_c]
        N = g_nrm[idx_c]

        top_w = torch.zeros((K_c, TOP_K), dtype=torch.float32, device=device)
        top_rgb = torch.zeros((K_c, TOP_K, 3), dtype=torch.float32, device=device)

        for vi, cam in enumerate(views_cam):
            sx, sy = float(wi) / cam["w"], float(hi) / cam["h"]
            fx, fy = cam["fx"] * sx, cam["fy"] * sy
            cx, cy = cam["cx"] * sx, cam["cy"] * sy

            pc = P @ R_all[vi].T + t_all[vi][None, :]
            zv = pc[:, 2]
            u = fx * (pc[:, 0] / zv.clamp(min=1e-4)) + cx
            v = fy * (pc[:, 1] / zv.clamp(min=1e-4)) + cy

            in_v = (zv > z_near) & (u >= 1.5) & (u < wi - 2.5) & (v >= 1.5) & (v < hi - 2.5)
            if not torch.any(in_v):
                continue
            ii = torch.nonzero(in_v, as_tuple=False).squeeze(-1)
            zv_i = zv[ii]

            d_map_v = mesh_depths_cpu[vi].to(device, non_blocking=True)
            ud = (u[ii] * (float(zbuf_res) / float(wi))).round().long().clamp(0, zbuf_res - 1)
            vd = (v[ii] * (float(zbuf_res) / float(hi))).round().long().clamp(0, zbuf_res - 1)
            d_m = d_map_v[vd, ud]

            vdir = C_all[vi][None, :] - P[ii]
            vdir = vdir / vdir.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            cos_th = (N[ii] * vdir).sum(dim=-1).clamp(min=0.0)

            vis = (d_m > z_near) & (torch.abs(zv_i - d_m) <= occ_tol) & (cos_th > 0.08)
            if not torch.any(vis):
                continue
            ii = ii[vis]
            zv_i = zv_i[vis]
            cos_th = cos_th[vis]

            rgb_v = rgb_dil_cpu[vi : vi + 1].to(device, dtype=torch.float32, non_blocking=True)
            alp_v = alpha_er_cpu[vi : vi + 1].to(device, dtype=torch.float32, non_blocking=True)

            gx = (u[ii] / float(wi - 1)) * 2.0 - 1.0
            gy = (v[ii] / float(hi - 1)) * 2.0 - 1.0
            grid = torch.stack([gx, gy], dim=-1).view(1, -1, 1, 2)
            col_s = F.grid_sample(rgb_v, grid, mode="bilinear", align_corners=True)[0, :, :, 0].T
            alp_e = F.grid_sample(alp_v, grid, mode="bilinear", align_corners=True)[0, 0, :, 0]

            good = alp_e >= 0.45
            if not torch.any(good):
                continue
            ii = ii[good]
            col_s = col_s[good]
            alp_e = alp_e[good]
            cos_th = cos_th[good]
            zv_i = zv_i[good]

            w_tot = (cos_th ** 3.0) * ((fx / zv_i.clamp(min=z_near)) ** 2.0) * alp_e

            min_vals, min_slot = top_w[ii].min(dim=1)
            better = w_tot > min_vals
            if torch.any(better):
                upd_rows = ii[better]
                slots = min_slot[better]
                top_w[upd_rows, slots] = w_tot[better]
                top_rgb[upd_rows, slots] = col_s[better]

        w_sum = top_w.sum(dim=1)
        has_v = w_sum > 1e-12
        if torch.any(has_v):
            blended = (top_w[has_v, :, None] * top_rgb[has_v]).sum(dim=1) / w_sum[has_v, None]
            tex_init[idx_c[has_v]] = blended.clamp(0.0, 1.0)
            seen_mask[idx_c[has_v]] = True

    del g_pos, g_nrm, mesh_depths_cpu, rgb_dil_cpu, alpha_er_cpu
    if device.type == "cuda":
        torch.cuda.empty_cache()
    t_bake = time.perf_counter() - t_bk0

    # Phase C: 60-step Differentiable 4K Texture Refinement (`L1 + 0.22 * Sobel + 0.06 * Anchor`)
    t_opt0 = time.perf_counter()
    valid_opt_cpu = valid_fg_cpu & (gt_alp_1k_cpu >= 0.70)
    del valid_fg_cpu, gt_alp_1k_cpu

    img_init_4d = tex_init.view(H, W, 3).permute(2, 0, 1).unsqueeze(0).contiguous()
    del tex_init

    loss_first = 0.0
    loss_last = 0.0
    n_views = len(views_cam)
    if diff_opt_steps > 0 and n_views > 0 and bool(torch.any(valid_opt_cpu)):
        tex_param = img_init_4d.clone().detach().requires_grad_(True)
        opt = torch.optim.Adam([tex_param], lr=0.015)
        rng = np.random.default_rng(42)
        batch_v = min(2, n_views)

        for step in range(diff_opt_steps):
            v_sel = rng.choice(n_views, size=batch_v, replace=False)
            grid_b = uv_maps_cpu[v_sel].to(device, non_blocking=True)
            mask_b = valid_opt_cpu[v_sel].to(device, non_blocking=True).unsqueeze(1)
            tgt_b = gt_rgb_1k_cpu[v_sel].to(device, non_blocking=True)

            pred_b = F.grid_sample(
                tex_param.expand(batch_v, -1, -1, -1),
                grid_b,
                mode="bilinear",
                padding_mode="border",
                align_corners=False,
            )
            m_flt = mask_b.float()
            l1_loss = ((pred_b - tgt_b).abs() * m_flt).sum() / m_flt.sum().clamp(min=1.0) / 3.0

            mask_in = (-F.max_pool2d(-m_flt, kernel_size=3, stride=1, padding=1) > 0.99)[:, :, 1:-1, 1:-1]
            g_pred = _sobel_grad(pred_b)
            g_tgt = _sobel_grad(tgt_b)
            edge_loss = ((g_pred - g_tgt).abs() * mask_in.float()).sum() / mask_in.float().sum().clamp(min=1.0) / 6.0

            anchor_loss = F.mse_loss(tex_param, img_init_4d)
            loss = l1_loss + 0.22 * edge_loss + 0.06 * anchor_loss

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            with torch.no_grad():
                tex_param.clamp_(0.0, 1.0)

            lv = float(loss.item())
            if step == 0:
                loss_first = lv
            loss_last = lv

        img_4d = tex_param.detach().clone()
        del tex_param, opt
    else:
        img_4d = img_init_4d.clone()

    del img_init_4d, uv_maps_cpu, valid_opt_cpu, gt_rgb_1k_cpu
    if device.type == "cuda":
        torch.cuda.empty_cache()
    t_opt = time.perf_counter() - t_opt0

    # Phase D: Object-Isolated Crevice Inpainting
    valid_4d = seen_mask.view(1, 1, H, W)
    cov_4d = g_cov.view(1, 1, H, W)
    n_unseen_init = int((g_cov & (~seen_mask)).sum().item())

    # Zero unseen pixels before diffusion so gradients never bleed into invalid slots
    img_4d = img_4d * valid_4d.float()
    k3_rgb = torch.ones((3, 1, 3, 3), dtype=torch.float32, device=device)
    k3_1 = torch.ones((1, 1, 3, 3), dtype=torch.float32, device=device)

    # 20 steps in-chart neighbor diffusion (charts are separated by >= 4 px empty gutters)
    for _ in range(20):
        s_rgb = F.conv2d(img_4d, k3_rgb, padding=1, groups=3)
        cnt = F.conv2d(valid_4d.float(), k3_1, padding=1)
        fill = cov_4d & (~valid_4d) & (cnt > 0.5)
        if not torch.any(fill):
            break
        img_4d = torch.where(fill, s_rgb / cnt.clamp(min=1.0), img_4d)
        valid_4d = valid_4d | fill

    # Nearest-3D photographed texel strictly within the SAME object_id (or Stage 4 median color fallback)
    still_unseen_cpu = (cov_4d & (~valid_4d)).view(-1).cpu().numpy()
    seen_mask_cpu = seen_mask.cpu().numpy()
    g_pos_np = g_pos_cpu.numpy()
    g_oid_np = g_oid_cpu.numpy()
    n_crevice = int(still_unseen_cpu.sum())

    if n_crevice > 0:
        flat_img_cpu = img_4d[0].permute(1, 2, 0).reshape(-1, 3).cpu().numpy()
        unseen_oids = np.unique(g_oid_np[still_unseen_cpu])
        for oid_val in unseen_oids.tolist():
            oid = int(oid_val)
            un_p = np.flatnonzero(still_unseen_cpu & (g_oid_np == oid))
            if len(un_p) == 0:
                continue
            seen_p = np.flatnonzero(seen_mask_cpu & (g_oid_np == oid))
            if len(seen_p) > 0:
                step_s = max(1, len(seen_p) // 120_000)
                sub_s = seen_p[::step_s]
                tree_s = cKDTree(g_pos_np[sub_s])
                _, nn = tree_s.query(g_pos_np[un_p], k=1, workers=-1)
                flat_img_cpu[un_p] = flat_img_cpu[sub_s[nn]]
            else:
                # Object had 0 seen texels across all views -> Stage 4 3DGS median color fallback
                flat_img_cpu[un_p] = splat_medians.get(oid, np.array([0.5, 0.5, 0.5], dtype=np.float32))
        img_4d = (
            torch.from_numpy(flat_img_cpu)
            .to(device=device, dtype=torch.float32)
            .view(H, W, 3)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .contiguous()
        )
        valid_4d = cov_4d.clone()

    # 10 px mipmap-safe gutter dilation
    for _ in range(10):
        s_rgb = F.conv2d(img_4d, k3_rgb, padding=1, groups=3)
        cnt = F.conv2d(valid_4d.float(), k3_1, padding=1)
        fill = (~valid_4d) & (cnt > 0.5)
        if not torch.any(fill):
            break
        img_4d = torch.where(fill, s_rgb / cnt.clamp(min=1.0), img_4d)
        valid_4d = valid_4d | fill

    tex_u8 = torch.round(img_4d[0].permute(1, 2, 0).clamp(0.0, 1.0) * 255.0).to(torch.uint8).cpu().numpy()
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
        if device.type == "cuda"
        else 0.0
    )

    del img_4d, valid_4d, cov_4d, g_cov, seen_mask
    if device.type == "cuda":
        torch.cuda.empty_cache()

    loss_drop_pct = (
        100.0 * (loss_first - loss_last) / max(loss_first, 1e-8)
        if loss_first > 1e-8
        else 0.0
    )

    return {
        "tex_u8": tex_u8,
        "uv_coverage_pct": round(100.0 * n_cov / float(H * W), 2),
        "unseen_before_inpaint_pct": round(100.0 * n_unseen_init / max(n_cov, 1), 2),
        "crevice_fallback_pct": round(100.0 * n_crevice / max(n_cov, 1), 2),
        "diff_opt_steps": int(diff_opt_steps),
        "diff_loss_init": round(loss_first, 6),
        "diff_loss_final": round(loss_last, 6),
        "diff_loss_drop_pct": round(loss_drop_pct, 2),
        "zbuf_and_gbuf_s": round(t_zbuf, 2),
        "top4_bake_s": round(t_bake, 2),
        "diff_opt_s": round(t_opt, 2),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "total_bake_time_s": round(time.perf_counter() - t0, 2),
    }


# ---------------------------------------------------------------------------
# 3 & 4. Master Multi-Node `.GLB`, Strict Validator, and Per-Object `.GLB`
# ---------------------------------------------------------------------------

def _pack_glb_binary(gltf: dict[str, Any], bin_parts: list[bytes]) -> bytes:
    """Assemble a 4-byte-aligned Khronos glTF 2.0 binary `.glb` payload."""
    bin_blob = b"".join(bin_parts)
    tail = (4 - (len(bin_blob) % 4)) % 4
    if tail:
        bin_blob += b"\x00" * tail
    gltf["buffers"] = [{"byteLength": len(bin_blob)}]

    jb = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    jp = (4 - (len(jb) % 4)) % 4
    if jp:
        jb += b" " * jp

    total_len = 12 + 8 + len(jb) + 8 + len(bin_blob)
    return (
        struct.pack("<III", GLB_MAGIC, GLB_VERSION, total_len)
        + struct.pack("<II", len(jb), CHUNK_TYPE_JSON)
        + jb
        + struct.pack("<II", len(bin_blob), CHUNK_TYPE_BIN)
        + bin_blob
    )


def _append_bin_chunk(bin_parts: list[bytes], cur_offset: int, data: bytes) -> tuple[int, int, int]:
    pad = (4 - (cur_offset % 4)) % 4
    if pad:
        bin_parts.append(b"\x00" * pad)
        cur_offset += pad
    off = cur_offset
    ln = len(data)
    bin_parts.append(data)
    return off, ln, cur_offset + ln


def export_master_multinode_glb(
    out_glb: Path,
    v_yup: np.ndarray,
    n_yup: np.ndarray,
    uvs: np.ndarray,
    faces: np.ndarray,
    obj_ids: np.ndarray,
    obj_labels: list[str],
    obj_tiers: np.ndarray,
    obj_bottom_capped: np.ndarray,
    obj_vert_offsets: np.ndarray,
    obj_face_offsets: np.ndarray,
    png_bytes: bytes,
) -> None:
    """Export `lowpoly_city_modular.glb` with `K` named nodes/meshes + 1 shared 4K PNG material."""
    bin_parts: list[bytes] = []
    cur = 0
    buffer_views: list[dict[str, Any]] = []
    accessors: list[dict[str, Any]] = []
    meshes: list[dict[str, Any]] = []
    nodes: list[dict[str, Any]] = []

    for k in range(len(obj_ids)):
        v0, v1 = int(obj_vert_offsets[k]), int(obj_vert_offsets[k + 1])
        f0, f1 = int(obj_face_offsets[k]), int(obj_face_offsets[k + 1])
        if f1 <= f0 or v1 <= v0:
            continue

        pos_k = np.ascontiguousarray(v_yup[v0:v1], dtype=np.float32)
        nrm_k = np.ascontiguousarray(n_yup[v0:v1], dtype=np.float32)
        uv_k = np.ascontiguousarray(uvs[v0:v1], dtype=np.float32)
        idx_local = (faces[f0:f1] - v0).reshape(-1)
        if len(pos_k) < 65536:
            idx_bytes = np.ascontiguousarray(idx_local, dtype=np.uint16).tobytes()
            idx_comp_type = 5123
        else:
            idx_bytes = np.ascontiguousarray(idx_local, dtype=np.uint32).tobytes()
            idx_comp_type = 5125

        bv_base = len(buffer_views)
        acc_base = len(accessors)

        for arr_bytes, target in (
            (pos_k.tobytes(), 34962),
            (nrm_k.tobytes(), 34962),
            (uv_k.tobytes(), 34962),
            (idx_bytes, 34963),
        ):
            off, ln, cur = _append_bin_chunk(bin_parts, cur, arr_bytes)
            buffer_views.append({"buffer": 0, "byteOffset": off, "byteLength": ln, "target": target})

        accessors.extend(
            [
                {
                    "bufferView": bv_base + 0,
                    "componentType": 5126,
                    "count": int(len(pos_k)),
                    "type": "VEC3",
                    "min": pos_k.min(axis=0).astype(float).tolist(),
                    "max": pos_k.max(axis=0).astype(float).tolist(),
                },
                {
                    "bufferView": bv_base + 1,
                    "componentType": 5126,
                    "count": int(len(nrm_k)),
                    "type": "VEC3",
                },
                {
                    "bufferView": bv_base + 2,
                    "componentType": 5126,
                    "count": int(len(uv_k)),
                    "type": "VEC2",
                },
                {
                    "bufferView": bv_base + 3,
                    "componentType": idx_comp_type,
                    "count": int(len(idx_local)),
                    "type": "SCALAR",
                },
            ]
        )

        m_idx = len(meshes)
        lbl = obj_labels[k]
        meshes.append(
            {
                "name": lbl,
                "primitives": [
                    {
                        "attributes": {
                            "POSITION": acc_base + 0,
                            "NORMAL": acc_base + 1,
                            "TEXCOORD_0": acc_base + 2,
                        },
                        "indices": acc_base + 3,
                        "material": 0,
                        "mode": 4,
                    }
                ],
            }
        )
        nodes.append(
            {
                "mesh": m_idx,
                "name": lbl,
                "extras": {
                    "object_id": int(obj_ids[k]),
                    "tier": int(obj_tiers[k]),
                    "bottom_capped": bool(obj_bottom_capped[k]),
                },
            }
        )

    png_bv_idx = len(buffer_views)
    off_png, ln_png, cur = _append_bin_chunk(bin_parts, cur, png_bytes)
    buffer_views.append({"buffer": 0, "byteOffset": off_png, "byteLength": ln_png})

    gltf = {
        "asset": {"version": "2.0", "generator": "Lowpoly City Stage 5 Modular Pipeline"},
        "scene": 0,
        "scenes": [{"nodes": list(range(len(nodes)))}],
        "nodes": nodes,
        "materials": [
            {
                "name": "SatinPBR_4K",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                    "baseColorTexture": {"index": 0, "texCoord": 0},
                    "metallicFactor": 0.04,
                    "roughnessFactor": 0.84,
                },
                "doubleSided": False,
            }
        ],
        "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}],
        "images": [{"bufferView": png_bv_idx, "mimeType": "image/png", "name": "atlas_4k_srgb"}],
        "textures": [{"sampler": 0, "source": 0}],
        "meshes": meshes,
        "buffers": [],
        "bufferViews": buffer_views,
        "accessors": accessors,
    }

    out_glb.parent.mkdir(parents=True, exist_ok=True)
    out_glb.write_bytes(_pack_glb_binary(gltf, bin_parts))


def export_per_object_glbs(
    out_dir: Path,
    v_yup: np.ndarray,
    n_yup: np.ndarray,
    uvs: np.ndarray,
    faces: np.ndarray,
    obj_ids: np.ndarray,
    obj_labels: list[str],
    obj_tiers: np.ndarray,
    obj_bottom_capped: np.ndarray,
    obj_vert_offsets: np.ndarray,
    obj_face_offsets: np.ndarray,
    tex_u8: np.ndarray,
) -> list[dict[str, Any]]:
    """Crop tight UV bbox (+4 px margin, max side 1024) and write standalone single-node `.glb` per object."""
    out_dir.mkdir(parents=True, exist_ok=True)
    H, W = int(tex_u8.shape[0]), int(tex_u8.shape[1])
    per_obj_info: list[dict[str, Any]] = []

    for k in range(len(obj_ids)):
        v0, v1 = int(obj_vert_offsets[k]), int(obj_vert_offsets[k + 1])
        f0, f1 = int(obj_face_offsets[k]), int(obj_face_offsets[k + 1])
        lbl = obj_labels[k]
        glb_path = out_dir / f"{lbl}.glb"

        pos_k = np.ascontiguousarray(v_yup[v0:v1], dtype=np.float32)
        nrm_k = np.ascontiguousarray(n_yup[v0:v1], dtype=np.float32)
        uv_orig = uvs[v0:v1]
        idx_local = (faces[f0:f1] - v0).reshape(-1)

        u_px = uv_orig[:, 0] * float(W)
        v_px = uv_orig[:, 1] * float(H)
        cx0 = max(0, int(math.floor(float(u_px.min()))) - 4)
        cy0 = max(0, int(math.floor(float(v_px.min()))) - 4)
        cx1 = min(W, int(math.ceil(float(u_px.max()))) + 4)
        cy1 = min(H, int(math.ceil(float(v_px.max()))) + 4)
        if cx1 - cx0 < 4:
            cx1 = min(W, cx0 + 4)
            cx0 = max(0, cx1 - 4)
        if cy1 - cy0 < 4:
            cy1 = min(H, cy0 + 4)
            cy0 = max(0, cy1 - 4)

        cw, ch = cx1 - cx0, cy1 - cy0
        uv_local = np.column_stack(
            [
                np.clip((u_px - float(cx0)) / float(cw), 1e-5, 1.0 - 1e-5),
                np.clip((v_px - float(cy0)) / float(ch), 1e-5, 1.0 - 1e-5),
            ]
        ).astype(np.float32)

        crop = tex_u8[cy0:cy1, cx0:cx1]
        if max(cw, ch) > 1024:
            sc = 1024.0 / float(max(cw, ch))
            new_w = max(4, int(round(cw * sc)))
            new_h = max(4, int(round(ch * sc)))
            crop = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_AREA)

        ok, png_buf = cv2.imencode(".png", cv2.cvtColor(crop, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 6])
        if not ok:
            raise RuntimeError(f"PNG encoding failed for object {lbl}")
        png_bytes = png_buf.tobytes()

        if len(pos_k) < 65536:
            idx_bytes = np.ascontiguousarray(idx_local, dtype=np.uint16).tobytes()
            idx_ct = 5123
        else:
            idx_bytes = np.ascontiguousarray(idx_local, dtype=np.uint32).tobytes()
            idx_ct = 5125

        bin_parts: list[bytes] = []
        cur = 0
        bvs: list[dict[str, Any]] = []
        for arr_bytes, tgt in (
            (pos_k.tobytes(), 34962),
            (nrm_k.tobytes(), 34962),
            (uv_local.tobytes(), 34962),
            (idx_bytes, 34963),
            (png_bytes, None),
        ):
            off, ln, cur = _append_bin_chunk(bin_parts, cur, arr_bytes)
            bv: dict[str, Any] = {"buffer": 0, "byteOffset": off, "byteLength": ln}
            if tgt is not None:
                bv["target"] = tgt
            bvs.append(bv)

        gltf = {
            "asset": {"version": "2.0", "generator": "Lowpoly City Stage 5 Per-Object GLB"},
            "scene": 0,
            "scenes": [{"nodes": [0]}],
            "nodes": [
                {
                    "mesh": 0,
                    "name": lbl,
                    "extras": {
                        "object_id": int(obj_ids[k]),
                        "tier": int(obj_tiers[k]),
                        "bottom_capped": bool(obj_bottom_capped[k]),
                    },
                }
            ],
            "materials": [
                {
                    "name": "SatinPBR_4K",
                    "pbrMetallicRoughness": {
                        "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                        "baseColorTexture": {"index": 0, "texCoord": 0},
                        "metallicFactor": 0.04,
                        "roughnessFactor": 0.84,
                    },
                    "doubleSided": False,
                }
            ],
            "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}],
            "images": [{"bufferView": 4, "mimeType": "image/png", "name": f"{lbl}_tex"}],
            "textures": [{"sampler": 0, "source": 0}],
            "meshes": [
                {
                    "name": lbl,
                    "primitives": [
                        {
                            "attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2},
                            "indices": 3,
                            "material": 0,
                            "mode": 4,
                        }
                    ],
                }
            ],
            "buffers": [],
            "bufferViews": bvs,
            "accessors": [
                {
                    "bufferView": 0,
                    "componentType": 5126,
                    "count": int(len(pos_k)),
                    "type": "VEC3",
                    "min": pos_k.min(axis=0).astype(float).tolist(),
                    "max": pos_k.max(axis=0).astype(float).tolist(),
                },
                {"bufferView": 1, "componentType": 5126, "count": int(len(nrm_k)), "type": "VEC3"},
                {"bufferView": 2, "componentType": 5126, "count": int(len(uv_local)), "type": "VEC2"},
                {"bufferView": 3, "componentType": idx_ct, "count": int(len(idx_local)), "type": "SCALAR"},
            ],
        }

        raw_glb = _pack_glb_binary(gltf, bin_parts)
        glb_path.write_bytes(raw_glb)
        per_obj_info.append(
            {
                "glb_path": glb_path,
                "glb_bytes": len(raw_glb),
                "tex_wh": (int(crop.shape[1]), int(crop.shape[0])),
            }
        )

    return per_obj_info


def _read_glb_accessor(
    gltf: dict[str, Any],
    bin_chunk: bytes,
    accessor_idx: int,
    label: str,
    errors: list[str],
) -> tuple[np.ndarray | None, dict[str, Any] | None]:
    accessors = gltf.get("accessors", [])
    buffer_views = gltf.get("bufferViews", [])
    if not isinstance(accessor_idx, int) or accessor_idx < 0 or accessor_idx >= len(accessors):
        errors.append(f"{label}: invalid accessor index {accessor_idx}")
        return None, None

    acc = accessors[accessor_idx]
    bv_idx = acc.get("bufferView")
    if not isinstance(bv_idx, int) or bv_idx < 0 or bv_idx >= len(buffer_views):
        errors.append(f"{label}: accessor {accessor_idx} invalid bufferView {bv_idx}")
        return None, acc

    bv = buffer_views[bv_idx]
    if bv.get("buffer", 0) != 0:
        errors.append(f"{label}: bufferView {bv_idx} references buffer {bv.get('buffer')} != 0")
        return None, acc

    comp_type = acc.get("componentType")
    acc_type = acc.get("type")
    count = acc.get("count")
    if comp_type not in _COMPONENT_DTYPES:
        errors.append(f"{label}: unsupported componentType {comp_type}")
        return None, acc
    if acc_type not in _TYPE_COMPONENTS:
        errors.append(f"{label}: unsupported accessor type {acc_type!r}")
        return None, acc
    if not isinstance(count, int) or count <= 0:
        errors.append(f"{label}: accessor count must be > 0, got {count}")
        return None, acc

    np_dtype, comp_bytes = _COMPONENT_DTYPES[comp_type]
    num_comps = _TYPE_COMPONENTS[acc_type]
    bv_offset = int(bv.get("byteOffset", 0))
    bv_length = int(bv.get("byteLength", -1))
    acc_offset = int(acc.get("byteOffset", 0))
    total_offset = bv_offset + acc_offset

    if bv_offset < 0 or acc_offset < 0 or bv_length <= 0 or bv_offset + bv_length > len(bin_chunk):
        errors.append(f"{label}: bufferView bounds invalid")
        return None, acc
    if total_offset % comp_bytes != 0:
        errors.append(f"{label}: byteOffset {total_offset} not aligned to {comp_bytes}")
        return None, acc

    packed_stride = num_comps * comp_bytes
    byte_stride = int(bv.get("byteStride") or packed_stride)
    if byte_stride < packed_stride or byte_stride % comp_bytes != 0:
        errors.append(f"{label}: invalid byteStride {byte_stride}")
        return None, acc
    if acc_offset + (count - 1) * byte_stride + packed_stride > bv_length:
        errors.append(f"{label}: accessor exceeds bufferView length")
        return None, acc

    if byte_stride == packed_stride:
        arr = np.frombuffer(bin_chunk, dtype=np_dtype, count=count * num_comps, offset=total_offset)
        if num_comps > 1:
            arr = arr.reshape(count, num_comps)
    else:
        raw_view = np.frombuffer(
            bin_chunk, dtype=np.uint8, count=(count - 1) * byte_stride + packed_stride, offset=total_offset
        )
        strided = np.lib.stride_tricks.as_strided(
            raw_view, shape=(count, packed_stride), strides=(byte_stride, 1)
        )
        arr = np.ascontiguousarray(strided).view(np_dtype)
        arr = arr.reshape(count, num_comps) if num_comps > 1 else arr.reshape(count)

    return arr.copy(), acc


def validate_multinode_glb(
    glb_path: Path | str,
    expected_tex_size: tuple[int, int] | None = (4096, 4096),
    strict: bool = True,
) -> dict[str, Any]:
    """
    Strict Khronos glTF 2.0 `.glb` validator for multi-node and standalone GLBs:
      - Magic, version 2, exact total byteLength, 4-byte chunk & buffer padding.
      - Every node/scene/mesh/accessor finite + exact `POSITION` min/max match + unit normals + `[0, 1]` UVs.
      - Zero `COLOR_0` attributes anywhere.
      - Valid embedded PNG signature & exact WxH resolution.
      - Independent `trimesh.load(glb_path)` verification.
    """
    path = Path(glb_path)
    errors: list[str] = []
    warnings: list[str] = []

    if not path.is_file():
        msg = f"GLB file missing: {path}"
        if strict:
            raise FileNotFoundError(msg)
        return {"valid": False, "glb_path": str(path), "errors": [msg], "warnings": []}

    raw = path.read_bytes()
    file_bytes = len(raw)
    if file_bytes < 12:
        msg = f"GLB too small: {file_bytes} bytes"
        if strict:
            raise ValueError(msg)
        return {"valid": False, "glb_path": str(path), "file_bytes": file_bytes, "errors": [msg], "warnings": []}

    magic, version, total_length = struct.unpack_from("<III", raw, 0)
    if magic != GLB_MAGIC:
        errors.append(f"Invalid GLB magic 0x{magic:08X}")
    if version != GLB_VERSION:
        errors.append(f"Invalid GLB version {version}")
    if total_length != file_bytes:
        errors.append(f"GLB header byteLength {total_length} != actual {file_bytes}")

    offset = 12
    chunk_idx = 0
    json_bytes: bytes | None = None
    bin_chunk: bytes | None = None
    while offset < min(total_length, file_bytes):
        if offset + 8 > file_bytes:
            errors.append(f"Truncated chunk header at {offset}")
            break
        chunk_len, chunk_type = struct.unpack_from("<II", raw, offset)
        if chunk_len % 4 != 0:
            errors.append(f"Chunk {chunk_idx} length {chunk_len} not 4-byte aligned")
        chunk_start = offset + 8
        chunk_end = chunk_start + chunk_len
        if chunk_end > min(total_length, file_bytes):
            errors.append(f"Chunk {chunk_idx} overruns GLB bounds")
            break
        chunk_data = raw[chunk_start:chunk_end]
        if chunk_idx == 0:
            if chunk_type != CHUNK_TYPE_JSON:
                errors.append("First chunk is not JSON")
            else:
                json_bytes = chunk_data
        elif chunk_type == CHUNK_TYPE_BIN and bin_chunk is None:
            bin_chunk = chunk_data
        else:
            errors.append(f"Unexpected or duplicate chunk type 0x{chunk_type:08X}")
        offset = chunk_end
        chunk_idx += 1

    if offset != total_length and total_length == file_bytes:
        errors.append(f"Chunks ended at {offset} != {total_length}")

    gltf: dict[str, Any] = {}
    if json_bytes is None:
        errors.append("Missing JSON chunk")
    else:
        last_brace = json_bytes.rfind(b"}")
        if last_brace == -1:
            errors.append("JSON missing closing '}'")
        elif not all(b == 0x20 for b in json_bytes[last_brace + 1 :]):
            errors.append("JSON chunk padding contains non-space bytes")
        try:
            gltf = json.loads(json_bytes.decode("utf-8"))
        except Exception as exc:
            errors.append(f"JSON decode failed: {exc}")

    if str(gltf.get("asset", {}).get("version", "")) != "2.0":
        errors.append("glTF asset.version must be '2.0'")

    buffers = gltf.get("buffers", [])
    buffer_views = gltf.get("bufferViews", [])
    if not buffers or bin_chunk is None:
        errors.append("Missing buffers or BIN chunk")
    else:
        buf0_len = int(buffers[0].get("byteLength", -1))
        if len(bin_chunk) % 4 != 0 or buf0_len <= 0 or buf0_len > len(bin_chunk) or (len(bin_chunk) - buf0_len) >= 4:
            errors.append("BIN chunk / buffer byteLength alignment mismatch")
        max_bv_end = max(
            (int(bv.get("byteOffset", 0)) + int(bv.get("byteLength", 0)) for bv in buffer_views),
            default=0,
        )
        if max_bv_end > buf0_len:
            errors.append(f"bufferViews exceed buffers[0].byteLength ({max_bv_end} > {buf0_len})")

    meshes = gltf.get("meshes", [])
    nodes = gltf.get("nodes", [])
    scenes = gltf.get("scenes", [])
    materials = gltf.get("materials", [])
    textures = gltf.get("textures", [])
    images = gltf.get("images", [])

    if not meshes or not nodes or not scenes:
        errors.append("glTF missing meshes, nodes, or scenes")
    else:
        scene_nodes = scenes[0].get("nodes", [])
        if len(scene_nodes) != len(nodes):
            errors.append(f"scenes[0].nodes count {len(scene_nodes)} != nodes count {len(nodes)}")
        for ni in scene_nodes:
            if not isinstance(ni, int) or ni < 0 or ni >= len(nodes):
                errors.append(f"Invalid node index {ni} in scenes[0].nodes")
        for ni, node in enumerate(nodes):
            m_i = node.get("mesh")
            if not isinstance(m_i, int) or m_i < 0 or m_i >= len(meshes):
                errors.append(f"Node {ni} references invalid mesh {m_i}")

    total_vertices = 0
    total_triangles = 0
    max_normal_err = 0.0
    max_pos_bounds_err = 0.0
    uv_min_g = float("inf")
    uv_max_g = float("-inf")
    has_color_0 = False
    ref_images: set[int] = set()

    if bin_chunk is not None:
        for mi, mesh in enumerate(meshes):
            prims = mesh.get("primitives", [])
            if not prims:
                errors.append(f"Mesh {mi} has no primitives")
                continue
            for pi, prim in enumerate(prims):
                p_lbl = f"mesh[{mi}].prim[{pi}]"
                if prim.get("mode", 4) != 4:
                    errors.append(f"{p_lbl}: mode != 4")
                attrs = prim.get("attributes", {})
                if "COLOR_0" in attrs:
                    has_color_0 = True
                    errors.append(f"{p_lbl}: forbidden COLOR_0 attribute present")
                for req in ("POSITION", "NORMAL", "TEXCOORD_0"):
                    if req not in attrs:
                        errors.append(f"{p_lbl}: missing {req}")

                pos, pos_acc = (
                    _read_glb_accessor(gltf, bin_chunk, attrs["POSITION"], f"{p_lbl}.POSITION", errors)
                    if "POSITION" in attrs
                    else (None, None)
                )
                nrm, _ = (
                    _read_glb_accessor(gltf, bin_chunk, attrs["NORMAL"], f"{p_lbl}.NORMAL", errors)
                    if "NORMAL" in attrs
                    else (None, None)
                )
                uv, _ = (
                    _read_glb_accessor(gltf, bin_chunk, attrs["TEXCOORD_0"], f"{p_lbl}.TEXCOORD_0", errors)
                    if "TEXCOORD_0" in attrs
                    else (None, None)
                )

                v_cnt = 0
                if pos is not None and pos_acc is not None:
                    if not np.all(np.isfinite(pos)):
                        errors.append(f"{p_lbl}.POSITION non-finite")
                    else:
                        v_cnt = int(len(pos))
                        total_vertices += v_cnt
                        act_min = pos.min(axis=0).astype(np.float64)
                        act_max = pos.max(axis=0).astype(np.float64)
                        if "min" not in pos_acc or "max" not in pos_acc:
                            errors.append(f"{p_lbl}.POSITION missing min/max")
                        else:
                            j_min = np.asarray(pos_acc["min"], dtype=np.float64)
                            j_max = np.asarray(pos_acc["max"], dtype=np.float64)
                            b_err = float(max(np.max(np.abs(act_min - j_min)), np.max(np.abs(act_max - j_max))))
                            max_pos_bounds_err = max(max_pos_bounds_err, b_err)
                            if b_err >= 1e-4:
                                errors.append(f"{p_lbl}.POSITION min/max mismatch {b_err:.3e}")

                if nrm is not None:
                    if not np.all(np.isfinite(nrm)):
                        errors.append(f"{p_lbl}.NORMAL non-finite")
                    elif len(nrm) > 0:
                        n_err = float(np.max(np.abs(np.linalg.norm(nrm.astype(np.float64), axis=1) - 1.0)))
                        max_normal_err = max(max_normal_err, n_err)
                        if n_err >= 1e-3:
                            errors.append(f"{p_lbl}.NORMAL non-unit err={n_err:.3e}")

                if uv is not None:
                    if not np.all(np.isfinite(uv)):
                        errors.append(f"{p_lbl}.TEXCOORD_0 non-finite")
                    elif len(uv) > 0:
                        u0, u1 = float(uv.min()), float(uv.max())
                        uv_min_g = min(uv_min_g, u0)
                        uv_max_g = max(uv_max_g, u1)
                        if u0 < 0.0 or u1 > 1.0:
                            errors.append(f"{p_lbl}.TEXCOORD_0 out of [0,1]: [{u0:.4f}, {u1:.4f}]")

                if "indices" in prim:
                    idx_arr, idx_acc = _read_glb_accessor(
                        gltf, bin_chunk, prim["indices"], f"{p_lbl}.indices", errors
                    )
                    if idx_arr is not None and idx_acc is not None:
                        if idx_acc.get("componentType") not in (5121, 5123, 5125) or len(idx_arr) % 3 != 0:
                            errors.append(f"{p_lbl}.indices invalid")
                        else:
                            total_triangles += len(idx_arr) // 3
                            if v_cnt > 0 and (int(idx_arr.min()) < 0 or int(idx_arr.max()) >= v_cnt):
                                errors.append(f"{p_lbl}.indices out of range")

                mat_i = prim.get("material")
                if not isinstance(mat_i, int) or mat_i < 0 or mat_i >= len(materials):
                    errors.append(f"{p_lbl}: invalid material {mat_i}")
                else:
                    bct = materials[mat_i].get("pbrMetallicRoughness", {}).get("baseColorTexture", {})
                    tx_i = bct.get("index")
                    if not isinstance(tx_i, int) or tx_i < 0 or tx_i >= len(textures):
                        errors.append(f"{p_lbl}: invalid texture {tx_i}")
                    else:
                        src_i = textures[tx_i].get("source")
                        if not isinstance(src_i, int) or src_i < 0 or src_i >= len(images):
                            errors.append(f"{p_lbl}: invalid image source {src_i}")
                        else:
                            ref_images.add(src_i)

    tex_reports: list[dict[str, Any]] = []
    if bin_chunk is not None:
        if not ref_images:
            errors.append("No referenced PNG textures")
        for img_i in sorted(ref_images):
            meta = images[img_i]
            bv_i = meta.get("bufferView")
            if meta.get("mimeType") != "image/png" or not isinstance(bv_i, int) or bv_i >= len(buffer_views):
                errors.append(f"Image {img_i}: invalid mimeType or bufferView")
                continue
            bv = buffer_views[bv_i]
            png_data = bin_chunk[int(bv["byteOffset"]) : int(bv["byteOffset"]) + int(bv["byteLength"])]
            if not png_data.startswith(PNG_SIGNATURE):
                errors.append(f"Image {img_i}: invalid PNG signature")
                continue
            dec = cv2.imdecode(np.frombuffer(png_data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
            if dec is None or dec.ndim < 3:
                errors.append(f"Image {img_i}: cv2.imdecode failed")
                continue
            th, tw = int(dec.shape[0]), int(dec.shape[1])
            if expected_tex_size is not None and (tw, th) != tuple(expected_tex_size):
                errors.append(f"Image {img_i}: expected {expected_tex_size}, got {(tw, th)}")
            luma = (
                0.2126 * dec[:, :, 2].astype(np.float32)
                + 0.7152 * dec[:, :, 1].astype(np.float32)
                + 0.0722 * dec[:, :, 0].astype(np.float32)
            ) * (1.0 / 255.0)
            luma_mean = float(luma.mean())
            if luma_mean < 0.005:
                errors.append(f"Image {img_i}: completely black texture (luma_mean={luma_mean:.4f})")
            tex_reports.append(
                {
                    "image_index": img_i,
                    "width": tw,
                    "height": th,
                    "png_bytes": len(png_data),
                    "luma_mean": round(luma_mean, 4),
                }
            )

    # Independent trimesh.load verification
    tm_type = "none"
    tm_geoms = 0
    tm_tris = 0
    try:
        loaded = trimesh.load(str(path), process=False)
        if isinstance(loaded, trimesh.Scene):
            tm_type = "Scene"
            tm_geoms = len(loaded.geometry)
            tm_tris = sum(int(len(g.faces)) for g in loaded.geometry.values())
        elif isinstance(loaded, trimesh.Trimesh):
            tm_type = "Trimesh"
            tm_geoms = 1
            tm_tris = int(len(loaded.faces))
        else:
            errors.append(f"trimesh.load returned unexpected type {type(loaded).__name__}")
        if tm_tris != total_triangles:
            errors.append(f"trimesh.load triangle count {tm_tris} != GLB {total_triangles}")
    except Exception as exc:
        errors.append(f"trimesh.load failed: {exc}")

    report = {
        "valid": len(errors) == 0,
        "glb_path": str(path),
        "file_bytes": int(file_bytes),
        "node_count": int(len(nodes)),
        "mesh_count": int(len(meshes)),
        "total_vertices": int(total_vertices),
        "total_triangles": int(total_triangles),
        "has_color_0": bool(has_color_0),
        "max_normal_unit_error": round(max_normal_err, 8),
        "max_position_bounds_error": round(max_pos_bounds_err, 8),
        "uv_range": [round(uv_min_g, 6), round(uv_max_g, 6)] if np.isfinite(uv_min_g) else None,
        "textures": tex_reports,
        "trimesh_type": tm_type,
        "trimesh_geometries": int(tm_geoms),
        "trimesh_triangles": int(tm_tris),
        "warnings": warnings,
        "errors": errors,
    }
    if strict and errors:
        raise ValueError("GLB validation failed:\n  - " + "\n  - ".join(errors))
    return report


# ---------------------------------------------------------------------------
# 5. Quad Pairing (Within Same UV Chart & Same Object) + `.OBJ` / `.MTL` Export
# ---------------------------------------------------------------------------

def pair_uv_preserved_quads_and_export_obj(
    out_obj_master: Path,
    out_mtl_master: Path,
    out_obj_dir: Path,
    v_yup: np.ndarray,
    n_yup: np.ndarray,
    uvs: np.ndarray,
    faces: np.ndarray,
    face_obj_id: np.ndarray,
    face_chart_id: np.ndarray,
    face_orig_idx: np.ndarray,
    tri_quad_edge_mask: np.ndarray,
    orig_faces: np.ndarray,
    orig_tri_quad_edge_mask: np.ndarray,
    orig_face_obj_id: np.ndarray,
    obj_ids: np.ndarray,
    obj_labels: list[str],
    obj_vert_offsets: np.ndarray,
    obj_face_offsets: np.ndarray,
) -> dict[str, Any]:
    """
    Re-pair triangles into 4-vertex Quads strictly within the same UV chart and object when
    their Step-2 hidden diagonal was NOT split by crease or UV seam.
    Updates `tri_quad_edge_mask` in-place so `mask == 0` edges match `.obj` Quads 100%,
    and writes `lowpoly_city_quad.obj`, `lowpoly_city_quad.mtl`, and `objects/obj_quad/<label>.obj`.
    """
    # Map Step-2 original paired triangles via their hidden diagonal edge `(oid, min(u,v), max(u,v))`
    orig_edge_map: dict[tuple[int, int, int], list[int]] = {}
    for fi in range(len(orig_faces)):
        m_row = orig_tri_quad_edge_mask[fi]
        if int((m_row == 0).sum()) != 1:
            continue
        e_idx = int(np.flatnonzero(m_row == 0)[0])
        va = int(orig_faces[fi, e_idx])
        vb = int(orig_faces[fi, (e_idx + 1) % 3])
        key = (int(orig_face_obj_id[fi]), min(va, vb), max(va, vb))
        orig_edge_map.setdefault(key, []).append(fi)

    orig_partner: dict[int, int] = {}
    for lst in orig_edge_map.values():
        if len(lst) == 2:
            orig_partner[lst[0]] = lst[1]
            orig_partner[lst[1]] = lst[0]

    # Map original face index -> new UV-split face index
    orig_to_uv: dict[int, int] = {int(o_i): uv_i for uv_i, o_i in enumerate(face_orig_idx.tolist())}

    # Start with all edges visible (1); selectively mark 0 only for verified surviving quad pairs!
    final_mask = np.ones_like(tri_quad_edge_mask, dtype=np.uint8)
    paired_uv = np.zeros(len(faces), dtype=bool)

    obj_quads_list: list[list[tuple[int, int, int, int]]] = [[] for _ in range(len(obj_ids))]
    obj_res_tris_list: list[list[tuple[int, int, int]]] = [[] for _ in range(len(obj_ids))]

    for k in range(len(obj_ids)):
        f0, f1 = int(obj_face_offsets[k]), int(obj_face_offsets[k + 1])
        q_list = obj_quads_list[k]
        t_list = obj_res_tris_list[k]

        for f_uv in range(f0, f1):
            if paired_uv[f_uv]:
                continue
            o_f = int(face_orig_idx[f_uv])
            o_mate = orig_partner.get(o_f)
            if o_mate is not None and o_mate in orig_to_uv:
                f2_uv = orig_to_uv[o_mate]
                if (
                    f2_uv != f_uv
                    and not paired_uv[f2_uv]
                    and face_obj_id[f_uv] == face_obj_id[f2_uv]
                    and face_chart_id[f_uv] == face_chart_id[f2_uv]
                ):
                    m1 = tri_quad_edge_mask[f_uv]
                    m2 = tri_quad_edge_mask[f2_uv]
                    if int((m1 == 0).sum()) == 1 and int((m2 == 0).sum()) == 1:
                        e1 = int(np.flatnonzero(m1 == 0)[0])
                        e2 = int(np.flatnonzero(m2 == 0)[0])
                        ua, ub = int(faces[f_uv, e1]), int(faces[f_uv, (e1 + 1) % 3])
                        u_opp1 = int(faces[f_uv, (e1 + 2) % 3])
                        vc, vd = int(faces[f2_uv, e2]), int(faces[f2_uv, (e2 + 1) % 3])
                        u_opp2 = int(faces[f2_uv, (e2 + 2) % 3])

                        # Same UV-split vertices in consistent opposite winding!
                        if ua == vd and ub == vc and u_opp1 != u_opp2:
                            paired_uv[f_uv] = True
                            paired_uv[f2_uv] = True
                            final_mask[f_uv, e1] = 0
                            final_mask[f2_uv, e2] = 0
                            q_list.append((u_opp1, ua, u_opp2, ub))
                            continue

            paired_uv[f_uv] = True
            t_list.append((int(faces[f_uv, 0]), int(faces[f_uv, 1]), int(faces[f_uv, 2])))

    # Write shared MTL
    mtl_text = (
        "# Lowpoly City Stage 5 Material\n"
        "newmtl SatinPBR_4K\n"
        "Ka 0.0000 0.0000 0.0000\n"
        "Kd 1.0000 1.0000 1.0000\n"
        "Ks 0.0400 0.0400 0.0400\n"
        "Ns 32.0000\n"
        "d 1.0\n"
        "illum 2\n"
        f"map_Kd {out_mtl_master.parent.joinpath('atlas_4k_srgb.png').name}\n"
    )
    out_mtl_master.parent.mkdir(parents=True, exist_ok=True)
    out_mtl_master.write_text(mtl_text, encoding="utf-8")

    out_obj_dir.mkdir(parents=True, exist_ok=True)
    obj_files: list[str] = []

    with out_obj_master.open("w", encoding="utf-8", buffering=1 << 20) as f_master:
        f_master.write("# Lowpoly City Stage 5 Quad-Dominant Modular Mesh\n")
        f_master.write(f"mtllib {out_mtl_master.name}\n")

        for k in range(len(obj_ids)):
            lbl = obj_labels[k]
            v0, v1 = int(obj_vert_offsets[k]), int(obj_vert_offsets[k + 1])
            q_list = obj_quads_list[k]
            t_list = obj_res_tris_list[k]

            pos_k = v_yup[v0:v1]
            uv_k = uvs[v0:v1]
            nrm_k = n_yup[v0:v1]

            # Build block strings cleanly
            lines_v = [f"v {x:.6f} {y:.6f} {z:.6f}\n" for x, y, z in pos_k.tolist()]
            lines_vt = [f"vt {u:.6f} {1.0 - v:.6f}\n" for u, v in uv_k.tolist()]
            lines_vn = [f"vn {nx:.6f} {ny:.6f} {nz:.6f}\n" for nx, ny, nz in nrm_k.tolist()]

            # Master OBJ uses global 1-based vertex indices
            f_master.write(f"o {lbl}\n")
            f_master.write("usemtl SatinPBR_4K\n")
            f_master.writelines(lines_v)
            f_master.writelines(lines_vt)
            f_master.writelines(lines_vn)
            for a, b, c, d in q_list:
                i1, i2, i3, i4 = a + 1, b + 1, c + 1, d + 1
                f_master.write(f"f {i1}/{i1}/{i1} {i2}/{i2}/{i2} {i3}/{i3}/{i3} {i4}/{i4}/{i4}\n")
            for a, b, c in t_list:
                i1, i2, i3 = a + 1, b + 1, c + 1
                f_master.write(f"f {i1}/{i1}/{i1} {i2}/{i2}/{i2} {i3}/{i3}/{i3}\n")

            # Standalone per-object OBJ uses local 1-based vertex indices (idx - v0 + 1)
            sub_obj_path = out_obj_dir / f"{lbl}.obj"
            obj_files.append(str(sub_obj_path))
            shift = 1 - v0
            with sub_obj_path.open("w", encoding="utf-8", buffering=1 << 18) as f_sub:
                f_sub.write(f"# Lowpoly City Stage 5 Object {lbl}\n")
                f_sub.write(f"mtllib ../../{out_mtl_master.name}\n")
                f_sub.write(f"o {lbl}\n")
                f_sub.write("usemtl SatinPBR_4K\n")
                f_sub.writelines(lines_v)
                f_sub.writelines(lines_vt)
                f_sub.writelines(lines_vn)
                for a, b, c, d in q_list:
                    i1, i2, i3, i4 = a + shift, b + shift, c + shift, d + shift
                    f_sub.write(f"f {i1}/{i1}/{i1} {i2}/{i2}/{i2} {i3}/{i3}/{i3} {i4}/{i4}/{i4}\n")
                for a, b, c in t_list:
                    i1, i2, i3 = a + shift, b + shift, c + shift
                    f_sub.write(f"f {i1}/{i1}/{i1} {i2}/{i2}/{i2} {i3}/{i3}/{i3}\n")

    obj_quad_counts = np.asarray([len(q) for q in obj_quads_list], dtype=np.int32)
    obj_res_tri_counts = np.asarray([len(t) for t in obj_res_tris_list], dtype=np.int32)

    return {
        "tri_quad_edge_mask": final_mask,
        "obj_quad_counts": obj_quad_counts,
        "obj_res_tri_counts": obj_res_tri_counts,
        "total_obj_quads": int(obj_quad_counts.sum()),
        "total_obj_res_tris": int(obj_res_tri_counts.sum()),
        "per_object_obj_files": obj_files,
    }


# ---------------------------------------------------------------------------
# End-to-End Stage 5 Step 3 Orchestrator
# ---------------------------------------------------------------------------

def run_stage5_step3(
    step2_npz: Path,
    step2_stats_json: Path | None,
    splats_npz: Path,
    objects_manifest_json: Path | None,
    sparse_dir: Path,
    images_dir: Path,
    out_dir: Path,
    tex_size: int = 4096,
    diff_opt_steps: int = 60,
    zbuf_res: int = 1024,
    mod_s4_01_path: Path = DEFAULT_MOD_S4_01,
) -> dict[str, Any]:
    """Run full Stage 5 Module 3 pipeline and emit all GLB, OBJ, NPZ, and JSON outputs."""
    t_start = time.perf_counter()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for Stage 5 Module 3")
    device = torch.device("cuda:0")

    out_dir.mkdir(parents=True, exist_ok=True)
    inter_dir = out_dir / "intermediate"
    inter_dir.mkdir(parents=True, exist_ok=True)

    # Load Step 2 modular mesh & Stage 4 alignment metadata
    with np.load(step2_npz, allow_pickle=False) as m_npz:
        verts_world = np.asarray(m_npz["verts_world"], dtype=np.float32)
        faces = np.asarray(m_npz["faces"], dtype=np.int32)
        face_obj_id = np.asarray(m_npz["face_obj_id"], dtype=np.int32)
        tri_quad_edge_mask = np.asarray(m_npz["tri_quad_edge_mask"], dtype=np.uint8)
        obj_ids = np.asarray(m_npz["obj_ids"], dtype=np.int32)
        obj_labels_raw = m_npz["obj_labels"]
        obj_labels = [str(x) for x in obj_labels_raw.tolist()]
        obj_tiers = np.asarray(m_npz["obj_tiers"], dtype=np.int32)
        obj_face_offsets = np.asarray(m_npz["obj_face_offsets"], dtype=np.int32)
        obj_bottom_capped = np.asarray(m_npz["obj_bottom_capped"], dtype=np.uint8)

    with np.load(splats_npz, allow_pickle=False) as s4_npz:
        R_align = np.asarray(s4_npz["R_align"], dtype=np.float32).reshape(3, 3)
        scene_center_world = np.asarray(s4_npz["scene_center_world"], dtype=np.float32).reshape(3)
        norm_scale = float(s4_npz["norm_scale"])
        D_xz = float(s4_npz["D_xz"])

    # Compute proportional `min_edge_len` from the mesh itself
    tri_w = verts_world[faces]
    e0 = np.linalg.norm(tri_w[:, 1] - tri_w[:, 0], axis=1)
    e1 = np.linalg.norm(tri_w[:, 2] - tri_w[:, 1], axis=1)
    e2 = np.linalg.norm(tri_w[:, 0] - tri_w[:, 2], axis=1)
    all_e = np.concatenate([e0, e1, e2])
    pos_e = all_e[all_e > 1e-9]
    min_edge_len = float(np.percentile(pos_e, 1.0)) if len(pos_e) > 0 else 0.002 * D_xz

    # 1. Shared 4K Connected Crease-Aligned UV Atlas
    atlas = build_shared_4k_atlas(
        verts_world=verts_world,
        faces=faces,
        tri_quad_edge_mask=tri_quad_edge_mask,
        obj_ids=obj_ids,
        obj_labels=obj_labels,
        obj_tiers=obj_tiers,
        obj_face_offsets=obj_face_offsets,
        obj_bottom_capped=obj_bottom_capped,
        D_xz=D_xz,
        tex_size=tex_size,
        crease_deg=42.0,
        cone_deg=40.0,
    )

    # Load COLMAP cameras via Stage 4 helper
    mod_s4 = _load_s4_colmap_module(mod_s4_01_path)
    colmap_data = mod_s4.load_colmap_views(sparse_dir, render_res=zbuf_res)
    cams_full = (
        mod_s4.parse_cameras_bin(Path(colmap_data["sparse_dir"]) / "cameras.bin")
        if colmap_data["format"] == "bin"
        else mod_s4.parse_cameras_txt(Path(colmap_data["sparse_dir"]) / "cameras.txt")
    )
    recs_full = (
        mod_s4.parse_images_bin(Path(colmap_data["sparse_dir"]) / "images.bin")
        if colmap_data["format"] == "bin"
        else mod_s4.parse_images_txt(Path(colmap_data["sparse_dir"]) / "images.txt")
    )
    views_cam: list[dict[str, Any]] = []
    for rec in recs_full:
        c = cams_full[rec["camera_id"]]
        views_cam.append(
            {
                "name": rec["name"],
                "R": np.asarray(rec["R"], dtype=np.float32).reshape(3, 3),
                "t": np.asarray(rec["t"], dtype=np.float32).reshape(3),
                "C": np.asarray(rec["C"], dtype=np.float32).reshape(3),
                "w": float(c["width"]),
                "h": float(c["height"]),
                "fx": float(c["fx"]),
                "fy": float(c["fy"]),
                "cx": float(c["cx"]),
                "cy": float(c["cy"]),
            }
        )

    splat_medians = _compute_splat_median_colors(splats_npz, atlas["obj_ids"])

    # 2. Bake + Differentiable 4K Refinement + Object-Isolated Inpainting
    bake_res = bake_and_refine_4k_atlas(
        atlas=atlas,
        views_cam=views_cam,
        images_dir=images_dir,
        splat_medians=splat_medians,
        D_xz=D_xz,
        min_edge_len=min_edge_len,
        tex_size=tex_size,
        diff_opt_steps=diff_opt_steps,
        device=device,
        zbuf_res=zbuf_res,
    )
    tex_u8 = bake_res["tex_u8"]

    atlas_png_path = out_dir / "atlas_4k_srgb.png"
    atlas_jpg_path = inter_dir / "atlas_4k_viewer.jpg"
    bgr = cv2.cvtColor(tex_u8, cv2.COLOR_RGB2BGR)
    ok_png, png_buf = cv2.imencode(".png", bgr, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok_png:
        raise RuntimeError("Failed to encode atlas_4k_srgb.png")
    png_bytes = png_buf.tobytes()
    atlas_png_path.write_bytes(png_bytes)
    cv2.imwrite(str(atlas_jpg_path), bgr, [cv2.IMWRITE_JPEG_QUALITY, 93])

    # 3. Transform to Stage 4 Y-Up Normalized Frame & Export Master Multi-Node `.GLB`
    v_yup = ((atlas["verts_world"] - scene_center_world[None, :]) @ R_align.T) * norm_scale
    v_yup = np.ascontiguousarray(v_yup, dtype=np.float32)
    n_yup = atlas["normals_world"] @ R_align.T
    n_len = np.linalg.norm(n_yup, axis=1, keepdims=True)
    n_yup = np.where(
        n_len > 1e-8,
        n_yup / np.maximum(n_len, 1e-8),
        np.array([[0.0, 1.0, 0.0]], dtype=np.float32),
    ).astype(np.float32)

    master_glb_path = out_dir / "lowpoly_city_modular.glb"
    export_master_multinode_glb(
        out_glb=master_glb_path,
        v_yup=v_yup,
        n_yup=n_yup,
        uvs=atlas["uvs"],
        faces=atlas["faces"],
        obj_ids=atlas["obj_ids"],
        obj_labels=atlas["obj_labels"],
        obj_tiers=atlas["obj_tiers"],
        obj_bottom_capped=atlas["obj_bottom_capped"],
        obj_vert_offsets=atlas["obj_vert_offsets"],
        obj_face_offsets=atlas["obj_face_offsets"],
        png_bytes=png_bytes,
    )
    glb_validation = validate_multinode_glb(master_glb_path, expected_tex_size=(tex_size, tex_size), strict=True)

    # 4. Compact Per-Object `.GLB`
    per_obj_glb_dir = out_dir / "objects" / "glb"
    per_obj_glbs = export_per_object_glbs(
        out_dir=per_obj_glb_dir,
        v_yup=v_yup,
        n_yup=n_yup,
        uvs=atlas["uvs"],
        faces=atlas["faces"],
        obj_ids=atlas["obj_ids"],
        obj_labels=atlas["obj_labels"],
        obj_tiers=atlas["obj_tiers"],
        obj_bottom_capped=atlas["obj_bottom_capped"],
        obj_vert_offsets=atlas["obj_vert_offsets"],
        obj_face_offsets=atlas["obj_face_offsets"],
        tex_u8=tex_u8,
    )
    # Validate sample per-object GLBs (first, last, largest) + check all byte lengths
    sample_indices = sorted({0, len(per_obj_glbs) - 1, max(range(len(per_obj_glbs)), key=lambda i: per_obj_glbs[i]["glb_bytes"])})
    for si in sample_indices:
        validate_multinode_glb(per_obj_glbs[si]["glb_path"], expected_tex_size=per_obj_glbs[si]["tex_wh"], strict=True)
    for info in per_obj_glbs:
        assert info["glb_bytes"] > 12 and info["glb_path"].stat().st_size == info["glb_bytes"]

    # 5. Quad-Dominant `.OBJ` + `.MTL` + Per-Object `.OBJ`
    master_obj_path = out_dir / "lowpoly_city_quad.obj"
    master_mtl_path = out_dir / "lowpoly_city_quad.mtl"
    per_obj_obj_dir = out_dir / "objects" / "obj_quad"
    quad_res = pair_uv_preserved_quads_and_export_obj(
        out_obj_master=master_obj_path,
        out_mtl_master=master_mtl_path,
        out_obj_dir=per_obj_obj_dir,
        v_yup=v_yup,
        n_yup=n_yup,
        uvs=atlas["uvs"],
        faces=atlas["faces"],
        face_obj_id=atlas["face_obj_id"],
        face_chart_id=atlas["face_chart_id"],
        face_orig_idx=atlas["face_orig_idx"],
        tri_quad_edge_mask=atlas["tri_quad_edge_mask"],
        orig_faces=faces,
        orig_tri_quad_edge_mask=tri_quad_edge_mask,
        orig_face_obj_id=face_obj_id,
        obj_ids=atlas["obj_ids"],
        obj_labels=atlas["obj_labels"],
        obj_vert_offsets=atlas["obj_vert_offsets"],
        obj_face_offsets=atlas["obj_face_offsets"],
    )

    # 6. `viewer_mesh_pack.npz` & `stage5_mesh_manifest.json`
    k_cnt = len(atlas["obj_ids"])
    obj_centroids_yup = np.zeros((k_cnt, 3), dtype=np.float32)
    obj_tri_counts = np.zeros(k_cnt, dtype=np.int32)
    for k in range(k_cnt):
        v0, v1 = int(atlas["obj_vert_offsets"][k]), int(atlas["obj_vert_offsets"][k + 1])
        f0, f1 = int(atlas["obj_face_offsets"][k]), int(atlas["obj_face_offsets"][k + 1])
        obj_centroids_yup[k] = v_yup[v0:v1].mean(axis=0)
        obj_tri_counts[k] = f1 - f0

    viewer_pack_path = inter_dir / "viewer_mesh_pack.npz"
    np.savez_compressed(
        viewer_pack_path,
        verts_yup=v_yup,
        normals_yup=n_yup,
        uvs=atlas["uvs"],
        faces=atlas["faces"],
        face_obj_id=atlas["face_obj_id"],
        tri_quad_edge_mask=quad_res["tri_quad_edge_mask"],
        obj_ids=atlas["obj_ids"],
        obj_centroids_yup=obj_centroids_yup,
        obj_tiers=atlas["obj_tiers"],
        obj_tri_counts=obj_tri_counts,
        obj_quad_counts=quad_res["obj_quad_counts"],
        obj_res_tri_counts=quad_res["obj_res_tri_counts"],
        obj_bottom_capped=atlas["obj_bottom_capped"],
        obj_labels=np.asarray(atlas["obj_labels"], dtype="<U64"),
    )

    total_tris = int(len(atlas["faces"]))
    total_q = int(quad_res["total_obj_quads"])
    total_rt = int(quad_res["total_obj_res_tris"])
    total_obj_faces = total_q + total_rt

    objects_list = []
    for k in range(k_cnt):
        v0, v1 = int(atlas["obj_vert_offsets"][k]), int(atlas["obj_vert_offsets"][k + 1])
        objects_list.append(
            {
                "object_id": int(atlas["obj_ids"][k]),
                "label": atlas["obj_labels"][k],
                "tier": int(atlas["obj_tiers"][k]),
                "uv_verts": int(v1 - v0),
                "triangles": int(obj_tri_counts[k]),
                "obj_quads": int(quad_res["obj_quad_counts"][k]),
                "obj_res_tris": int(quad_res["obj_res_tri_counts"][k]),
                "bottom_capped": int(atlas["obj_bottom_capped"][k]),
                "centroid_yup": [round(float(x), 6) for x in obj_centroids_yup[k].tolist()],
                "glb_file": str(per_obj_glbs[k]["glb_path"]),
                "glb_kb": round(per_obj_glbs[k]["glb_bytes"] / 1024.0, 2),
                "obj_file": quad_res["per_object_obj_files"][k],
            }
        )

    per_obj_total_mb = sum(info["glb_bytes"] for info in per_obj_glbs) / (1024.0 * 1024.0)
    manifest = {
        "master_glb": str(master_glb_path),
        "master_glb_mb": round(master_glb_path.stat().st_size / (1024.0 * 1024.0), 3),
        "master_obj": str(master_obj_path),
        "master_obj_mb": round(master_obj_path.stat().st_size / (1024.0 * 1024.0), 3),
        "atlas_png": str(atlas_png_path),
        "atlas_size": [int(tex_size), int(tex_size)],
        "px_per_unit": round(float(atlas["px_per_unit"]), 2),
        "uv_charts": int(atlas["uv_charts"]),
        "uv_coverage_pct": bake_res["uv_coverage_pct"],
        "unseen_before_inpaint_pct": bake_res["unseen_before_inpaint_pct"],
        "diff_opt_steps": bake_res["diff_opt_steps"],
        "diff_loss_init": bake_res["diff_loss_init"],
        "diff_loss_final": bake_res["diff_loss_final"],
        "diff_loss_drop_pct": bake_res["diff_loss_drop_pct"],
        "total_uv_vertices": int(len(v_yup)),
        "total_triangles": total_tris,
        "total_obj_quads": total_q,
        "total_obj_res_tris": total_rt,
        "obj_quad_face_pct": round(100.0 * total_q / max(total_obj_faces, 1), 2),
        "glb_validation": glb_validation,
        "per_object_glb_dir": str(per_obj_glb_dir),
        "per_object_obj_dir": str(per_obj_obj_dir),
        "per_object_glb_total_mb": round(per_obj_total_mb, 3),
        "objects": objects_list,
        "peak_vram_mb": bake_res["peak_vram_mb"],
        "elapsed_s": round(time.perf_counter() - t_start, 2),
    }

    manifest_path = out_dir / "stage5_mesh_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


# ---------------------------------------------------------------------------
# 7. Mandatory `--self-test` (Synthetic 2-Object End-to-End Verification)
# ---------------------------------------------------------------------------

def _make_box_quads_and_tris(
    bmin: tuple[float, float, float],
    bmax: tuple[float, float, float],
    v_offset: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Create a watertight CCW 8-vertex, 6-quad, 12-triangle box with diagonal edge masks."""
    x0, y0, z0 = bmin
    x1, y1, z1 = bmax
    verts = np.array(
        [
            [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
            [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
        ],
        dtype=np.float32,
    )
    quads = np.array(
        [
            [3, 2, 1, 0],  # -Z
            [4, 5, 6, 7],  # +Z
            [0, 1, 5, 4],  # -Y
            [2, 3, 7, 6],  # +Y
            [0, 4, 7, 3],  # -X
            [1, 2, 6, 5],  # +X
        ],
        dtype=np.int32,
    ) + v_offset
    tris = []
    masks = []
    for a, b, c, d in quads:
        tris.append([a, b, c])
        masks.append([1, 1, 0])  # diagonal (c, a)
        tris.append([a, c, d])
        masks.append([0, 1, 1])  # diagonal (a, c)
    return verts, quads, np.asarray(tris, dtype=np.int32), np.asarray(masks, dtype=np.uint8)


def _render_synthetic_rgba_view(
    verts_w: np.ndarray,
    faces: np.ndarray,
    face_rgb_u8: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    W: int,
    H: int,
) -> np.ndarray:
    """Simple CPU Z-buffered triangle renderer for synthetic RGBA test views."""
    p_cam = verts_w @ R.T + t[None, :]
    z = p_cam[:, 2]
    px = fx * (p_cam[:, 0] / z) + cx
    py = fy * (p_cam[:, 1] / z) + cy

    rgba = np.zeros((H, W, 4), dtype=np.uint8)
    zbuf = np.full((H, W), 1e9, dtype=np.float32)

    tri_v = verts_w[faces]
    fn = np.cross(tri_v[:, 1] - tri_v[:, 0], tri_v[:, 2] - tri_v[:, 0])
    C = -(R.T @ t)

    for fi, f in enumerate(faces):
        fc = tri_v[fi].mean(axis=0)
        if float(np.dot(fn[fi], C - fc)) <= 0.0:
            continue
        ax, ay, za = px[f[0]], py[f[0]], z[f[0]]
        bx, by, zb = px[f[1]], py[f[1]], z[f[1]]
        cx_t, cy_t, zc = px[f[2]], py[f[2]], z[f[2]]
        if min(za, zb, zc) <= 0.05:
            continue

        x0 = max(0, int(math.floor(min(ax, bx, cx_t))))
        x1 = min(W - 1, int(math.ceil(max(ax, bx, cx_t))))
        y0 = max(0, int(math.floor(min(ay, by, cy_t))))
        y1 = min(H - 1, int(math.ceil(max(ay, by, cy_t))))
        if x1 < x0 or y1 < y0:
            continue

        gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        den = (bx - ax) * (cy_t - ay) - (cx_t - ax) * (by - ay)
        if abs(den) < 1e-8:
            continue
        inv_d = 1.0 / den
        w1 = ((gx - ax) * (cy_t - ay) - (cx_t - ax) * (gy - ay)) * inv_d
        w2 = ((bx - ax) * (gy - ay) - (gx - ax) * (by - ay)) * inv_d
        w0 = 1.0 - w1 - w2
        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not np.any(inside):
            continue
        zp = 1.0 / (w0 / za + w1 / zb + w2 / zc)
        sub_z = zbuf[y0 : y1 + 1, x0 : x1 + 1]
        hit = inside & (zp < sub_z)
        if np.any(hit):
            sub_z[hit] = zp[hit]
            rgba[y0 : y1 + 1, x0 : x1 + 1][hit, :3] = face_rgb_u8[fi]
            rgba[y0 : y1 + 1, x0 : x1 + 1][hit, 3] = 255
    return rgba


def run_self_test() -> None:
    """Synthetic 2-object self-test exercising atlas, GPU bake, diff-opt, GLBs, OBJs, and validation."""
    print("[self-test] Starting synthetic 2-object Stage 5 Module 3 verification...")
    with tempfile.TemporaryDirectory(prefix="s5_m3_selftest_") as tmp:
        root = Path(tmp)
        inter_dir = root / "intermediate"
        inter_dir.mkdir(parents=True, exist_ok=True)
        sparse_dir = root / "sparse"
        sparse_dir.mkdir(parents=True, exist_ok=True)
        images_dir = root / "images"
        images_dir.mkdir(parents=True, exist_ok=True)
        out_dir = root / "out"

        # Object 0: flat base quad grid (2x2 coplanar quads -> 4 quads) + 1 folded quad (65 deg crease -> 2 res tris)
        v0_base = np.array(
            [
                [-0.30, -0.30, 0.0], [0.00, -0.30, 0.0], [0.30, -0.30, 0.0],
                [-0.30,  0.00, 0.0], [0.00,  0.00, 0.0], [0.30,  0.00, 0.0],
                [-0.30,  0.30, 0.0], [0.00,  0.30, 0.0], [0.30,  0.30, 0.0],
                # Folded quad (vertices 9,10,11,12) bent 65 deg across diagonal (10,11)
                [0.20, -0.25, 0.02], [0.28, -0.25, 0.02], [0.20, -0.15, 0.08], [0.28, -0.15, 0.18],
            ],
            dtype=np.float32,
        )
        q0_list = [[0, 1, 4, 3], [1, 2, 5, 4], [3, 4, 7, 6], [4, 5, 8, 7], [9, 10, 12, 11]]
        f0_tris, f0_masks = [], []
        for a, b, c, d in q0_list:
            f0_tris.append([a, b, c])
            f0_masks.append([1, 1, 0])
            f0_tris.append([a, c, d])
            f0_masks.append([0, 1, 1])
        q0_arr = np.asarray(q0_list, dtype=np.int32)
        f0_arr = np.asarray(f0_tris, dtype=np.int32)
        m0_arr = np.asarray(f0_masks, dtype=np.uint8)

        # Object 1: closed box (6 quads -> 12 tris, all 6 quads preserved after 42 deg crease split!)
        v1_box, q1_arr, f1_arr, m1_arr = _make_box_quads_and_tris((-0.12, -0.12, 0.0), (0.12, 0.12, 0.24), len(v0_base))

        verts_world = np.vstack([v0_base, v1_box]).astype(np.float32)
        faces = np.vstack([f0_arr, f1_arr]).astype(np.int32)
        tri_quad_edge_mask = np.vstack([m0_arr, m1_arr]).astype(np.uint8)
        face_obj_id = np.concatenate(
            [np.zeros(len(f0_arr), dtype=np.int32), np.ones(len(f1_arr), dtype=np.int32)]
        )
        quad_indices = np.vstack([q0_arr, q1_arr]).astype(np.int32)
        quad_obj_id = np.concatenate(
            [np.zeros(len(q0_arr), dtype=np.int32), np.ones(len(q1_arr), dtype=np.int32)]
        )

        step2_npz = inter_dir / "modular_objects_mesh.npz"
        np.savez(
            step2_npz,
            verts_world=verts_world,
            faces=faces,
            face_obj_id=face_obj_id,
            tri_quad_edge_mask=tri_quad_edge_mask,
            quad_indices=quad_indices,
            quad_obj_id=quad_obj_id,
            res_tri_indices=np.empty((0, 3), dtype=np.int32),
            res_tri_obj_id=np.empty((0,), dtype=np.int32),
            obj_ids=np.array([0, 1], dtype=np.int32),
            obj_labels=np.array(["obj_000_base_support", "obj_001"], dtype="<U32"),
            obj_tiers=np.array([0, 1], dtype=np.int32),
            obj_vert_offsets=np.array([0, len(v0_base), len(verts_world)], dtype=np.int32),
            obj_face_offsets=np.array([0, len(f0_arr), len(faces)], dtype=np.int32),
            obj_bottom_capped=np.array([0, 1], dtype=np.uint8),
            obj_used_fallback=np.array([0, 0], dtype=np.uint8),
        )

        # Synthetic Stage 4 splats (Z-up -> Y-up transform)
        R_align = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], dtype=np.float32)
        splat_xyz = np.vstack([v0_base, v1_box]).astype(np.float32)
        splat_oid = np.concatenate([np.zeros(len(v0_base), dtype=np.int32), np.ones(len(v1_box), dtype=np.int32)])
        f_dc = np.zeros((len(splat_xyz), 3), dtype=np.float32)
        # Greenish base, terracotta/blue box
        f_dc[splat_oid == 0] = (np.array([0.30, 0.65, 0.28], dtype=np.float32) - 0.5) / SH_C0
        f_dc[splat_oid == 1] = (np.array([0.82, 0.42, 0.25], dtype=np.float32) - 0.5) / SH_C0
        splats_npz = root / "city_segmented_splats.npz"
        np.savez(
            splats_npz,
            xyz=splat_xyz,
            f_dc=f_dc,
            opacity_logit=np.full(len(splat_xyz), 4.0, dtype=np.float32),
            object_ids=splat_oid,
            R_align=R_align,
            scene_center_world=np.array([0.0, 0.0, 0.0], dtype=np.float32),
            norm_scale=np.array(1.5, dtype=np.float32),
            D_xz=np.array(0.60, dtype=np.float32),
        )

        # Build 8 synthetic COLMAP PINHOLE views around the 2-object scene
        W_im, H_im = 256, 256
        fx = fy = 300.0
        cx = cy = 128.0
        (sparse_dir / "cameras.txt").write_text(f"1 PINHOLE {W_im} {H_im} {fx} {fy} {cx} {cy}\n", encoding="utf-8")

        face_rgb_u8 = np.zeros((len(faces), 3), dtype=np.uint8)
        face_rgb_u8[face_obj_id == 0] = np.array([76, 175, 80], dtype=np.uint8)
        face_rgb_u8[face_obj_id == 1] = np.array([220, 110, 65], dtype=np.uint8)

        img_lines: list[str] = []
        target_pt = np.array([0.0, 0.0, 0.08], dtype=np.float64)
        world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        for vi in range(8):
            az = 2.0 * math.pi * float(vi) / 8.0
            el = math.radians(32.0)
            dist = 1.05
            cam_pos = target_pt + np.array(
                [dist * math.cos(el) * math.cos(az), dist * math.cos(el) * math.sin(az), dist * math.sin(el)],
                dtype=np.float64,
            )
            z_cam = (target_pt - cam_pos)
            z_cam /= np.linalg.norm(z_cam)
            x_cam = np.cross(z_cam, world_up)
            x_cam /= np.linalg.norm(x_cam)
            y_cam = np.cross(z_cam, x_cam)
            R_mat = np.vstack([x_cam, y_cam, z_cam])
            t_vec = -(R_mat @ cam_pos)

            # Convert R_mat to quaternion (qw, qx, qy, qz) using trimesh/scipy-free exact formula
            tr = float(np.trace(R_mat))
            if tr > 0.0:
                s = 2.0 * math.sqrt(tr + 1.0)
                qw = 0.25 * s
                qx = (R_mat[2, 1] - R_mat[1, 2]) / s
                qy = (R_mat[0, 2] - R_mat[2, 0]) / s
                qz = (R_mat[1, 0] - R_mat[0, 1]) / s
            elif R_mat[0, 0] > R_mat[1, 1] and R_mat[0, 0] > R_mat[2, 2]:
                s = 2.0 * math.sqrt(1.0 + R_mat[0, 0] - R_mat[1, 1] - R_mat[2, 2])
                qw = (R_mat[2, 1] - R_mat[1, 2]) / s
                qx = 0.25 * s
                qy = (R_mat[0, 1] + R_mat[1, 0]) / s
                qz = (R_mat[0, 2] + R_mat[2, 0]) / s
            elif R_mat[1, 1] > R_mat[2, 2]:
                s = 2.0 * math.sqrt(1.0 + R_mat[1, 1] - R_mat[0, 0] - R_mat[2, 2])
                qw = (R_mat[0, 2] - R_mat[2, 0]) / s
                qx = (R_mat[0, 1] + R_mat[1, 0]) / s
                qy = 0.25 * s
                qz = (R_mat[1, 2] + R_mat[2, 1]) / s
            else:
                s = 2.0 * math.sqrt(1.0 + R_mat[2, 2] - R_mat[0, 0] - R_mat[1, 1])
                qw = (R_mat[1, 0] - R_mat[0, 1]) / s
                qx = (R_mat[0, 2] + R_mat[2, 0]) / s
                qy = (R_mat[1, 2] + R_mat[2, 1]) / s
                qz = 0.25 * s

            vname = f"view_{vi:03d}.png"
            rgba = _render_synthetic_rgba_view(
                verts_world, faces, face_rgb_u8, R_mat.astype(np.float32), t_vec.astype(np.float32),
                fx, fy, cx, cy, W_im, H_im
            )
            cv2.imwrite(str(images_dir / vname), cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
            img_lines.append(
                f"{vi + 1} {qw:.10f} {qx:.10f} {qy:.10f} {qz:.10f} {t_vec[0]:.10f} {t_vec[1]:.10f} {t_vec[2]:.10f} 1 {vname}\n\n"
            )
        (sparse_dir / "images.txt").write_text("".join(img_lines), encoding="utf-8")

        manifest = run_stage5_step3(
            step2_npz=step2_npz,
            step2_stats_json=None,
            splats_npz=splats_npz,
            objects_manifest_json=None,
            sparse_dir=sparse_dir,
            images_dir=images_dir,
            out_dir=out_dir,
            tex_size=512,
            diff_opt_steps=20,
            zbuf_res=256,
        )

        # Strict assertions on all deliverables
        assert manifest["glb_validation"]["valid"] is True
        assert manifest["glb_validation"]["node_count"] == 2
        assert manifest["glb_validation"]["trimesh_type"] == "Scene"
        assert manifest["glb_validation"]["trimesh_geometries"] == 2
        assert manifest["total_obj_quads"] == 10, f"Expected 10 preserved quads (4 base + 6 box), got {manifest['total_obj_quads']}"
        assert manifest["total_obj_res_tris"] == 2, f"Expected 2 residual tris (folded quad), got {manifest['total_obj_res_tris']}"
        assert manifest["peak_vram_mb"] < 2048.0, f"Peak VRAM {manifest['peak_vram_mb']} MB >= 2048 MB"

        # Verify OBJ quad lines, MTL link, and 1.0 - v UV convention
        obj_txt = Path(manifest["master_obj"]).read_text(encoding="utf-8")
        assert "mtllib lowpoly_city_quad.mtl" in obj_txt
        assert "usemtl SatinPBR_4K" in obj_txt
        f_lines = [ln for ln in obj_txt.splitlines() if ln.startswith("f ")]
        vt_lines = [ln for ln in obj_txt.splitlines() if ln.startswith("vt ")]
        n_quad_lines = sum(1 for ln in f_lines if len(ln.split()) == 5)
        n_tri_lines = sum(1 for ln in f_lines if len(ln.split()) == 4)
        assert n_quad_lines == 10 and n_tri_lines == 2

        with np.load(out_dir / "intermediate" / "viewer_mesh_pack.npz", allow_pickle=False) as vp:
            req_keys = {
                "verts_yup", "normals_yup", "uvs", "faces", "face_obj_id", "tri_quad_edge_mask",
                "obj_ids", "obj_centroids_yup", "obj_tiers", "obj_tri_counts", "obj_quad_counts",
                "obj_res_tri_counts", "obj_bottom_capped", "obj_labels",
            }
            assert req_keys.issubset(set(vp.files)), f"Missing keys in viewer_mesh_pack.npz: {req_keys - set(vp.files)}"
            assert int((vp["tri_quad_edge_mask"] == 0).sum()) == 2 * int(vp["obj_quad_counts"].sum())
            assert np.array_equal(2 * vp["obj_quad_counts"] + vp["obj_res_tri_counts"], vp["obj_tri_counts"])

            # Check 1.0 - v UV convention against viewer_mesh_pack.npz
            vt_v_vals = np.array([float(ln.split()[2]) for ln in vt_lines], dtype=np.float32)
            expected_vt_v = 1.0 - vp["uvs"][:, 1]
            max_vt_err = float(np.max(np.abs(vt_v_vals - expected_vt_v)))
            assert max_vt_err < 2e-6, f"OBJ 1.0 - v mismatch: {max_vt_err}"

        # Check per-object GLB & OBJ files
        for obj_m in manifest["objects"]:
            assert Path(obj_m["glb_file"]).is_file()
            assert Path(obj_m["obj_file"]).is_file()
            validate_multinode_glb(obj_m["glb_file"], expected_tex_size=None, strict=True)

        print(
            f"[self-test] PASS! nodes=2, quads={n_quad_lines}, res_tris={n_tri_lines}, "
            f"vt_1_minus_v_err={max_vt_err:.2e}, diff_loss={manifest['diff_loss_init']:.4f}->{manifest['diff_loss_final']:.4f}, "
            f"peak_vram={manifest['peak_vram_mb']:.1f} MB, elapsed={manifest['elapsed_s']:.2f}s"
        )


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Stage 5 Module 3: 4K Atlas, Bake, Diff-Tex, Multi-Node GLB & Quad OBJ")
    ap.add_argument("--step2-npz", type=Path, default=DEFAULT_STEP2_NPZ)
    ap.add_argument("--step2-stats", type=Path, default=DEFAULT_STEP2_STATS)
    ap.add_argument("--splats-npz", type=Path, default=DEFAULT_SPLATS_NPZ)
    ap.add_argument("--objects-manifest", type=Path, default=DEFAULT_OBJECTS_MANIFEST)
    ap.add_argument("--sparse-dir", type=Path, default=DEFAULT_SPARSE_DIR)
    ap.add_argument("--images-dir", type=Path, default=DEFAULT_IMAGES_DIR)
    ap.add_argument("--out-dir", type=Path, default=STAGE5_DIR)
    ap.add_argument("--tex-size", type=int, default=4096)
    ap.add_argument("--diff-opt-steps", type=int, default=60)
    ap.add_argument("--zbuf-res", type=int, default=1024)
    ap.add_argument("--self-test", action="store_true", help="Run synthetic 2-object self-test in temp dir")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.self_test:
        run_self_test()
        return
    manifest = run_stage5_step3(
        step2_npz=args.step2_npz,
        step2_stats_json=args.step2_stats,
        splats_npz=args.splats_npz,
        objects_manifest_json=args.objects_manifest,
        sparse_dir=args.sparse_dir,
        images_dir=args.images_dir,
        out_dir=args.out_dir,
        tex_size=args.tex_size,
        diff_opt_steps=args.diff_opt_steps,
        zbuf_res=args.zbuf_res,
    )
    print(
        json.dumps(
            {
                "master_glb": manifest["master_glb"],
                "master_glb_mb": manifest["master_glb_mb"],
                "master_obj": manifest["master_obj"],
                "master_obj_mb": manifest["master_obj_mb"],
                "total_obj_quads": manifest["total_obj_quads"],
                "total_obj_res_tris": manifest["total_obj_res_tris"],
                "obj_quad_face_pct": manifest["obj_quad_face_pct"],
                "glb_valid": manifest["glb_validation"]["valid"],
                "peak_vram_mb": manifest["peak_vram_mb"],
                "elapsed_s": manifest["elapsed_s"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
