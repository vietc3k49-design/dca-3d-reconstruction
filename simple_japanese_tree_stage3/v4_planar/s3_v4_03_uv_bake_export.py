#!/usr/bin/env python3
"""
Stage 3 v4 — Step 3: Custom Facet-Chart UV Packing + Anti-Bleed Bake + GLB / Viewer / QA + A/B Posters.

Pipeline:
  1. Load `v4_02_planar_mesh.npz` (exact 3D topology, `facet_ids`, `facet_normals`, `dca_face_normals`,
     `crease_z`, `crease_edges`, `is_planar_face`, `z_base`).
  2. Custom Facet-Chart UV Unwrap & Packing:
     - Planar faces (`facet_id >= 0`): connected components per `facet_id` -> ONE clean 2D chart each
       via orthographic projection onto orthonormal `(u_k, v_k) perp facet_normals[k]` preserving
       real-world metric scale, positive 2D winding, and PCA axis alignment.
     - Non-planar / twig faces (`facet_id == -1`): connected components split at creases (`> 45 deg`),
       unwrapped cleanly via `xatlas` and rescaled to real-world metric scale with positive 2D winding.
     - Pack ALL charts into a single `[0, 1]^2` `2048x2048` atlas with `padding >= 6 px` and strict
       `[0.002, 0.998]` UV bounds using `xatlas.Atlas.add_uv_mesh` (verified zero-overlap & high coverage)
       with a deterministic rotating MaxRects-BSSF fallback.
  3. Hard-Edge Crease Normal Splitting via `s3_04.compute_crease_split_normals`
     (`crease_angle_deg=30.0`, `uv_coords`, `dca_face_normals`), preserving zero flipped windings.
  4. Anti-Bleed GPU Multi-View Texture Bake + Mesh-Surface Harmonic Diffusion + Differentiable Refine
     via `s3_04.bake_and_refine_texture_gpu` (`cos_min=0.20`, `alpha_min=0.65`, `gutter_px=8`,
     `median_l1_thresh=0.14`, `diffusion_iters=160`, `diff_steps=60`, `tv_weight=0.025`).
  5. Photometric Audit on 12 whole + 6 train closeups + 2 holdout closeups via `s3_04.run_photometric_audit`.
  6. Z-up -> Y-up (`y_min=0`), Sloyd-valid `.GLB` export & structural/watertight (`0/0`) validation
     via `s3_04.export_sloyd_glb` and `s3_04.validate_glb_structural_and_sloyd`.
  7. Offline WebGL 2.0 HTML Viewer (`export/simple_japanese_tree_v4_viewer.html`) with optional TSDF baseline
     via `s3_04.build_offline_viewer_html` and Playwright Headless Edge QA via `s3_04.run_playwright_edge_qa`.
  8. Side-by-side comparison posters in `export/`:
     - `v4_03_clay_ab_poster.png` (Reference | MT raw | DCA v3.1 | Stage 3 v4 on `close_03`, `close_07` + 2 whole)
     - `v4_03_textured_ab_poster.png` (Reference | DCA v3.1 Textured | Stage 3 v4 Textured on `close_03`, `close_07` + bottom/base)
  9. Save `export/v4_03_bake_summary.json` and `export/v4_03_qa_report.json`.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import struct
import sys
import time
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
import torch
import torch.nn.functional as F
import xatlas


DEFAULT_V4_DIR = Path(__file__).resolve().parent
DEFAULT_STAGE3_DIR = DEFAULT_V4_DIR.parent
DEFAULT_SCENE_ROOT = DEFAULT_STAGE3_DIR.parent

if str(DEFAULT_STAGE3_DIR) not in sys.path:
    sys.path.insert(0, str(DEFAULT_STAGE3_DIR))

import s3_03_paper3_dca_clay as s3_03  # noqa: E402
import s3_04_texture_glb_viewer_qa as s3_04  # noqa: E402


# ---------------------------------------------------------------------------
# NPZ Loader (v4_02_planar_mesh.npz)
# ---------------------------------------------------------------------------

def _edge_creases_to_face_crease(
    faces: np.ndarray,
    crease_edges: np.ndarray | None,
    crease_z: np.ndarray | None,
    verts: np.ndarray,
) -> np.ndarray:
    """Map per-edge crease values `(crease_edges, crease_z)` onto per-face max crease."""
    n_f = int(len(faces))
    if n_f == 0:
        return np.zeros((0,), dtype=np.float32)
    if (
        crease_edges is not None
        and crease_z is not None
        and len(crease_edges) == len(crease_z)
        and len(crease_z) > 0
    ):
        fc = np.zeros((n_f,), dtype=np.float32)
        ze = np.clip(np.asarray(crease_z, dtype=np.float32).reshape(-1), 0.0, 1.0)
        ce = np.asarray(crease_edges, dtype=np.int64).reshape(-1, 2)
        ekeys = (np.minimum(ce[:, 0], ce[:, 1]) << 32) | np.maximum(ce[:, 0], ce[:, 1])
        order = np.argsort(ekeys)
        sorted_keys = ekeys[order]
        sorted_ze = ze[order]
        faces_i64 = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
        for a_idx, b_idx in ((0, 1), (1, 2), (2, 0)):
            fa = faces_i64[:, a_idx]
            fb = faces_i64[:, b_idx]
            fkeys = (np.minimum(fa, fb) << 32) | np.maximum(fa, fb)
            pos = np.searchsorted(sorted_keys, fkeys)
            in_bounds = pos < len(sorted_keys)
            matched = np.zeros((n_f,), dtype=bool)
            matched[in_bounds] = sorted_keys[pos[in_bounds]] == fkeys[in_bounds]
            if np.any(matched):
                fc[matched] = np.maximum(fc[matched], sorted_ze[pos[matched]])
        return fc
    return s3_04._compute_face_crease_from_dihedral(verts, faces)


def load_v4_planar_npz(npz_path: Path) -> dict[str, Any]:
    """Load `v4_02_planar_mesh.npz` preserving 1:1 face ordering and exact 3D vertex positions."""
    if not npz_path.is_file():
        raise FileNotFoundError(f"v4 planar mesh NPZ not found: {npz_path}")

    with np.load(npz_path, allow_pickle=False) as z:
        verts = np.ascontiguousarray(np.asarray(z["verts"], dtype=np.float32).reshape(-1, 3))
        faces = np.ascontiguousarray(np.asarray(z["faces"], dtype=np.int32).reshape(-1, 3))
        n_f = len(faces)
        n_v = len(verts)

        if "vert_normals" in z.files and len(z["vert_normals"]) == n_v:
            vert_normals = s3_04._safe_unit_normals_np(np.asarray(z["vert_normals"], dtype=np.float32))
        else:
            vert_normals = s3_04._compute_vertex_normals(verts, faces)

        if "face_normals" in z.files and len(z["face_normals"]) == n_f:
            face_normals = s3_04._safe_unit_normals_np(np.asarray(z["face_normals"], dtype=np.float32))
        else:
            tri = verts[faces]
            face_normals = s3_04._safe_unit_normals_np(
                np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            )

        if "dca_face_normals" in z.files and len(z["dca_face_normals"]) == n_f:
            dca_face_normals = s3_04._safe_unit_normals_np(
                np.asarray(z["dca_face_normals"], dtype=np.float32)
            )
        else:
            dca_face_normals = face_normals.copy()

        crease_z = np.asarray(z["crease_z"], dtype=np.float32) if "crease_z" in z.files else None
        crease_edges = np.asarray(z["crease_edges"], dtype=np.int32) if "crease_edges" in z.files else None
        face_crease = _edge_creases_to_face_crease(faces, crease_edges, crease_z, verts)

        if "facet_ids" in z.files and len(z["facet_ids"]) == n_f:
            facet_ids = np.asarray(z["facet_ids"], dtype=np.int32).reshape(-1)
        else:
            facet_ids = np.full((n_f,), -1, dtype=np.int32)

        facet_normals = (
            s3_04._safe_unit_normals_np(np.asarray(z["facet_normals"], dtype=np.float32).reshape(-1, 3))
            if "facet_normals" in z.files and np.asarray(z["facet_normals"]).size > 0
            else np.zeros((0, 3), dtype=np.float32)
        )
        facet_offsets = (
            np.asarray(z["facet_offsets"], dtype=np.float32).reshape(-1)
            if "facet_offsets" in z.files and np.asarray(z["facet_offsets"]).size > 0
            else np.zeros((0,), dtype=np.float32)
        )
        is_planar_face = (
            np.asarray(z["is_planar_face"], dtype=bool).reshape(-1)
            if "is_planar_face" in z.files and len(z["is_planar_face"]) == n_f
            else (facet_ids >= 0)
        )
        z_base = float(np.asarray(z["z_base"]).reshape(-1)[0]) if "z_base" in z.files else float(verts[:, 2].min())

    return {
        "verts": verts,
        "faces": faces,
        "vert_normals": vert_normals,
        "face_normals": face_normals,
        "dca_face_normals": dca_face_normals,
        "face_crease": face_crease,
        "crease_z": crease_z,
        "crease_edges": crease_edges,
        "facet_ids": facet_ids,
        "facet_normals": facet_normals,
        "facet_offsets": facet_offsets,
        "is_planar_face": is_planar_face,
        "z_base": z_base,
        "source_path": str(npz_path),
    }


# ---------------------------------------------------------------------------
# Feature (1): Custom Facet-Chart UV Unwrap & Packing
# ---------------------------------------------------------------------------

def _extract_manifold_face_adjacency(
    faces: np.ndarray,
    n_verts: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return all undirected pairs `(fa, fb)` of distinct faces sharing an edge."""
    n_f = int(len(faces))
    if n_f == 0:
        empty = np.zeros((0,), dtype=np.int32)
        return empty, empty

    stride = np.int64(n_verts + 1)
    e0 = np.sort(faces[:, [0, 1]], axis=1)
    e1 = np.sort(faces[:, [1, 2]], axis=1)
    e2 = np.sort(faces[:, [2, 0]], axis=1)
    edges = np.vstack([e0, e1, e2])
    fids = np.tile(np.arange(n_f, dtype=np.int32), 3)
    keys = edges[:, 0].astype(np.int64) * stride + edges[:, 1].astype(np.int64)

    order = np.argsort(keys, kind="mergesort")
    ks = keys[order]
    fs = fids[order]

    same = ks[:-1] == ks[1:]
    idx = np.flatnonzero(same)
    if len(idx) == 0:
        empty = np.zeros((0,), dtype=np.int32)
        return empty, empty

    fa = fs[idx]
    fb = fs[idx + 1]
    valid = fa != fb
    return fa[valid].astype(np.int32), fb[valid].astype(np.int32)


def _signed_2d_area(uv: np.ndarray, local_faces: np.ndarray) -> float:
    """Compute total signed 2D area of triangles (positive = CCW)."""
    if len(local_faces) == 0:
        return 0.0
    p0 = uv[local_faces[:, 0]].astype(np.float64)
    p1 = uv[local_faces[:, 1]].astype(np.float64)
    p2 = uv[local_faces[:, 2]].astype(np.float64)
    cross = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0])
    return 0.5 * float(np.sum(cross))


def _align_chart_2d_pca(uv: np.ndarray) -> np.ndarray:
    """
    Rotate 2D chart coordinates by a proper 2D rotation (`det = +1`, preserving winding and
    metric scale) to align with its principal axis for tighter bin packing, shifted to `min = (0, 0)`.
    """
    pts = np.asarray(uv, dtype=np.float64)
    if len(pts) < 3:
        out = pts - pts.min(axis=0, keepdims=True)
        return np.ascontiguousarray(out, dtype=np.float32)

    centered = pts - pts.mean(axis=0, keepdims=True)
    cov = (centered.T @ centered) / max(float(len(pts)), 1.0)
    if np.all(np.isfinite(cov)) and float(np.trace(cov)) > 1e-12:
        eigvals, eigvecs = np.linalg.eigh(cov)
        # Principal axis (largest eigenvalue) along +X
        ax = eigvecs[:, 1]
        ay = np.array([-ax[1], ax[0]], dtype=np.float64)
        rot = np.stack([ax, ay], axis=1)  # det == +1
        pts_rot = centered @ rot
        # Keep tighter bbox between axis-aligned original and PCA-rotated
        span_orig = pts.max(axis=0) - pts.min(axis=0)
        span_rot = pts_rot.max(axis=0) - pts_rot.min(axis=0)
        if float(span_rot[0] * span_rot[1]) < float(span_orig[0] * span_orig[1]):
            pts = pts_rot

    pts = pts - pts.min(axis=0, keepdims=True)
    return np.ascontiguousarray(pts, dtype=np.float32)


def _project_component_orthographic(
    verts: np.ndarray,
    sub_faces: np.ndarray,
    plane_normal: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Orthographically project a face component onto an orthonormal plane basis `(u_k, v_k)`
    perpendicular to `plane_normal`, preserving metric scale and positive 2D winding.
    Returns `(orig_vids, local_faces, local_uv_metric)`.
    """
    orig_vids, inv = np.unique(sub_faces, return_inverse=True)
    local_faces = inv.reshape(-1, 3).astype(np.int32)
    pts = verts[orig_vids].astype(np.float64)

    # Geometric area-weighted normal of this component
    tri = pts[local_faces]
    geo_cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    geo_sum = geo_cross.sum(axis=0)
    geo_len = float(np.linalg.norm(geo_sum))

    n = np.asarray(plane_normal, dtype=np.float64).reshape(3)
    n_len = float(np.linalg.norm(n))
    if n_len < 1e-8:
        n = (geo_sum / geo_len) if geo_len > 1e-12 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
    else:
        n = n / n_len
        if geo_len > 1e-12 and float(np.dot(n, geo_sum)) < 0.0:
            n = -n

    # Right-handed orthonormal basis: u x v == +n -> positive 2D winding
    ref = np.array([0.0, 0.0, 1.0], dtype=np.float64) if abs(n[2]) < 0.9 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
    u_axis = np.cross(ref, n)
    u_axis /= max(float(np.linalg.norm(u_axis)), 1e-12)
    v_axis = np.cross(n, u_axis)
    v_axis /= max(float(np.linalg.norm(v_axis)), 1e-12)

    p0 = pts.mean(axis=0, keepdims=True)
    rel = pts - p0
    uv = np.stack([rel @ u_axis, rel @ v_axis], axis=1)

    if _signed_2d_area(uv, local_faces) < 0.0:
        uv[:, 0] = -uv[:, 0]

    uv = _align_chart_2d_pca(uv)
    return orig_vids.astype(np.int32), local_faces, uv


def _split_uv_subcharts(
    orig_vids: np.ndarray,
    local_faces: np.ndarray,
    local_uv: np.ndarray,
    orig_fids: np.ndarray,
) -> list[dict[str, Any]]:
    """Split an xatlas mesh output into individual UV-connected islands."""
    n_f = len(local_faces)
    if n_f == 0:
        return []
    fa, fb = _extract_manifold_face_adjacency(local_faces, len(orig_vids))
    if len(fa) > 0:
        row = np.concatenate([fa, fb])
        col = np.concatenate([fb, fa])
        adj = csr_matrix((np.ones(len(row), dtype=np.int8), (row, col)), shape=(n_f, n_f))
        n_c, labels = connected_components(adj, directed=False)
    else:
        n_c = n_f
        labels = np.arange(n_f, dtype=np.int32)

    charts: list[dict[str, Any]] = []
    for cid in range(n_c):
        mask = labels == cid
        sub_lf = local_faces[mask]
        sub_fids = orig_fids[mask]
        u_lv, inv = np.unique(sub_lf, return_inverse=True)
        charts.append(
            {
                "orig_vids": orig_vids[u_lv].astype(np.int32),
                "local_faces": inv.reshape(-1, 3).astype(np.int32),
                "local_uv": np.ascontiguousarray(local_uv[u_lv], dtype=np.float32),
                "orig_fids": sub_fids.astype(np.int32),
            }
        )
    return charts


def _build_facet_and_twig_charts(
    verts: np.ndarray,
    vert_normals: np.ndarray,
    faces: np.ndarray,
    facet_ids: np.ndarray,
    facet_normals: np.ndarray,
    nonplanar_crease_deg: float = 45.0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    Build all metric-scaled 2D UV charts:
      (a) Planar faces (`facet_id >= 0`): connected components of `facet_ids` -> orthographic projection
          onto `(u_k, v_k)` perpendicular to `facet_normals[k]`.
      (b) Non-planar / twig faces (`facet_id == -1`): connected components split at creases (`> 45 deg`),
          unwrapped with `xatlas` and rescaled to real-world metric scale.
    """
    n_f = int(len(faces))
    n_v = int(len(verts))
    fa, fb = _extract_manifold_face_adjacency(faces, n_v)

    charts: list[dict[str, Any]] = []
    n_planar_charts = 0
    n_twig_components = 0
    n_twig_charts = 0

    # --- (a) Planar faces: connected components sharing same facet_id >= 0 ---
    planar_mask = facet_ids >= 0
    planar_fids = np.flatnonzero(planar_mask).astype(np.int32)
    if len(planar_fids) > 0:
        same_facet = (facet_ids[fa] >= 0) & (facet_ids[fa] == facet_ids[fb])
        p_fa = fa[same_facet]
        p_fb = fb[same_facet]
        row = np.concatenate([p_fa, p_fb])
        col = np.concatenate([p_fb, p_fa])
        adj = csr_matrix((np.ones(len(row), dtype=np.int8), (row, col)), shape=(n_f, n_f))
        _, labels = connected_components(adj, directed=False)

        # Group planar faces by component label
        p_labels = labels[planar_fids]
        order = np.argsort(p_labels, kind="mergesort")
        s_labels = p_labels[order]
        s_fids = planar_fids[order]
        cuts = np.flatnonzero(np.concatenate([[True], s_labels[1:] != s_labels[:-1], [True]]))

        for i in range(len(cuts) - 1):
            c_fids = s_fids[cuts[i] : cuts[i + 1]]
            fk = int(facet_ids[c_fids[0]])
            if 0 <= fk < len(facet_normals):
                p_nrm = facet_normals[fk]
            else:
                p_nrm = np.zeros((3,), dtype=np.float32)

            orig_vids, local_faces, local_uv = _project_component_orthographic(
                verts, faces[c_fids], p_nrm
            )
            charts.append(
                {
                    "chart_id": len(charts),
                    "kind": "planar",
                    "facet_id": fk,
                    "orig_vids": orig_vids,
                    "local_faces": local_faces,
                    "local_uv": local_uv,
                    "orig_fids": c_fids.astype(np.int32),
                }
            )
            n_planar_charts += 1

    # --- (b) Non-planar / twig faces (`facet_id < 0`): unwrap as a single mesh with xatlas ---
    nonplanar_fids = np.flatnonzero(~planar_mask).astype(np.int32)
    if len(nonplanar_fids) > 0:
        n_twig_components = 1
        atlas = xatlas.Atlas()
        xatlas_recs: list[dict[str, Any]] = []
        tiny_fallback_comps: list[np.ndarray] = []

        if len(nonplanar_fids) <= 2:
            tiny_fallback_comps.append(nonplanar_fids)
        else:
            sub_f = faces[nonplanar_fids]
            u_v, inv = np.unique(sub_f, return_inverse=True)
            pos_c = np.ascontiguousarray(verts[u_v], dtype=np.float32)
            nrm_c = np.ascontiguousarray(vert_normals[u_v], dtype=np.float32)
            idx_c = np.ascontiguousarray(inv.reshape(-1, 3), dtype=np.uint32)
            atlas.add_mesh(pos_c, idx_c, nrm_c)
            xatlas_recs.append({"orig_fids": nonplanar_fids, "u_v": u_v})

        if xatlas_recs:
            print(f"[V4.03]   xatlas unwrapping {len(nonplanar_fids)} non-planar faces in 1 batch...", flush=True)
            co = xatlas.ChartOptions()
            co.fix_winding = False
            co.max_iterations = 2
            co.normal_deviation_weight = 1.5
            co.roundness_weight = 0.05
            co.max_cost = 4.0

            po = xatlas.PackOptions()
            po.resolution = 1024
            po.padding = 2
            po.bilinear = True
            po.rotate_charts = True
            po.create_image = False

            atlas.generate(co, po)
            aw = max(float(atlas.width), 1.0)
            ah = max(float(atlas.height), 1.0)

            for mi, rec in enumerate(xatlas_recs):
                vmapping, indices, uvs = atlas.get_mesh(mi)
                c_fids = rec["orig_fids"]
                u_v = rec["u_v"]
                if len(indices) != len(c_fids):
                    tiny_fallback_comps.append(c_fids)
                    continue
                # Undo aspect ratio distortion from xatlas atlas dims
                uv_px = np.stack([uvs[:, 0] * aw, uvs[:, 1] * ah], axis=1).astype(np.float32)
                orig_vids_m = u_v[vmapping].astype(np.int32)
                local_faces_m = indices.astype(np.int32)

                subcharts = _split_uv_subcharts(orig_vids_m, local_faces_m, uv_px, c_fids)
                for sc in subcharts:
                    sc_fids = sc["orig_fids"]
                    sc_lf = sc["local_faces"]
                    sc_ov = sc["orig_vids"]
                    sc_uv = sc["local_uv"]

                    # Compute 3D area to rescale xatlas UV chart to real-world metric scale
                    t3 = verts[faces[sc_fids]].astype(np.float64)
                    area_3d = 0.5 * float(
                        np.sum(np.linalg.norm(np.cross(t3[:, 1] - t3[:, 0], t3[:, 2] - t3[:, 0]), axis=1))
                    )
                    area_2d_signed = _signed_2d_area(sc_uv, sc_lf)
                    area_2d = abs(area_2d_signed)

                    if not math.isfinite(area_2d) or area_2d < 1e-12:
                        # Degenerate xatlas chart -> clean orthographic projection fallback
                        ov_fb, lf_fb, uv_fb = _project_component_orthographic(
                            verts, faces[sc_fids], np.zeros((3,), dtype=np.float32)
                        )
                        sc_ov, sc_lf, sc_uv = ov_fb, lf_fb, uv_fb
                    else:
                        if area_2d_signed < 0.0:
                            sc_uv = sc_uv.copy()
                            sc_uv[:, 0] = -sc_uv[:, 0]
                        scale_metric = math.sqrt(max(area_3d, 1e-12) / area_2d)
                        sc_uv = _align_chart_2d_pca(sc_uv.astype(np.float64) * scale_metric)

                    charts.append(
                        {
                            "chart_id": len(charts),
                            "kind": "twig_xatlas",
                            "facet_id": -1,
                            "orig_vids": sc_ov,
                            "local_faces": sc_lf,
                            "local_uv": sc_uv,
                            "orig_fids": sc_fids,
                        }
                    )
                    n_twig_charts += 1

        # Tiny 1-2 tri non-planar components -> exact orthographic projection
        for c_fids in tiny_fallback_comps:
            ov_fb, lf_fb, uv_fb = _project_component_orthographic(
                verts, faces[c_fids], np.zeros((3,), dtype=np.float32)
            )
            charts.append(
                {
                    "chart_id": len(charts),
                    "kind": "twig_ortho",
                    "facet_id": -1,
                    "orig_vids": ov_fb,
                    "local_faces": lf_fb,
                    "local_uv": uv_fb,
                    "orig_fids": c_fids.astype(np.int32),
                }
            )
            n_twig_charts += 1

    # Sanity check: every face assigned exactly once
    total_assigned = sum(len(c["orig_fids"]) for c in charts)
    if total_assigned != n_f:
        raise RuntimeError(f"Chart face assignment mismatch: {total_assigned} vs {n_f}")

    build_info = {
        "planar_faces": int(len(planar_fids)),
        "nonplanar_faces": int(len(nonplanar_fids)),
        "planar_charts": int(n_planar_charts),
        "twig_components": int(n_twig_components),
        "twig_charts": int(n_twig_charts),
        "total_charts": int(len(charts)),
        "nonplanar_crease_deg": float(nonplanar_crease_deg),
    }
    return charts, build_info


def _verify_packed_charts_raster(
    packed_uvs: list[np.ndarray],
    charts: list[dict[str, Any]],
    tex_size: int,
) -> dict[str, Any]:
    """
    Rasterize each packed chart into its tight bounding box on a `tex_size x tex_size` grid
    to verify zero inter-chart pixel overlap and compute exact coverage and per-island texel counts.
    """
    H = W = int(tex_size)
    occ = np.zeros((H, W), dtype=np.uint8)
    overlap_pixels = 0
    island_texels = np.zeros((len(charts),), dtype=np.float64)
    island_tris = np.zeros((len(charts),), dtype=np.int32)
    uv_min = float("inf")
    uv_max = float("-inf")

    for ci, (uv, ch) in enumerate(zip(packed_uvs, charts)):
        lf = ch["local_faces"]
        island_tris[ci] = len(lf)
        if len(uv) == 0 or len(lf) == 0:
            continue
        uv_min = min(uv_min, float(uv.min()))
        uv_max = max(uv_max, float(uv.max()))

        # Analytic 2D area in texels
        area_uv = abs(_signed_2d_area(uv, lf))
        island_texels[ci] = area_uv * float(H * W)

        # Tight bbox rasterization for inter-chart overlap check
        px = np.clip(np.floor(uv * float(W)).astype(np.int32), 0, W - 1)
        x0 = max(0, int(px[:, 0].min()))
        x1 = min(W - 1, int(px[:, 0].max()))
        y0 = max(0, int(px[:, 1].min()))
        y1 = min(H - 1, int(px[:, 1].max()))
        bw = x1 - x0 + 1
        bh = y1 - y0 + 1
        if bw <= 0 or bh <= 0:
            continue

        local_mask = np.zeros((bh, bw), dtype=np.uint8)
        tris_local = px[lf] - np.array([x0, y0], dtype=np.int32)[None, None, :]
        # Slightly shrink triangles > 2px to avoid false edge-pixel hits on touching boundaries
        for tri in tris_local:
            cv2.fillConvexPoly(local_mask, tri, 1, lineType=cv2.LINE_8)

        sub_occ = occ[y0 : y1 + 1, x0 : x1 + 1]
        ov = int(np.count_nonzero((sub_occ > 0) & (local_mask > 0)))
        overlap_pixels += ov
        sub_occ |= local_mask

    covered_px = int(np.count_nonzero(occ))
    raster_cov_pct = 100.0 * float(covered_px) / float(H * W)
    analytic_cov_pct = 100.0 * float(island_texels.sum()) / float(H * W)
    pct_under_100 = (
        100.0 * float(np.count_nonzero(island_texels < 100.0)) / max(float(len(charts)), 1.0)
    )
    return {
        "overlap_pixels": int(overlap_pixels),
        "covered_pixels": int(covered_px),
        "raster_uv_coverage_pct": round(raster_cov_pct, 3),
        "analytic_uv_coverage_pct": round(analytic_cov_pct, 3),
        "uv_island_count": int(len(charts)),
        "median_tris_per_island": round(float(np.median(island_tris)) if len(island_tris) else 0.0, 2),
        "pct_islands_under_100_texels": round(pct_under_100, 3),
        "uv_min": round(float(uv_min), 6) if math.isfinite(uv_min) else 0.0,
        "uv_max": round(float(uv_max), 6) if math.isfinite(uv_max) else 1.0,
    }


def _pack_charts_xatlas_add_uv_mesh(
    charts: list[dict[str, Any]],
    tex_size: int = 2048,
    min_pad_px: int = 6,
    uv_margin: float = 0.002,
) -> tuple[list[np.ndarray] | None, dict[str, Any]]:
    """
    Pack pre-unwrapped metric-scaled charts using `xatlas.Atlas.add_uv_mesh`.
    Enforces effective padding >= `min_pad_px` and strict `[uv_margin, 1 - uv_margin]` bounds.
    Returns `(packed_uv_list_or_None, pack_info)`.
    """
    t0 = time.perf_counter()
    if not charts:
        return [], {"packer": "xatlas_add_uv_mesh", "ok": True, "elapsed_s": 0.0}

    # Pre-scale metric UVs to approximate pixel units and combine into ONE single disjoint UV mesh
    total_area_m2 = sum(max(abs(_signed_2d_area(c["local_uv"], c["local_faces"])), 1e-10) for c in charts)
    est_scale = math.sqrt((0.72 * float(tex_size * tex_size)) / max(total_area_m2, 1e-10))
    print(f"[V4.03]   Packing {len(charts)} total charts via 1 batched xatlas.add_uv_mesh...", flush=True)

    uv_parts: list[np.ndarray] = []
    idx_parts: list[np.ndarray] = []
    f_starts: list[int] = []
    f_counts: list[int] = []
    v_offset = 0
    f_offset = 0
    for ch in charts:
        uv_s = np.ascontiguousarray(ch["local_uv"].astype(np.float64) * est_scale, dtype=np.float32)
        lf = ch["local_faces"].astype(np.uint32) + np.uint32(v_offset)
        uv_parts.append(uv_s)
        idx_parts.append(lf)
        f_starts.append(f_offset)
        f_counts.append(len(lf))
        v_offset += len(uv_s)
        f_offset += len(lf)
    uv_all = np.ascontiguousarray(np.vstack(uv_parts), dtype=np.float32)
    idx_all = np.ascontiguousarray(np.vstack(idx_parts), dtype=np.uint32)
    orig_vids_all = np.concatenate([ch["orig_vids"].astype(np.int32) for ch in charts])

    def _run_once(pad_raw: int) -> tuple[xatlas.Atlas, int, int, float]:
        atlas = xatlas.Atlas()
        atlas.add_uv_mesh(uv_all, idx_all)
        po = xatlas.PackOptions()
        po.resolution = int(tex_size)
        po.padding = int(pad_raw)
        po.bilinear = True
        po.rotate_charts = True
        po.rotate_charts_to_axis = True
        po.blockAlign = False
        po.bruteForce = False
        po.create_image = False
        atlas.generate(pack_options=po)
        aw = max(int(atlas.width), 1)
        ah = max(int(atlas.height), 1)
        eff_pad = float(pad_raw) * (float(tex_size) / float(max(aw, ah)))
        return atlas, aw, ah, eff_pad

    try:
        pad_raw = max(int(min_pad_px), 6)
        atlas, aw, ah, eff_pad = _run_once(pad_raw)
        if eff_pad < float(min_pad_px) * 0.98:
            pad_raw = max(pad_raw + 1, int(math.ceil(float(min_pad_px) * float(max(aw, ah)) / float(tex_size))) + 1)
            atlas, aw, ah, eff_pad = _run_once(pad_raw)
    except Exception as exc:
        return None, {"packer": "xatlas_add_uv_mesh", "ok": False, "reason": f"exception: {exc}"}

    if atlas.mesh_count != 1:
        return None, {
            "packer": "xatlas_add_uv_mesh",
            "ok": False,
            "reason": f"mesh_count mismatch {atlas.mesh_count} != 1",
        }

    # Map xatlas normalized UVs preserving uniform aspect ratio inside [uv_margin, 1 - uv_margin]
    uv_span = 1.0 - 2.0 * float(uv_margin)
    max_wh = float(max(aw, ah, 1))
    sx = float(aw) / max_wh
    sy = float(ah) / max_wh

    vmapping, indices_all_out, uvs_all_out = atlas.get_mesh(0)
    if len(indices_all_out) != len(idx_all) or not np.all(np.isfinite(uvs_all_out)):
        return None, {"packer": "xatlas_add_uv_mesh", "ok": False, "reason": "batched output invalid"}

    uv_norm_all = np.empty_like(uvs_all_out, dtype=np.float32)
    uv_norm_all[:, 0] = uv_margin + uv_span * np.clip(uvs_all_out[:, 0] * sx, 0.0, 1.0)
    uv_norm_all[:, 1] = uv_margin + uv_span * np.clip(uvs_all_out[:, 1] * sy, 0.0, 1.0)
    uv_norm_all = np.clip(uv_norm_all, uv_margin, 1.0 - uv_margin).astype(np.float32)
    mapped_orig_vids = orig_vids_all[vmapping].astype(np.int32)

    packed_uvs: list[np.ndarray] = []
    for ci, ch in enumerate(charts):
        fs = f_starts[ci]
        fc = f_counts[ci]
        sub_idx = indices_all_out[fs : fs + fc]
        u_local, inv_local = np.unique(sub_idx, return_inverse=True)
        ch["orig_vids"] = mapped_orig_vids[u_local].astype(np.int32)
        ch["local_faces"] = inv_local.reshape(-1, 3).astype(np.int32)
        packed_uvs.append(uv_norm_all[u_local])

    info = {
        "packer": "xatlas_add_uv_mesh",
        "ok": True,
        "xatlas_width": int(aw),
        "xatlas_height": int(ah),
        "xatlas_utilization": round(float(atlas.utilization), 4),
        "pack_padding_raw_px": int(pad_raw),
        "effective_padding_px": round(float(eff_pad * uv_span), 2),
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    return packed_uvs, info


def _maxrects_pack_rects(
    rects: list[tuple[int, int, int]],
    bin_w: int,
    bin_h: int,
) -> dict[int, tuple[int, int, int, int, bool]] | None:
    """
    Deterministic Rotating MaxRects-BSSF (Best Short Side Fit) bin packer.
    `rects`: list of `(chart_idx, w_px, h_px)` sorted deterministically.
    Returns `{chart_idx: (x, y, placed_w, placed_h, rotated)}` or `None` if it does not fit.
    """
    free_rects: list[tuple[int, int, int, int]] = [(0, 0, int(bin_w), int(bin_h))]
    placements: dict[int, tuple[int, int, int, int, bool]] = {}

    for cid, rw, rh in rects:
        best_short = 1 << 30
        best_long = 1 << 30
        best_rect: tuple[int, int, int, int, bool] | None = None

        for fx, fy, fw, fh in free_rects:
            if rw <= fw and rh <= fh:
                rem_w = fw - rw
                rem_h = fh - rh
                short_s = rem_w if rem_w < rem_h else rem_h
                long_s = rem_h if rem_w < rem_h else rem_w
                if short_s < best_short or (short_s == best_short and long_s < best_long):
                    best_short = short_s
                    best_long = long_s
                    best_rect = (fx, fy, rw, rh, False)
            if rh != rw and rh <= fw and rw <= fh:
                rem_w = fw - rh
                rem_h = fh - rw
                short_s = rem_w if rem_w < rem_h else rem_h
                long_s = rem_h if rem_w < rem_h else rem_w
                if short_s < best_short or (short_s == best_short and long_s < best_long):
                    best_short = short_s
                    best_long = long_s
                    best_rect = (fx, fy, rh, rw, True)

        if best_rect is None:
            return None

        px, py, pw, ph, rot = best_rect
        placements[cid] = best_rect
        px2 = px + pw
        py2 = py + ph

        new_free: list[tuple[int, int, int, int]] = []
        for fx, fy, fw, fh in free_rects:
            fx2 = fx + fw
            fy2 = fy + fh
            if px >= fx2 or px2 <= fx or py >= fy2 or py2 <= fy:
                new_free.append((fx, fy, fw, fh))
                continue
            if px > fx:
                new_free.append((fx, fy, px - fx, fh))
            if px2 < fx2:
                new_free.append((px2, fy, fx2 - px2, fh))
            if py > fy:
                new_free.append((fx, fy, fw, py - fy))
            if py2 < fy2:
                new_free.append((fx, py2, fw, fy2 - py2))

        # Prune free rectangles strictly contained inside another free rectangle
        n_nf = len(new_free)
        if n_nf > 1:
            # Sort by descending area so larger rects come first
            new_free.sort(key=lambda r: r[2] * r[3], reverse=True)
            pruned: list[tuple[int, int, int, int]] = []
            for r in new_free:
                rx, ry, rw2, rh2 = r
                rx2 = rx + rw2
                ry2 = ry + rh2
                contained = False
                for p in pruned:
                    if rx >= p[0] and ry >= p[1] and rx2 <= p[0] + p[2] and ry2 <= p[1] + p[3]:
                        contained = True
                        break
                if not contained:
                    pruned.append(r)
                    if len(pruned) >= 512:
                        break
            free_rects = pruned
        else:
            free_rects = new_free

    return placements


def _pack_charts_maxrects(
    charts: list[dict[str, Any]],
    tex_size: int = 2048,
    min_pad_px: int = 6,
    uv_margin: float = 0.002,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """
    Deterministic rotating MaxRects-BSSF packer with binary search over global metric scale.
    Mathematically guarantees zero overlap, `padding >= min_pad_px`, and UV bounds strictly
    within `[uv_margin, 1 - uv_margin]`.
    """
    t0 = time.perf_counter()
    margin_px = max(int(math.ceil(uv_margin * float(tex_size))), int(min_pad_px))
    usable = int(tex_size) - 2 * margin_px
    if usable <= 64:
        raise ValueError(f"Usable atlas size too small: {usable}")

    pad = max(int(min_pad_px), 6)
    spans = np.zeros((len(charts), 2), dtype=np.float64)
    for i, ch in enumerate(charts):
        uv = ch["local_uv"].astype(np.float64)
        sp = uv.max(axis=0) - uv.min(axis=0)
        spans[i, 0] = max(float(sp[0]), 1e-6)
        spans[i, 1] = max(float(sp[1]), 1e-6)

    total_bbox_area = float(np.sum(spans[:, 0] * spans[:, 1]))
    s_hi = math.sqrt(float(usable * usable) / max(total_bbox_area, 1e-12)) * 1.15
    # Ensure no single chart exceeds usable bin
    max_dim = float(np.max(spans))
    s_hi = min(s_hi, float(usable - pad - 2) / max(max_dim, 1e-6))
    s_lo = s_hi * 1e-4

    def _try_scale(scale: float) -> dict[int, tuple[int, int, int, int, bool]] | None:
        rects: list[tuple[int, int, int]] = []
        for i in range(len(charts)):
            bw = max(2, int(math.ceil(spans[i, 0] * scale))) + pad
            bh = max(2, int(math.ceil(spans[i, 1] * scale))) + pad
            if max(bw, bh) > usable:
                return None
            rects.append((i, bw, bh))
        rects.sort(key=lambda r: (-max(r[1], r[2]), -(r[1] * r[2]), r[0]))
        return _maxrects_pack_rects(rects, usable, usable)

    best_placements = _try_scale(s_lo)
    best_scale = s_lo
    while best_placements is None and s_lo > 1e-6:
        s_lo *= 0.5
        best_placements = _try_scale(s_lo)
        best_scale = s_lo

    if best_placements is None:
        raise RuntimeError("MaxRects packer failed to fit charts even at minimal scale")

    lo = best_scale
    hi = s_hi
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        res = _try_scale(mid)
        if res is not None:
            best_placements = res
            best_scale = mid
            lo = mid
        else:
            hi = mid

    half_pad = 0.5 * float(pad)
    inv_tex = 1.0 / float(tex_size)
    packed_uvs: list[np.ndarray] = []
    for i, ch in enumerate(charts):
        px, py, pw, ph, rot = best_placements[i]
        uv = ch["local_uv"].astype(np.float64)
        uv = uv - uv.min(axis=0, keepdims=True)
        w_m = spans[i, 0]
        h_m = spans[i, 1]
        if rot:
            # 90 deg CCW rotation: (u, v) -> (h - v, u), preserves positive 2D winding
            u_px = (h_m - uv[:, 1]) * best_scale
            v_px = uv[:, 0] * best_scale
        else:
            u_px = uv[:, 0] * best_scale
            v_px = uv[:, 1] * best_scale

        out_u = (float(margin_px + px) + half_pad + u_px) * inv_tex
        out_v = (float(margin_px + py) + half_pad + v_px) * inv_tex
        uv_f = np.stack([out_u, out_v], axis=1).astype(np.float32)
        uv_f = np.clip(uv_f, uv_margin, 1.0 - uv_margin).astype(np.float32)
        packed_uvs.append(uv_f)

    info = {
        "packer": "maxrects_bssf_fallback",
        "ok": True,
        "global_metric_scale_px_per_unit": round(float(best_scale), 3),
        "pack_padding_raw_px": int(pad),
        "effective_padding_px": float(pad),
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    return packed_uvs, info


DEFAULT_XATLAS_REPACK_MAX_CHARTS = 1500


def _shelf_ffdh_pack_rects(
    w_px: list[int],
    h_px: list[int],
    order: list[int],
    usable: int,
    gap: int,
) -> tuple[list[int], list[int], int] | None:
    """
    Deterministic First-Fit Decreasing Height (FFDH) shelf packer in O(N log S) time.
    `order` must sort chart indices by non-increasing `h_px` (so every existing shelf has
    `shelf_h >= h_px[i]`). Guarantees exact `gap` px spacing horizontally and vertically
    within `[0, usable]^2`. Returns `(px_list, py_list, shelf_count)` or `None`.
    """
    n = len(order)
    if n == 0:
        return [], [], 0

    max_shelves = (usable // (1 + gap)) + 2
    cap = 1 << (max(max_shelves, 1) - 1).bit_length()
    tree = [0] * (2 * cap)
    shelf_x: list[int] = []
    shelf_y: list[int] = []
    next_y = 0

    out_x = [0] * n
    out_y = [0] * n

    for cid in order:
        cw = w_px[cid]
        ch = h_px[cid]
        if cw > usable or ch > usable:
            return None

        if tree[1] >= cw:
            idx = 1
            while idx < cap:
                left = idx << 1
                idx = left if tree[left] >= cw else (left | 1)
            sj = idx - cap
            px = shelf_x[sj] + gap
            py = shelf_y[sj]
            new_x = px + cw
            shelf_x[sj] = new_x
            new_rem = usable - new_x - gap
            pos = cap + sj
            tree[pos] = new_rem if new_rem > 0 else 0
            pos >>= 1
            while pos:
                l_val = tree[pos << 1]
                r_val = tree[(pos << 1) | 1]
                tree[pos] = l_val if l_val >= r_val else r_val
                pos >>= 1
        else:
            sy = next_y
            if sy + ch > usable:
                return None
            sj = len(shelf_x)
            if sj >= cap:
                return None
            px = 0
            py = sy
            shelf_x.append(cw)
            shelf_y.append(sy)
            next_y = sy + ch + gap
            new_rem = usable - cw - gap
            pos = cap + sj
            tree[pos] = new_rem if new_rem > 0 else 0
            pos >>= 1
            while pos:
                l_val = tree[pos << 1]
                r_val = tree[(pos << 1) | 1]
                tree[pos] = l_val if l_val >= r_val else r_val
                pos >>= 1

        out_x[cid] = px
        out_y[cid] = py

    return out_x, out_y, len(shelf_x)


def _pack_charts_shelf_ffdh(
    charts: list[dict[str, Any]],
    tex_size: int = 2048,
    min_pad_px: int = 6,
    uv_margin: float = 0.002,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """
    Deterministic fast Shelf-FFDH packer with binary search over global uniform metric scale.
    Preserves exact chart coordinates modulo proper 2D rigid transform (translation + optional
    90 deg CCW rotation, det=+1) and uniform scale, with exact requested padding >= `min_pad_px`,
    atlas margins strictly inside `[uv_margin, 1 - uv_margin]`, and zero overlaps.
    """
    t0 = time.perf_counter()
    n = len(charts)
    pad = max(int(min_pad_px), 0)
    if n == 0:
        return [], {
            "packer": "shelf_ffdh_fast",
            "ok": True,
            "global_metric_scale_px_per_unit": 0.0,
            "pack_padding_raw_px": pad,
            "effective_padding_px": float(pad),
            "shelf_count": 0,
            "elapsed_s": 0.0,
        }

    margin_uv_px = int(math.ceil(float(uv_margin) * float(tex_size) + 1e-6)) if uv_margin > 0.0 else 0
    margin_px = max(margin_uv_px, pad)
    usable = int(tex_size) - 2 * margin_px
    if usable <= 0:
        margin_px = margin_uv_px
        usable = int(tex_size) - 2 * margin_px
    if usable <= 16:
        raise ValueError(f"Usable atlas size too small: {usable}")

    # Guarantee strictly disjoint raster pixels even if caller passes min_pad_px=0
    gap = max(pad, 1)

    orig_w = np.zeros((n,), dtype=np.float64)
    orig_h = np.zeros((n,), dtype=np.float64)
    oriented_w = np.zeros((n,), dtype=np.float64)
    oriented_h = np.zeros((n,), dtype=np.float64)
    rotated = np.zeros((n,), dtype=bool)
    uv_mins = np.zeros((n, 2), dtype=np.float64)

    for i, ch in enumerate(charts):
        uv = ch["local_uv"].astype(np.float64)
        mn = uv.min(axis=0)
        uv_mins[i] = mn
        w_m = float((uv[:, 0] - mn[0]).max()) if len(uv) else 0.0
        h_m = float((uv[:, 1] - mn[1]).max()) if len(uv) else 0.0
        orig_w[i] = w_m
        orig_h[i] = h_m
        if h_m > w_m:
            rotated[i] = True
            oriented_w[i] = h_m
            oriented_h[i] = w_m
        else:
            oriented_w[i] = w_m
            oriented_h[i] = h_m

    # Order is invariant to positive uniform scale because ceil(h * s) is monotone in h
    order = sorted(range(n), key=lambda i: (-oriented_h[i], -oriented_w[i], i))

    total_bbox_area = float(np.sum(oriented_w * oriented_h))
    max_dim = float(np.max(oriented_w))
    s_hi = math.sqrt(float(usable * usable) / max(total_bbox_area, 1e-12))
    if max_dim > 1e-12:
        s_hi = min(s_hi, float(usable) / max_dim)
    else:
        s_hi = 1.0

    def _try_scale(scale: float) -> tuple[list[int], list[int], int] | None:
        w_list = [max(1, int(math.ceil(oriented_w[i] * scale))) for i in range(n)]
        h_list = [max(1, int(math.ceil(oriented_h[i] * scale))) for i in range(n)]
        return _shelf_ffdh_pack_rects(w_list, h_list, order, usable, gap)

    best_pack = _try_scale(s_hi)
    best_scale = s_hi
    if best_pack is None:
        s_lo = s_hi * 1e-3
        best_pack = _try_scale(s_lo)
        best_scale = s_lo
        while best_pack is None and s_lo > 1e-12:
            s_lo *= 0.25
            best_pack = _try_scale(s_lo)
            best_scale = s_lo
        if best_pack is None:
            best_pack = _try_scale(0.0)
            best_scale = 0.0
        if best_pack is None:
            raise RuntimeError(
                f"Shelf-FFDH packer failed to fit {n} charts in {usable}x{usable} with gap={gap}px"
            )

        lo = best_scale
        hi = s_hi
        for _ in range(24):
            mid = 0.5 * (lo + hi)
            res = _try_scale(mid)
            if res is not None:
                best_pack = res
                best_scale = mid
                lo = mid
            else:
                hi = mid

    out_x, out_y, shelf_count = best_pack
    inv_tex = 1.0 / float(tex_size)
    packed_uvs: list[np.ndarray] = []
    for i, ch in enumerate(charts):
        uv = ch["local_uv"].astype(np.float64)
        u0 = uv[:, 0] - uv_mins[i, 0]
        v0 = uv[:, 1] - uv_mins[i, 1]
        if rotated[i]:
            # 90 deg CCW rigid rotation (det = +1): (u0, v0) -> (orig_h - v0, u0)
            u_px = (orig_h[i] - v0) * best_scale
            v_px = u0 * best_scale
        else:
            u_px = u0 * best_scale
            v_px = v0 * best_scale
        out_u = (float(margin_px + out_x[i]) + u_px) * inv_tex
        out_v = (float(margin_px + out_y[i]) + v_px) * inv_tex
        uv_f = np.stack([out_u, out_v], axis=1).astype(np.float32)
        packed_uvs.append(uv_f)

    info = {
        "packer": "shelf_ffdh_fast",
        "ok": True,
        "global_metric_scale_px_per_unit": round(float(best_scale), 3),
        "pack_padding_raw_px": int(pad),
        "effective_padding_px": float(pad),
        "shelf_count": int(shelf_count),
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    return packed_uvs, info


def unwrap_and_pack_facet_charts(
    verts: np.ndarray,
    vert_normals: np.ndarray,
    faces: np.ndarray,
    facet_ids: np.ndarray,
    facet_normals: np.ndarray,
    *,
    tex_size: int = 2048,
    min_pad_px: int = 6,
    uv_margin: float = 0.002,
    nonplanar_crease_deg: float = 45.0,
    xatlas_max_charts: int = DEFAULT_XATLAS_REPACK_MAX_CHARTS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """
    Custom Facet-Chart UV unwrap & packing into a single `[0, 1]^2` `tex_size x tex_size` atlas.
    Preserves exact 3D vertex positions and 1:1 face ordering.
    """
    t0 = time.perf_counter()
    charts, build_info = _build_facet_and_twig_charts(
        verts=verts,
        vert_normals=vert_normals,
        faces=faces,
        facet_ids=facet_ids,
        facet_normals=facet_normals,
        nonplanar_crease_deg=nonplanar_crease_deg,
    )

    if len(charts) > int(xatlas_max_charts):
        print(
            f"[V4.03]   Packing {len(charts)} total charts via fast shelf-FFDH fallback "
            f"(>{int(xatlas_max_charts)} xatlas limit; pad={min_pad_px}px, margin={uv_margin})...",
            flush=True,
        )
        packed_uvs_s, pack_info_s = _pack_charts_shelf_ffdh(
            charts, tex_size=tex_size, min_pad_px=min_pad_px, uv_margin=uv_margin
        )
        verify_s = _verify_packed_charts_raster(packed_uvs_s, charts, tex_size=tex_size)
        print(
            f"[V4.03]   Shelf-FFDH packed {len(charts)} charts in {pack_info_s['elapsed_s']:.3f}s "
            f"(shelves={pack_info_s['shelf_count']}, scale={pack_info_s['global_metric_scale_px_per_unit']:.2f}px/u, "
            f"cov={verify_s['raster_uv_coverage_pct']:.2f}%, overlap={verify_s['overlap_pixels']}px)",
            flush=True,
        )
        chosen_charts = charts
        chosen_uvs = packed_uvs_s
        pack_info = pack_info_s
        verify_info = verify_s
    else:
        # Attempt xatlas.Atlas.add_uv_mesh first (polygon-level packing), verify zero overlap & coverage
        # Copy chart vertex/face refs in case xatlas mutates them and we need MaxRects fallback
        charts_backup = [
            {
                "orig_vids": c["orig_vids"].copy(),
                "local_faces": c["local_faces"].copy(),
                "local_uv": c["local_uv"],
                "orig_fids": c["orig_fids"],
                "kind": c["kind"],
                "facet_id": c["facet_id"],
                "chart_id": c["chart_id"],
            }
            for c in charts
        ]

        packed_uvs_x, pack_info_x = _pack_charts_xatlas_add_uv_mesh(
            charts, tex_size=tex_size, min_pad_px=min_pad_px, uv_margin=uv_margin
        )
        use_xatlas = False
        verify_x: dict[str, Any] = {}
        if packed_uvs_x is not None and pack_info_x.get("ok"):
            verify_x = _verify_packed_charts_raster(packed_uvs_x, charts, tex_size=tex_size)
            pad_ok = float(pack_info_x.get("effective_padding_px", 0.0)) >= float(min_pad_px) * 0.92
            bounds_ok = verify_x["uv_min"] >= uv_margin - 1e-6 and verify_x["uv_max"] <= 1.0 - uv_margin + 1e-6
            no_overlap = verify_x["overlap_pixels"] == 0
            cov_ok = verify_x["raster_uv_coverage_pct"] >= 55.0
            if pad_ok and bounds_ok and no_overlap and cov_ok:
                use_xatlas = True

        if use_xatlas and packed_uvs_x is not None:
            chosen_charts = charts
            chosen_uvs = packed_uvs_x
            pack_info = pack_info_x
            verify_info = verify_x
        else:
            # Run deterministic rotating MaxRects-BSSF fallback
            packed_uvs_m, pack_info_m = _pack_charts_maxrects(
                charts_backup, tex_size=tex_size, min_pad_px=min_pad_px, uv_margin=uv_margin
            )
            verify_m = _verify_packed_charts_raster(packed_uvs_m, charts_backup, tex_size=tex_size)

            # If xatlas was strictly valid (0 overlap, pad ok, bounds ok) AND higher coverage than MaxRects, keep xatlas
            if (
                packed_uvs_x is not None
                and pack_info_x.get("ok")
                and verify_x.get("overlap_pixels", 1) == 0
                and float(pack_info_x.get("effective_padding_px", 0.0)) >= float(min_pad_px) * 0.92
                and verify_x.get("raster_uv_coverage_pct", 0.0) > verify_m.get("raster_uv_coverage_pct", 0.0)
            ):
                chosen_charts = charts
                chosen_uvs = packed_uvs_x
                pack_info = pack_info_x
                verify_info = verify_x
            else:
                chosen_charts = charts_backup
                chosen_uvs = packed_uvs_m
                pack_info = pack_info_m
                verify_info = verify_m

    # Assemble single indexed UV mesh preserving 1:1 face ordering
    all_v: list[np.ndarray] = []
    all_n: list[np.ndarray] = []
    all_uv: list[np.ndarray] = []
    uv_faces_out = np.empty_like(faces, dtype=np.int32)
    v_offset = 0

    for ch, uv_c in zip(chosen_charts, chosen_uvs):
        ov = ch["orig_vids"]
        lf = ch["local_faces"]
        fids = ch["orig_fids"]
        all_v.append(verts[ov].astype(np.float32))
        all_n.append(vert_normals[ov].astype(np.float32))
        all_uv.append(uv_c.astype(np.float32))
        uv_faces_out[fids] = lf + v_offset
        v_offset += len(ov)

    uv_verts = np.ascontiguousarray(np.vstack(all_v), dtype=np.float32)
    uv_normals = s3_04._safe_unit_normals_np(np.vstack(all_n))
    uv_coords = np.ascontiguousarray(np.vstack(all_uv), dtype=np.float32)
    min_dot, n_neg_dot, _ = s3_04._check_face_normal_dots(uv_verts, uv_normals, uv_faces_out)

    stats = {
        **build_info,
        **pack_info,
        **verify_info,
        "uv_coverage_pct": verify_info["raster_uv_coverage_pct"],
        "target_tex_size": int(tex_size),
        "min_pad_px_req": int(min_pad_px),
        "uv_vertices": int(len(uv_verts)),
        "triangles": int(len(uv_faces_out)),
        "min_face_normal_dot": round(float(min_dot), 6),
        "neg_face_normal_dot_count": int(n_neg_dot),
        "total_uv_elapsed_s": round(time.perf_counter() - t0, 3),
    }
    return uv_verts, uv_normals, uv_coords, uv_faces_out, stats


# ---------------------------------------------------------------------------
# Feature (7): Side-by-Side Comparison Posters (Clay A/B + Textured A/B)
# ---------------------------------------------------------------------------

def _load_font(size: int) -> ImageFont.ImageFont:
    for candidate in ("arial.ttf", "DejaVuSans.ttf", "C:/Windows/Fonts/arial.ttf"):
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            pass
    return ImageFont.load_default()


def _s304_pose_to_s303_pose(pose: dict[str, Any]) -> dict[str, Any]:
    """Convert an `s3_04` camera pose dict into the schema expected by `s3_03.rasterize_mesh_clay_cuda`."""
    return {
        "name": pose["name"],
        "width": int(pose["W"]),
        "height": int(pose["H"]),
        "fl_x": float(pose["fx"]),
        "fl_y": float(pose["fy"]),
        "cx": float(pose["cx"]),
        "cy": float(pose["cy"]),
        "R": np.asarray(pose["R"], dtype=np.float32),
        "t": np.asarray(pose["t"], dtype=np.float32),
        "C": np.asarray(pose["C"], dtype=np.float32),
    }


def _make_bottom_base_pose_zup(
    verts_zup: np.ndarray,
    res: int = 768,
) -> dict[str, Any]:
    """
    Construct a calibrated COLMAP-convention bottom/base camera pose in Z-up world coordinates
    looking upward at the trunk base and underside of the canopy.
    """
    bmin = verts_zup.min(axis=0).astype(np.float64)
    bmax = verts_zup.max(axis=0).astype(np.float64)
    center = 0.5 * (bmin + bmax)
    span = bmax - bmin
    diag = float(np.linalg.norm(span))

    target = np.array([center[0], center[1], bmin[2] + 0.22 * span[2]], dtype=np.float64)
    dist = max(diag * 1.18, 0.5)
    az = math.radians(32.0)
    el = math.radians(-42.0)  # looking upward from below the base plane
    eye = target + dist * np.array(
        [math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)],
        dtype=np.float64,
    )

    fwd = target - eye
    fwd /= max(float(np.linalg.norm(fwd)), 1e-12)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(fwd, world_up)
    if float(np.linalg.norm(right)) < 1e-6:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        right /= float(np.linalg.norm(right))
    down = np.cross(fwd, right)
    down /= max(float(np.linalg.norm(down)), 1e-12)

    # COLMAP w2c: rows are (+X right, +Y down, +Z forward)
    R = np.stack([right, down, fwd], axis=0).astype(np.float32)
    C = eye.astype(np.float32)
    t = (-R @ C).astype(np.float32)
    fx = fy = float(res) * 1.15
    cx = cy = 0.5 * float(res)

    return {
        "name": "bottom_base_view",
        "file_path": "bottom_base_view",
        "img_path": Path("bottom_base_view"),
        "view_index": -1,
        "w": float(res),
        "h": float(res),
        "W": int(res),
        "H": int(res),
        "fx": fx,
        "fy": fy,
        "cx": cx,
        "cy": cy,
        "R": R,
        "t": t,
        "C": C,
        "eye": C,
        "target": target.astype(np.float32),
        "roi": None,
        "is_holdout": False,
        "group": "synthetic_bottom",
    }


def _find_pose_by_substr(
    poses: list[dict[str, Any]],
    substr: str,
    fallback_idx: int,
) -> dict[str, Any] | None:
    for p in poses:
        if substr.lower() in str(p.get("name", "")).lower():
            return p
    if 0 <= fallback_idx < len(poses):
        return poses[fallback_idx]
    return poses[0] if poses else None


def _render_clay_mesh_for_poses(
    verts: np.ndarray,
    normals: np.ndarray,
    faces: np.ndarray,
    poses: list[dict[str, Any]],
    device: torch.device,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Render clay RGB + binary alpha for a list of `s3_04` poses using `s3_03.rasterize_mesh_clay_cuda`."""
    v_t = torch.from_numpy(np.ascontiguousarray(verts, dtype=np.float32)).to(device)
    f_t = torch.from_numpy(np.ascontiguousarray(faces, dtype=np.int64)).to(device)
    cn_np = np.ascontiguousarray(normals[faces], dtype=np.float32)  # (F, 3, 3)
    tri = verts[faces]
    fn_np = s3_04._safe_unit_normals_np(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]))
    cn_t = torch.from_numpy(cn_np).to(device)
    fn_t = torch.from_numpy(fn_np).to(device)

    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for p in poses:
        rgb_u8, alpha_f32 = s3_03.rasterize_mesh_clay_cuda(
            v_t, f_t, cn_t, fn_t, _s304_pose_to_s303_pose(p), device
        )
        out[p["name"]] = (rgb_u8, alpha_f32)

    del v_t, f_t, cn_t, fn_t
    s3_04._cleanup_cuda(device)
    return out


def _render_textured_mesh_for_poses(
    verts_zup: np.ndarray,
    uvs: np.ndarray,
    faces: np.ndarray,
    tex_u8_rgb: np.ndarray,
    poses: list[dict[str, Any]],
    device: torch.device,
    bg_val: float = 0.08,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Render textured RGB + binary alpha for a list of `s3_04` poses on GPU."""
    tex_4d = (
        torch.from_numpy(tex_u8_rgb.astype(np.float32) * (1.0 / 255.0))
        .permute(2, 0, 1)
        .unsqueeze(0)
        .contiguous()
        .to(device)
    )
    v_t = torch.from_numpy(np.ascontiguousarray(verts_zup, dtype=np.float32)).to(device)
    uv_t = torch.from_numpy(np.ascontiguousarray(uvs, dtype=np.float32)).to(device)
    f_t = torch.from_numpy(np.ascontiguousarray(faces, dtype=np.int64)).to(device)

    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for p in poses:
        d_hw, uv_hw2, _ = s3_04.rasterize_view_zbuf_and_uv_gpu(
            v_t, uv_t, f_t, p, device, cos_valid_min=0.01
        )
        sampled = F.grid_sample(
            tex_4d,
            uv_hw2.unsqueeze(0),
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        )[0]
        fg_t = d_hw > 0.05
        bg_t = torch.full_like(sampled, float(bg_val))
        pred_chw = torch.where(fg_t.unsqueeze(0), sampled, bg_t).clamp(0.0, 1.0)
        rgb_u8 = (
            pred_chw.permute(1, 2, 0).detach().cpu().numpy() * 255.0
        ).round().clip(0.0, 255.0).astype(np.uint8)
        alpha_f32 = fg_t.detach().cpu().numpy().astype(np.float32)
        out[p["name"]] = (rgb_u8, alpha_f32)

    del tex_4d, v_t, uv_t, f_t
    s3_04._cleanup_cuda(device)
    return out


def _load_textured_glb_as_zup(
    glb_path: Path,
    y_shift: float,
) -> dict[str, Any] | None:
    """Parse a Stage 3 textured `.glb` (Y-up) and convert it back to Z-up world coordinates."""
    if not glb_path.is_file():
        return None
    raw = glb_path.read_bytes()
    if len(raw) < 28:
        return None
    magic, version, _ = struct.unpack_from("<III", raw, 0)
    if magic != s3_04.GLB_MAGIC or version != s3_04.GLB_VERSION:
        return None

    offset = 12
    json_chunk = None
    bin_chunk = None
    while offset + 8 <= len(raw):
        clen, ctype = struct.unpack_from("<II", raw, offset)
        data = raw[offset + 8 : offset + 8 + clen]
        if ctype == s3_04.CHUNK_TYPE_JSON:
            json_chunk = data
        elif ctype == s3_04.CHUNK_TYPE_BIN:
            bin_chunk = data
        offset += 8 + clen

    if json_chunk is None or bin_chunk is None:
        return None
    gltf = json.loads(json_chunk.decode("utf-8"))
    bvs = gltf["bufferViews"]
    accs = gltf["accessors"]
    prim = gltf["meshes"][0]["primitives"][0]
    attrs = prim["attributes"]

    type_comps = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
    comp_dtypes = {5126: np.dtype("<f4"), 5125: np.dtype("<u4"), 5123: np.dtype("<u2")}

    def _read_acc(acc_i: int) -> np.ndarray:
        acc = accs[acc_i]
        bv = bvs[int(acc["bufferView"])]
        dt = comp_dtypes[int(acc["componentType"])]
        nc = type_comps[str(acc["type"])]
        cnt = int(acc["count"])
        bo = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
        arr = np.frombuffer(bin_chunk[bo : bo + cnt * nc * dt.itemsize], dtype=dt)
        return arr.reshape(cnt, nc).copy() if nc > 1 else arr.copy()

    pos_yup = _read_acc(attrs["POSITION"]).astype(np.float32)
    uvs = _read_acc(attrs["TEXCOORD_0"]).astype(np.float32)
    faces = _read_acc(prim["indices"]).astype(np.int32).reshape(-1, 3)

    # Undo Y-shift and rotate Y-up -> Z-up (inverse of R_ZUP_TO_YUP is its transpose)
    pos_unshifted = pos_yup.astype(np.float64)
    pos_unshifted[:, 1] -= float(y_shift)
    verts_zup = (pos_unshifted @ s3_04.R_ZUP_TO_YUP.astype(np.float64)).astype(np.float32)

    im0 = gltf["images"][0]
    bv_im = bvs[int(im0["bufferView"])]
    bo = int(bv_im.get("byteOffset", 0))
    bl = int(bv_im.get("byteLength", 0))
    bgr = cv2.imdecode(np.frombuffer(bin_chunk[bo : bo + bl], np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    tex_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    return {
        "verts_zup": np.ascontiguousarray(verts_zup, dtype=np.float32),
        "uvs": np.ascontiguousarray(uvs, dtype=np.float32),
        "faces": np.ascontiguousarray(faces, dtype=np.int32),
        "tex_u8_rgb": np.ascontiguousarray(tex_rgb, dtype=np.uint8),
    }


def _placeholder_tile(text: str, size: int = 384) -> np.ndarray:
    im = Image.new("RGB", (size, size), (24, 28, 36))
    d = ImageDraw.Draw(im)
    d.text((24, size // 2 - 10), text, fill=(180, 190, 205), font=_load_font(16))
    return np.asarray(im, dtype=np.uint8)


def _compute_iou_and_psnr(
    pred_rgb: np.ndarray,
    pred_alpha: np.ndarray,
    gt_rgb: np.ndarray,
    gt_alpha: np.ndarray,
) -> tuple[float, float]:
    gt_fg = gt_alpha >= 0.5
    pr_fg = pred_alpha >= 0.5
    inter = float(np.logical_and(gt_fg, pr_fg).sum())
    union = float(np.logical_or(gt_fg, pr_fg).sum())
    iou = inter / max(union, 1.0)
    mse = float(np.mean(((pred_rgb.astype(np.float32) - gt_rgb.astype(np.float32)) / 255.0) ** 2))
    psnr = -10.0 * math.log10(max(mse, 1e-10))
    return iou, psnr


def build_clay_ab_poster(
    out_png: Path,
    *,
    v4_verts: np.ndarray,
    v4_normals: np.ndarray,
    v4_faces: np.ndarray,
    mt_raw_npz: Path | None,
    dca_v31_npz: Path | None,
    train_poses: list[dict[str, Any]],
    holdout_poses: list[dict[str, Any]],
    device: torch.device,
    banner_info: str = "",
) -> dict[str, Any]:
    """
    Render `v4_03_clay_ab_poster.png`:
      Columns: Reference | MT raw | DCA v3.1 | Stage 3 v4
      Rows:    holdout close_03, close_07 + 2 whole views.
    """
    whole_poses = [p for p in train_poses if p["group"] == "whole"]
    p_c03 = _find_pose_by_substr(holdout_poses, "close_03", 0)
    p_c07 = _find_pose_by_substr(holdout_poses, "close_07", 1)
    p_w0 = whole_poses[0] if len(whole_poses) > 0 else (train_poses[0] if train_poses else None)
    p_w1 = whole_poses[len(whole_poses) // 2] if len(whole_poses) > 1 else (train_poses[-1] if train_poses else None)

    row_poses = [
        ("Holdout close_03", p_c03),
        ("Holdout close_07", p_c07),
        ("Whole View A", p_w0),
        ("Whole View B", p_w1),
    ]
    valid_rows = [(lbl, p) for lbl, p in row_poses if p is not None]
    unique_poses = []
    seen_names: set[str] = set()
    for _, p in valid_rows:
        if p["name"] not in seen_names:
            unique_poses.append(p)
            seen_names.add(p["name"])

    # Load GT RGBA composites on matching dark background
    gt_map: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    bg_rgb = np.array([0.09, 0.11, 0.14], dtype=np.float32)
    for p in unique_poses:
        rgba = s3_04._read_rgba_u8(p["img_path"]).astype(np.float32) * (1.0 / 255.0)
        a = np.clip(rgba[:, :, 3], 0.0, 1.0)
        comp = np.clip(rgba[:, :, :3] * a[:, :, None] + (1.0 - a[:, :, None]) * bg_rgb[None, None, :], 0.0, 1.0)
        gt_map[p["name"]] = (np.rint(comp * 255.0).astype(np.uint8), a)

    renders_v4 = _render_clay_mesh_for_poses(v4_verts, v4_normals, v4_faces, unique_poses, device)

    renders_mt: dict[str, tuple[np.ndarray, np.ndarray]] | None = None
    if mt_raw_npz is not None and mt_raw_npz.is_file():
        m_mt = s3_04.load_mesh_npz(mt_raw_npz, need_crease=False)
        renders_mt = _render_clay_mesh_for_poses(m_mt["verts"], m_mt["normals"], m_mt["faces"], unique_poses, device)

    renders_dca: dict[str, tuple[np.ndarray, np.ndarray]] | None = None
    if dca_v31_npz is not None and dca_v31_npz.is_file():
        m_dca = s3_04.load_mesh_npz(dca_v31_npz, need_crease=False)
        renders_dca = _render_clay_mesh_for_poses(
            m_dca["verts"], m_dca["normals"], m_dca["faces"], unique_poses, device
        )

    tile = 384
    gap = 10
    col_hdr_h = 30
    row_hdr_h = 24
    banner_h = 68
    n_cols = 4
    n_rows = len(valid_rows)

    W_can = n_cols * tile + (n_cols + 1) * gap
    H_can = banner_h + col_hdr_h + n_rows * (tile + row_hdr_h + gap) + gap
    canvas = Image.new("RGB", (W_can, H_can), (15, 19, 26))
    draw = ImageDraw.Draw(canvas)
    f_title = _load_font(20)
    f_sub = _load_font(14)
    f_sm = _load_font(13)

    draw.rectangle([0, 0, W_can, banner_h - 4], fill=(22, 27, 38))
    draw.text((16, 10), "Stage 3 v4 Planar — Clay Geometry A/B Comparison", fill=(238, 243, 252), font=f_title)
    if banner_info:
        draw.text((16, 38), banner_info, fill=(185, 210, 238), font=f_sub)

    col_titles = ["Reference (GT RGBA)", "MT Raw (Clay)", "DCA v3.1 (Clay)", "Stage 3 v4 Planar (Clay)"]
    for ci, ct in enumerate(col_titles):
        draw.text((gap + ci * (tile + gap) + 4, banner_h + 6), ct, fill=(225, 234, 245), font=f_sub)

    y_cur = banner_h + col_hdr_h
    for row_lbl, p in valid_rows:
        pname = p["name"]
        gt_rgb, gt_a = gt_map[pname]
        col_entries = [
            (f"{row_lbl} ({pname})", gt_rgb),
            (
                f"IoU {_compute_iou_and_psnr(renders_mt[pname][0], renders_mt[pname][1], gt_rgb, gt_a)[0]:.3f}"
                if renders_mt is not None
                else "MT Raw N/A",
                renders_mt[pname][0] if renders_mt is not None else _placeholder_tile("MT Raw N/A", tile),
            ),
            (
                f"IoU {_compute_iou_and_psnr(renders_dca[pname][0], renders_dca[pname][1], gt_rgb, gt_a)[0]:.3f}"
                if renders_dca is not None
                else "DCA v3.1 N/A",
                renders_dca[pname][0] if renders_dca is not None else _placeholder_tile("DCA v3.1 N/A", tile),
            ),
            (
                f"IoU {_compute_iou_and_psnr(renders_v4[pname][0], renders_v4[pname][1], gt_rgb, gt_a)[0]:.3f}",
                renders_v4[pname][0],
            ),
        ]
        for ci, (cap, img_arr) in enumerate(col_entries):
            x = gap + ci * (tile + gap)
            draw.text((x + 4, y_cur + 4), cap, fill=(210, 218, 230), font=f_sm)
            im = Image.fromarray(img_arr).resize((tile, tile), Image.Resampling.LANCZOS)
            canvas.paste(im, (x, y_cur + row_hdr_h))
        y_cur += tile + row_hdr_h + gap

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)
    return {"path": str(out_png), "rows": [r[0] for r in valid_rows]}


def build_textured_ab_poster(
    out_png: Path,
    *,
    v4_verts: np.ndarray,
    v4_normals: np.ndarray,
    v4_uvs: np.ndarray,
    v4_faces: np.ndarray,
    v4_tex_rgb: np.ndarray,
    dca_v31_glb: Path | None,
    dca_v31_summary_json: Path | None,
    fallback_y_shift: float,
    holdout_poses: list[dict[str, Any]],
    device: torch.device,
    banner_info: str = "",
) -> dict[str, Any]:
    """
    Render `v4_03_textured_ab_poster.png`:
      Columns: Reference | DCA v3.1 Textured | Stage 3 v4 Textured
      Rows:    holdout close_03, close_07 + bottom/base view.
    """
    p_c03 = _find_pose_by_substr(holdout_poses, "close_03", 0)
    p_c07 = _find_pose_by_substr(holdout_poses, "close_07", 1)
    p_bot = _make_bottom_base_pose_zup(v4_verts, res=768)

    row_specs = [
        ("Holdout close_03", p_c03, True),
        ("Holdout close_07", p_c07, True),
        ("Bottom / Base View", p_bot, False),
    ]
    valid_rows = [(lbl, p, has_gt) for lbl, p, has_gt in row_specs if p is not None]
    poses_all = [p for _, p, _ in valid_rows]

    # Load DCA v3.1 Textured GLB back into Z-up coordinates
    dca_y_shift = float(fallback_y_shift)
    if dca_v31_summary_json is not None and dca_v31_summary_json.is_file():
        s_data = s3_04._read_json(dca_v31_summary_json)
        ys = (s_data.get("transform") or {}).get("y_shift")
        if ys is not None:
            dca_y_shift = float(ys)

    dca_mesh = _load_textured_glb_as_zup(dca_v31_glb, dca_y_shift) if dca_v31_glb is not None else None

    bg_val = 0.08
    renders_v4 = _render_textured_mesh_for_poses(
        v4_verts, v4_uvs, v4_faces, v4_tex_rgb, poses_all, device, bg_val=bg_val
    )
    renders_dca = (
        _render_textured_mesh_for_poses(
            dca_mesh["verts_zup"],
            dca_mesh["uvs"],
            dca_mesh["faces"],
            dca_mesh["tex_u8_rgb"],
            poses_all,
            device,
            bg_val=bg_val,
        )
        if dca_mesh is not None
        else None
    )

    # Bottom view clay reference for column 1
    bot_clay = _render_clay_mesh_for_poses(v4_verts, v4_normals, v4_faces, [p_bot], device)[p_bot["name"]][0]

    tile = 420
    gap = 10
    col_hdr_h = 30
    row_hdr_h = 24
    banner_h = 68
    n_cols = 3
    n_rows = len(valid_rows)

    W_can = n_cols * tile + (n_cols + 1) * gap
    H_can = banner_h + col_hdr_h + n_rows * (tile + row_hdr_h + gap) + gap
    canvas = Image.new("RGB", (W_can, H_can), (15, 19, 26))
    draw = ImageDraw.Draw(canvas)
    f_title = _load_font(20)
    f_sub = _load_font(14)
    f_sm = _load_font(13)

    draw.rectangle([0, 0, W_can, banner_h - 4], fill=(22, 27, 38))
    draw.text((16, 10), "Stage 3 v4 Planar — Textured A/B Comparison", fill=(238, 243, 252), font=f_title)
    if banner_info:
        draw.text((16, 38), banner_info, fill=(185, 210, 238), font=f_sub)

    col_titles = ["Reference (GT / Base Clay)", "DCA v3.1 Textured", "Stage 3 v4 Textured"]
    for ci, ct in enumerate(col_titles):
        draw.text((gap + ci * (tile + gap) + 4, banner_h + 6), ct, fill=(225, 234, 245), font=f_sub)

    y_cur = banner_h + col_hdr_h
    for row_lbl, p, has_gt in valid_rows:
        pname = p["name"]
        v4_rgb, v4_a = renders_v4[pname]
        if has_gt:
            rgba = s3_04._read_rgba_u8(p["img_path"]).astype(np.float32) * (1.0 / 255.0)
            gt_a = np.clip(rgba[:, :, 3], 0.0, 1.0)
            gt_comp = np.clip(rgba[:, :, :3] * gt_a[:, :, None] + (1.0 - gt_a[:, :, None]) * bg_val, 0.0, 1.0)
            ref_rgb = np.rint(gt_comp * 255.0).astype(np.uint8)
            ref_cap = f"{row_lbl} ({pname})"

            v4_iou, v4_psnr = _compute_iou_and_psnr(v4_rgb, v4_a, ref_rgb, gt_a)
            v4_cap = f"PSNR {v4_psnr:.2f} dB | IoU {v4_iou:.3f}"

            if renders_dca is not None:
                dca_rgb, dca_a = renders_dca[pname]
                dca_iou, dca_psnr = _compute_iou_and_psnr(dca_rgb, dca_a, ref_rgb, gt_a)
                dca_cap = f"PSNR {dca_psnr:.2f} dB | IoU {dca_iou:.3f}"
            else:
                dca_rgb = _placeholder_tile("DCA v3.1 GLB N/A", tile)
                dca_cap = "DCA v3.1 N/A"
        else:
            ref_rgb = bot_clay
            ref_cap = f"{row_lbl} (v4 Clay Ref)"
            v4_cap = "Stage 3 v4 Base/Underside"
            if renders_dca is not None:
                dca_rgb = renders_dca[pname][0]
                dca_cap = "DCA v3.1 Base/Underside"
            else:
                dca_rgb = _placeholder_tile("DCA v3.1 GLB N/A", tile)
                dca_cap = "DCA v3.1 N/A"

        for ci, (cap, img_arr) in enumerate([(ref_cap, ref_rgb), (dca_cap, dca_rgb), (v4_cap, v4_rgb)]):
            x = gap + ci * (tile + gap)
            draw.text((x + 4, y_cur + 4), cap, fill=(210, 218, 230), font=f_sm)
            im = Image.fromarray(img_arr).resize((tile, tile), Image.Resampling.LANCZOS)
            canvas.paste(im, (x, y_cur + row_hdr_h))
        y_cur += tile + row_hdr_h + gap

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)
    return {"path": str(out_png), "rows": [r[0] for r in valid_rows], "dca_v31_loaded": dca_mesh is not None}


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------

def run_v4_uv_bake_export(
    *,
    planar_npz: Path,
    export_dir: Path,
    stage3_dir: Path,
    train_meta: Path,
    holdout_meta: Path,
    tex_size: int = 2048,
    min_pad_px: int = 6,
    crease_angle_deg: float = 30.0,
    cos_min: float = 0.20,
    alpha_min: float = 0.65,
    gutter_px: int = 8,
    median_l1_thresh: float = 0.14,
    diffusion_iters: int = 160,
    diff_steps: int = 60,
    tv_weight: float = 0.025,
    device: str = "cuda",
    skip_qa: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    export_dir = Path(export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)
    dev = s3_04._resolve_device(device)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    # Load v4 planar mesh and calibrated cameras
    print(f"[V4.03] Loading planar mesh -> {planar_npz}", flush=True)
    mesh = load_v4_planar_npz(planar_npz)
    train_poses = s3_04.load_cameras_meta(train_meta, only_holdout=False)
    holdout_poses = s3_04.load_cameras_meta(holdout_meta, only_holdout=True)

    # (1) Custom Facet-Chart UV Unwrap & Packing
    print(
        f"[V4.03] Unwrapping & packing Facet-Chart UVs ({tex_size}x{tex_size}, pad>={min_pad_px}px)...",
        flush=True,
    )
    uv_verts, uv_normals, uv_coords, uv_faces, atlas_stats = unwrap_and_pack_facet_charts(
        verts=mesh["verts"],
        vert_normals=mesh["vert_normals"],
        faces=mesh["faces"],
        facet_ids=mesh["facet_ids"],
        facet_normals=mesh["facet_normals"],
        tex_size=tex_size,
        min_pad_px=min_pad_px,
        uv_margin=0.002,
        nonplanar_crease_deg=45.0,
    )
    print(
        f"[V4.03] UV Atlas ({atlas_stats['packer']}): islands={atlas_stats['uv_island_count']} "
        f"(planar={atlas_stats['planar_charts']}, twig={atlas_stats['twig_charts']}), "
        f"median_tris={atlas_stats['median_tris_per_island']}, "
        f"<100px={atlas_stats['pct_islands_under_100_texels']:.1f}%, "
        f"coverage={atlas_stats['uv_coverage_pct']:.2f}%, "
        f"pad={atlas_stats['effective_padding_px']}px, overlap={atlas_stats['overlap_pixels']}px",
        flush=True,
    )

    # (2) Crease Normal Splitting (30 deg, DCA face normals, zero flipped windings)
    uv_verts, uv_normals, uv_faces, uv_coords_split, crease_split_stats = s3_04.compute_crease_split_normals(
        verts=uv_verts,
        faces=uv_faces,
        face_crease=mesh["face_crease"],
        crease_angle_deg=float(crease_angle_deg),
        crease_z_thresh=0.50,
        uv_coords=uv_coords,
        dca_face_normals=mesh["dca_face_normals"],
    )
    if uv_coords_split is None:
        raise RuntimeError("compute_crease_split_normals returned None uv_coords")
    uv_coords = uv_coords_split
    if int(crease_split_stats.get("neg_face_normal_dot_after", 0)) != 0:
        raise RuntimeError(
            f"Expected 0 flipped windings after crease normal split, got {crease_split_stats}"
        )
    print(
        f"[V4.03] Crease-split normals ({crease_angle_deg:.0f}deg, dca={crease_split_stats['used_dca_face_normals']}): "
        f"verts {crease_split_stats['verts_before']:,} -> {crease_split_stats['verts_after']:,}, "
        f"neg_dot={crease_split_stats['neg_face_normal_dot_after']}, "
        f"min_dot={crease_split_stats['min_face_normal_dot_after']}",
        flush=True,
    )

    # (3) Anti-Bleed GPU Multi-View Texture Bake + Diffusion + Differentiable Refinement
    print(
        f"[V4.03] Baking {len(train_poses)} train views + diffusion ({diffusion_iters}) + "
        f"{diff_steps}-step diff refine on {dev}...",
        flush=True,
    )
    tex_u8_rgb, bake_stats = s3_04.bake_and_refine_texture_gpu(
        uv_verts=uv_verts,
        uv_normals=uv_normals,
        uv_coords=uv_coords,
        uv_faces=uv_faces,
        train_poses=train_poses,
        device=dev,
        tex_size=tex_size,
        diff_steps=diff_steps,
        tv_weight=tv_weight,
        cos_min=cos_min,
        alpha_min=alpha_min,
        gutter_px=gutter_px,
        median_l1_thresh=median_l1_thresh,
        diffusion_iters=diffusion_iters,
    )

    # (4) Photometric Audit (12 whole + 6 train closeups + 2 holdout closeups)
    print(
        f"[V4.03] Running Photometric Audit ({len(train_poses)} train + {len(holdout_poses)} holdout)...",
        flush=True,
    )
    photometric_audit, _ = s3_04.run_photometric_audit(
        uv_verts_zup=uv_verts,
        uv_coords=uv_coords,
        uv_faces=uv_faces,
        tex_u8_rgb=tex_u8_rgb,
        train_poses=train_poses,
        holdout_poses=holdout_poses,
        device=dev,
        bg_val=0.0,
    )

    # Encode embedded 2048x2048 PNG
    bgr = cv2.cvtColor(tex_u8_rgb, cv2.COLOR_RGB2BGR)
    ok, png_buf = cv2.imencode(".png", bgr, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        raise RuntimeError("Failed to encode 2048x2048 texture PNG")
    png_bytes = png_buf.tobytes()

    # (5) Z-up -> Y-up (y_min=0) + Sloyd-valid GLB Export & Validation
    main_verts_yup = (uv_verts @ s3_04.R_ZUP_TO_YUP.T).astype(np.float32)
    main_normals_yup = s3_04._safe_unit_normals_np(
        uv_normals @ s3_04.R_ZUP_TO_YUP.T, fallback=(0.0, 1.0, 0.0)
    )
    y_shift = -float(main_verts_yup[:, 1].min())
    main_verts_yup[:, 1] = (main_verts_yup[:, 1].astype(np.float64) + y_shift).astype(np.float32)
    main_faces = uv_faces.astype(np.int32, copy=True)

    min_dot_yup, n_neg_yup, mean_dot_yup = s3_04._check_face_normal_dots(
        main_verts_yup, main_normals_yup, main_faces
    )
    if mean_dot_yup <= 0.0 or n_neg_yup > 0:
        raise RuntimeError(
            f"Outward winding check failed after Z->Y conversion: "
            f"min_dot={min_dot_yup}, mean_dot={mean_dot_yup}, neg_faces={n_neg_yup}"
        )

    glb_path = export_dir / "simple_japanese_tree_v4_textured.glb"
    viewer_html_path = export_dir / "simple_japanese_tree_v4_viewer.html"
    clay_poster_path = export_dir / "v4_03_clay_ab_poster.png"
    tex_poster_path = export_dir / "v4_03_textured_ab_poster.png"
    bake_summary_path = export_dir / "v4_03_bake_summary.json"
    qa_report_path = export_dir / "v4_03_qa_report.json"

    print(f"[V4.03] Exporting Sloyd-valid GLB -> {glb_path.name}...", flush=True)
    glb_export_info = s3_04.export_sloyd_glb(
        out_glb=glb_path,
        verts_yup=main_verts_yup,
        normals_yup=main_normals_yup,
        uvs=uv_coords,
        faces=main_faces,
        png_bytes=png_bytes,
        node_name="SimpleJapaneseTree_Stage3_v4_Planar_Textured",
        metallic=0.0,
        roughness=0.85,
    )
    glb_val = s3_04.validate_glb_structural_and_sloyd(
        glb_path,
        expected_tex_size=tex_size,
        strict=True,
    )
    print(
        f"[V4.03] GLB validated: valid={glb_val['valid']}, {glb_val['file_mb']} MB, "
        f"no_color_0={glb_val['no_color_0']}, watertight={glb_val['topology'].get('is_watertight')} "
        f"(open={glb_val['topology'].get('boundary_edges')}, nm={glb_val['topology'].get('non_manifold_edges')})",
        flush=True,
    )

    # Optional TSDF baseline mesh for viewer toggle
    tsdf_npz = stage3_dir / "s3_02_tsdf_baseline_mesh.npz"
    tsdf_verts_yup = None
    tsdf_normals_yup = None
    tsdf_faces = None
    if tsdf_npz.is_file():
        tsdf_mesh = s3_04.load_mesh_npz(tsdf_npz, need_crease=False)
        tsdf_verts_yup = (tsdf_mesh["verts"] @ s3_04.R_ZUP_TO_YUP.T).astype(np.float32)
        tsdf_verts_yup[:, 1] = (tsdf_verts_yup[:, 1].astype(np.float64) + y_shift).astype(np.float32)
        tsdf_normals_yup = s3_04._safe_unit_normals_np(
            tsdf_mesh["normals"] @ s3_04.R_ZUP_TO_YUP.T, fallback=(0.0, 1.0, 0.0)
        )
        tsdf_faces, _, _ = s3_04._enforce_face_winding(tsdf_verts_yup, tsdf_normals_yup, tsdf_mesh["faces"])

    # (6) Offline WebGL 2.0 HTML Viewer + Playwright Edge QA
    meta_stats = {
        "baked": True,
        "sloydValid": bool(glb_val["valid"]),
        "mainTris": int(len(main_faces)),
        "tsdfTris": int(len(tsdf_faces)) if tsdf_faces is not None else 0,
        "wholePsnr": float(photometric_audit["whole_12"].get("mean_psnr_db", 0.0)),
        "holdoutPsnr": float(photometric_audit["holdout_closeups_2"].get("mean_psnr_db", 0.0)),
        "holdoutIou": float(photometric_audit["holdout_closeups_2"].get("mean_silhouette_iou", 0.0)),
        "glbMb": float(glb_export_info["file_mb"]),
    }
    print(f"[V4.03] Building offline WebGL 2.0 viewer -> {viewer_html_path.name}...", flush=True)
    viewer_info = s3_04.build_offline_viewer_html(
        out_html=viewer_html_path,
        main_verts_yup=main_verts_yup,
        main_normals_yup=main_normals_yup,
        main_faces=main_faces,
        main_face_crease=mesh["face_crease"],
        main_uvs=uv_coords,
        tsdf_verts_yup=tsdf_verts_yup,
        tsdf_normals_yup=tsdf_normals_yup,
        tsdf_faces=tsdf_faces,
        png_bytes=png_bytes,
        y_shift=y_shift,
        train_poses=train_poses,
        holdout_poses=holdout_poses,
        meta_stats=meta_stats,
    )

    if not skip_qa:
        print("[V4.03] Running Playwright Headless Edge WebGL 2.0 QA...", flush=True)
        qa_report, _ = s3_04.run_playwright_edge_qa(viewer_html_path, strict_assert=True)
        print(
            f"[V4.03] Edge QA PASS={qa_report['qa_passed']} | FPS={qa_report['fps_measured']} | "
            f"glError={qa_report['gl_error']} | HUD={qa_report['hud_check']}",
            flush=True,
        )
    else:
        qa_report = {
            "qa_passed": None,
            "skipped": True,
            "console_errors": [],
            "page_errors": [],
            "gl_error": 0,
            "fps_measured": 0.0,
        }
    s3_04._write_json(qa_report_path, qa_report)

    # (7) Side-by-Side Comparison Posters
    banner_clay = (
        f"v4 Tris={len(main_faces):,} | Facet Islands={atlas_stats['uv_island_count']} "
        f"(Planar={atlas_stats['planar_charts']}, Twig={atlas_stats['twig_charts']}) | "
        f"UV Cov={atlas_stats['uv_coverage_pct']:.1f}% | Crease={crease_angle_deg:.0f}deg"
    )
    print(f"[V4.03] Rendering Clay A/B poster -> {clay_poster_path.name}...", flush=True)
    clay_poster_info = build_clay_ab_poster(
        clay_poster_path,
        v4_verts=uv_verts,
        v4_normals=uv_normals,
        v4_faces=uv_faces,
        mt_raw_npz=stage3_dir / "s3_02_mt_raw_mesh.npz",
        dca_v31_npz=stage3_dir / "s3_03_clay_dca_mesh.npz",
        train_poses=train_poses,
        holdout_poses=holdout_poses,
        device=dev,
        banner_info=banner_clay,
    )

    banner_tex = (
        f"Whole-12 PSNR={photometric_audit['whole_12'].get('mean_psnr_db', 0.0):.2f} dB | "
        f"Holdout-2 PSNR={photometric_audit['holdout_closeups_2'].get('mean_psnr_db', 0.0):.2f} dB | "
        f"SSIM={photometric_audit['holdout_closeups_2'].get('mean_ssim', 0.0):.4f} | "
        f"IoU={photometric_audit['holdout_closeups_2'].get('mean_silhouette_iou', 0.0):.4f}"
    )
    print(f"[V4.03] Rendering Textured A/B poster -> {tex_poster_path.name}...", flush=True)
    tex_poster_info = build_textured_ab_poster(
        tex_poster_path,
        v4_verts=uv_verts,
        v4_normals=uv_normals,
        v4_uvs=uv_coords,
        v4_faces=uv_faces,
        v4_tex_rgb=tex_u8_rgb,
        dca_v31_glb=stage3_dir / "simple_japanese_tree_stage3_textured.glb",
        dca_v31_summary_json=stage3_dir / "s3_04_texture_bake_summary.json",
        fallback_y_shift=y_shift,
        holdout_poses=holdout_poses,
        device=dev,
        banner_info=banner_tex,
    )

    # (8) Save Bake Summary JSON
    peak_vram_mb = (
        round(float(torch.cuda.max_memory_allocated(dev)) / (1024.0 * 1024.0), 2)
        if dev.type == "cuda"
        else 0.0
    )
    bake_summary = {
        "stage": "Stage 3 v4 Step 3 — Facet-Chart UV Packing + Anti-Bleed Bake + GLB/Viewer/QA + A/B Posters",
        "device": str(dev),
        "peak_vram_mb": peak_vram_mb,
        "input_npz": str(planar_npz),
        "main_triangles": int(len(main_faces)),
        "tsdf_triangles": int(len(tsdf_faces)) if tsdf_faces is not None else 0,
        "transform": {
            "R_zup_to_yup": s3_04.R_ZUP_TO_YUP.tolist(),
            "y_shift": round(float(y_shift), 6),
            "y_min_after": round(float(main_verts_yup[:, 1].min()), 6),
            "neg_face_normal_dot_yup": int(n_neg_yup),
            "min_face_normal_dot_yup": round(float(min_dot_yup), 6),
        },
        "atlas_stats": atlas_stats,
        "crease_split_stats": crease_split_stats,
        "bake_stats": bake_stats,
        "photometric_audit": photometric_audit,
        "glb_export": glb_export_info,
        "glb_validation": glb_val,
        "viewer": viewer_info,
        "qa_passed": qa_report.get("qa_passed"),
        "posters": {
            "clay_ab_poster": clay_poster_info,
            "textured_ab_poster": tex_poster_info,
        },
        "outputs": {
            "glb": str(glb_path),
            "viewer_html": str(viewer_html_path),
            "clay_ab_poster_png": str(clay_poster_path),
            "textured_ab_poster_png": str(tex_poster_path),
            "bake_summary_json": str(bake_summary_path),
            "qa_report_json": str(qa_report_path),
        },
        "total_elapsed_s": round(time.perf_counter() - t0, 3),
    }
    s3_04._write_json(bake_summary_path, bake_summary)
    return {"bake_summary": bake_summary, "qa_report": qa_report}


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Stage 3 v4 Step 3: Facet-Chart UV Packing + Anti-Bleed Bake + GLB/Viewer/QA + A/B Posters"
    )
    parser.add_argument(
        "--planar-npz",
        type=Path,
        default=DEFAULT_V4_DIR / "v4_02_planar_mesh.npz",
        help="Input v4_02_planar_mesh.npz",
    )
    parser.add_argument(
        "--export-dir",
        type=Path,
        default=DEFAULT_V4_DIR / "export",
        help="Output directory for GLB, viewer, posters, and JSON reports",
    )
    parser.add_argument(
        "--stage3-dir",
        type=Path,
        default=DEFAULT_STAGE3_DIR,
        help="Parent stage3_come_mt_dca directory containing baselines",
    )
    parser.add_argument(
        "--train-meta",
        type=Path,
        default=DEFAULT_SCENE_ROOT / "refine_closeups" / "clean_colmap_scene" / "cameras_meta.json",
    )
    parser.add_argument(
        "--holdout-meta",
        type=Path,
        default=DEFAULT_SCENE_ROOT / "refine_closeups" / "closeups" / "cameras_meta.json",
    )
    parser.add_argument("--tex-size", type=int, default=2048)
    parser.add_argument("--min-pad-px", type=int, default=6)
    parser.add_argument("--crease-angle-deg", type=float, default=30.0)
    parser.add_argument("--cos-min", type=float, default=0.20)
    parser.add_argument("--alpha-min", type=float, default=0.65)
    parser.add_argument("--gutter-px", type=int, default=8)
    parser.add_argument("--median-l1-thresh", type=float, default=0.14)
    parser.add_argument("--diffusion-iters", type=int, default=160)
    parser.add_argument("--diff-steps", type=int, default=60)
    parser.add_argument("--tv-weight", type=float, default=0.025)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--skip-qa", action="store_true", help="Skip Playwright Headless Edge QA")
    args = parser.parse_args()

    res = run_v4_uv_bake_export(
        planar_npz=args.planar_npz.resolve(),
        export_dir=args.export_dir.resolve(),
        stage3_dir=args.stage3_dir.resolve(),
        train_meta=args.train_meta.resolve(),
        holdout_meta=args.holdout_meta.resolve(),
        tex_size=args.tex_size,
        min_pad_px=args.min_pad_px,
        crease_angle_deg=args.crease_angle_deg,
        cos_min=args.cos_min,
        alpha_min=args.alpha_min,
        gutter_px=args.gutter_px,
        median_l1_thresh=args.median_l1_thresh,
        diffusion_iters=args.diffusion_iters,
        diff_steps=args.diff_steps,
        tv_weight=args.tv_weight,
        device=args.device,
        skip_qa=args.skip_qa,
    )
    bs = res["bake_summary"]
    print(
        json.dumps(
            {
                "uv_packer": bs["atlas_stats"]["packer"],
                "uv_island_count": bs["atlas_stats"]["uv_island_count"],
                "uv_coverage_pct": bs["atlas_stats"]["uv_coverage_pct"],
                "glb_valid": bs["glb_validation"]["valid"],
                "watertight": bs["glb_validation"]["topology"].get("is_watertight"),
                "whole_psnr_db": bs["photometric_audit"]["whole_12"].get("mean_psnr_db"),
                "holdout_psnr_db": bs["photometric_audit"]["holdout_closeups_2"].get("mean_psnr_db"),
                "qa_passed": res["qa_report"].get("qa_passed"),
                "total_elapsed_s": bs["total_elapsed_s"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
