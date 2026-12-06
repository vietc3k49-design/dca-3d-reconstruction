#!/usr/bin/env python3
"""
Exp 1B: Marching Tetrahedra Surface Extraction (with conservative anti-pinhole-tunnel guard)
and Bijective 3DGS <-> Mesh + 2D RGB-Modulated Paper 3 DCA Optimization.

Read-only dependencies:
  - ../s3_02_extract_mt_vs_tsdf.py
  - ../s3_03_paper3_dca_clay.py
  - ./exp1_bijection_rgb.py
"""

from __future__ import annotations

import gc
import inspect
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
STAGE3_DIR = SCRIPT_DIR.parent

for _p in (str(SCRIPT_DIR), str(STAGE3_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    import exp1_bijection_rgb  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - parallel creation by W2-1
    exp1_bijection_rgb = None  # type: ignore[assignment]

try:
    import s3_02_extract_mt_vs_tsdf as _default_s3_02  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover
    _default_s3_02 = None  # type: ignore[assignment]

try:
    import s3_03_paper3_dca_clay as _default_s3_03  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover
    _default_s3_03 = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------


def _to_np_f32(x: Any) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return np.ascontiguousarray(x.detach().cpu().numpy(), dtype=np.float32)
    return np.ascontiguousarray(np.asarray(x), dtype=np.float32)


def _to_np_bool(x: Any) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return np.ascontiguousarray(x.detach().cpu().numpy(), dtype=bool)
    return np.ascontiguousarray(np.asarray(x), dtype=bool)


def _to_vertex_scalar_np(
    arr: Any,
    faces: np.ndarray,
    n_verts: int,
    default: float = 1.0,
) -> np.ndarray:
    """Convert a per-vertex (V,) or per-face (F,) scalar signal to a finite (V,) float32 array."""
    v = _to_np_f32(arr).reshape(-1)
    if len(v) == n_verts:
        return np.nan_to_num(v, nan=default, posinf=default, neginf=default).astype(np.float32)
    if len(v) == len(faces) and len(faces) > 0:
        v_clean = np.nan_to_num(v, nan=default, posinf=default, neginf=default)
        acc = np.zeros((n_verts,), dtype=np.float64)
        cnt = np.zeros((n_verts,), dtype=np.float64)
        for k in range(3):
            vk = faces[:, k]
            np.add.at(acc, vk, v_clean)
            np.add.at(cnt, vk, 1.0)
        return np.where(cnt > 0.5, acc / np.maximum(cnt, 1.0), default).astype(np.float32)
    return np.full((n_verts,), float(default), dtype=np.float32)


@torch.no_grad()
def _eval_hull_empty_counts_gpu(
    pts_np: np.ndarray,
    evaluator: Any,
    chunk_size: int = 32_768,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute exact `(whole_empty, close_empty)` counts per query point using the
    evaluator's 18-view Alpha-Hull parameters (without modifying evaluator state).
    """
    m = int(len(pts_np))
    if m == 0:
        return np.empty((0,), dtype=np.int16), np.empty((0,), dtype=np.int16)

    whole_out = np.zeros((m,), dtype=np.int16)
    close_out = np.zeros((m,), dtype=np.int16)
    dev = evaluator.device
    step = max(1024, int(chunk_size))

    for b0 in range(0, m, step):
        b1 = min(m, b0 + step)
        pts_t = torch.from_numpy(np.ascontiguousarray(pts_np[b0:b1], dtype=np.float32)).to(
            dev, dtype=torch.float32
        )
        bn = int(pts_t.shape[0])
        close_empty = torch.zeros((bn,), dtype=torch.int16, device=dev)
        whole_empty = torch.zeros((bn,), dtype=torch.int16, device=dev)

        for vi in range(int(evaluator.n_views)):
            W_v, H_v = evaluator.WH[vi]
            fx, fy, cx, cy = [float(x) for x in evaluator.K_np[vi]]
            pc = pts_t @ evaluator.R_t[vi].T + evaluator.t_t[vi][None, :]
            zv = pc[:, 2]
            iz = 1.0 / zv.clamp(min=1e-4)
            u = fx * (pc[:, 0] * iz) + cx
            v = fy * (pc[:, 1] * iz) + cy
            in_b = (zv > 1e-3) & (u >= 0.0) & (u < float(W_v)) & (v >= 0.0) & (v < float(H_v))
            if not torch.any(in_b):
                continue
            idx_in = torch.nonzero(in_b, as_tuple=False).squeeze(-1)
            un = u[idx_in].floor().long().clamp(0, W_v - 1)
            vn = v[idx_in].floor().long().clamp(0, H_v - 1)
            a_dil = evaluator.alphas_dil[vi][vn, un]
            thr = (
                float(evaluator.closeup_carve_thresh)
                if bool(evaluator.is_closeup[vi])
                else float(evaluator.alpha_carve_thresh)
            )
            is_emp = a_dil < thr
            if torch.any(is_emp):
                emp_idx = idx_in[is_emp]
                if bool(evaluator.is_closeup[vi]):
                    close_empty[emp_idx] += 1
                else:
                    whole_empty[emp_idx] += 1

        whole_out[b0:b1] = whole_empty.cpu().numpy()
        close_out[b0:b1] = close_empty.cpu().numpy()
        del pts_t, close_empty, whole_empty

    return whole_out, close_out


def _heal_isolated_pinhole_tunnels(
    del_verts: np.ndarray,
    tets: np.ndarray,
    o_verts: np.ndarray,
    carved_verts: np.ndarray,
    evaluator: Any,
    n_delaunay_verts: int,
    base_clip_z: float,
    tau: float = 0.50,
    min_inside_nbr_frac: float = 0.75,
    min_o_raw: float = 0.45,
) -> int:
    """
    Conservative anti-pinhole-tunnel guard (in-place on `o_verts`, `carved_verts`):
      - Restricted strictly to Delaunay surface vertices `< n_delaunay_verts`
        with `z >= base_clip_z` (never touches empty-space scaffold or base clip).
      - Un-carves ONLY isolated 1-view pinhole tunnels where:
          1) `whole_empty == 1` and `close_empty == 0`
             (strictly preserves `close_empty >= 1` and `whole_empty >= 2` canopy gaps),
          2) `>= 75%` of unique incident tet neighbors are inside (`o_verts >= tau`),
          3) `o_raw >= 0.45`.
    Returns number of pinhole vertices healed.
    """
    n_v = int(len(del_verts))
    n_del = min(int(n_delaunay_verts), n_v)
    if n_del <= 0 or len(tets) == 0:
        return 0

    cand_mask = carved_verts[:n_del] & (del_verts[:n_del, 2] >= float(base_clip_z))
    cand_idx = np.flatnonzero(cand_mask)
    if len(cand_idx) == 0:
        return 0

    # (1) Check exact per-view empty counts: require whole_empty == 1 and close_empty == 0
    whole_emp, close_emp = _eval_hull_empty_counts_gpu(del_verts[cand_idx], evaluator)
    one_view_sel = (whole_emp == 1) & (close_emp == 0)
    cand_1v = cand_idx[one_view_sel]
    if len(cand_1v) == 0:
        return 0

    # (2) Compute unique incident tet-neighbor inside fraction for `cand_1v`
    is_cand = np.zeros((n_v,), dtype=bool)
    is_cand[cand_1v] = True
    inside = o_verts >= float(tau)

    u_parts: list[np.ndarray] = []
    v_parts: list[np.ndarray] = []
    for a, b in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)):
        ua = tets[:, a]
        vb = tets[:, b]
        touch = is_cand[ua] | is_cand[vb]
        if np.any(touch):
            u_parts.append(ua[touch])
            v_parts.append(vb[touch])

    if not u_parts:
        return 0

    eu = np.concatenate(u_parts, axis=0)
    ev = np.concatenate(v_parts, axis=0)
    lo_e = np.minimum(eu, ev).astype(np.int64)
    hi_e = np.maximum(eu, ev).astype(np.int64)
    uniq_k = np.unique(lo_e * int(n_v) + hi_e)
    uu = (uniq_k // int(n_v)).astype(np.int32)
    vv = (uniq_k % int(n_v)).astype(np.int32)

    deg_tot = np.zeros((n_v,), dtype=np.int32)
    deg_in = np.zeros((n_v,), dtype=np.int32)
    np.add.at(deg_tot, uu, 1)
    np.add.at(deg_tot, vv, 1)
    np.add.at(deg_in, uu, inside[vv].astype(np.int32))
    np.add.at(deg_in, vv, inside[uu].astype(np.int32))

    c_tot = deg_tot[cand_1v]
    c_in = deg_in[cand_1v]
    nbr_ok = (c_tot > 0) & ((c_in.astype(np.float32) / np.maximum(c_tot, 1).astype(np.float32)) >= float(min_inside_nbr_frac))
    cand_nbr = cand_1v[nbr_ok]
    if len(cand_nbr) == 0:
        return 0

    # (3) Require raw 3D Gaussian opacity o_raw >= 0.45
    o_raw = evaluator.evaluate_raw_only(np.ascontiguousarray(del_verts[cand_nbr], dtype=np.float32))
    heal_sel = o_raw >= float(min_o_raw)
    healed_idx = cand_nbr[heal_sel]
    if len(healed_idx) == 0:
        return 0

    o_raw_healed = o_raw[heal_sel].astype(np.float32)
    o_unc = evaluator.evaluate_uncarved_occupancy(
        np.ascontiguousarray(del_verts[healed_idx], dtype=np.float32)
    ).astype(np.float32)

    carved_verts[healed_idx] = False
    # Ensure healed pinhole vertices cross strictly inside tau while preserving strong solid occupancy
    o_verts[healed_idx] = np.maximum(
        np.maximum(o_unc, o_raw_healed),
        np.float32(max(float(tau) + 0.02, 0.52)),
    )
    return int(len(healed_idx))


def _build_evaluator(
    s3_02_mod: Any,
    xyz_act: np.ndarray,
    scales_act: np.ndarray,
    quats_act: np.ndarray,
    opac_act: np.ndarray,
    views_18: dict[str, Any],
    refined_depths_18: list[torch.Tensor],
    pred_alphas_18: list[torch.Tensor],
    device: torch.device,
    scene_diag: float,
    tau: float,
    base_clip_z: float,
) -> Any:
    """Instantiate `OpacityHullFieldEvaluator` matching its exact signature in `s3_02_mod`."""
    sig_params = set(inspect.signature(s3_02_mod.OpacityHullFieldEvaluator.__init__).parameters.keys())
    kwargs: dict[str, Any] = {
        "xyz_act": xyz_act,
        "scales_act": scales_act,
        "quats_act": quats_act,
        "opac_act": opac_act,
        "views": views_18,
        "device": device,
        "knn_k": 24,
        "batch_size": 32_768,
        "alpha_carve_thresh": 0.04,
        "closeup_carve_thresh": 0.05,
        "whole_carve_min_views": 1,
        "scene_diag": scene_diag,
        "tau": tau,
        "base_clip_z": float(base_clip_z),
    }
    if "solid_depths" in sig_params:
        kwargs["solid_depths"] = refined_depths_18
    elif "depths_list" in sig_params:
        kwargs["depths_list"] = refined_depths_18
    if "solid_alphas" in sig_params:
        kwargs["solid_alphas"] = pred_alphas_18
    if "solid_depth_consensus" in sig_params:
        kwargs["solid_depth_consensus"] = False
    return s3_02_mod.OpacityHullFieldEvaluator(**kwargs)


# ---------------------------------------------------------------------------
# Public Function 1: Exp 1B MT Extraction
# ---------------------------------------------------------------------------


def extract_exp1b_rgb_mt(
    come_splats: dict[str, Any],
    views_18: dict[str, Any],
    refined_depths_18: list[torch.Tensor],
    pred_alphas_18: list[torch.Tensor],
    s3_02_mod: Any,
    device: torch.device,
    out_npz: Path,
    base_clip_z: float = 0.03324,
) -> dict[str, Any]:
    """
    Extract Exp 1B watertight Marching Tetrahedra surface from refined 18-view depths
    with a conservative 1-view anti-pinhole-tunnel guard on Delaunay surface vertices.
    """
    t0 = time.perf_counter()
    if s3_02_mod is None:
        s3_02_mod = _default_s3_02
    if s3_02_mod is None:
        raise RuntimeError("s3_02_extract_mt_vs_tsdf module is required.")

    dev = torch.device(device)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)

    tau = 0.50
    min_opac = 0.08
    resolved_base_clip_z = float(base_clip_z)

    act_mask = come_splats["opac"] >= min_opac
    if int(np.sum(act_mask)) < 16:
        act_mask = np.ones(len(come_splats["xyz"]), dtype=bool)

    xyz_act = np.ascontiguousarray(come_splats["xyz"][act_mask], dtype=np.float32)
    scales_act = np.ascontiguousarray(come_splats["scales"][act_mask], dtype=np.float32)
    quats_act = np.ascontiguousarray(come_splats["quats_wxyz"][act_mask], dtype=np.float32)
    opac_act = np.ascontiguousarray(come_splats["opac"][act_mask], dtype=np.float32)

    bbox_diag = max(float(np.linalg.norm(xyz_act.max(axis=0) - xyz_act.min(axis=0))), 1e-4)
    lo_pct = np.percentile(xyz_act, 0.05, axis=0).astype(np.float64)
    hi_pct = np.percentile(xyz_act, 99.95, axis=0).astype(np.float64)
    scene_diag = max(float(np.linalg.norm(hi_pct - lo_pct)), 1e-4)

    evaluator = _build_evaluator(
        s3_02_mod=s3_02_mod,
        xyz_act=xyz_act,
        scales_act=scales_act,
        quats_act=quats_act,
        opac_act=opac_act,
        views_18=views_18,
        refined_depths_18=refined_depths_18,
        pred_alphas_18=pred_alphas_18,
        device=dev,
        scene_diag=scene_diag,
        tau=tau,
        base_clip_z=resolved_base_clip_z,
    )

    try:
        # (1) Adaptive Delaunay vertices + Empty-Space/Interior Steiner Scaffold + Base Steiner Grid
        del_verts_base, sample_stats = s3_02_mod.build_adaptive_delaunay_vertices(
            xyz_act,
            scales_act,
            quats_act,
            target_min=65_000,
            target_max=110_000,
        )
        surf_verts = del_verts_base[:-8]
        b0 = del_verts_base[-8:].min(axis=0)
        b1 = del_verts_base[-8:].max(axis=0)

        near_empty_pts, outer_shell_pts, interior_solid_pts, scaffold_stats = (
            s3_02_mod.build_empty_space_steiner_scaffold(
                b0=b0,
                b1=b1,
                evaluator=evaluator,
                grid_res=64,
                min_dist_cells=0.8,
                max_dist_cells=6.0,
                max_near_pts=45_000,
                outer_shell_pts=2_000,
                max_interior_pts=8_000,
            )
        )

        # Horizontal exterior Steiner grid just below base_clip_z for clean flat base cap
        base_steiner_pts = np.empty((0, 3), dtype=np.float32)
        sh_cell = max(float(sample_stats["spatial_hash_cell"]), 1e-4 * scene_diag)
        z_span = max(float(xyz_act[:, 2].max() - xyz_act[:, 2].min()), 1e-4)
        base_foot = xyz_act[xyz_act[:, 2] <= resolved_base_clip_z + 0.03 * z_span]
        if len(base_foot) < 8:
            base_foot = xyz_act[xyz_act[:, 2] <= float(np.percentile(xyz_act[:, 2], 5.0))]
        xy_margin = max(2.0 * sh_cell, 0.02 * scene_diag)
        x_lo = max(float(b0[0]) + 1e-4, float(base_foot[:, 0].min()) - xy_margin)
        x_hi = min(float(b1[0]) - 1e-4, float(base_foot[:, 0].max()) + xy_margin)
        y_lo = max(float(b0[1]) + 1e-4, float(base_foot[:, 1].min()) - xy_margin)
        y_hi = min(float(b1[1]) - 1e-4, float(base_foot[:, 1].max()) + xy_margin)
        if x_hi > x_lo and y_hi > y_lo:
            step_xy = max(sh_cell, 0.005 * scene_diag)
            nx_b = int(np.clip(round((x_hi - x_lo) / step_xy) + 1, 12, 48))
            ny_b = int(np.clip(round((y_hi - y_lo) / step_xy) + 1, 12, 48))
            gx_b, gy_b = np.meshgrid(
                np.linspace(x_lo, x_hi, nx_b, dtype=np.float32),
                np.linspace(y_lo, y_hi, ny_b, dtype=np.float32),
                indexing="ij",
            )
            z_plane = max(float(b0[2]) + 1e-4, resolved_base_clip_z - 0.5 * sh_cell)
            rng_b = np.random.default_rng(1337)
            jit_xy = rng_b.uniform(-1e-4 * sh_cell, 1e-4 * sh_cell, size=(nx_b * ny_b, 2)).astype(np.float32)
            jit_z = rng_b.uniform(-1e-4 * sh_cell, 1e-4 * sh_cell, size=(nx_b * ny_b,)).astype(np.float32)
            z_vals = np.minimum(
                np.full((nx_b * ny_b,), z_plane, dtype=np.float32) + jit_z,
                np.float32(resolved_base_clip_z - 1e-5),
            )
            base_steiner_pts = np.column_stack(
                [gx_b.ravel() + jit_xy[:, 0], gy_b.ravel() + jit_xy[:, 1], z_vals]
            ).astype(np.float32)

        n_delaunay_verts = int(len(surf_verts))
        n_interior = int(len(interior_solid_pts))
        n_near = int(len(near_empty_pts))
        n_base_steiner = int(len(base_steiner_pts))
        n_bbox_face = int(scaffold_stats["scaffold_bbox_face_pts"])

        del_verts = np.ascontiguousarray(
            np.concatenate(
                [surf_verts, interior_solid_pts, near_empty_pts, base_steiner_pts, outer_shell_pts],
                axis=0,
            ),
            dtype=np.float32,
        )
        tets = s3_02_mod.build_positively_oriented_tets(del_verts)

        # (2) Evaluate O(x) + 18-View Alpha-Hull carving on all Delaunay vertices
        o_verts, carved_verts, vert_carve_stats = evaluator.evaluate(del_verts, return_details=True)
        bbox_face_start = n_delaunay_verts + n_interior + n_near + n_base_steiner
        bbox_face_end = bbox_face_start + n_bbox_face
        o_verts[bbox_face_start:bbox_face_end] = 0.0
        carved_verts[bbox_face_start:bbox_face_end] = True
        vert_carve_stats["carved_total"] = int(np.sum(carved_verts))

        # (2.5) Conservative anti-pinhole-tunnel guard (strictly on Delaunay verts < n_delaunay_verts & z >= base_clip_z)
        pinholes_healed = _heal_isolated_pinhole_tunnels(
            del_verts=del_verts,
            tets=tets,
            o_verts=o_verts,
            carved_verts=carved_verts,
            evaluator=evaluator,
            n_delaunay_verts=n_delaunay_verts,
            base_clip_z=resolved_base_clip_z,
            tau=tau,
            min_inside_nbr_frac=0.75,
            min_o_raw=0.45,
        )
        vert_carve_stats["carved_total"] = int(np.sum(carved_verts))

        # (3) Watertight bridging-tet Steiner refinement
        del_verts, tets, o_verts, carved_verts, vert_carve_stats, refine_stats = (
            s3_02_mod.refine_bridging_tets_with_steiner(
                del_verts=del_verts,
                tets=tets,
                o_verts=o_verts,
                carved_verts=carved_verts,
                vert_carve_stats=vert_carve_stats,
                evaluator=evaluator,
                tau=tau,
                bbox_diag=bbox_diag,
                spatial_hash_cell=float(sample_stats["spatial_hash_cell"]),
                max_iters=2,
                bridge_edge_diag_frac=0.055,
                bridge_centroid_opac_thresh=0.25,
            )
        )

        # (4) Delaunay topological cavity fill & isolated inside-speck cleanup
        cavity_stats = s3_02_mod.fill_delaunay_cavities_and_drop_specks(
            tets=tets,
            o_verts=o_verts,
            carved_verts=carved_verts,
            tau=tau,
            bbox_face_start=bbox_face_start,
            bbox_face_end=bbox_face_end,
            min_inside_component_verts=4,
        )
        vert_carve_stats["carved_total"] = int(np.sum(carved_verts))

        # (5) Marching Tetrahedra + 6-step binary search
        verts, faces, mt_stats = s3_02_mod.run_marching_tetrahedra_with_binary_search(
            del_verts=del_verts,
            tets=tets,
            o_verts=o_verts,
            carved_verts=carved_verts,
            evaluator=evaluator,
            tau=tau,
            bs_steps=6,
        )
    finally:
        evaluator.release()

    # (6) Dust filtering, outward orientation, compaction
    verts, faces, dust_stats = s3_02_mod.filter_dust_components(verts, faces, min_face_ratio=0.0005)
    faces, orient_stats = s3_02_mod.orient_faces_outward(
        verts=verts,
        faces=faces,
        views=views_18,
        device=dev,
        depths_list=refined_depths_18,
    )
    verts, faces = s3_02_mod.compact_mesh(verts, faces)

    topo = s3_02_mod.compute_mesh_topology_metrics(verts, faces)
    if (
        int(topo["open_edges"]) != 0
        or int(topo["non_manifold_edges"]) != 0
        or int(topo["n_components"]) != 1
    ):
        raise AssertionError(
            f"Exp 1B MT topology verification failed: open_edges={topo['open_edges']}, "
            f"non_manifold_edges={topo['non_manifold_edges']}, n_components={topo['n_components']}"
        )

    out_path = Path(out_npz)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        verts=np.ascontiguousarray(verts, dtype=np.float32),
        faces=np.ascontiguousarray(faces, dtype=np.int32),
        z_base=np.float32(resolved_base_clip_z),
    )

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        peak_vram_mb = round(float(torch.cuda.max_memory_allocated(dev)) / (1024.0 * 1024.0), 2)
        torch.cuda.empty_cache()
    else:
        peak_vram_mb = 0.0

    elapsed_s = time.perf_counter() - t0
    return {
        "V": int(topo["V"]),
        "F": int(topo["F"]),
        "open_edges": int(topo["open_edges"]),
        "non_manifold_edges": int(topo["non_manifold_edges"]),
        "n_components": int(topo["n_components"]),
        "watertight": bool(topo["watertight"]),
        "euler_characteristic": int(topo["euler_characteristic"]),
        "genus_est": float(topo["genus_est"]),
        "pinholes_healed": int(pinholes_healed),
        "z_base": round(resolved_base_clip_z, 6),
        "runtime_s": round(float(elapsed_s), 3),
        "peak_vram_mb": peak_vram_mb,
        "refine_stats": refine_stats,
        "cavity_stats": cavity_stats,
        "mt_stats": mt_stats,
        "dust_stats": dust_stats,
        "orient_stats": orient_stats,
        "out_npz": str(out_path),
    }


# ---------------------------------------------------------------------------
# Public Function 2: Bijective + 2D RGB Paper 3 DCA Optimization
# ---------------------------------------------------------------------------


def _compute_euler_and_genus(
    verts: np.ndarray,
    faces: np.ndarray,
    s3_03_mod: Any,
) -> tuple[int, int, float]:
    n_v = int(len(verts))
    n_f = int(len(faces))
    if n_v == 0 or n_f == 0:
        return 0, 0, 0.0
    all_e = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    u = np.minimum(all_e[:, 0], all_e[:, 1]).astype(np.int64)
    v = np.maximum(all_e[:, 0], all_e[:, 1]).astype(np.int64)
    keys = u * max(n_v, 1) + v
    n_edges = int(len(np.unique(keys)))
    n_comp, _ = s3_03_mod._compute_face_components(faces, n_v)
    euler = int(n_v - n_edges + n_f)
    genus_est = round(float(2 * int(n_comp) - euler) / 2.0, 2)
    return int(n_comp), euler, genus_est


@torch.no_grad()
def _apply_bidirectional_vertex_correction_gpu(
    V_opt_t: torch.Tensor,
    V_orig_t: torch.Tensor,
    F_t: torch.Tensor,
    faces_np: np.ndarray,
    bidir: dict[str, Any],
    v_loc_len_t: torch.Tensor,
    z_base: float,
    n_orig_t: torch.Tensor,
    area_orig_t: torch.Tensor,
    s3_03_mod: Any,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """
    Foldover-safe bidirectional vertex correction:
      - Pulls low-support (`rev_opac_support < 0.6`) or drifting (`rev_euc_dist > median`)
        faces' incident vertices toward `rev_anchor_pos`.
      - Applies `-vert_depth_pull` weighted by normalized `depth_err_abs`.
      - Locks base cap vertices (`z <= z_base + 1e-3`).
      - Clamps displacement `<= 0.30 * local_edge_len` and guards with
        `_apply_foldover_safe_displacement_gpu` (`min_dot=0.40`, 0 flips).
    """
    dev = V_opt_t.device
    n_verts = int(V_opt_t.shape[0])
    n_faces = int(F_t.shape[0])

    rev_opac_f = _to_np_f32(bidir["rev_opac_support"]).reshape(-1)
    rev_euc_f = _to_np_f32(bidir["rev_euc_dist"]).reshape(-1)
    rev_anchor_f = _to_np_f32(bidir["rev_anchor_pos"]).reshape(n_faces, 3)

    finite_anchor = np.all(np.isfinite(rev_anchor_f), axis=1) & np.isfinite(rev_euc_f) & np.isfinite(rev_opac_f)
    if np.any(finite_anchor):
        med_euc = max(float(np.median(rev_euc_f[finite_anchor])), 1e-6)
    else:
        med_euc = 1e-3

    low_sup = rev_opac_f < 0.60
    drifting = rev_euc_f > med_euc
    active_f = finite_anchor & (low_sup | drifting)

    w_low = np.clip((0.60 - rev_opac_f) / 0.60, 0.0, 1.0)
    w_drift = np.clip((rev_euc_f - med_euc) / max(med_euc, 1e-6), 0.0, 1.0)
    w_face_pull = (np.maximum(w_low, w_drift) * active_f.astype(np.float32)).astype(np.float32)

    dV_anchor = torch.zeros_like(V_opt_t)
    if np.any(w_face_pull > 1e-6):
        wf_t = torch.from_numpy(w_face_pull).to(dev)
        anch_t = torch.from_numpy(np.nan_to_num(rev_anchor_f, nan=0.0, posinf=0.0, neginf=0.0)).to(dev)
        anch_acc = torch.zeros_like(V_opt_t)
        w_acc = torch.zeros((n_verts,), dtype=torch.float32, device=dev)
        cnt_acc = torch.zeros((n_verts,), dtype=torch.float32, device=dev)
        ones_f = (wf_t > 1e-6).to(torch.float32)
        for k in range(3):
            vk = F_t[:, k]
            anch_acc.index_add_(0, vk, wf_t[:, None] * anch_t)
            w_acc.index_add_(0, vk, wf_t)
            cnt_acc.index_add_(0, vk, ones_f)
        has_anch = w_acc > 1e-6
        if torch.any(has_anch):
            target_pos = torch.where(
                has_anch[:, None],
                anch_acc / w_acc.clamp(min=1e-6)[:, None],
                V_opt_t,
            )
            mean_w = (w_acc / cnt_acc.clamp(min=1.0)).clamp(0.0, 1.0)
            dV_anchor = (0.28 * mean_w[:, None]) * (target_pos - V_opt_t)
        del wf_t, anch_t, anch_acc, w_acc, cnt_acc, ones_f

    # Depth pull: `-vert_depth_pull` weighted by normalized `depth_err_abs`
    v_dp_np = _to_np_f32(bidir["vert_depth_pull"])
    if v_dp_np.shape != (n_verts, 3):
        v_dp_np = np.zeros((n_verts, 3), dtype=np.float32)
    v_dp_np = np.nan_to_num(v_dp_np, nan=0.0, posinf=0.0, neginf=0.0)
    derr_v_np = _to_vertex_scalar_np(bidir["depth_err_abs"], faces_np, n_verts, default=0.0)
    derr_pos = derr_v_np[derr_v_np > 1e-6]
    derr_scale = max(float(np.median(derr_pos)) * 2.0, 1e-4) if len(derr_pos) > 0 else 1.0
    w_derr_np = np.clip(derr_v_np / derr_scale, 0.0, 1.0).astype(np.float32)

    v_dp_t = torch.from_numpy(v_dp_np).to(dev)
    w_derr_t = torch.from_numpy(w_derr_np).to(dev)
    dV_depth = -0.30 * w_derr_t[:, None] * v_dp_t

    dV_total = torch.nan_to_num(dV_anchor + dV_depth, nan=0.0, posinf=0.0, neginf=0.0)

    # Lock base cap vertices (`z <= z_base + 1e-3`)
    base_lock = (V_opt_t[:, 2] <= float(z_base) + 1e-3) | (V_orig_t[:, 2] <= float(z_base) + 1e-3)
    dV_total = torch.where(base_lock[:, None], torch.zeros_like(dV_total), dV_total)

    # Clamp displacement <= 0.30 * local_edge_len
    max_step = (0.30 * v_loc_len_t).clamp(min=0.0)[:, None]
    dn = dV_total.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    dV_total = dV_total * torch.minimum(torch.ones_like(dn), max_step / dn)

    n_opt_t, area_opt_t = s3_03_mod._compute_face_normals_and_areas_gpu(V_opt_t, F_t)
    V_corr_t, dV_applied, n_flips = s3_03_mod._apply_foldover_safe_displacement_gpu(
        V_base=V_opt_t,
        dV_init=dV_total,
        faces=F_t,
        n_old=n_opt_t,
        area_old=area_opt_t,
        min_dot=0.40,
        min_area_ratio=0.12,
        damp_factor=0.25,
        max_rounds=6,
        n_ref=n_orig_t,
        area_ref=area_orig_t,
    )
    if int(n_flips) != 0:
        raise AssertionError(f"Bidirectional vertex correction caused {n_flips} face flips.")

    disp_norm = dV_applied.norm(dim=-1)
    stats = {
        "active_anchor_faces": int(np.count_nonzero(active_f)),
        "mean_disp_world": round(float(disp_norm.mean().item()), 6),
        "max_disp_world": round(float(disp_norm.max().item()), 6),
        "n_flips": int(n_flips),
    }
    del dV_anchor, v_dp_t, w_derr_t, dV_depth, dV_total, n_opt_t, area_opt_t, dV_applied, disp_norm
    return V_corr_t, stats


def run_bijective_rgb_dca(
    verts_in: np.ndarray,
    faces_in: np.ndarray,
    come_splats: dict[str, Any],
    views_18: dict[str, Any],
    depths_3dgs: list[torch.Tensor],
    z_base: float,
    s3_03_mod: Any,
    biject_mod: Any,
    device: torch.device,
    out_npz: Path,
    n_bijective_rounds: int = 2,
) -> dict[str, Any]:
    """
    Run outer bijective `3DGS <-> Mesh` + 2D RGB-modulated Paper 3 DCA optimization cycles,
    snap base cap cleanly to `z_base`, verify 0/0 watertightness & 0 flips, and save NPZ.
    """
    t0 = time.perf_counter()
    if s3_03_mod is None:
        s3_03_mod = _default_s3_03
    if biject_mod is None:
        biject_mod = exp1_bijection_rgb
    if s3_03_mod is None:
        raise RuntimeError("s3_03_paper3_dca_clay module is required.")
    if biject_mod is None:
        raise RuntimeError("exp1_bijection_rgb module is required.")

    dev = torch.device(device)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)

    verts_orig = np.ascontiguousarray(verts_in, dtype=np.float32)
    faces = np.ascontiguousarray(faces_in, dtype=np.int32)
    n_verts = int(len(verts_orig))
    n_faces = int(len(faces))
    if n_verts == 0 or n_faces == 0:
        raise ValueError("Input mesh to run_bijective_rgb_dca is empty.")

    edges, fa_pairs, boundary_verts, topo_in = s3_03_mod._extract_edge_topology(faces, n_verts)
    M_cnt = int(len(edges))
    f_plus_np = fa_pairs[:, 0].astype(np.int32) if M_cnt > 0 else np.zeros((0,), dtype=np.int32)
    f_minus_np = fa_pairs[:, 1].astype(np.int32) if M_cnt > 0 else np.zeros((0,), dtype=np.int32)

    splat_xyz = np.ascontiguousarray(come_splats["xyz"], dtype=np.float32)
    if "conf_tilde" in come_splats:
        splat_conf = np.ascontiguousarray(come_splats["conf_tilde"], dtype=np.float32).reshape(-1)
    elif "opac" in come_splats:
        splat_conf = np.ascontiguousarray(come_splats["opac"], dtype=np.float32).reshape(-1)
    else:
        splat_conf = np.ones((len(splat_xyz),), dtype=np.float32)
    splat_scales = (
        np.ascontiguousarray(come_splats["scales"], dtype=np.float32)
        if "scales" in come_splats and come_splats["scales"] is not None
        else None
    )

    V_orig_t = torch.from_numpy(verts_orig.copy()).to(dev)
    F_t = torch.from_numpy(faces.astype(np.int64)).to(dev)
    fp_t = (
        torch.from_numpy(f_plus_np.astype(np.int64)).to(dev)
        if M_cnt > 0
        else torch.zeros((0,), dtype=torch.long, device=dev)
    )
    fm_t = (
        torch.from_numpy(f_minus_np.astype(np.int64)).to(dev)
        if M_cnt > 0
        else torch.zeros((0,), dtype=torch.long, device=dev)
    )
    n_orig_t, area_orig_t = s3_03_mod._compute_face_normals_and_areas_gpu(V_orig_t, F_t)
    n_orig_np = n_orig_t.cpu().numpy().astype(np.float32)
    area_orig_np = area_orig_t.cpu().numpy().astype(np.float32)

    verts_cur = verts_orig.copy()
    bidir_before: dict[str, Any] = {}
    last_dc_rel_err = 0.0
    last_monotonic = True
    N_star_np = n_orig_np.copy()
    z_star_np = np.zeros((M_cnt,), dtype=np.float32)
    round_history: list[dict[str, Any]] = []

    n_rounds = max(int(n_bijective_rounds), 1)
    for r_idx in range(n_rounds):
        tr0 = time.perf_counter()

        # (1) Bidirectional 3DGS <-> Mesh + 2D RGB signals
        bidir = biject_mod.compute_bidirectional_signals_gpu(
            verts_cur, faces, come_splats, views_18, depths_3dgs, dev
        )
        if r_idx == 0:
            bidir_before = dict(bidir.get("summary", {}))

        if M_cnt > 0:
            rgb_edge_score_raw, rgb_edge_stat = biject_mod.compute_edge_rgb_scores(
                f_plus_np, f_minus_np, verts_cur, faces, views_18, bidir, dev
            )
            rgb_edge_score_np = np.clip(
                np.nan_to_num(_to_np_f32(rgb_edge_score_raw).reshape(-1), nan=0.0, posinf=1.0, neginf=0.0),
                0.0,
                1.0,
            )
        else:
            rgb_edge_score_np = np.zeros((0,), dtype=np.float32)
            rgb_edge_stat = 0.0

        # (2) Adaptive splat confidence, collinear graph, Section 8 weights, N0_guided, RGB-modulated s_e
        w_vert_splat, w_face_splat, _ = s3_03_mod._compute_adaptive_confidence_from_splats(
            verts=verts_cur,
            faces=faces,
            splat_xyz=splat_xyz,
            splat_conf=splat_conf,
            splat_scales=splat_scales,
        )
        edge_len_np, col_pairs_np, col_w_np = s3_03_mod.build_collinear_edge_graph(
            verts_cur, edges, cos_thresh=0.80
        )
        fn_raw_np, _ = s3_03_mod._compute_face_normals_np(verts_cur, faces)
        thin_boost_np, v_local_len_np = s3_03_mod._compute_thin_curvature_fidelity_boost(
            n_verts=n_verts,
            edges=edges,
            fa_pairs=fa_pairs,
            edge_len_np=edge_len_np,
            face_normals_raw=fn_raw_np,
        )

        V_cur_t = torch.from_numpy(verts_cur.copy()).to(dev)
        N0_raw_t, face_areas_t = s3_03_mod._compute_face_normals_and_areas_gpu(V_cur_t, F_t)
        mean_area = max(float(face_areas_t.mean().item()), 1e-12)
        face_areas_norm = face_areas_t / mean_area

        if M_cnt > 0:
            med_len = max(float(np.median(edge_len_np)), 1e-12)
            edge_len_norm = torch.from_numpy(
                np.ascontiguousarray(edge_len_np / med_len, dtype=np.float32)
            ).to(dev)
        else:
            edge_len_norm = torch.zeros((0,), dtype=torch.float32, device=dev)

        w_fid_t = torch.from_numpy(w_face_splat.copy()).to(dev)
        col_e1_t = torch.from_numpy(np.ascontiguousarray(col_pairs_np[:, 0], dtype=np.int64)).to(dev)
        col_e2_t = torch.from_numpy(np.ascontiguousarray(col_pairs_np[:, 1], dtype=np.int64)).to(dev)
        col_w_raw_t = torch.from_numpy(np.ascontiguousarray(col_w_np, dtype=np.float32)).to(dev)

        w_edge_sec8, s_e_sec8, col_w_sec8, _ = s3_03_mod._compute_edge_length_normalized_weights(
            edge_len_norm=edge_len_norm,
            face_areas_norm=face_areas_norm,
            f_plus=fp_t,
            f_minus=fm_t,
            col_e1=col_e1_t,
            col_e2=col_e2_t,
            col_w=col_w_raw_t,
            s_e_base=0.42,
        )

        # Modulate s_e per interior edge with 2D RGB edge score
        if M_cnt > 0:
            rgb_score_t = torch.from_numpy(rgb_edge_score_np).to(dev)
            s_e_mod = s_e_sec8 * torch.clamp(1.12 - 0.62 * rgb_score_t, 0.42, 1.18)
            del rgb_score_t
        else:
            s_e_mod = s_e_sec8

        # Build N0_guided: blend current face normals (N0_raw) with rev_splat_normal weighted by rev_opac_support,
        # then apply 2-ring bilateral guidance
        rev_sn_np = np.nan_to_num(_to_np_f32(bidir["rev_splat_normal"]).reshape(n_faces, 3), nan=0.0, posinf=0.0, neginf=0.0)
        rev_opac_np = np.clip(
            np.nan_to_num(_to_np_f32(bidir["rev_opac_support"]).reshape(n_faces), nan=0.0, posinf=1.0, neginf=0.0),
            0.0,
            1.0,
        )
        rev_sn_t = torch.from_numpy(rev_sn_np).to(dev)
        rev_sn_norm = rev_sn_t.norm(dim=-1, keepdim=True)
        rev_valid = (rev_sn_norm[:, 0] > 1e-6)
        rev_sn_unit = torch.where(
            rev_valid[:, None],
            rev_sn_t / rev_sn_norm.clamp(min=1e-6),
            N0_raw_t,
        )
        # Align sign of splat normal with outward mesh face normal
        dot_sr = (rev_sn_unit * N0_raw_t).sum(dim=-1, keepdim=True)
        rev_sn_aligned = torch.where(dot_sr < 0.0, -rev_sn_unit, rev_sn_unit)
        w_splat_n = (0.35 * torch.from_numpy(rev_opac_np).to(dev) * rev_valid.to(torch.float32))[:, None]
        N0_blend_t = (1.0 - w_splat_n) * N0_raw_t + w_splat_n * rev_sn_aligned
        N0_blend_t = N0_blend_t / N0_blend_t.norm(dim=-1, keepdim=True).clamp(min=1e-8)

        N0_guided_t = s3_03_mod.compute_multi_ring_guided_normals(
            N0_blend_t, face_areas_norm, fp_t, fm_t, n_passes=2, sigma_cos=0.13
        )

        # (3) Solve Paper 3 DCA normals & creases and verify DC identity + monotonicity
        N_star_t, z_star_t, dca_diag = s3_03_mod.solve_paper3_dca_normals_and_creases_gpu(
            N0_raw=N0_raw_t,
            N0_guided=N0_guided_t,
            face_areas=face_areas_norm,
            w_fid_face=w_fid_t,
            f_plus=fp_t,
            f_minus=fm_t,
            edge_len=edge_len_norm,
            w_edge=w_edge_sec8,
            s_e=s_e_mod,
            col_e1=col_e1_t,
            col_e2=col_e2_t,
            col_w=col_w_sec8,
            lam=4.60,
            beta=3.90,
            eta=0.40,
            gamma=0.30,
            huber_delta=0.22,
            outer_dca_iters=12,
        )
        last_dc_rel_err = float(dca_diag["max_dc_rel_err"])
        last_monotonic = bool(dca_diag["dc_monotonic_verified"])
        if last_dc_rel_err >= 1e-12:
            raise AssertionError(
                f"Round {r_idx}: Paper 3 DCA DC_rel_err={last_dc_rel_err:.3e} >= 1e-12"
            )
        if not last_monotonic:
            raise AssertionError(f"Round {r_idx}: Paper 3 DCA energy failed monotonic descent.")

        # (4) Vertex integration from DCA normals (modulating w_vert_data with fwd_support_weight)
        fwd_w_v = _to_vertex_scalar_np(bidir["fwd_support_weight"], faces, n_verts, default=1.0)
        fwd_w_mod = np.clip(0.65 + 0.70 * np.clip(fwd_w_v, 0.0, 1.5), 0.45, 1.85).astype(np.float32)
        w_vert_pcg = (w_vert_splat * thin_boost_np * fwd_w_mod).astype(np.float32)
        w_vert_t = torch.from_numpy(w_vert_pcg).to(dev)
        thin_boost_t = torch.from_numpy(thin_boost_np).to(dev)
        v_loc_len_t = torch.from_numpy(v_local_len_np).to(dev)

        vert_int_diag: dict[str, Any] = {}
        V_opt_t = s3_03_mod.optimize_vertices_from_dca_normals_gpu(
            V0=V_cur_t,
            faces=F_t,
            N_star=N_star_t,
            face_areas=face_areas_norm,
            w_vert_data=w_vert_t,
            v_local_edge_len=v_loc_len_t,
            mu_data=0.65,
            mu_data_flat=0.12,
            thin_boost=thin_boost_t,
            tau_tang=0.12,
            cg_iters=65,
            max_edge_frac=0.30,
            max_cum_edge_frac=0.50,
            n_outer_passes=2,
            f_plus=fp_t,
            f_minus=fm_t,
            z_star=z_star_t,
            diag_out=vert_int_diag,
        )

        # Foldover-safe filter relative to both V_cur_t and V_orig_t so cumulative movement
        # across outer rounds never flips faces relative to V_orig_t
        n_cur_t, area_cur_t = s3_03_mod._compute_face_normals_and_areas_gpu(V_cur_t, F_t)
        dV_opt = V_opt_t - V_cur_t
        V_opt_t, _, _ = s3_03_mod._apply_foldover_safe_displacement_gpu(
            V_base=V_cur_t,
            dV_init=dV_opt,
            faces=F_t,
            n_old=n_cur_t,
            area_old=area_cur_t,
            min_dot=0.20,
            min_area_ratio=0.10,
            n_ref=n_orig_t,
            area_ref=area_orig_t,
        )
        del n_cur_t, area_cur_t, dV_opt

        # Keep base cap vertices locked during vertex integration
        base_lock_t = (V_orig_t[:, 2] <= float(z_base) + 1e-3)
        if torch.any(base_lock_t):
            V_opt_t = torch.where(base_lock_t[:, None], V_cur_t, V_opt_t)

        # (5) Foldover-safe bidirectional vertex correction step
        V_corr_t, corr_stats = _apply_bidirectional_vertex_correction_gpu(
            V_opt_t=V_opt_t,
            V_orig_t=V_orig_t,
            F_t=F_t,
            faces_np=faces,
            bidir=bidir,
            v_loc_len_t=v_loc_len_t,
            z_base=float(z_base),
            n_orig_t=n_orig_t,
            area_orig_t=area_orig_t,
            s3_03_mod=s3_03_mod,
        )

        verts_cur = V_corr_t.cpu().numpy().astype(np.float32)
        N_star_np = N_star_t.cpu().numpy().astype(np.float32)
        z_star_np = z_star_t.cpu().numpy().astype(np.float32)

        round_history.append(
            {
                "round": int(r_idx + 1),
                "dc_rel_err": last_dc_rel_err,
                "monotonic": last_monotonic,
                "rgb_edge_stat": round(float(rgb_edge_stat), 6),
                "vert_int_passes_accepted": int(vert_int_diag.get("passes_accepted", 0)),
                "bidir_corr": corr_stats,
                "round_s": round(time.perf_counter() - tr0, 3),
            }
        )

        del (
            V_cur_t,
            N0_raw_t,
            face_areas_t,
            face_areas_norm,
            edge_len_norm,
            w_fid_t,
            col_e1_t,
            col_e2_t,
            col_w_raw_t,
            w_edge_sec8,
            s_e_sec8,
            s_e_mod,
            col_w_sec8,
            rev_sn_t,
            rev_sn_norm,
            rev_sn_unit,
            rev_sn_aligned,
            w_splat_n,
            N0_blend_t,
            N0_guided_t,
            N_star_t,
            z_star_t,
            w_vert_t,
            thin_boost_t,
            v_loc_len_t,
            V_opt_t,
            V_corr_t,
        )
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # Final base cap snap to exact z_base (foldover-safe)
    V_fin_t = torch.from_numpy(verts_cur.copy()).to(dev)
    z_fin_t = torch.from_numpy(z_star_np.copy()).to(dev)
    V_snapped_t, z_fin_t, base_cap_info = s3_03_mod._snap_flat_trunk_base_cap_gpu(
        V_in=V_fin_t,
        faces=F_t,
        fa_pairs_np=fa_pairs,
        z_star_t=z_fin_t,
        z_base_hint=float(z_base),
    )

    # Explicitly snap any remaining vertex with z <= z_base + 1e-3 to exact z_base (foldover-safe)
    rem_base = V_snapped_t[:, 2] <= float(z_base) + 1e-3
    if torch.any(rem_base):
        dV_base = torch.zeros_like(V_snapped_t)
        dV_base[rem_base, 2] = float(z_base) - V_snapped_t[rem_base, 2]
        n_snap_cur, area_snap_cur = s3_03_mod._compute_face_normals_and_areas_gpu(V_snapped_t, F_t)
        V_snapped_t, _, n_base_flips = s3_03_mod._apply_foldover_safe_displacement_gpu(
            V_base=V_snapped_t,
            dV_init=dV_base,
            faces=F_t,
            n_old=n_snap_cur,
            area_old=area_snap_cur,
            min_dot=0.25,
            min_area_ratio=0.10,
            damp_factor=0.25,
            max_rounds=6,
            n_ref=n_orig_t,
            area_ref=area_orig_t,
        )
        if int(n_base_flips) != 0:
            raise AssertionError(f"Base cap snap caused {n_base_flips} face flips.")
        del dV_base, n_snap_cur, area_snap_cur

    # V_orig-anchored foldover-safe filter before _guard_nondegenerate_vertices
    V_snapped_t, _, _ = s3_03_mod._apply_foldover_safe_displacement_gpu(
        V_base=V_orig_t,
        dV_init=V_snapped_t - V_orig_t,
        faces=F_t,
        n_old=n_orig_t,
        area_old=area_orig_t,
        min_dot=0.05,
        min_area_ratio=0.05,
        damp_factor=0.5,
        max_rounds=8,
    )

    verts_final_raw = V_snapped_t.cpu().numpy().astype(np.float32)
    z_star_final = z_fin_t.cpu().numpy().astype(np.float32)
    del V_fin_t, V_snapped_t, z_fin_t, fp_t, fm_t

    verts_final, repaired_tris = s3_03_mod._guard_nondegenerate_vertices(verts_orig, verts_final_raw, faces)
    face_normals_final, _ = s3_03_mod._compute_face_normals_np(verts_final, faces)

    check_f_guard = area_orig_np > 5e-12
    dots_post_guard = np.sum(face_normals_final * n_orig_np, axis=1)
    has_flip_post_guard = bool(
        np.any(check_f_guard & ((~np.isfinite(dots_post_guard)) | (dots_post_guard < 0.0)))
    )
    if int(repaired_tris) > 0 or has_flip_post_guard:
        V_guard_t = torch.from_numpy(verts_final.copy()).to(dev)
        V_guard_t, _, _ = s3_03_mod._apply_foldover_safe_displacement_gpu(
            V_base=V_orig_t,
            dV_init=V_guard_t - V_orig_t,
            faces=F_t,
            n_old=n_orig_t,
            area_old=area_orig_t,
            min_dot=0.05,
            min_area_ratio=0.05,
            damp_factor=0.5,
            max_rounds=8,
        )
        verts_final = V_guard_t.cpu().numpy().astype(np.float32)
        del V_guard_t
        face_normals_final, _ = s3_03_mod._compute_face_normals_np(verts_final, faces)

    del V_orig_t, F_t, n_orig_t, area_orig_t
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    vert_normals_final = s3_03_mod._compute_vertex_normals_np(verts_final, faces)

    # Lock dca_face_normals = [0, 0, -1] on base cap faces
    dca_face_normals_final = s3_03_mod._safe_unit_normals_np(N_star_np).copy()
    fc_z_final = verts_final[faces, 2].mean(axis=1)
    all_v_on_base = np.all(np.abs(verts_final[faces, 2] - float(z_base)) <= 1e-3, axis=1)
    is_base_cap_face = all_v_on_base | (
        (fc_z_final <= float(z_base) + 1e-3) & (face_normals_final[:, 2] < -0.5)
    )
    if np.any(is_base_cap_face):
        dca_face_normals_final[is_base_cap_face] = np.array([0.0, 0.0, -1.0], dtype=np.float32)
    dca_face_normals_final = np.ascontiguousarray(
        s3_03_mod._safe_unit_normals_np(dca_face_normals_final), dtype=np.float32
    )

    # Verify 0/0 watertightness and 0 flips
    edges_final, fa_pairs_final, _, topo_final = s3_03_mod._extract_edge_topology(faces, len(verts_final))
    if int(topo_final["open_edges"]) != 0 or int(topo_final["non_manifold_edges"]) != 0:
        raise AssertionError(
            f"Final DCA mesh is not watertight: open_edges={topo_final['open_edges']}, "
            f"non_manifold_edges={topo_final['non_manifold_edges']}"
        )

    check_f = area_orig_np > 5e-12
    dots_final = np.sum(face_normals_final * n_orig_np, axis=1)
    n_flips_final = int(np.count_nonzero(check_f & ((~np.isfinite(dots_final)) | (dots_final < 0.0))))
    if n_flips_final != 0:
        raise AssertionError(f"Final DCA mesh has {n_flips_final} flipped faces.")

    # Final dihedral roughness / sharpness metrics
    if len(fa_pairs_final) > 0 and len(z_star_final) == len(fa_pairs_final):
        ang_deg = np.degrees(
            np.arccos(
                np.clip(
                    np.sum(
                        face_normals_final[fa_pairs_final[:, 0]]
                        * face_normals_final[fa_pairs_final[:, 1]],
                        axis=1,
                    ),
                    -1.0,
                    1.0,
                )
            )
        )
        smooth_m = z_star_final < 0.25
        sharp_m = z_star_final >= 0.50
        smooth_rms_deg = float(np.sqrt(np.mean(ang_deg[smooth_m] ** 2))) if np.any(smooth_m) else 0.0
        sharp_rms_deg = float(np.sqrt(np.mean(ang_deg[sharp_m] ** 2))) if np.any(sharp_m) else 0.0
        sharp_mean_deg = float(np.mean(ang_deg[sharp_m])) if np.any(sharp_m) else 0.0
        crease_edge_pct = round(100.0 * float(np.count_nonzero(sharp_m)) / float(max(len(z_star_final), 1)), 3)
    else:
        smooth_rms_deg = 0.0
        sharp_rms_deg = 0.0
        sharp_mean_deg = 0.0
        crease_edge_pct = 0.0

    # Final bidirectional evaluation for after-metrics and NPZ diagnostics
    bidir_after_full = biject_mod.compute_bidirectional_signals_gpu(
        verts_final, faces, come_splats, views_18, depths_3dgs, dev
    )
    bidir_after = dict(bidir_after_full.get("summary", {}))

    rev_opac_save = _to_np_f32(bidir_after_full["rev_opac_support"]).reshape(-1)
    rev_euc_save = _to_np_f32(bidir_after_full["rev_euc_dist"]).reshape(-1)
    depth_err_save = _to_np_f32(bidir_after_full["depth_err_abs"]).reshape(-1)
    orphan_save = _to_np_bool(bidir_after_full["is_orphan_face"]).reshape(-1)

    n_comp, euler_char, genus_est = _compute_euler_and_genus(verts_final, faces, s3_03_mod)

    out_path = Path(out_npz)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        verts=np.ascontiguousarray(verts_final, dtype=np.float32),
        faces=np.ascontiguousarray(faces, dtype=np.int32),
        vert_normals=np.ascontiguousarray(vert_normals_final, dtype=np.float32),
        face_normals=np.ascontiguousarray(face_normals_final, dtype=np.float32),
        dca_face_normals=dca_face_normals_final,
        crease_z=np.ascontiguousarray(z_star_final, dtype=np.float32),
        crease_edges=np.ascontiguousarray(edges_final, dtype=np.int32),
        z_base=np.float32(z_base),
        rev_opac_support=rev_opac_save,
        rev_euc_dist=rev_euc_save,
        depth_err_abs=depth_err_save,
        is_orphan_face=orphan_save,
    )

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        peak_vram_mb = round(float(torch.cuda.max_memory_allocated(dev)) / (1024.0 * 1024.0), 2)
        torch.cuda.empty_cache()
    else:
        peak_vram_mb = 0.0
    gc.collect()

    elapsed_s = time.perf_counter() - t0
    return {
        "V": int(len(verts_final)),
        "F": int(len(faces)),
        "open_edges": int(topo_final["open_edges"]),
        "non_manifold_edges": int(topo_final["non_manifold_edges"]),
        "n_components": int(n_comp),
        "euler_characteristic": int(euler_char),
        "genus_est": float(genus_est),
        "dc_rel_err": float(last_dc_rel_err),
        "monotonic": bool(last_monotonic),
        "smooth_rms_deg": round(smooth_rms_deg, 3),
        "sharp_rms_deg": round(sharp_rms_deg, 3),
        "sharp_mean_deg": round(sharp_mean_deg, 3),
        "crease_edge_pct": crease_edge_pct,
        "n_flips": int(n_flips_final),
        "repaired_near_degenerate_tris": int(repaired_tris),
        "n_bijective_rounds": int(n_rounds),
        "base_cap_info": base_cap_info,
        "round_history": round_history,
        "bidir_before": bidir_before,
        "bidir_after": bidir_after,
        "runtime_s": round(float(elapsed_s), 3),
        "peak_vram_mb": peak_vram_mb,
        "out_npz": str(out_path),
    }
