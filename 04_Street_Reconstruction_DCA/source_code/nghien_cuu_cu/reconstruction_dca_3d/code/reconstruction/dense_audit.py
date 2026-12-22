"""Dense 1-1 pixel/surface audit, multi-view NCC check, error heatmaps, and hard-penalty re-optimization setup."""
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt

from .rotations import look_at
from .texture import bake_texture, rasterize_depth_and_faces, render_textured_mesh


def _sobel_mag(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(float)
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3) / 4.0
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3) / 4.0
    return np.hypot(gx, gy)


def _bilinear_sample_gray(gray, x, y):
    H, W = gray.shape
    xc = np.clip(x, 0.0, W - 1.000001)
    yc = np.clip(y, 0.0, H - 1.000001)
    ix = xc.astype(int)
    iy = yc.astype(int)
    fx = xc - ix
    fy = yc - iy
    return (
        (1.0 - fx) * (1.0 - fy) * gray[iy, ix]
        + fx * (1.0 - fy) * gray[iy, ix + 1]
        + (1.0 - fx) * fy * gray[iy + 1, ix]
        + fx * fy * gray[iy + 1, ix + 1]
    )


def _gain_normalized_mae(src_rgb, tgt_rgb):
    """Best scalar affine gain/bias match from src_rgb to tgt_rgb (both Nx3 in [0, 255])."""
    s = src_rgb.reshape(-1)
    t = tgt_rgb.reshape(-1)
    sm = float(np.mean(s))
    tm = float(np.mean(t))
    var_s = float(np.mean((s - sm) ** 2))
    cov_st = float(np.mean((s - sm) * (t - tm)))
    a = float(np.clip((cov_st + 25.0) / (var_s + 25.0), 0.5, 2.0))
    b = float(np.clip(tm - a * sm, -60.0, 60.0))
    matched = np.clip(a * src_rgb + b, 0.0, 255.0)
    return float(np.mean(np.abs(matched - tgt_rgb)))


def _mesh_fold_and_spikes(X, faces, L):
    tri = X[faces]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    edges = {}
    for fi, f in enumerate(faces):
        for j in range(3):
            edges.setdefault(tuple(sorted((int(f[j]), int(f[(j + 1) % 3])))), []).append(fi)
    v_max_fold = np.zeros(len(X), float)
    for (u, v), flist in edges.items():
        if len(flist) == 2:
            ang = float(np.degrees(np.arccos(np.clip(fn[flist[0]] @ fn[flist[1]], -1.0, 1.0))))
            if ang > v_max_fold[u]:
                v_max_fold[u] = ang
            if ang > v_max_fold[v]:
                v_max_fold[v] = ang
    lap_norm = np.linalg.norm(L @ X, axis=1)
    med_lap = max(float(np.median(lap_norm)), 1e-8)
    spike_score = np.maximum(0.0, (v_max_fold - 35.0) / 35.0) * (lap_norm / med_lap)
    return v_max_fold, lap_norm, spike_score


def audit_1to1(state, a, images, masks, tex_bundle=None):
    """Perform full-image 1-1 pixel, gradient, NCC, and 3D spike verification across all views."""
    X = state['X']
    faces = a['faces']
    K = len(images)
    width = int(a['width'])
    T = len(faces)
    P = len(X)

    depth_maps = []
    face_maps = []
    bary_maps = []
    for v in range(K):
        f_px = float(np.exp(state['lf'][v]) * width)
        pp_px = np.array([width / 2.0, width / 2.0]) + state['pp'][v] * width
        zb, fm, bm = rasterize_depth_and_faces(X, faces, state['C'][v], state['g'][v], f_px, pp_px, (width, width))
        depth_maps.append(zb)
        face_maps.append(fm)
        bary_maps.append(bm)

    if tex_bundle is None:
        tex_bundle = bake_texture(
            X, faces, state, images, masks, width,
            depth_maps=depth_maps, face_maps=face_maps, bary_maps=bary_maps,
        )

    rendered_imgs = []
    per_view = []
    extra_masks = []
    missing_masks = []
    err_maps = []

    face_extra_hits = np.zeros((K, T), int)
    face_rgb_sum = np.zeros(T, float)
    face_rgb_cnt = np.zeros(T, int)
    face_grad_sum = np.zeros(T, float)
    face_tex_grad_sum = np.zeros(T, float)

    # Precompute image gradient magnitudes
    real_grads = [_sobel_mag(im) for im in images]

    for v in range(K):
        f_px = float(np.exp(state['lf'][v]) * width)
        pp_px = np.array([width / 2.0, width / 2.0]) + state['pp'][v] * width
        bg_col = tuple(np.median(images[v][:6, :6].reshape(-1, 3), axis=0))
        ren = render_textured_mesh(
            X, faces, tex_bundle['face_uvs'], tex_bundle['texture_array'],
            state['C'][v], state['g'][v], f_px, pp_px, size=(width, width), bg_rgb=bg_col,
            face_map=face_maps[v], bary_map=bary_maps[v],
        )
        ren_arr = np.array(ren)
        rendered_imgs.append(ren_arr)

        fm = face_maps[v]
        pred_m = fm >= 0
        tgt_m = masks[v]
        extra = pred_m & (~tgt_m)
        missing = tgt_m & (~pred_m)
        extra_masks.append(extra)
        missing_masks.append(missing)

        if np.any(extra):
            extra_f = fm[extra]
            np.add.at(face_extra_hits[v], extra_f[extra_f >= 0], 1)

        # Connected component cluster sizes for extra & missing
        _, _, st_ex, _ = cv2.connectedComponentsWithStats(np.uint8(extra), connectivity=8)
        max_ex_cl = int(st_ex[1:, cv2.CC_STAT_AREA].max()) if len(st_ex) > 1 else 0
        _, _, st_ms, _ = cv2.connectedComponentsWithStats(np.uint8(missing), connectivity=8)
        max_ms_cl = int(st_ms[1:, cv2.CC_STAT_AREA].max()) if len(st_ms) > 1 else 0

        # Dense 1-1 RGB & Gradient comparison strictly inside eroded intersection
        both = binary_erosion(pred_m & tgt_m, iterations=1)
        rgb_diff = np.mean(np.abs(ren_arr.astype(float) - images[v].astype(float)), axis=2)
        ren_grad = _sobel_mag(ren_arr)
        grad_diff = np.abs(ren_grad - real_grads[v])

        if np.any(both):
            rgb_mae = float(np.mean(rgb_diff[both]))
            gn_rgb_mae = _gain_normalized_mae(ren_arr[both].astype(float), images[v][both].astype(float))
            rgb_p95 = float(np.percentile(rgb_diff[both], 95))
            grad_mae = float(np.mean(grad_diff[both]))
            f_both = fm[both]
            np.add.at(face_rgb_sum, f_both, rgb_diff[both])
            np.add.at(face_grad_sum, f_both, grad_diff[both])
            np.add.at(face_tex_grad_sum, f_both, real_grads[v][both])
            np.add.at(face_rgb_cnt, f_both, 1)
        else:
            rgb_mae, gn_rgb_mae, rgb_p95, grad_mae = 255.0, 255.0, 255.0, 255.0

        # Combined 1-1 error map [0..1]
        emap = np.zeros((width, width), float)
        emap[both] = np.clip((0.65 * rgb_diff[both] + 0.35 * grad_diff[both]) / 35.0, 0.0, 1.0)
        emap[extra | missing] = 1.0
        err_maps.append(emap)

        iou = float((pred_m & tgt_m).sum() / max((pred_m | tgt_m).sum(), 1))
        per_view.append(dict(
            view=v + 1,
            mask_IoU_pct=round(iou * 100.0, 2),
            extra_px=int(extra.sum()),
            missing_px=int(missing.sum()),
            max_extra_cluster_px=max_ex_cl,
            max_missing_cluster_px=max_ms_cl,
            rgb_mae_255=round(rgb_mae, 2),
            gain_normalized_rgb_mae_255=round(gn_rgb_mae, 2),
            rgb_p95_255=round(rgb_p95, 2),
            grad_mae_255=round(grad_mae, 2),
        ))

    # Multi-view tangent-plane warped 5x5 ZNCC consistency on adjacent ring pairs
    ncc_vals = []
    face_ncc_sum = np.zeros(T, float)
    face_ncc_cnt = np.zeros(T, int)
    tri = X[faces]
    fnorm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    fnorm /= np.maximum(np.linalg.norm(fnorm, axis=1, keepdims=True), 1e-12)
    if np.mean(np.sum(fnorm * (tri.mean(1) - X.mean(0)), axis=1)) < 0:
        fnorm = -fnorm
    obj_rad = float(np.sqrt(np.mean(np.sum((X - X.mean(0))**2, axis=1))))
    depth_tol = max(0.02 * obj_rad, 0.02)
    grays = [cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype(float) for im in images]
    patch_offs = np.array([(dy, dx) for dy in range(-2, 3) for dx in range(-2, 3)], int)
    dy_off = patch_offs[:, 0].astype(float)
    dx_off = patch_offs[:, 1].astype(float)

    for v in range(K):
        vn = (v + 1) % K
        fm = face_maps[v]
        bm = bary_maps[v]
        interior = binary_erosion(fm >= 0, iterations=3) & masks[v]
        ys, xs = np.nonzero(interior)
        if not len(ys):
            continue
        # Subsample every 3rd pixel on grid for fast dense ZNCC
        sel = ((ys % 3) == 0) & ((xs % 3) == 0)
        ys = ys[sel]; xs = xs[sel]
        if not len(ys):
            continue
        fids = fm[ys, xs]
        b_sel = bm[ys, xs]
        pts3 = np.einsum('ni,nid->nd', b_sel, tri[fids])
        nrm_sel = fnorm[fids]

        Cv = state['C'][v]; gv = state['g'][v]
        f_px_v = float(np.exp(state['lf'][v]) * width)
        pp_px_v = np.array([width / 2.0, width / 2.0]) + state['pp'][v] * width
        vd_v = Cv[None, :] - pts3
        vd_v /= np.maximum(np.linalg.norm(vd_v, axis=1, keepdims=True), 1e-12)
        cos_v = np.sum(nrm_sel * vd_v, axis=1)

        Cn = state['C'][vn]; gn = state['g'][vn]
        f_px_n = float(np.exp(state['lf'][vn]) * width)
        pp_px_n = np.array([width / 2.0, width / 2.0]) + state['pp'][vn] * width
        q_n = (pts3 - Cn) @ gn.T
        vd_n = Cn[None, :] - pts3
        vd_n /= np.maximum(np.linalg.norm(vd_n, axis=1, keepdims=True), 1e-12)
        cos_n = np.sum(nrm_sel * vd_n, axis=1)

        px_n = f_px_n * q_n[:, 0] / np.maximum(q_n[:, 2], 1e-4) + pp_px_n[0]
        py_n = f_px_n * q_n[:, 1] / np.maximum(q_n[:, 2], 1e-4) + pp_px_n[1]
        ix_n = np.round(px_n - 0.5).astype(int)
        iy_n = np.round(py_n - 0.5).astype(int)
        ok_n = (
            (q_n[:, 2] > 0.05) & (cos_v > 0.25) & (cos_n > 0.25)
            & (ix_n >= 3) & (ix_n < width - 3) & (iy_n >= 3) & (iy_n < width - 3)
        )
        if not np.any(ok_n):
            continue
        ok_idx = np.flatnonzero(ok_n)
        vis_n = ok_idx[
            (q_n[ok_idx, 2] <= depth_maps[vn][iy_n[ok_idx], ix_n[ok_idx]] + depth_tol)
            & masks[vn][iy_n[ok_idx], ix_n[ok_idx]]
        ]
        if not len(vis_n):
            continue

        # Project 5x5 patch rays of view v onto local 3D triangle tangent plane and warp into vn
        pts_v = pts3[vis_n]
        nrm_v = nrm_sel[vis_n]
        plane_d = np.sum((pts_v - Cv[None, :]) * nrm_v, axis=1)  # (N_vis,)
        rx = (xs[vis_n][:, None] + dx_off[None, :] + 0.5 - pp_px_v[0]) / f_px_v
        ry = (ys[vis_n][:, None] + dy_off[None, :] + 0.5 - pp_px_v[1]) / f_px_v
        rays_w = np.stack([rx, ry, np.ones_like(rx)], axis=-1) @ gv  # (N_vis, 25, 3)
        denom = np.sum(rays_w * nrm_v[:, None, :], axis=-1)
        valid_ray = np.all(np.abs(denom) > 1e-4, axis=1)
        if not np.any(valid_ray):
            continue
        vis_r = vis_n[valid_ray]
        t_hit = plane_d[valid_ray, None] / denom[valid_ray]
        valid_hit = np.all(t_hit > 0.05, axis=1)
        if not np.any(valid_hit):
            continue
        vis_h = vis_r[valid_hit]
        P3D = Cv[None, None, :] + t_hit[valid_hit, :, None] * rays_w[valid_ray][valid_hit]
        qn_p = (P3D - Cn[None, None, :]) @ gn.T
        px_np = f_px_n * qn_p[..., 0] / np.maximum(qn_p[..., 2], 1e-4) + pp_px_n[0] - 0.5
        py_np = f_px_n * qn_p[..., 1] / np.maximum(qn_p[..., 2], 1e-4) + pp_px_n[1] - 0.5
        in_p = np.all(
            (qn_p[..., 2] > 0.05) & (px_np >= 1.0) & (px_np <= width - 2.0) & (py_np >= 1.0) & (py_np <= width - 2.0),
            axis=1,
        )
        if not np.any(in_p):
            continue
        vis_f = vis_h[in_p]
        px_np = px_np[in_p]
        py_np = py_np[in_p]
        ix_np = np.clip(np.round(px_np).astype(int), 0, width - 1)
        iy_np = np.clip(np.round(py_np).astype(int), 0, width - 1)
        all_fg = np.all(masks[vn][iy_np, ix_np], axis=1)
        if not np.any(all_fg):
            continue
        vis_f = vis_f[all_fg]
        px_np = px_np[all_fg]
        py_np = py_np[all_fg]

        yv = ys[vis_f][:, None] + patch_offs[None, :, 0]
        xv = xs[vis_f][:, None] + patch_offs[None, :, 1]
        pv = grays[v][yv, xv]
        pn = _bilinear_sample_gray(grays[vn], px_np, py_np)
        pv = pv - pv.mean(axis=1, keepdims=True)
        pn = pn - pn.mean(axis=1, keepdims=True)
        nv = np.linalg.norm(pv, axis=1)
        nn = np.linalg.norm(pn, axis=1)
        textured = (nv > 12.0) & (nn > 12.0)
        if np.any(textured):
            ncc = np.sum(pv[textured] * pn[textured], axis=1) / (nv[textured] * nn[textured])
            err_ncc = 1.0 - np.clip(ncc, -1.0, 1.0)
            ncc_vals.append(err_ncc)
            np.add.at(face_ncc_sum, fids[vis_f[textured]], err_ncc)
            np.add.at(face_ncc_cnt, fids[vis_f[textured]], 1)

    face_rgb_err = face_rgb_sum / np.maximum(face_rgb_cnt, 1)
    face_grad_err = face_grad_sum / np.maximum(face_rgb_cnt, 1)
    face_tex_grad = face_tex_grad_sum / np.maximum(face_rgb_cnt, 1)
    face_ncc_err = face_ncc_sum / np.maximum(face_ncc_cnt, 1)
    face_extra_tot = face_extra_hits.sum(axis=0)

    v_max_fold, lap_norm, spike_score = _mesh_fold_and_spikes(X, faces, a['L'])
    # A vertex is a geometric spike if it has high fold/Laplacian AND sits on extra/high-error faces
    v_extra = np.zeros(P, float)
    v_photo = np.zeros(P, float)
    for c in range(3):
        np.maximum.at(v_extra, faces[:, c], face_extra_tot)
        np.maximum.at(v_photo, faces[:, c], face_rgb_err)
    spike_mask = (v_max_fold > 42.0) & (spike_score > 1.2) & ((v_extra >= 1) | (v_photo > 12.0) | (v_max_fold > 75.0))

    mean_ncc_err = float(np.mean(np.concatenate(ncc_vals))) if ncc_vals else 0.0
    summary = dict(
        mean_mask_IoU_pct=round(float(np.mean([r['mask_IoU_pct'] for r in per_view])), 2),
        min_mask_IoU_pct=round(float(np.min([r['mask_IoU_pct'] for r in per_view])), 2),
        total_extra_px=int(sum(r['extra_px'] for r in per_view)),
        total_missing_px=int(sum(r['missing_px'] for r in per_view)),
        max_extra_cluster_px=int(max(r['max_extra_cluster_px'] for r in per_view)),
        max_missing_cluster_px=int(max(r['max_missing_cluster_px'] for r in per_view)),
        mean_rgb_mae_255=round(float(np.mean([r['rgb_mae_255'] for r in per_view])), 2),
        mean_gain_normalized_rgb_mae_255=round(float(np.mean([r['gain_normalized_rgb_mae_255'] for r in per_view])), 2),
        mean_grad_mae_255=round(float(np.mean([r['grad_mae_255'] for r in per_view])), 2),
        mean_ncc_error=round(mean_ncc_err, 4),
        spike_vertex_count=int(np.sum(spike_mask)),
        dihedral_gt_60_pct=round(float(np.mean(v_max_fold > 60.0) * 100.0), 2),
        texture_coverage_pct=round(tex_bundle['coverage_fraction'] * 100.0, 2),
    )

    return dict(
        summary=summary,
        per_view=per_view,
        tex_bundle=tex_bundle,
        rendered_imgs=rendered_imgs,
        extra_masks=extra_masks,
        missing_masks=missing_masks,
        err_maps=err_maps,
        depth_maps=depth_maps,
        face_maps=face_maps,
        face_extra_hits=face_extra_hits,
        face_rgb_err=face_rgb_err,
        face_grad_err=face_grad_err,
        face_tex_grad=face_tex_grad,
        face_ncc_err=face_ncc_err,
        spike_mask=spike_mask,
        spike_score=spike_score,
        v_max_fold=v_max_fold,
    )


def build_hard_penalty_problem(state, a, images, masks, audit, penalty_mult=12.0, photo_weight_px=1.5):
    """Build heavy-penalty objective dict targeting exact 1-1 silhouette/photometric/spike errors."""
    b = dict(a)
    b['non_cauchy_outside'] = True
    K = len(images)
    width = int(a['width'])
    X = state['X']
    faces = a['faces']
    T = len(faces)
    P = len(X)

    # 1. Smoothed & cluster-distance-ramped heavy penalty on triangles causing extra (red) silhouette pixels
    extra_hits = audit['face_extra_hits']
    eff_mult = min(float(penalty_mult), 12.0)
    raw_fw = np.ones((K, T), float)
    bad = extra_hits >= 2
    raw_fw[bad] = 1.0 + eff_mult * np.minimum(1.0, extra_hits[bad] / 10.0)
    max_spike_fw = 1.0 + 3.0 * float(penalty_mult)
    for k in range(K):
        ex = audit['extra_masks'][k]
        if not np.any(ex):
            continue
        dist_out = distance_transform_edt(~masks[k])
        n_cc, labels, _, _ = cv2.connectedComponentsWithStats(np.uint8(ex), connectivity=8)
        ex_y, ex_x = np.nonzero(ex)
        ex_lbl = labels[ex_y, ex_x]
        comp_max_dist = np.zeros(n_cc, float)
        np.maximum.at(comp_max_dist, ex_lbl, dist_out[ex_y, ex_x])
        ex_faces = audit['face_maps'][k][ex_y, ex_x]
        valid_f = ex_faces >= 0
        if np.any(valid_f):
            face_cl_dist = np.zeros(T, float)
            np.maximum.at(face_cl_dist, ex_faces[valid_f], comp_max_dist[ex_lbl[valid_f]])
            far = face_cl_dist > 2.0
            if np.any(far):
                ramp = np.clip((face_cl_dist[far] - 2.0) / 8.0, 0.0, 1.0)
                spike_fw = 1.0 + 3.0 * float(penalty_mult) * ramp
                raw_fw[k, far] = np.maximum(raw_fw[k, far], spike_fw)

    edge_map = {}
    for fi, f in enumerate(faces):
        for j in range(3):
            u, v = int(f[j]), int(f[(j + 1) % 3])
            edge_map.setdefault((min(u, v), max(u, v)), []).append(fi)
    f_nbrs = [[] for _ in range(T)]
    for flist in edge_map.values():
        if len(flist) == 2:
            f_nbrs[flist[0]].append(flist[1])
            f_nbrs[flist[1]].append(flist[0])
    out_fw = raw_fw.copy()
    for fi in range(T):
        if f_nbrs[fi]:
            nbr_mean = np.mean(raw_fw[:, f_nbrs[fi]], axis=1)
            out_fw[:, fi] = np.clip(
                np.maximum(raw_fw[:, fi], 0.7 * raw_fw[:, fi] + 0.3 * nbr_mean),
                1.0,
                max_spike_fw,
            )
    b['out_face_weights'] = out_fw

    # 2. Hard-mining ALL missing (blue) pixel clusters into silhouette targets with heavy weight
    rng = np.random.default_rng(777)
    base_targets = a['targets']  # (K, M0, 2)
    M0 = base_targets.shape[1]
    n_hard = 220
    new_targets = np.zeros((K, M0 + n_hard, 2), float)
    new_weights = np.ones((K, M0 + n_hard), float)
    for k in range(K):
        new_targets[k, :M0] = base_targets[k]
        ms = audit['missing_masks'][k]
        # Prefer missing pixels along the boundary of missing clusters
        ms_edge = ms & (~binary_erosion(ms))
        yy, xx = np.nonzero(ms_edge)
        if len(xx) == 0:
            yy, xx = np.nonzero(ms)
        if len(xx) > 0:
            take = rng.choice(len(xx), size=min(n_hard, len(xx)), replace=False)
            pts_norm = (np.column_stack([xx[take] + 0.5, yy[take] + 0.5]) - width / 2.0) / width
            m_cnt = len(take)
            new_targets[k, M0:M0 + m_cnt] = pts_norm
            new_weights[k, M0:M0 + m_cnt] = penalty_mult
            if m_cnt < n_hard:
                # Pad unused slots with zero weight
                new_targets[k, M0 + m_cnt:] = pts_norm[0]
                new_weights[k, M0 + m_cnt:] = 0.0
        else:
            new_targets[k, M0:] = base_targets[k, 0]
            new_weights[k, M0:] = 0.0
    b['targets'] = new_targets
    b['target_weights'] = new_weights

    # 3. Feature-preserving & bottom-zone smooth weights + heavy smoothness on bottom/needle spikes
    sp = a.get('support_plane')
    if sp is not None and sp.get('valid'):
        up_vec = np.asarray(sp['normal'], float)
    elif 'g' in state and len(state['g']):
        up_vec = np.mean(-state['g'][:, 1], axis=0)
    else:
        up_vec = np.array([0.0, 0.0, 1.0], float)
    up_norm = float(np.linalg.norm(up_vec))
    up_vec = (up_vec / up_norm) if up_norm > 1e-12 else np.array([0.0, 0.0, 1.0], float)

    h_up = X @ up_vec
    z_rel = (h_up - float(h_up.min())) / max(float(h_up.max() - h_up.min()), 1e-8)
    d_ctr = X - X.mean(axis=0)[None, :]
    d_xy = d_ctr - np.outer(d_ctr @ up_vec, up_vec)
    r_xy = np.linalg.norm(d_xy, axis=1)

    t_z = np.clip((z_rel - 0.25) / 0.05, 0.0, 1.0)
    vw = 1.35 - 0.50 * t_z
    upper = z_rel > 0.30
    extremity_prot = np.zeros(P, bool)
    if np.any(upper):
        r_up = r_xy[upper]
        q75 = float(np.percentile(r_up, 75))
        q85 = float(np.percentile(r_up, 85))
        t_r = np.clip((r_xy - q75) / max(q85 - q75, 1e-8), 0.0, 1.0)
        vw_ext = 0.85 - 0.60 * t_r
        vw = np.where(upper, np.minimum(vw, vw_ext), vw)
        extremity_prot = upper & (r_xy >= q85)

    if np.any(audit['spike_mask']):
        v_max_fold = audit.get('v_max_fold')
        core = audit['spike_mask'] & (~extremity_prot)
        if v_max_fold is not None:
            core = core & ((z_rel < 0.26) | (np.asarray(v_max_fold, float) >= 130.0))
        if np.any(core):
            ring1 = np.zeros(P, bool)
            for c in range(3):
                hit = core[faces[:, c]]
                if np.any(hit):
                    ring1[faces[hit, (c + 1) % 3]] = True
                    ring1[faces[hit, (c + 2) % 3]] = True
            ring1 &= (~core) & (~extremity_prot)
            if v_max_fold is not None:
                ring1 &= ((z_rel < 0.26) | (np.asarray(v_max_fold, float) >= 130.0))
            cap_mult = min(float(penalty_mult), 14.0)
            vw[ring1] = np.maximum(vw[ring1], max(3.5, 0.30 * cap_mult))
            vw[core] = np.maximum(vw[core], max(10.0, 0.85 * cap_mult))
    b['vertex_smooth_weights'] = vw.astype(np.float64)
    b['point_tolerance_pixels'] = max(float(a.get('point_tolerance_pixels', 0.0)), 1.2)

    # 4. Exposure-normalized, specular-robust 1-1 multi-view photometric alignment constraints
    if photo_weight_px > 0.:
        smooth_imgs = np.array([cv2.GaussianBlur(im, (0, 0), 0.9).astype(float) / 255.0 for im in images])
        tri = X[faces]
        fnorm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        fnorm /= np.maximum(np.linalg.norm(fnorm, axis=1, keepdims=True), 1e-12)
        if np.mean(np.sum(fnorm * (tri.mean(1) - X.mean(0)), axis=1)) < 0:
            fnorm = -fnorm
        obj_rad = float(np.sqrt(np.mean(np.sum((X - X.mean(0))**2, axis=1))))
        depth_tol = max(0.015 * obj_rad, 0.015)

        # Sample face centroids + 3 interior points on faces with notable 1-1 error or high texture gradient
        bary_cand = np.array([[1/3, 1/3, 1/3], [2/3, 1/6, 1/6], [1/6, 2/3, 1/6], [1/6, 1/6, 2/3]], float)
        face_tex_grad = np.asarray(audit.get('face_tex_grad', np.zeros(T)), float)
        f_score = audit['face_rgb_err'] + 0.5 * audit['face_grad_err'] + 0.4 * face_tex_grad + 30.0 * audit['face_ncc_err']
        top_faces = np.argsort(-f_score)[:min(T, 900)]
        cand_f = np.repeat(top_faces, len(bary_cand))
        cand_b = np.tile(bary_cand, (len(top_faces), 1))
        pts3 = np.einsum('ni,nid->nd', cand_b, tri[cand_f])
        nrm3 = fnorm[cand_f]

        eroded = [binary_erosion(m, iterations=2) for m in masks]
        vis_records = [[] for _ in range(len(pts3))]
        for v in range(K):
            Cv = state['C'][v]; gv = state['g'][v]
            f_px = float(np.exp(state['lf'][v]) * width)
            pp_px = np.array([width / 2.0, width / 2.0]) + state['pp'][v] * width
            q = (pts3 - Cv) @ gv.T
            vd = Cv[None, :] - pts3
            vd /= np.maximum(np.linalg.norm(vd, axis=1, keepdims=True), 1e-12)
            cos_t = np.sum(nrm3 * vd, axis=1)
            px = f_px * q[:, 0] / np.maximum(q[:, 2], 1e-4) + pp_px[0]
            py = f_px * q[:, 1] / np.maximum(q[:, 2], 1e-4) + pp_px[1]
            ix = np.clip(np.round(px - 0.5).astype(int), 0, width - 1)
            iy = np.clip(np.round(py - 0.5).astype(int), 0, width - 1)
            ok = (
                (q[:, 2] > 0.05) & (cos_t > 0.30) &
                (px >= 2) & (px <= width - 3) & (py >= 2) & (py <= width - 3)
            )
            idx = np.flatnonzero(ok)
            if not len(idx):
                continue
            ok_vis = idx[(q[idx, 2] <= audit['depth_maps'][v][iy[idx], ix[idx]] + depth_tol) & eroded[v][iy[idx], ix[idx]]]
            for pid in ok_vis:
                vis_records[pid].append((v, float(cos_t[pid]**3), int(iy[pid]), int(ix[pid])))

        # Estimate per-view linear luminance gain/bias across multi-view overlapping points
        luma_pairs_v = [[] for _ in range(K)]
        luma_pairs_ref = [[] for _ in range(K)]
        luma_pairs_w = [[] for _ in range(K)]
        for recs in vis_records:
            if len(recs) < 2:
                continue
            ys_p = [0.299 * smooth_imgs[v, y, x, 0] + 0.587 * smooth_imgs[v, y, x, 1] + 0.114 * smooth_imgs[v, y, x, 2]
                    for v, _, y, x in recs]
            y_med = float(np.median(ys_p))
            for (v, w_ang, _, _), y_v in zip(recs, ys_p):
                luma_pairs_v[v].append(y_v)
                luma_pairs_ref[v].append(y_med)
                luma_pairs_w[v].append(w_ang)
        gains = np.ones(K, float)
        biases = np.zeros(K, float)
        for v in range(K):
            if len(luma_pairs_v[v]) >= 16:
                yv = np.array(luma_pairs_v[v], float)
                yr = np.array(luma_pairs_ref[v], float)
                wv = np.array(luma_pairs_w[v], float)
                wsum = float(np.sum(wv))
                ym = float(np.sum(wv * yv) / wsum)
                rm = float(np.sum(wv * yr) / wsum)
                var_y = float(np.sum(wv * (yv - ym) ** 2) / wsum)
                cov_yr = float(np.sum(wv * (yv - ym) * (yr - rm)) / wsum)
                gains[v] = float(np.clip((cov_yr + 0.002) / (var_y + 0.002), 0.65, 1.55))
                biases[v] = float(np.clip(rm - gains[v] * ym, -0.16, 0.16))
        gains = gains / max(float(np.median(gains)), 1e-6)
        biases = biases - float(np.median(biases))
        for v in range(K):
            smooth_imgs[v] = np.clip(smooth_imgs[v] * gains[v] + biases[v], 0.0, 1.0)

        obs_k, obs_f, obs_b, tgt_rgb, obs_w = [], [], [], [], []
        for pid, recs in enumerate(vis_records):
            if len(recs) < 2:
                continue
            cols_all = np.array([smooth_imgs[v, y, x] for v, _, y, x in recs], float)
            ws_all = np.array([w_ang for _, w_ang, _, _ in recs], float)
            keep = np.ones(len(recs), dtype=bool)
            if len(recs) >= 3:
                lum = 0.299 * cols_all[:, 0] + 0.587 * cols_all[:, 1] + 0.114 * cols_all[:, 2]
                y_med = float(np.median(lum))
                non_spec = (lum - y_med) <= 0.075
                if np.sum(non_spec) >= 2:
                    keep = non_spec
            ws = ws_all[keep]
            cols = cols_all[keep]
            mean_col = np.sum(ws[:, None] * cols, axis=0) / np.sum(ws)
            detail_sig = audit['face_rgb_err'][cand_f[pid]] + 0.5 * face_tex_grad[cand_f[pid]]
            face_mult = 1.0 + 2.0 * min(1.0, detail_sig / 20.0)
            for (v, _, _, _), ok_k in zip(recs, keep):
                if not ok_k:
                    continue
                obs_k.append(v)
                obs_f.append(cand_f[pid])
                obs_b.append(cand_b[pid])
                tgt_rgb.append(mean_col)
                obs_w.append(face_mult)

        if obs_k:
            photo_cauchy = 0.12
            b['photo_images'] = smooth_imgs
            b['photo_obs_k'] = np.array(obs_k, int)
            b['photo_obs_f'] = np.array(obs_f, int)
            b['photo_obs_b'] = np.array(obs_b, float)
            b['photo_target_rgb'] = np.array(tgt_rgb, float)
            b['photo_obs_w'] = np.array(obs_w, float)
            b['photo_cauchy'] = photo_cauchy
            # Compensate for 0.5 * photo_cauchy^2 in losses.photometric_terms
            b['photo_weight'] = float(photo_weight_px) / ((width ** 2) * (0.5 * photo_cauchy ** 2))

    return b


def save_audit_visuals(out_dir, images, masks, audit, title='Đối chiếu 1-1: Ảnh gốc vs Render có màu vs Heatmap sai số'):
    """Save 1-1 visual comparison grid and 3D error heatmap views."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    K = len(images)
    fig, axs = plt.subplots(K, 4, figsize=(16, 4 * K), squeeze=False)
    for v in range(K):
        pv = audit['per_view'][v]
        ren = audit['rendered_imgs'][v]
        emap = audit['err_maps'][v]
        pen = images[v].copy()
        ex = audit['extra_masks'][v]
        ms = audit['missing_masks'][v]
        # Highlight hard-penalized areas
        pen[ex] = np.uint8(0.25 * pen[ex] + 0.75 * np.array([230, 40, 50]))
        pen[ms] = np.uint8(0.25 * pen[ms] + 0.75 * np.array([35, 110, 235]))
        panels = [
            (images[v], f'Ảnh {v+1}: Gốc'),
            (ren, f'Render 3D có màu | IoU {pv["mask_IoU_pct"]:.2f}%'),
            (emap, f'Sai số 1-1 | RGB MAE {pv["rgb_mae_255"]:.1f}/255', 'inferno'),
            (pen, f'Vùng phạt nặng: +{pv["extra_px"]}px thừa / -{pv["missing_px"]}px thiếu'),
        ]
        for col, item in enumerate(panels):
            ax = axs[v, col]
            if len(item) == 3:
                ax.imshow(item[0], cmap=item[2], vmin=0.0, vmax=1.0)
            else:
                ax.imshow(item[0])
            ax.set_title(item[1], fontsize=9.5)
            ax.set_xticks([])
            ax.set_yticks([])
    s = audit['summary']
    fig.suptitle(
        f'{title}\nMean IoU {s["mean_mask_IoU_pct"]:.2f}% | Extra {s["total_extra_px"]}px | '
        f'Missing {s["total_missing_px"]}px | RGB MAE {s["mean_rgb_mae_255"]:.1f}/255 | '
        f'NCC err {s["mean_ncc_error"]:.4f} | Gai: {s["spike_vertex_count"]}',
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out_dir / 'audit_1to1_comparison.png', dpi=135)
    plt.close(fig)
