"""Background-assisted 360-degree Structure-from-Motion with shared intrinsics and mask-centroid loop closure."""
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix, lil_matrix

from .geometry import focal_from_F
from .rotations import exp_rotation


def _build_raw_tracks(raw_paths, ring_window=2):
    imgs = [np.array(ImageOps.exif_transpose(Image.open(p)).convert('RGB')) for p in raw_paths]
    K_views = len(imgs)
    H, W = imgs[0].shape[:2]
    eff_window = (
        max(int(ring_window), min(4, K_views // 3))
        if (ring_window is not None and K_views >= 8)
        else ring_window
    )

    sift = cv2.SIFT_create(nfeatures=10000, contrastThreshold=0.006, edgeThreshold=20)
    kps, descs = [], []
    for rgb in imgs:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        kp, d = sift.detectAndCompute(gray, None)
        if d is not None:
            d = np.sqrt(d / (d.sum(1, keepdims=True) + 1e-12)).astype(np.float32)
        kps.append(kp)
        descs.append(d)

    matcher = cv2.BFMatcher(cv2.NORM_L2)
    pair_matches = {}
    for i in range(K_views):
        for j in range(i + 1, K_views):
            if eff_window is not None and min(j - i, K_views - (j - i)) > eff_window:
                continue
            da, db = descs[i], descs[j]
            if da is None or db is None or len(da) < 8 or len(db) < 8:
                continue
            fwd = matcher.knnMatch(da, db, k=2)
            bwd = matcher.knnMatch(db, da, k=2)
            gb = {x.queryIdx: x.trainIdx for x, y in bwd if x.distance < 0.84 * y.distance}
            good = [
                x for x, y in fwd
                if x.distance < 0.84 * y.distance and gb.get(x.trainIdx) == x.queryIdx
                and abs((kps[i][x.queryIdx].angle - kps[j][x.trainIdx].angle + 180.0) % 360.0 - 180.0) <= 75.0
            ]
            if len(good) < 10:
                continue
            a = np.float64([kps[i][m.queryIdx].pt for m in good])
            b = np.float64([kps[j][m.trainIdx].pt for m in good])
            seen_p = set()
            uniq_idx = []
            for idx_m, (pa, pb) in enumerate(zip(a, b)):
                key = (round(pa[0], 1), round(pa[1], 1), round(pb[0], 1), round(pb[1], 1))
                if key not in seen_p:
                    seen_p.add(key)
                    uniq_idx.append(idx_m)
            if len(uniq_idx) < 10:
                continue
            good = [good[idx_m] for idx_m in uniq_idx]
            a = a[uniq_idx]
            b = b[uniq_idx]
            cv2.setRNGSeed(592 + i * 100 + j)
            try:
                F, inl = cv2.findFundamentalMat(a, b, cv2.USAC_MAGSAC, 2.0, 0.999, 10000)
            except cv2.error:
                F, inl = cv2.findFundamentalMat(a, b, cv2.FM_RANSAC, 2.0, 0.999)
            if F is None or inl is None:
                continue
            keep = inl.ravel().astype(bool)
            if int(keep.sum()) < 10:
                continue
            idx_keep = np.flatnonzero(keep)
            pair_matches[(i, j)] = (
                [good[k].queryIdx for k in idx_keep],
                [good[k].trainIdx for k in idx_keep],
                F,
            )

    parent = {}
    comp_views = {}
    comp_order = {}

    def find(u):
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u

    def ensure(u):
        if u not in parent:
            parent[u] = u
            comp_views[u] = {u[0]}
            comp_order[u] = len(comp_order)

    for (i, j), (q_list, t_list, _) in pair_matches.items():
        for qi, tj in zip(q_list, t_list):
            u, vn = (i, int(qi)), (j, int(tj))
            ensure(u)
            ensure(vn)
            ru, rv = find(u), find(vn)
            if ru != rv and comp_views[ru].isdisjoint(comp_views[rv]):
                if comp_order[rv] < comp_order[ru]:
                    ru, rv = rv, ru
                parent[rv] = ru
                comp_views[ru] |= comp_views[rv]

    groups = {}
    for node in parent:
        groups.setdefault(find(node), []).append((node[0], kps[node[0]][node[1]].pt))
    tracks = [sorted(obs, key=lambda x: x[0]) for obs in groups.values() if len(obs) >= 2]
    return imgs, (W, H), pair_matches, tracks


def _estimate_initial_focal(pair_matches, W, H):
    pp = np.array([W / 2.0, H / 2.0])
    S = np.array([[W, 0., pp[0]], [0., W, pp[1]], [0., 0., 1.]])
    focals = []
    for (i, j), (q_list, _, F) in sorted(pair_matches.items(), key=lambda x: -len(x[1][0]))[:8]:
        if len(q_list) < 25:
            continue
        Fn = S.T @ F @ S
        f_norm, fun = focal_from_F(Fn)
        if 0.4 <= f_norm <= 4.0 and fun < 0.05:
            focals.append(f_norm * W)
    return float(np.median(focals)) if focals else float(max(W, H))


def _triangulate_multi(obs_list, poses_R, poses_t, K_mat, max_err=12.0):
    A = []
    for v, uv in obs_list:
        P = K_mat @ np.hstack([poses_R[v], poses_t[v].reshape(3, 1)])
        A.append(uv[0] * P[2] - P[0])
        A.append(uv[1] * P[2] - P[1])
    _, _, vt = np.linalg.svd(np.asarray(A))
    X = vt[-1]
    if abs(X[3]) < 1e-12:
        return None
    X = X[:3] / X[3]
    for v, uv in obs_list:
        Xc = poses_R[v] @ X + poses_t[v]
        if Xc[2] <= 1e-3:
            return None
        proj = K_mat @ Xc
        proj = proj[:2] / proj[2]
        if np.linalg.norm(proj - uv) > max_err:
            return None
    return X


def _bundle_adjust_subset(reg_list, poses_R, poses_t, pts3d, tracks, f_init, pp, fix_cam, f_scale=2.0, optimize_f=True, max_nfev=80, allowed_tids=None):
    cam_to_local = {v: idx for idx, v in enumerate(reg_list)}
    other_cams = [v for v in reg_list if v != fix_cam]
    other_map = {v: idx for idx, v in enumerate(other_cams)}
    valid_tids = sorted(pts3d) if allowed_tids is None else [tid for tid in sorted(pts3d) if tid in allowed_tids]
    if not valid_tids or not other_cams:
        return f_init, np.empty(0, float), np.empty(0, int), np.empty(0, int), np.empty((0, 2), float)
    tid_to_idx = {tid: idx for idx, tid in enumerate(valid_tids)}
    pts_arr = np.array([pts3d[tid] for tid in valid_tids], float)

    obs_cam, obs_pt, obs_uv = [], [], []
    for tid in valid_tids:
        for v, uv in tracks[tid]:
            if v in cam_to_local:
                obs_cam.append(cam_to_local[v])
                obs_pt.append(tid_to_idx[tid])
                obs_uv.append(uv)
    obs_cam = np.array(obs_cam, int)
    obs_pt = np.array(obs_pt, int)
    obs_uv = np.array(obs_uv, float)

    n_other = len(other_cams)
    n_cam_params = 6 * n_other
    n_f = 1 if optimize_f else 0
    M_pts = len(pts_arr)
    R_base = [poses_R[v].copy() for v in reg_list]
    t_init = np.array([poses_t[v] for v in other_cams], float)
    x0 = np.concatenate([
        np.hstack([np.zeros((n_other, 3)), t_init]).ravel(),
        np.array([np.log(f_init)]) if optimize_f else np.empty(0),
        pts_arr.ravel(),
    ])
    target_scale = float(np.mean(np.linalg.norm(t_init, axis=1))) + 1e-8

    n_obs = len(obs_cam)
    rows_list, cols_list = [], []
    r0 = 2 * np.arange(n_obs, dtype=int)
    obs_other_idx = np.array([other_map.get(reg_list[c], -1) for c in obs_cam], dtype=int)
    valid_other = obs_other_idx >= 0
    if np.any(valid_other):
        ro = r0[valid_other]
        co = obs_other_idx[valid_other] * 6
        for dr in (0, 1):
            rows_list.append(np.repeat(ro + dr, 6))
            cols_list.append((co[:, None] + np.arange(6)[None, :]).ravel())
    if optimize_f and n_obs:
        rows_list.extend([r0, r0 + 1])
        cols_list.extend([np.full(n_obs, n_cam_params, dtype=int), np.full(n_obs, n_cam_params, dtype=int)])
    if n_obs:
        cp_col = n_cam_params + n_f + 3 * obs_pt
        for dr in (0, 1):
            rows_list.append(np.repeat(r0 + dr, 3))
            cols_list.append((cp_col[:, None] + np.arange(3)[None, :]).ravel())
    rows_list.append(np.full(n_cam_params, 2 * n_obs, dtype=int))
    cols_list.append(np.arange(n_cam_params, dtype=int))
    rr = np.concatenate(rows_list)
    cc = np.concatenate(cols_list)
    A = coo_matrix((np.ones(len(rr), dtype=np.int8), (rr, cc)), shape=(2 * n_obs + 1, len(x0))).tocsr()

    fix_local = cam_to_local[fix_cam]
    other_locals = [cam_to_local[v] for v in other_cams]

    def residuals(x):
        c_pars = x[:n_cam_params].reshape(n_other, 6)
        f = np.exp(x[n_cam_params]) if optimize_f else f_init
        pts = x[n_cam_params + n_f:].reshape(M_pts, 3)

        R_all = np.empty((len(reg_list), 3, 3), float)
        t_all = np.empty((len(reg_list), 3), float)
        R_all[fix_local] = poses_R[fix_cam]
        t_all[fix_local] = poses_t[fix_cam]
        for idx, loc in enumerate(other_locals):
            R_all[loc] = exp_rotation(c_pars[idx, :3]) @ R_base[loc]
            t_all[loc] = c_pars[idx, 3:6]

        Xc = np.einsum('nij,nj->ni', R_all[obs_cam], pts[obs_pt]) + t_all[obs_cam]
        z = np.where(np.abs(Xc[:, 2]) > 1e-4, Xc[:, 2], 1e-4)
        pred = f * Xc[:, :2] / z[:, None] + pp[None, :]
        err = (pred - obs_uv).ravel()
        cur_scale = np.mean(np.linalg.norm(t_all[other_locals], axis=1))
        return np.concatenate([err, [10.0 * (cur_scale - target_scale)]])

    sol = least_squares(residuals, x0, jac_sparsity=A, loss='cauchy', f_scale=f_scale, max_nfev=max_nfev, xtol=1e-6, ftol=1e-6)
    c_pars = sol.x[:n_cam_params].reshape(n_other, 6)
    f_opt = float(np.exp(sol.x[n_cam_params])) if optimize_f else f_init
    pts_opt = sol.x[n_cam_params + n_f:].reshape(M_pts, 3)
    for idx, v in enumerate(other_cams):
        poses_R[v] = exp_rotation(c_pars[idx, :3]) @ R_base[cam_to_local[v]]
        poses_t[v] = c_pars[idx, 3:6]
    for tid, Xnew in zip(valid_tids, pts_opt):
        pts3d[tid] = Xnew
    err_px = np.linalg.norm(sol.fun[:-1].reshape(-1, 2), axis=1)
    return f_opt, err_px, obs_cam, obs_pt, obs_uv


def _map_masks_to_raw(masks, transforms, size, raw_w, raw_h, crop_info=None):
    """Map working masks back into raw photo coordinates for object-center loop closure."""
    fg_masks = []
    fg_centroids = []
    fg_heights = []
    for v, m_work in enumerate(masks):
        tr = transforms[v]
        off = np.array(tr['offset_px'], float)
        s_load = float(tr['resize_scale'])
        orig_w, orig_h = tr['original_size']
        wh = np.maximum(np.round(np.array([orig_w, orig_h]) * s_load).astype(int), 1)
        crop_m = m_work[int(off[1]):int(off[1]) + wh[1], int(off[0]):int(off[0]) + wh[0]]
        m_orig = np.array(Image.fromarray(np.uint8(crop_m) * 255).resize((int(orig_w), int(orig_h)), Image.Resampling.NEAREST)) > 127
        if crop_info is not None:
            info = crop_info[v]
            x0, y0, x1, y1 = info['crop_box']
            cs = int(info['crop_side'])
            m_cs = np.array(Image.fromarray(np.uint8(m_orig) * 255).resize((cs, cs), Image.Resampling.NEAREST)) > 127
            fg = np.zeros((raw_h, raw_w), bool)
            sx0, sy0 = max(0, x0), max(0, y0)
            sx1, sy1 = min(raw_w, x1), min(raw_h, y1)
            fg[sy0:sy1, sx0:sx1] = m_cs[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0]
        else:
            if (orig_w, orig_h) != (raw_w, raw_h):
                fg = np.array(Image.fromarray(np.uint8(m_orig) * 255).resize((raw_w, raw_h), Image.Resampling.NEAREST)) > 127
            else:
                fg = m_orig
        fg_masks.append(fg)
        yy, xx = np.nonzero(fg)
        if len(xx):
            fg_centroids.append(np.array([xx.mean(), yy.mean()], float))
            fg_heights.append(float(max(yy.max() - yy.min(), 1)))
        else:
            fg_centroids.append(np.array([raw_w / 2.0, raw_h / 2.0], float))
            fg_heights.append(float(raw_h * 0.3))
    return fg_masks, np.array(fg_centroids, float), np.array(fg_heights, float)


def _extract_silhouette_bounds(fg_masks, pp):
    """Extract 8 unit-direction extreme pixel offsets relative to principal point."""
    dirs_2d = np.array([
        [1., 0.], [-1., 0.], [0., 1.], [0., -1.],
        [1., 1.], [-1., 1.], [1., -1.], [-1., -1.],
    ], float)
    dirs_2d /= np.linalg.norm(dirs_2d, axis=1, keepdims=True)
    obs_sil = np.zeros((len(fg_masks), len(dirs_2d)), float)
    valid_sil = np.zeros(len(fg_masks), bool)
    for v, fg in enumerate(fg_masks):
        yy, xx = np.nonzero(fg)
        if len(xx):
            pts2 = np.column_stack([xx + 0.5, yy + 0.5]) - pp[None, :]
            obs_sil[v] = np.max(pts2 @ dirs_2d.T, axis=0)
            valid_sil[v] = True
    return dirs_2d, obs_sil, valid_sil


def _select_screening_tracks(tracks, max_tracks=500):
    if len(tracks) <= max_tracks:
        return set(range(len(tracks)))
    long_tids = [tid for tid, tr in enumerate(tracks) if len(tr) >= 3]
    short_tids = [tid for tid, tr in enumerate(tracks) if len(tr) < 3]
    half = max_tracks // 2
    keep = set()
    if long_tids:
        n_long = min(len(long_tids), half)
        step_l = len(long_tids) / n_long
        for i in range(n_long):
            keep.add(long_tids[int(i * step_l)])
    need = max_tracks - len(keep)
    if short_tids and need > 0:
        step_s = len(short_tids) / min(len(short_tids), need)
        for i in range(min(len(short_tids), need)):
            keep.add(short_tids[int(i * step_s)])
    return keep


def _build_pose_graph_for_focal(
    f_seed, K_views, pp, tracks, pair_tracks, fg_centroids, fg_heights,
    allowed_tids=None, inc_max_nfev=80, optimize_f_inc=True, raise_on_fail=True,
):
    K_mat = np.array([[f_seed, 0., pp[0]], [0., f_seed, pp[1]], [0., 0., 1.]])
    seed_cand = None
    for (i_p, j_p), items_p in sorted(pair_tracks.items(), key=lambda kv: -len(kv[1])):
        if len(items_p) < 16:
            break
        pa_p = np.float64([x[1] for x in items_p])
        pb_p = np.float64([x[2] for x in items_p])
        Ep, emp = cv2.findEssentialMat(pa_p, pb_p, K_mat, cv2.RANSAC, 0.999, 1.5)
        if Ep is None or Ep.shape != (3, 3):
            continue
        _, Rp, tp, pmp = cv2.recoverPose(Ep, pa_p, pb_p, K_mat, mask=emp)
        rvp, _ = cv2.Rodrigues(Rp)
        ang = np.degrees(np.arccos(np.clip((np.trace(Rp) - 1) / 2, -1, 1)))
        if abs(rvp[2, 0]) <= 0.65 and ang >= 4.0 and int(pmp.sum()) >= 14:
            seed_cand = (i_p, j_p, Rp, tp.ravel())
            break
    if seed_cand is None:
        (va, vb), items_p = max(pair_tracks.items(), key=lambda kv: len(kv[1]))
        pa_p = np.float64([x[1] for x in items_p])
        pb_p = np.float64([x[2] for x in items_p])
        Ep, emp = cv2.findEssentialMat(pa_p, pb_p, K_mat, cv2.RANSAC, 0.999, 1.5)
        if Ep is None or Ep.shape != (3, 3):
            if raise_on_fail:
                raise RuntimeError('Background SfM failed to estimate seed essential matrix.')
            return None
        _, R_rel, t_rel, _ = cv2.recoverPose(Ep, pa_p, pb_p, K_mat, mask=emp)
        t_rel = t_rel.ravel()
    else:
        va, vb, R_rel, t_rel = seed_cand

    poses_R = [None] * K_views
    poses_t = [None] * K_views
    poses_R[va] = np.eye(3)
    poses_t[va] = np.zeros(3)
    poses_R[vb] = R_rel
    poses_t[vb] = t_rel
    registered = [va, vb]
    reg_set = {va, vb}
    pts3d = {}
    f_cur = float(f_seed)

    def triangulate_new(max_err=12.0, subset=None):
        tids_iter = range(len(tracks)) if subset is None else sorted(subset)
        for tid in tids_iter:
            if tid in pts3d:
                continue
            tr = tracks[tid]
            reg_obs = [(v, np.asarray(uv, float)) for v, uv in tr if v in reg_set]
            if len(reg_obs) >= 2:
                X = _triangulate_multi(reg_obs, poses_R, poses_t, K_mat, max_err=max_err)
                if X is not None:
                    pts3d[tid] = X

    def estimate_center_and_dists(reg):
        if len(reg) < 2:
            return None, None
        rA = np.zeros((3, 3))
        rb = np.zeros(3)
        for rv in reg:
            cx, cy = fg_centroids[rv]
            d_cam = np.array([(cx - pp[0]) / f_cur, (cy - pp[1]) / f_cur, 1.0])
            d_w = poses_R[rv].T @ d_cam
            d_w /= np.linalg.norm(d_w)
            P_p = np.eye(3) - np.outer(d_w, d_w)
            C_v = -(poses_R[rv].T @ poses_t[rv])
            rA += P_p
            rb += P_p @ C_v
        if np.linalg.cond(rA) > 1e6:
            return None, None
        ctr = np.linalg.solve(rA, rb)
        h_scales = [np.linalg.norm(-(poses_R[rv].T @ poses_t[rv]) - ctr) * fg_heights[rv] for rv in reg]
        return ctr, float(np.median(h_scales))

    def try_pnp(v_cand, min_inliers=12):
        p2, p3 = [], []
        for tid, tr in enumerate(tracks):
            if tid not in pts3d:
                continue
            for vv, uv in tr:
                if vv == v_cand:
                    p2.append(uv)
                    p3.append(pts3d[tid])
        if len(p2) < min_inliers:
            return False
        ok, rvec, tvec, inl = cv2.solvePnPRansac(
            np.float64(p3), np.float64(p2), K_mat, None,
            iterationsCount=3000, reprojectionError=5.0, confidence=0.999, flags=cv2.SOLVEPNP_EPNP
        )
        if not ok or inl is None or len(inl) < min_inliers:
            return False
        R_v, _ = cv2.Rodrigues(rvec)
        up_v = R_v.T @ np.array([0., -1., 0.])
        up_ref = np.mean([poses_R[r].T @ np.array([0., -1., 0.]) for r in registered], axis=0)
        up_ref /= np.linalg.norm(up_ref)
        if up_v @ up_ref < 0.4:
            return False
        poses_R[v_cand] = R_v
        poses_t[v_cand] = tvec.ravel()
        return True

    def bridge_from(rv, uv_cand):
        key = (min(rv, uv_cand), max(rv, uv_cand))
        items_b = pair_tracks.get(key, [])
        if len(items_b) < 10:
            return False
        pa_b = np.float64([x[1] if rv < uv_cand else x[2] for x in items_b])
        pb_b = np.float64([x[2] if rv < uv_cand else x[1] for x in items_b])
        Eb, em = cv2.findEssentialMat(pa_b, pb_b, K_mat, cv2.RANSAC, 0.999, 1.5)
        if Eb is None or Eb.shape != (3, 3):
            return False
        _, R_rel_b, t_rel_b, pm = cv2.recoverPose(Eb, pa_b, pb_b, K_mat, mask=em)
        rvec_b, _ = cv2.Rodrigues(R_rel_b)
        if abs(rvec_b[2, 0]) > 0.65:
            Hb, _ = cv2.findHomography(pa_b, pb_b, cv2.RANSAC, 2.0)
            if Hb is None:
                return False
            _, Rs, ts, _ = cv2.decomposeHomographyMat(Hb, K_mat)
            best_h = None
            for Rh, th in zip(Rs, ts):
                rv_h, _ = cv2.Rodrigues(Rh)
                if abs(rv_h[2, 0]) < 0.45:
                    sc = abs(rv_h[2, 0]) + 0.1 * abs(rv_h[0, 0])
                    if best_h is None or sc < best_h[0]:
                        best_h = (sc, Rh, th.ravel())
            if best_h is None:
                return False
            _, R_rel_b, t_rel_vec = best_h
            t_rel_b = t_rel_vec.reshape(3, 1)

        P1 = K_mat @ np.hstack([np.eye(3), np.zeros((3, 1))])
        P2 = K_mat @ np.hstack([R_rel_b, t_rel_b])
        in_m = pm.ravel().astype(bool)
        X_loc = cv2.triangulatePoints(P1, P2, pa_b[in_m].T, pb_b[in_m].T)
        X_loc = (X_loc[:3] / X_loc[3]).T
        scale_ratios = []
        for idx_l, item_idx in enumerate(np.flatnonzero(in_m)):
            tid = items_b[item_idx][0]
            if tid in pts3d:
                X_rv = poses_R[rv] @ pts3d[tid] + poses_t[rv]
                if np.linalg.norm(X_loc[idx_l]) > 1e-4 and X_rv[2] > 1e-3:
                    scale_ratios.append(np.linalg.norm(X_rv) / np.linalg.norm(X_loc[idx_l]))
        ctr, h_scale = estimate_center_and_dists(registered)
        R_uv = R_rel_b @ poses_R[rv]
        C_rv = -(poses_R[rv].T @ poses_t[rv])
        dC_dir = -(R_uv.T @ t_rel_b.ravel())
        if ctr is not None and len(scale_ratios) < 3:
            cx, cy = fg_centroids[uv_cand]
            ray_uv = R_uv.T @ np.array([(cx - pp[0]) / f_cur, (cy - pp[1]) / f_cur, 1.0])
            ray_uv /= np.linalg.norm(ray_uv)
            C_desired = ctr - (h_scale / fg_heights[uv_cand]) * ray_uv
            s_bridge = max(0.15, float(np.dot(C_desired - C_rv, dC_dir) / max(np.dot(dC_dir, dC_dir), 1e-12)))
            if scale_ratios:
                s_bridge = 0.5 * s_bridge + 0.5 * float(np.median(scale_ratios))
        elif scale_ratios:
            s_bridge = float(np.median(scale_ratios))
        else:
            s_bridge = 1.0
        poses_R[uv_cand] = R_uv
        poses_t[uv_cand] = R_rel_b @ poses_t[rv] + t_rel_b.ravel() * s_bridge
        return True

    triangulate_new(max_err=12.0, subset=allowed_tids)
    while len(registered) < K_views:
        candidates = sorted(
            [(sum(1 for tid in (allowed_tids if allowed_tids is not None else range(len(tracks)))
                  if tid in pts3d and any(vv == v for vv, _ in tracks[tid])), v)
             for v in range(K_views) if v not in reg_set],
            reverse=True,
        )
        added = False
        for cnt, v in candidates:
            if cnt >= 12 and try_pnp(v, min_inliers=12):
                registered.append(v)
                reg_set.add(v)
                added = True
                break
        if not added:
            bridges = []
            for rv in registered:
                for step_d in (1, -1, 2, -2):
                    uv_cand = (rv + step_d) % K_views
                    if uv_cand not in reg_set:
                        items_b = pair_tracks.get((min(rv, uv_cand), max(rv, uv_cand)), [])
                        if len(items_b) >= 10:
                            bridges.append((len(items_b), abs(step_d), rv, uv_cand))
            bridges.sort(key=lambda x: (x[1], -x[0]))
            for _, _, rv, uv_cand in bridges:
                if bridge_from(rv, uv_cand):
                    registered.append(uv_cand)
                    reg_set.add(uv_cand)
                    added = True
                    break
        if not added:
            if raise_on_fail:
                raise RuntimeError(f'Background SfM disconnected; unregistered views={[v+1 for v in range(K_views) if v not in reg_set]}')
            return None
        triangulate_new(max_err=12.0, subset=allowed_tids)
        f_cur, _, _, _, _ = _bundle_adjust_subset(
            registered, poses_R, poses_t, pts3d, tracks, f_cur, pp, fix_cam=va,
            f_scale=2.5, optimize_f=(optimize_f_inc and len(registered) >= 5),
            max_nfev=inc_max_nfev, allowed_tids=allowed_tids,
        )
        K_mat[0, 0] = K_mat[1, 1] = f_cur

    # Relaxed re-triangulation after all views register so loop-closure pairs join BA
    triangulate_new(max_err=80.0, subset=allowed_tids)
    f_cur, _, _, _, _ = _bundle_adjust_subset(
        registered, poses_R, poses_t, pts3d, tracks, f_cur, pp, fix_cam=va,
        f_scale=3.0, optimize_f=optimize_f_inc, max_nfev=max(inc_max_nfev, 45), allowed_tids=allowed_tids,
    )
    K_mat[0, 0] = K_mat[1, 1] = f_cur

    # Strict outlier pruning on background tracks
    triangulate_new(max_err=5.0, subset=allowed_tids)
    f_cur, err_px, _, obs_pt0, _ = _bundle_adjust_subset(
        registered, poses_R, poses_t, pts3d, tracks, f_cur, pp, fix_cam=va,
        f_scale=1.5, optimize_f=optimize_f_inc, max_nfev=max(inc_max_nfev, 45), allowed_tids=allowed_tids,
    )
    valid_tids = sorted(pts3d)
    pt_errs = [[] for _ in range(len(valid_tids))]
    for p_id, e in zip(obs_pt0, err_px):
        pt_errs[p_id].append(e)
    for idx_t, tid in enumerate(valid_tids):
        if len(pt_errs[idx_t]) < 2 or max(pt_errs[idx_t]) > 2.5:
            del pts3d[tid]

    if not pts3d:
        if raise_on_fail:
            raise RuntimeError('No valid background 3D tracks survived BA outlier pruning.')
        return None
    return va, poses_R, poses_t, pts3d, f_cur


def _joint_ellipsoid_ba(
    va, poses_R, poses_t, pts3d, tracks, f_init, pp,
    fg_centroids, dirs_2d, obs_sil, valid_sil, max_nfev=150,
):
    """Jointly optimize poses, shared focal, 3D background points, and 3D bounding ellipsoid tangent rays."""
    K_views = len(poses_R)
    rA = np.zeros((3, 3))
    rb = np.zeros(3)
    for rv in range(K_views):
        cx, cy = fg_centroids[rv]
        d_cam = np.array([(cx - pp[0]) / f_init, (cy - pp[1]) / f_init, 1.0])
        d_w = poses_R[rv].T @ d_cam
        d_w /= np.linalg.norm(d_w)
        P_p = np.eye(3) - np.outer(d_w, d_w)
        C_v = -(poses_R[rv].T @ poses_t[rv])
        rA += P_p
        rb += P_p @ C_v
    if np.linalg.cond(rA) <= 1e6:
        ctr_init = np.linalg.solve(rA, rb)
    else:
        ctr_init = np.mean([-(poses_R[v].T @ poses_t[v]) for v in range(K_views)], axis=0)
    d_init = np.array([np.linalg.norm(-(poses_R[v].T @ poses_t[v]) - ctr_init) for v in range(K_views)])
    w_med = float(np.median(obs_sil[valid_sil, 0] + obs_sil[valid_sil, 1])) if np.any(valid_sil) else 100.0
    h_med = float(np.median(obs_sil[valid_sil, 2] + obs_sil[valid_sil, 3])) if np.any(valid_sil) else 100.0
    rx_init = max(0.5 * float(np.median(d_init)) * w_med / f_init, 1e-3)
    ry_init = max(0.5 * float(np.median(d_init)) * h_med / f_init, 1e-3)
    r_init = np.array([rx_init, ry_init, rx_init], float)

    valid_tids = sorted(pts3d)
    tid_to_idx = {tid: idx for idx, tid in enumerate(valid_tids)}
    pts_arr = np.array([pts3d[tid] for tid in valid_tids], float)
    obs_cam, obs_pt_arr, obs_uv = [], [], []
    for tid in valid_tids:
        for v, uv in tracks[tid]:
            obs_cam.append(v)
            obs_pt_arr.append(tid_to_idx[tid])
            obs_uv.append(uv)
    obs_cam = np.array(obs_cam, int)
    obs_pt_arr = np.array(obs_pt_arr, int)
    obs_uv = np.array(obs_uv, float)

    other_cams = [v for v in range(K_views) if v != va]
    cam_map = {v: i for i, v in enumerate(other_cams)}
    n_cam = 6 * len(other_cams)
    n_ell = 9
    R_base = [r.copy() for r in poses_R]
    t_init = np.array([poses_t[v] for v in other_cams], float)
    t_scale = float(np.mean(np.linalg.norm(t_init, axis=1))) + 1e-8
    x0 = np.concatenate([
        np.hstack([np.zeros((len(other_cams), 3)), t_init]).ravel(),
        np.array([np.log(f_init)]),
        ctr_init,
        np.log(r_init),
        np.zeros(3),
        pts_arr.ravel(),
    ])
    n_bg = len(obs_cam)
    n_dirs = len(dirs_2d)
    n_sil = n_dirs * K_views
    n_res = 2 * n_bg + n_sil + 2 * K_views + 4
    ell_off = n_cam + 1
    pts_off = ell_off + n_ell
    A = lil_matrix((n_res, len(x0)), dtype=int)
    for k in range(n_bg):
        c = obs_cam[k]
        p = obs_pt_arr[k]
        if c in cam_map:
            A[2 * k:2 * k + 2, cam_map[c] * 6:cam_map[c] * 6 + 6] = 1
        A[2 * k:2 * k + 2, n_cam] = 1
        A[2 * k:2 * k + 2, pts_off + 3 * p:pts_off + 3 * p + 3] = 1
    for v in range(K_views):
        rs = 2 * n_bg + n_dirs * v
        if v in cam_map:
            A[rs:rs + n_dirs, cam_map[v] * 6:cam_map[v] * 6 + 6] = 1
        A[rs:rs + n_dirs, n_cam] = 1
        A[rs:rs + n_dirs, ell_off:ell_off + n_ell] = 1
        rc = 2 * n_bg + n_sil + 2 * v
        if v in cam_map:
            A[rc:rc + 2, cam_map[v] * 6:cam_map[v] * 6 + 6] = 1
        A[rc:rc + 2, n_cam] = 1
        A[rc:rc + 2, ell_off:ell_off + 3] = 1
    A[-4, :n_cam] = 1
    A[-3:, ell_off + 6:ell_off + 9] = 1

    w_dirs = np.array([0.5, 0.5, 0.8, 0.8, 0.4, 0.4, 0.4, 0.4], float) * valid_sil[:, None]
    nx = dirs_2d[None, :, 0]
    ny = dirs_2d[None, :, 1]

    def res_joint(x):
        cp = x[:n_cam].reshape(len(other_cams), 6)
        f = np.exp(np.clip(x[n_cam], np.log(50.0), np.log(50000.0)))
        c_ell = x[ell_off:ell_off + 3]
        r_ell = np.exp(np.clip(x[ell_off + 3:ell_off + 6], -8.0, 4.0))
        theta_e = x[ell_off + 6:ell_off + 9]
        R_ell = exp_rotation(theta_e)
        Q_ell = R_ell @ np.diag(r_ell**2) @ R_ell.T
        pts = x[pts_off:].reshape(len(pts_arr), 3)

        R_all = np.empty((K_views, 3, 3))
        t_all = np.empty((K_views, 3))
        R_all[va] = R_base[va]
        t_all[va] = poses_t[va]
        for idx, v in enumerate(other_cams):
            R_all[v] = exp_rotation(cp[idx, :3]) @ R_base[v]
            t_all[v] = cp[idx, 3:6]

        Xc = np.einsum('nij,nj->ni', R_all[obs_cam], pts[obs_pt_arr]) + t_all[obs_cam]
        z = np.where(np.abs(Xc[:, 2]) > 1e-4, Xc[:, 2], 1e-4)
        pred_bg = f * Xc[:, :2] / z[:, None] + pp[None, :]
        err_bg = (pred_bg - obs_uv).ravel()

        c_cam = np.einsum('nij,j->ni', R_all, c_ell) + t_all
        Q_cam = np.einsum('nij,jk,nlk->nil', R_all, Q_ell, R_all)
        A_mat = c_cam[:, :, None] * c_cam[:, None, :] - Q_cam
        A22 = np.maximum(A_mat[:, 2, 2], 1e-6)
        bq = A_mat[:, 2, 0:1] * nx + A_mat[:, 2, 1:2] * ny
        cq = A_mat[:, 0, 0:1] * nx**2 + 2.0 * A_mat[:, 0, 1:2] * nx * ny + A_mat[:, 1, 1:2] * ny**2
        disc = np.maximum(bq**2 - A22[:, None] * cq, 0.0)
        pred_sil = f * (bq + np.sqrt(disc)) / A22[:, None]
        err_sil = (w_dirs * (pred_sil - obs_sil)).ravel()

        pred_c = f * c_cam[:, :2] / np.maximum(c_cam[:, 2:3], 1e-4) + pp[None, :]
        err_c = (0.25 * valid_sil[:, None] * (pred_c - fg_centroids)).ravel()
        err_s = np.array([10.0 * (np.mean(np.linalg.norm(t_all[other_cams], axis=1)) - t_scale)])
        err_reg = 1e-2 * theta_e
        return np.concatenate([err_bg, err_sil, err_c, err_s, err_reg])

    sol = least_squares(res_joint, x0, jac_sparsity=A, loss='soft_l1', f_scale=2.0, max_nfev=max_nfev, xtol=1e-7, ftol=1e-7)
    cp = sol.x[:n_cam].reshape(len(other_cams), 6)
    f_opt = float(np.exp(np.clip(sol.x[n_cam], np.log(50.0), np.log(50000.0))))
    ctr_opt = sol.x[ell_off:ell_off + 3]
    pts_opt = sol.x[pts_off:].reshape(len(pts_arr), 3)
    R_opt = [r.copy() for r in R_base]
    t_opt = [tv.copy() for tv in poses_t]
    for idx, v in enumerate(other_cams):
        R_opt[v] = exp_rotation(cp[idx, :3]) @ R_base[v]
        t_opt[v] = cp[idx, 3:6]

    bg_err = np.linalg.norm(sol.fun[:2 * n_bg].reshape(-1, 2), axis=1)
    sil_raw = sol.fun[2 * n_bg:2 * n_bg + n_sil].reshape(K_views, n_dirs)
    sil_err = sil_raw[valid_sil] / np.maximum(w_dirs[valid_sil], 1e-8)
    mean_bg_cost = float(np.mean(np.sqrt(1.0 + (bg_err / 2.0)**2) - 1.0)) if len(bg_err) else 0.0
    mean_sil_cost = float(np.mean(np.sqrt(1.0 + (sil_err / 4.0)**2) - 1.0)) if sil_err.size else 0.0
    if len(pts_opt) >= 4:
        sv = np.linalg.svd(pts_opt - pts_opt.mean(0), compute_uv=False)
        s3_s1 = float(sv[-1] / max(sv[0], 1e-12))
    else:
        s3_s1 = 0.0
    return dict(
        f_opt=f_opt, R_opt=R_opt, t_opt=t_opt, ctr_opt=ctr_opt,
        pts_opt=pts_opt, valid_tids=valid_tids, bg_err=bg_err, sil_err=sil_err,
        n_points=len(valid_tids), n_obs=int(n_bg), s3_s1=s3_s1,
        score=mean_bg_cost + 0.35 * mean_sil_cost,
    )


def _extract_support_plane(pts_bg_plane, C_work, threshold=0.06, n_iters=160, seed=42):
    """Fit a deterministic RANSAC + SVD support plane in working coordinates."""
    pts = np.asarray(pts_bg_plane, dtype=float)
    cams = np.asarray(C_work, dtype=float)
    n_pts = len(pts)
    if n_pts < 3:
        normal = np.array([0.0, 0.0, 1.0], dtype=float)
        p0 = np.zeros(3, dtype=float)
        offset = 0.0
        return dict(
            valid=False,
            normal=normal.tolist(),
            point=p0.tolist(),
            offset=offset,
            safe_offset=offset - 0.015,
            inlier_ratio=0.0,
            inliers=0,
        )

    rng = np.random.default_rng(seed)
    best_inl = None
    best_cnt = -1
    best_err_sum = np.inf
    for _ in range(n_iters):
        idx = rng.choice(n_pts, size=3, replace=False)
        pa, pb, pc = pts[idx]
        n_cand = np.cross(pb - pa, pc - pa)
        n_norm = float(np.linalg.norm(n_cand))
        if n_norm < 1e-8:
            continue
        n_cand = n_cand / n_norm
        dists = np.abs((pts - pa) @ n_cand)
        inl = dists <= threshold
        cnt = int(inl.sum())
        err_sum = float(dists[inl].sum()) if cnt > 0 else np.inf
        if cnt > best_cnt or (cnt == best_cnt and err_sum < best_err_sum):
            best_cnt = cnt
            best_inl = inl
            best_err_sum = err_sum

    if best_inl is None or best_cnt < 3:
        p0 = pts.mean(axis=0)
        _, _, vh = np.linalg.svd(pts - p0, full_matrices=False)
        normal = vh[-1]
    else:
        inl_pts = pts[best_inl]
        p0 = inl_pts.mean(axis=0)
        _, _, vh = np.linalg.svd(inl_pts - p0, full_matrices=False)
        normal = vh[-1]

    n_norm = float(np.linalg.norm(normal))
    if n_norm > 1e-12:
        normal = normal / n_norm

    if float(np.median((cams - p0) @ normal)) < 0.0:
        normal = -normal

    refined_inl = np.abs((pts - p0) @ normal) <= threshold
    n_inliers = int(refined_inl.sum())
    inlier_ratio = float(n_inliers) / float(n_pts)
    min_cam_height = float(np.min((cams - p0) @ normal))
    valid_plane = bool(
        n_pts >= 25
        and inlier_ratio >= 0.45
        and min_cam_height > 0.20
    )
    offset = float(np.dot(p0, normal))
    safe_offset = offset - 0.015
    return dict(
        valid=valid_plane,
        normal=normal.tolist(),
        point=p0.tolist(),
        offset=offset,
        safe_offset=safe_offset,
        inlier_ratio=inlier_ratio,
        inliers=n_inliers,
    )


def calibrate_cameras_from_raw(raw_paths, masks, transforms, size, dataset_summary_path=None, ring_window=2):
    """Calibrate all cameras using full raw background photos + silhouette ellipsoid tangency BA."""
    raw_paths = [Path(p) for p in raw_paths]
    crop_info = json.loads(Path(dataset_summary_path).read_text(encoding='utf-8')) if dataset_summary_path else None
    _, (W, H), pair_matches, tracks = _build_raw_tracks(raw_paths, ring_window=ring_window)
    K_views = len(raw_paths)
    if K_views < 2:
        raise ValueError('At least 2 raw views required for background SfM.')

    fg_masks, fg_centroids, fg_heights = _map_masks_to_raw(masks, transforms, size, W, H, crop_info=crop_info)
    f_est = _estimate_initial_focal(pair_matches, W, H)
    pp = np.array([W / 2.0, H / 2.0])
    dirs_2d, obs_sil, valid_sil = _extract_silhouette_bounds(fg_masks, pp)

    pair_tracks = {}
    for tid, tr in enumerate(tracks):
        views = {v: uv for v, uv in tr}
        vs = sorted(views)
        for a_i in range(len(vs)):
            for b_i in range(a_i + 1, len(vs)):
                pair_tracks.setdefault((vs[a_i], vs[b_i]), []).append((tid, views[vs[a_i]], views[vs[b_i]]))

    if not pair_tracks:
        raise RuntimeError('No SIFT matches found across raw background images.')

    # Multi-seed focal screening on a balanced track subset so planar/low-relief scenes do not lock into biased f_est
    screen_tids = _select_screening_tracks(tracks, max_tracks=500)
    n_screen = max(len(screen_tids), 1)
    best_mult = 1.0
    best_f_seed = f_est
    best_score = np.inf
    for mult in (0.85, 0.95, 1.0, 1.10, 1.22):
        pg = _build_pose_graph_for_focal(
            f_est * mult, K_views, pp, tracks, pair_tracks, fg_centroids, fg_heights,
            allowed_tids=screen_tids, inc_max_nfev=25, optimize_f_inc=False, raise_on_fail=False,
        )
        if pg is None:
            continue
        va_s, R_s, t_s, pts_s, f_s = pg
        res_s = _joint_ellipsoid_ba(
            va_s, R_s, t_s, pts_s, tracks, f_s, pp,
            fg_centroids, dirs_2d, obs_sil, valid_sil, max_nfev=50,
        )
        cov = res_s['n_points'] / n_screen
        sc = res_s['score'] + 0.08 * (1.0 - cov)
        if sc < best_score:
            best_score = sc
            best_mult = mult
            best_f_seed = res_s['f_opt']

    # Full all-track reconstruction + joint ellipsoid tangency BA at winning refined focal seed
    va, poses_R, poses_t, pts3d, f_cur = _build_pose_graph_for_focal(
        best_f_seed, K_views, pp, tracks, pair_tracks, fg_centroids, fg_heights,
        allowed_tids=None, inc_max_nfev=60, optimize_f_inc=False, raise_on_fail=True,
    )
    res_full = _joint_ellipsoid_ba(
        va, poses_R, poses_t, pts3d, tracks, f_cur, pp,
        fg_centroids, dirs_2d, obs_sil, valid_sil, max_nfev=150,
    )

    f_opt = res_full['f_opt']
    R_opt = res_full['R_opt']
    t_opt = res_full['t_opt']
    ctr_opt = res_full['ctr_opt']
    bg_err = res_full['bg_err']
    sil_err = res_full['sil_err']

    C_raw = np.array([-(R_opt[v].T @ t_opt[v]) for v in range(K_views)])
    mean_d = float(np.linalg.norm(C_raw - ctr_opt[None, :], axis=1).mean())

    pts_full = res_full['pts_opt']
    valid_tids_full = res_full['valid_tids']
    is_bg_pt = np.array([
        all(not fg_masks[v][min(H - 1, max(0, int(round(uv[1])))), min(W - 1, max(0, int(round(uv[0]))))]
            for v, uv in tracks[tid])
        for tid in valid_tids_full
    ], dtype=bool)
    d_ctr = np.linalg.norm(pts_full - ctr_opt[None, :], axis=1)
    near_bg = is_bg_pt & (d_ctr <= 2.0 * mean_d)
    pts_bg_eval = (
        pts_full[near_bg] if int(near_bg.sum()) >= 8
        else (pts_full[is_bg_pt] if int(is_bg_pt.sum()) >= 8 else pts_full)
    )
    if len(pts_bg_eval) >= 4:
        sv_bg = np.linalg.svd(pts_bg_eval - pts_bg_eval.mean(0), compute_uv=False)
        bg_thickness_ratio = float(sv_bg[-1] / max(sv_bg[0], 1e-12))
    else:
        bg_thickness_ratio = 0.0
    planar_background = bool(bg_thickness_ratio < 0.08)

    ws = 3.2 / max(mean_d, 1e-8)
    C_work = (C_raw - ctr_opt[None, :]) * ws
    g_work = np.array(R_opt, float)
    near_bg_plane = is_bg_pt & (d_ctr <= 2.2 * mean_d)
    pts_plane_raw = pts_full[near_bg_plane] if int(near_bg_plane.sum()) >= 25 else pts_bg_eval
    pts_bg_plane = (pts_plane_raw - ctr_opt[None, :]) * ws
    support_plane = _extract_support_plane(pts_bg_plane, C_work)

    # Map raw intrinsics (f_opt, pp) -> working normalized coordinates [-0.5, 0.5]
    lf_work = np.empty(K_views, float)
    pp_work = np.empty((K_views, 2), float)
    for v, tr in enumerate(transforms):
        off = np.array(tr['offset_px'], float)
        s_load = float(tr['resize_scale'])
        orig_w, orig_h = tr['original_size']
        if crop_info is not None:
            info_v = crop_info[v]
            x0_c, y0_c, _, _ = info_v['crop_box']
            cs = float(info_v['crop_side'])
            s_crop = float(orig_w) / cs  # orig images are square crop_side -> output_size (e.g. 512)
            tot = s_crop * s_load
            f_px = f_opt * tot
            pp_px = (pp - np.array([x0_c, y0_c])) * tot + off
        else:
            s_raw_to_orig = float(orig_w) / float(W)
            tot = s_raw_to_orig * s_load
            f_px = f_opt * tot
            pp_px = pp * tot + off
        lf_work[v] = np.log(f_px / size)
        pp_work[v] = pp_px / size - 0.5

    info = dict(
        mode='background_sfm_calibrated',
        raw_size=[W, H],
        shared_focal_raw_px=float(f_opt),
        bg_points_3d=int(res_full['n_points']),
        bg_observations=int(res_full['n_obs']),
        bg_reproj_median_px=float(np.median(bg_err)),
        bg_reproj_rms_px=float(np.sqrt(np.mean(bg_err**2))),
        bg_thickness_ratio=float(bg_thickness_ratio),
        planar_background=planar_background,
        focal_seed_selected=float(best_mult),
        silhouette_tangency_median_px=float(np.median(np.abs(sil_err))) if sil_err.size else 0.0,
        calibrated_views=list(range(K_views)),
        uncalibrated_views=[],
        support_plane=support_plane,
    )
    return dict(C=C_work, g=g_work, lf=lf_work, pp=pp_work), info
