"""Multi-view Visual Hull carving and smooth sphere-topology shrink-wrap initialization."""
import numpy as np
from igl.predicates import find_self_intersections
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import binary_fill_holes, distance_transform_edt, gaussian_filter, label
from scipy.spatial import cKDTree

from .mesh import laplacian, sphere, subdivide


def _has_intersections(X, faces):
    found, _, _ = find_self_intersections(
        np.ascontiguousarray(X, dtype=float),
        np.ascontiguousarray(faces, dtype=np.int64),
        True,
    )
    return bool(found)


def _extremity_smooth_scale(X):
    """Halve smoothing shrinkage on top-15% protruding extremity vertices."""
    r_dist = np.linalg.norm(X - X.mean(0), axis=1)
    if float(np.ptp(r_dist)) <= 1e-4:
        return np.ones((len(X), 1), float)
    r_thr = float(np.percentile(r_dist, 85.0))
    return np.where(r_dist >= r_thr, 0.5, 1.0)[:, None]


def _shrink_wrap_level(X, faces, sdf_and_grad, steps, sdf_w, smooth_w):
    """Run SDF shrink-wrap iterations with per-step edge-length clamping and libigl intersection guards."""
    L = laplacian(len(X), faces)
    edges = np.unique(
        np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1),
        axis=0,
    )
    def _step_disp(X_cur, cap_frac):
        val, grad = sdf_and_grad(X_cur)
        lap = L @ X_cur
        lap_n = np.sum(lap * grad, axis=1, keepdims=True) * grad
        lap_t = lap - lap_n
        evec = X_cur[edges[:, 1]] - X_cur[edges[:, 0]]
        elen = np.linalg.norm(evec, axis=1)
        med_e = max(float(np.median(elen)), 1e-6)
        f_edge = (0.14 * (elen - med_e) / np.maximum(elen, 1e-6))[:, None] * evec
        eq_force = np.zeros_like(X_cur)
        np.add.at(eq_force, edges[:, 0], f_edge)
        np.add.at(eq_force, edges[:, 1], -f_edge)
        eq_force -= np.sum(eq_force * grad, axis=1, keepdims=True) * grad
        smooth_scale = _extremity_smooth_scale(X_cur)
        disp = -sdf_w * val[:, None] * grad - smooth_w * smooth_scale * (lap_t + 0.35 * lap_n) + eq_force
        cap = max(cap_frac * float(np.percentile(elen, 10)), 1e-4)
        dnorm = np.linalg.norm(disp, axis=1, keepdims=True)
        return disp * np.minimum(1.0, cap / np.maximum(dnorm, 1e-12))

    X_safe = X.copy()
    step_idx = 0
    batch = 5
    while step_idx < steps:
        end_idx = min(steps, step_idx + batch)
        X_cur = X_safe.copy()
        for _ in range(step_idx, end_idx):
            X_cur = X_cur + _step_disp(X_cur, 0.30)
        if not _has_intersections(X_cur, faces):
            X_safe = X_cur
            step_idx = end_idx
            continue
        # Replay colliding batch step-by-step with step halving so mesh stays 0-intersection
        for _ in range(step_idx, end_idx):
            disp = _step_disp(X_safe, 0.25)
            moved = False
            for frac in (0.5, 0.25, 0.125, 0.0625):
                X_try = X_safe + frac * disp
                if not _has_intersections(X_try, faces):
                    X_safe = X_try
                    moved = True
                    break
            if not moved:
                X_try = X_safe - (0.35 * smooth_w) * _extremity_smooth_scale(X_safe) * (L @ X_safe)
                if not _has_intersections(X_try, faces):
                    X_safe = X_try
                else:
                    return X_safe
        step_idx = end_idx
    return X_safe


def _relax_vertex_separation(X, faces, sdf_and_grad, steps=6, min_edge_frac=0.45):
    """Tangential relaxation and minimum vertex-separation pass guarded by libigl."""
    X_cur = X.copy()
    L = laplacian(len(X_cur), faces)
    edges = np.unique(
        np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1),
        axis=0,
    )
    for _ in range(steps):
        val, grad = sdf_and_grad(X_cur)
        evec = X_cur[edges[:, 1]] - X_cur[edges[:, 0]]
        elen = np.linalg.norm(evec, axis=1)
        med_e = max(float(np.median(elen)), 1e-6)
        min_sep = min_edge_frac * med_e

        lap = L @ X_cur
        lap_t = lap - np.sum(lap * grad, axis=1, keepdims=True) * grad

        rep = np.zeros_like(X_cur)
        close_pairs = cKDTree(X_cur).query_pairs(min_sep)
        if close_pairs:
            pair_arr = np.array(sorted(close_pairs), int)
            diff = X_cur[pair_arr[:, 0]] - X_cur[pair_arr[:, 1]]
            dist = np.linalg.norm(diff, axis=1)
            need = dist < min_sep
            if np.any(need):
                pa = pair_arr[need]
                d_n = dist[need]
                u_n = diff[need] / np.maximum(d_n[:, None], 1e-12)
                push = (0.35 * (min_sep - d_n))[:, None] * u_n
                np.add.at(rep, pa[:, 0], push)
                np.add.at(rep, pa[:, 1], -push)
        rep -= np.sum(rep * grad, axis=1, keepdims=True) * grad

        smooth_scale = _extremity_smooth_scale(X_cur)
        disp = -0.18 * smooth_scale * lap_t + rep - 0.15 * val[:, None] * grad
        cap = max(0.22 * float(np.percentile(elen, 10)), 1e-4)
        dnorm = np.linalg.norm(disp, axis=1, keepdims=True)
        disp = disp * np.minimum(1.0, cap / np.maximum(dnorm, 1e-12))

        moved = False
        for frac in (1.0, 0.5, 0.25, 0.125):
            X_try = X_cur + frac * disp
            if not _has_intersections(X_try, faces):
                X_cur = X_try
                moved = True
                break
        if not moved:
            break
    return X_cur


def build_visual_hull_mesh(masks, C_work, g_work, lf_work, pp_work, size, subdivisions=3, grid_res=112,
                           support_plane=None):
    """Carve 3D Visual Hull from calibrated cameras/masks and shrink-wrap an equilateral sphere mesh."""
    K_views = len(masks)
    bound = 1.15
    lin = np.linspace(-bound, bound, grid_res)
    step_vox = (2.0 * bound) / (grid_res - 1)
    gx, gy, gz = np.meshgrid(lin, lin, lin, indexing='ij')
    pts = np.stack([gx, gy, gz], axis=-1).reshape(-1, 3)

    votes = np.zeros(len(pts), dtype=np.int32)
    for v in range(K_views):
        q = (pts - C_work[v]) @ g_work[v].T
        f_px = np.exp(lf_work[v]) * size
        pp_px = (pp_work[v] + 0.5) * size
        ix = np.round(f_px * q[:, 0] / np.maximum(q[:, 2], 1e-4) + pp_px[0]).astype(int)
        iy = np.round(f_px * q[:, 1] / np.maximum(q[:, 2], 1e-4) + pp_px[1]).astype(int)
        ib = np.flatnonzero((q[:, 2] > 0.1) & (ix >= 0) & (ix < size) & (iy >= 0) & (iy < size))
        votes[ib] += masks[v][iy[ib], ix[ib]]

    occ = (votes >= K_views).reshape(grid_res, grid_res, grid_res)
    if occ.sum() < 500 and K_views > 2:
        occ = (votes >= K_views - 1).reshape(grid_res, grid_res, grid_res)

    n_sp = None
    safe_off = None
    if support_plane is not None and support_plane.get('valid'):
        n_cand = np.asarray(support_plane['normal'], float)
        n_norm = float(np.linalg.norm(n_cand))
        if n_norm > 1e-12:
            n_sp = n_cand / n_norm
            safe_off = float(support_plane.get('safe_offset', support_plane['offset']))
            occ_plane = occ & ((pts @ n_sp) >= safe_off - step_vox).reshape(grid_res, grid_res, grid_res)
            if occ_plane.sum() >= 100:
                occ = occ_plane

    if occ.sum() < 100:
        raise RuntimeError('Visual hull is nearly empty; check camera calibration or masks.')

    lbl, n_cc = label(occ)
    if n_cc > 0:
        counts = np.bincount(lbl.ravel())
        counts[0] = 0
        occ = (lbl == counts.argmax())
    occ = binary_fill_holes(occ)

    smooth_occ = gaussian_filter(occ.astype(float), sigma=0.85) >= 0.45
    sdf_grid = (distance_transform_edt(~smooth_occ) - distance_transform_edt(smooth_occ)) * step_vox
    if n_sp is not None:
        sdf_plane = ((safe_off + 0.5 * step_vox) - (pts @ n_sp)).reshape(grid_res, grid_res, grid_res)
        sdf_grid = np.maximum(sdf_grid, sdf_plane)
    interp = RegularGridInterpolator((lin, lin, lin), sdf_grid, bounds_error=False, fill_value=2.0)

    def sdf_and_grad(X):
        val = interp(X)
        eps = step_vox * 0.5
        grad = np.empty_like(X)
        for d in range(3):
            dp = np.zeros(3)
            dp[d] = eps
            grad[:, d] = (interp(X + dp) - interp(X - dp)) / (2.0 * eps)
        nrm = np.linalg.norm(grad, axis=1, keepdims=True)
        return val, grad / np.maximum(nrm, 1e-8)

    # Coarse shrink-wrap at 642V (sphere(3)) then optional subdivision up to requested level
    base_level = min(3, max(1, int(subdivisions)))
    X, faces = sphere(base_level)
    X = X * 1.05
    X = _shrink_wrap_level(X, faces, sdf_and_grad, steps=90, sdf_w=0.35, smooth_w=0.18)

    for _ in range(max(0, int(subdivisions) - base_level)):
        X_sub, faces_sub = subdivide(X, faces)
        if _has_intersections(X_sub, faces_sub):
            break
        X, faces = _shrink_wrap_level(X_sub, faces_sub, sdf_and_grad, steps=50, sdf_w=0.30, smooth_w=0.22), faces_sub

    X = _relax_vertex_separation(X, faces, sdf_and_grad, steps=6)

    if n_sp is not None:
        L = laplacian(len(X), faces)
        for _ in range(12):
            h_v = X @ n_sp - safe_off
            min_h = float(h_v.min())
            if min_h >= 0.0:
                break
            # Prefer a strictly monotone height collar first so vertex vertical ordering never inverts
            pen_max = -min_h + 1e-4
            band = max(4.0 * pen_max, 0.04)
            in_collar = h_v < band
            t_c = np.clip((h_v[in_collar] - min_h) / max(band - min_h, 1e-8), 0.0, 1.0)
            h_new = 1e-4 + t_c * (band - 1e-4)
            disp_mono = np.zeros_like(X)
            disp_mono[in_collar] = (h_new - h_v[in_collar])[:, None] * n_sp[None, :]
            moved = False
            for frac in (1.0, 0.5, 0.25, 0.125):
                X_try = X + frac * disp_mono
                if not _has_intersections(X_try, faces):
                    X = X_try
                    moved = True
                    break
            if not moved:
                below = h_v < 0.0
                disp = np.zeros_like(X)
                disp[below] = (-h_v[below] + 1e-4)[:, None] * n_sp[None, :]
                lap = L @ X
                lap_t = lap - np.sum(lap * n_sp[None, :], axis=1, keepdims=True) * n_sp[None, :]
                disp[below] -= 0.15 * lap_t[below]
                for frac in (0.5, 0.25, 0.125, 0.0625):
                    X_try = X + frac * disp
                    if not _has_intersections(X_try, faces):
                        X = X_try
                        moved = True
                        break
            if not moved:
                break

    return X, faces
