"""Pha 4: Multi-view visibility-aware RGB texture baking, textured rendering, glTF/OBJ export, and metric height scaling."""
from collections import deque
import io
import json
import struct
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion

from .geometry import project
from .rotations import look_at


def rasterize_depth_and_faces(X, faces, C, g, f_px, pp_px, size=(512, 512)):
    """Perspective-correct z-buffer returning (depth_map, face_id_map, bary_map)."""
    width, height = size
    zbuffer = np.full((height, width), np.inf, float)
    face_map = np.full((height, width), -1, int)
    bary_map = np.zeros((height, width, 3), float)
    uv, z = project(X, C, g, f_px, size)
    uv = uv + np.asarray(pp_px, float) - np.asarray(size, float) / 2.0

    zf = z[faces]
    ok = np.all(zf > 0.05, axis=1)
    p = uv[faces]
    xmin = np.maximum(0, np.floor(p[:, :, 0].min(axis=1)).astype(int))
    xmax = np.minimum(width - 1, np.ceil(p[:, :, 0].max(axis=1)).astype(int))
    ymin = np.maximum(0, np.floor(p[:, :, 1].min(axis=1)).astype(int))
    ymax = np.minimum(height - 1, np.ceil(p[:, :, 1].max(axis=1)).astype(int))
    den = (p[:, 1, 1] - p[:, 2, 1]) * (p[:, 0, 0] - p[:, 2, 0]) + (p[:, 2, 0] - p[:, 1, 0]) * (p[:, 0, 1] - p[:, 2, 1])
    ok &= (xmin <= xmax) & (ymin <= ymax) & (np.abs(den) >= 1e-10)
    fids = np.flatnonzero(ok)
    if not len(fids):
        return zbuffer, face_map, bary_map

    w_box = xmax[fids] - xmin[fids] + 1
    h_box = ymax[fids] - ymin[fids] + 1
    areas = w_box * h_box
    big = areas > 4096
    small_fids = fids[~big]
    if len(small_fids):
        sb_w = w_box[~big]
        sb_ar = areas[~big]
        # Chunk small-bbox triangles so temporary arrays stay bounded in RAM
        cum_ar = np.cumsum(sb_ar)
        start_idx = 0
        while start_idx < len(small_fids):
            limit = (cum_ar[start_idx - 1] if start_idx > 0 else 0) + 1_500_000
            end_idx = int(np.searchsorted(cum_ar, limit, side='right'))
            end_idx = max(end_idx, start_idx + 1)
            cf = small_fids[start_idx:end_idx]
            cw = sb_w[start_idx:end_idx]
            car = sb_ar[start_idx:end_idx]
            start_idx = end_idx

            tot = int(car.sum())
            if tot <= 0:
                continue
            rep_f = np.repeat(cf, car)
            starts = np.cumsum(car) - car
            loc = np.arange(tot) - np.repeat(starts, car)
            rep_w = np.repeat(cw, car)
            px_x = np.repeat(xmin[cf], car) + (loc % rep_w)
            px_y = np.repeat(ymin[cf], car) + (loc // rep_w)
            xx = px_x + 0.5
            yy = px_y + 0.5
            pf = p[rep_f]
            df = den[rep_f]
            a = ((pf[:, 1, 1] - pf[:, 2, 1]) * (xx - pf[:, 2, 0]) + (pf[:, 2, 0] - pf[:, 1, 0]) * (yy - pf[:, 2, 1])) / df
            b = ((pf[:, 2, 1] - pf[:, 0, 1]) * (xx - pf[:, 2, 0]) + (pf[:, 0, 0] - pf[:, 2, 0]) * (yy - pf[:, 2, 1])) / df
            c = 1.0 - a - b
            inside = (a >= -1e-6) & (b >= -1e-6) & (c >= -1e-6)
            if not np.any(inside):
                continue
            fi_in = rep_f[inside]
            pix = px_y[inside] * width + px_x[inside]
            a_in = a[inside]
            b_in = b[inside]
            c_in = c[inside]
            inv_z = a_in / z[faces[fi_in, 0]] + b_in / z[faces[fi_in, 1]] + c_in / z[faces[fi_in, 2]]
            depth = 1.0 / np.maximum(inv_z, 1e-12)
            order = np.lexsort((fi_in, depth, pix))
            pix_s = pix[order]
            first = np.empty(len(pix_s), bool)
            first[0] = True
            first[1:] = pix_s[1:] != pix_s[:-1]
            win = order[first]
            wy = pix[win] // width
            wx = pix[win] % width
            keep = depth[win] < zbuffer[wy, wx]
            if np.any(keep):
                win = win[keep]
                wy = wy[keep]
                wx = wx[keep]
                d_w = depth[win]
                f_w = fi_in[win]
                zbuffer[wy, wx] = d_w
                face_map[wy, wx] = f_w
                bary_map[wy, wx, 0] = a_in[win] / z[faces[f_w, 0]] * d_w
                bary_map[wy, wx, 1] = b_in[win] / z[faces[f_w, 1]] * d_w
                bary_map[wy, wx, 2] = c_in[win] / z[faces[f_w, 2]] * d_w

    for fi in fids[big]:
        face = faces[fi]
        pf = p[fi]
        yy, xx = np.mgrid[ymin[fi]:ymax[fi] + 1, xmin[fi]:xmax[fi] + 1]
        xx = xx + 0.5
        yy = yy + 0.5
        a = ((pf[1, 1] - pf[2, 1]) * (xx - pf[2, 0]) + (pf[2, 0] - pf[1, 0]) * (yy - pf[2, 1])) / den[fi]
        b = ((pf[2, 1] - pf[0, 1]) * (xx - pf[2, 0]) + (pf[0, 0] - pf[2, 0]) * (yy - pf[2, 1])) / den[fi]
        c = 1.0 - a - b
        inv_z = a / z[face[0]] + b / z[face[1]] + c / z[face[2]]
        depth = 1.0 / np.maximum(inv_z, 1e-12)
        old = zbuffer[ymin[fi]:ymax[fi] + 1, xmin[fi]:xmax[fi] + 1]
        use = (a >= -1e-6) & (b >= -1e-6) & (c >= -1e-6) & (depth < old)
        if np.any(use):
            old[use] = depth[use]
            face_map[ymin[fi]:ymax[fi] + 1, xmin[fi]:xmax[fi] + 1][use] = fi
            sub_b = bary_map[ymin[fi]:ymax[fi] + 1, xmin[fi]:xmax[fi] + 1]
            # Perspective-correct barycentric weights on the 3D triangle!
            wa = a[use] / z[face[0]] * depth[use]
            wb = b[use] / z[face[1]] * depth[use]
            wc = c[use] / z[face[2]] * depth[use]
            sub_b[use] = np.column_stack([wa, wb, wc])
    return zbuffer, face_map, bary_map


def _build_triangle_atlas(T, cell_px=24, pad=2):
    """Pack T triangles into a distortion-free padded grid atlas with zero UV overlap."""
    n_cells = (T + 1) // 2
    grid = int(np.ceil(np.sqrt(n_cells)))
    tex_size = grid * cell_px
    inner = cell_px - 2 * pad
    # Precompute local pixel coordinates inside a cell
    yy, xx = np.mgrid[0:cell_px, 0:cell_px]
    lx = (xx.ravel() + 0.5 - pad) / inner
    ly = (yy.ravel() + 0.5 - pad) / inner
    # Even triangle (0,0)-(1,0)-(0,1): bary = (1-u-v, u, v), assigned where lx + ly <= 1
    # Odd triangle (1,1)-(0,1)-(1,0): bary = (u+v-1, 1-u, 1-v), assigned where lx + ly > 1
    even_mask = (lx + ly) <= 1.0001
    odd_mask = ~even_mask

    # UV coordinates in [0, 1] with V=0 at top (PIL/image space) -> glTF uses same top-left origin!
    face_uvs = np.zeros((T, 3, 2), float)
    lx_clip = np.clip(lx, 0.0, 1.0)
    ly_clip = np.clip(ly, 0.0, 1.0)

    def clip_bary_even(u, v):
        s = u + v
        over = s > 1.0
        u = np.where(over, u / np.maximum(s, 1e-12), u)
        v = np.where(over, v / np.maximum(s, 1e-12), v)
        return np.column_stack([np.maximum(1.0 - u - v, 0.0), u, v])

    def clip_bary_odd(u, v):
        b1 = 1.0 - u
        b2 = 1.0 - v
        s = b1 + b2
        over = s > 1.0
        b1 = np.where(over, b1 / np.maximum(s, 1e-12), b1)
        b2 = np.where(over, b2 / np.maximum(s, 1e-12), b2)
        return np.column_stack([np.maximum(1.0 - b1 - b2, 0.0), b1, b2])

    bary_even = clip_bary_even(lx_clip[even_mask], ly_clip[even_mask])
    bary_odd = clip_bary_odd(lx_clip[odd_mask], ly_clip[odd_mask])
    px_even_x = xx.ravel()[even_mask]
    px_even_y = yy.ravel()[even_mask]
    px_odd_x = xx.ravel()[odd_mask]
    px_odd_y = yy.ravel()[odd_mask]

    fi_all = np.arange(T)
    cell_all = fi_all // 2
    ox_all = (cell_all % grid) * cell_px
    oy_all = (cell_all // grid) * cell_px

    corners_even = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    corners_odd = np.array([[1.0, 1.0], [0.0, 1.0], [1.0, 0.0]])
    ev = fi_all[0::2]
    od = fi_all[1::2]
    face_uvs[ev, :, 0] = (ox_all[ev, None] + pad + corners_even[None, :, 0] * inner) / tex_size
    face_uvs[ev, :, 1] = (oy_all[ev, None] + pad + corners_even[None, :, 1] * inner) / tex_size
    if len(od):
        face_uvs[od, :, 0] = (ox_all[od, None] + pad + corners_odd[None, :, 0] * inner) / tex_size
        face_uvs[od, :, 1] = (oy_all[od, None] + pad + corners_odd[None, :, 1] * inner) / tex_size

    ne = len(px_even_x)
    no = len(px_odd_x)
    tex_x_e = (ox_all[ev, None] + px_even_x[None, :]).ravel()
    tex_y_e = (oy_all[ev, None] + px_even_y[None, :]).ravel()
    fids_e = np.repeat(ev, ne)
    bary_e = np.tile(bary_even, (len(ev), 1))
    if len(od):
        tex_x = np.concatenate([tex_x_e, (ox_all[od, None] + px_odd_x[None, :]).ravel()])
        tex_y = np.concatenate([tex_y_e, (oy_all[od, None] + px_odd_y[None, :]).ravel()])
        face_ids = np.concatenate([fids_e, np.repeat(od, no)])
        bary = np.vstack([bary_e, np.tile(bary_odd, (len(od), 1))])
    else:
        tex_x, tex_y, face_ids, bary = tex_x_e, tex_y_e, fids_e, bary_e

    return dict(
        tex_size=tex_size,
        face_uvs=face_uvs,
        tex_x=tex_x,
        tex_y=tex_y,
        face_ids=face_ids,
        bary=bary,
    )


def _bilinear_sample_rgb(image, xy, mask=None):
    """Bilinear RGB sampling, optionally zero-weighting taps outside a boolean foreground mask."""
    H, W = image.shape[:2]
    dtype = np.float32 if image.dtype == np.float32 else np.float64
    x = np.clip(xy[:, 0], 0.0, float(max(W - 1, 0))).astype(dtype, copy=False)
    y = np.clip(xy[:, 1], 0.0, float(max(H - 1, 0))).astype(dtype, copy=False)
    ix = np.minimum(x.astype(np.int32), max(W - 2, 0))
    iy = np.minimum(y.astype(np.int32), max(H - 2, 0))
    ix1 = np.minimum(ix + 1, max(W - 1, 0))
    iy1 = np.minimum(iy + 1, max(H - 1, 0))
    fx = (x - ix)[:, None]
    fy = (y - iy)[:, None]
    one = dtype(1.0)
    w00 = (one - fx) * (one - fy)
    w10 = fx * (one - fy)
    w01 = (one - fx) * fy
    w11 = fx * fy
    rgb = (
        w00 * image[iy, ix]
        + w10 * image[iy, ix1]
        + w01 * image[iy1, ix]
        + w11 * image[iy1, ix1]
    )
    if mask is None:
        return rgb
    m00 = mask[iy, ix]
    m10 = mask[iy, ix1]
    m01 = mask[iy1, ix]
    m11 = mask[iy1, ix1]
    rim = ~(m00 & m10 & m01 & m11)
    if not np.any(rim):
        return rgb
    idx = np.flatnonzero(rim)
    iy_r, ix_r = iy[idx], ix[idx]
    mw00 = w00[idx] * m00[idx][:, None]
    mw10 = w10[idx] * m10[idx][:, None]
    mw01 = w01[idx] * m01[idx][:, None]
    mw11 = w11[idx] * m11[idx][:, None]
    w_sum = mw00 + mw10 + mw01 + mw11
    has = w_sum[:, 0] > 1e-6
    if np.any(has):
        hi = idx[has]
        iy_h, ix_h = iy[hi], ix[hi]
        masked_rgb = (
            mw00[has] * image[iy_h, ix_h]
            + mw10[has] * image[iy_h, ix_h + 1]
            + mw01[has] * image[iy_h + 1, ix_h]
            + mw11[has] * image[iy_h + 1, ix_h + 1]
        )
        rgb[hi] = masked_rgb / w_sum[has]
    return rgb


def _fast_remap_rgb(image_f32, x, y):
    """Fast C-level bilinear RGB sampling on float32 image using cv2.remap."""
    n = len(x)
    if n == 0:
        return np.empty((0, 3), np.float32)
    w = 1024 if n >= 1024 else n
    h = (n + w - 1) // w
    pad = h * w - n
    if pad:
        mx = np.pad(x.astype(np.float32, copy=False), (0, pad)).reshape(h, w)
        my = np.pad(y.astype(np.float32, copy=False), (0, pad)).reshape(h, w)
    else:
        mx = x.astype(np.float32, copy=False).reshape(h, w)
        my = y.astype(np.float32, copy=False).reshape(h, w)
    return cv2.remap(image_f32, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).reshape(-1, 3)[:n]


def _rgb_to_luma(rgb):
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def _fast_col_nanmedian(arr):
    """Vectorized C-level column-wise nanmedian for (K, N) array without Python column loops."""
    valid = ~np.isnan(arr)
    cnt = np.sum(valid, axis=0)
    s = np.sort(np.where(valid, arr, np.inf), axis=0)
    cols = np.arange(arr.shape[1])
    c1 = np.maximum(cnt, 1)
    med = 0.5 * (s[(c1 - 1) // 2, cols] + s[c1 // 2, cols])
    return np.where(cnt >= 1, med, np.nan)


def _build_face_adjacency(faces):
    """Build edge-adjacency and vertex-incidence lookup for mesh faces."""
    T = len(faces)
    edge_map = {}
    vert_map = {}
    for fi, f in enumerate(faces):
        for j in range(3):
            u, v = int(f[j]), int(f[(j + 1) % 3])
            edge_map.setdefault((min(u, v), max(u, v)), []).append(fi)
            vert_map.setdefault(u, []).append(fi)
    adj = [set() for _ in range(T)]
    for flist in edge_map.values():
        if len(flist) > 1:
            for a_i in flist:
                for b_i in flist:
                    if a_i != b_i:
                        adj[a_i].add(b_i)
    return adj, vert_map


def _propagate_unseen_face_colors(faces, fids, tex_colors, seen_mask, adj_cache=None):
    """Fill unseen texels via local face-mean + mesh-adjacency BFS color diffusion."""
    T = len(faces)
    seen_idx = np.flatnonzero(seen_mask)
    if len(seen_idx) == 0:
        tex_colors[~seen_mask] = np.array([180.0, 180.0, 180.0], dtype=tex_colors.dtype)
        return tex_colors

    f_seen = fids[seen_idx]
    face_cnt = np.bincount(f_seen, minlength=T)
    face_sum = np.zeros((T, 3), np.float32)
    cols_seen = tex_colors[seen_idx]
    for ch in range(3):
        face_sum[:, ch] = np.bincount(f_seen, weights=cols_seen[:, ch], minlength=T)

    face_seen = face_cnt > 0
    face_col = np.zeros((T, 3), np.float32)
    face_col[face_seen] = face_sum[face_seen] / face_cnt[face_seen, None]

    adj, vert_map = adj_cache if adj_cache is not None else _build_face_adjacency(faces)

    # Wavefront BFS so each unseen ring averages all already-colored adjacent faces
    filled = face_seen.copy()
    frontier = deque(np.flatnonzero(face_seen).tolist())
    while frontier:
        next_cands = set()
        for _ in range(len(frontier)):
            fi = frontier.popleft()
            for nb in adj[fi]:
                if not filled[nb]:
                    next_cands.add(nb)
        if not next_cands:
            break
        newly_filled = []
        for nb in next_cands:
            cols = [face_col[nbr] for nbr in adj[nb] if filled[nbr]]
            if cols:
                face_col[nb] = np.mean(cols, axis=0)
                newly_filled.append(nb)
        for nb in newly_filled:
            filled[nb] = True
            frontier.append(nb)

    if not np.all(filled):
        # Fallback across shared vertices or global median for disconnected islands
        for fi in np.flatnonzero(~filled):
            nbrs = [nb for v in faces[fi] for nb in vert_map.get(int(v), []) if filled[nb]]
            if nbrs:
                face_col[fi] = np.mean(face_col[nbrs], axis=0)
                filled[fi] = True
        if not np.all(filled):
            face_col[~filled] = np.median(cols_seen, axis=0)

    unseen_idx = np.flatnonzero(~seen_mask)
    tex_colors[unseen_idx] = face_col[fids[unseen_idx]]
    return tex_colors


def _compute_smooth_split_normals(X, faces, crease_deg=45.0):
    """Angle-weighted smooth vertex normals split across dihedral edges >= crease_deg."""
    tri = X[faces]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-15)

    # Interior angle at each of the 3 corners of each triangle
    e01 = tri[:, 1] - tri[:, 0]
    e12 = tri[:, 2] - tri[:, 1]
    e20 = tri[:, 0] - tri[:, 2]
    e01 /= np.maximum(np.linalg.norm(e01, axis=1, keepdims=True), 1e-15)
    e12 /= np.maximum(np.linalg.norm(e12, axis=1, keepdims=True), 1e-15)
    e20 /= np.maximum(np.linalg.norm(e20, axis=1, keepdims=True), 1e-15)
    a0 = np.arccos(np.clip(np.sum(e01 * (-e20), axis=1), -1.0, 1.0))
    a1 = np.arccos(np.clip(np.sum(e12 * (-e01), axis=1), -1.0, 1.0))
    a2 = np.arccos(np.clip(np.sum(e20 * (-e12), axis=1), -1.0, 1.0))
    corner_angles = np.column_stack([a0, a1, a2])

    vert_inc = [[] for _ in range(len(X))]
    for fi, f in enumerate(faces):
        for c in range(3):
            vert_inc[int(f[c])].append((fi, c))

    cos_thresh = float(np.cos(np.radians(crease_deg)))
    out = np.zeros((len(faces), 3, 3), float)
    for fi, f in enumerate(faces):
        n_ref = fn[fi]
        for c in range(3):
            acc = np.zeros(3, float)
            for fj, cj in vert_inc[int(f[c])]:
                if float(np.dot(fn[fj], n_ref)) > cos_thresh:
                    acc += corner_angles[fj, cj] * fn[fj]
            norm_a = float(np.linalg.norm(acc))
            out[fi, c] = (acc / norm_a) if norm_a > 1e-15 else n_ref
    return out.reshape(-1, 3)


def _render_from_cached_maps(face_map, bary_map, face_uvs, texture_array, bg_rgb=(235., 239., 241.)):
    """Fast vectorized textured rendering using pre-rasterized (face_map, bary_map)."""
    height, width = face_map.shape
    tex_h, tex_w = texture_array.shape[:2]
    image = np.full((height, width, 3), bg_rgb, np.float32)
    hit = face_map >= 0
    if np.any(hit):
        fi = face_map[hit]
        b = bary_map[hit]
        uv_tri = face_uvs[fi]
        tx = (b[:, 0] * uv_tri[:, 0, 0] + b[:, 1] * uv_tri[:, 1, 0] + b[:, 2] * uv_tri[:, 2, 0]) * tex_w - 0.5
        ty = (b[:, 0] * uv_tri[:, 0, 1] + b[:, 1] * uv_tri[:, 1, 1] + b[:, 2] * uv_tri[:, 2, 1]) * tex_h - 0.5
        tex_f = texture_array.astype(np.float32, copy=False)
        image[hit] = _bilinear_sample_rgb(tex_f, np.column_stack([tx, ty]))
    return image


def bake_texture(X, faces, state, images, masks, width, depth_maps=None, refine_iters=2, face_maps=None, bary_maps=None):
    """Bake exposure-normalized, detail-sharp, 1-1 refined RGB texture from multi-view images."""
    K = len(images)
    T = len(faces)
    atlas = _build_triangle_atlas(T, cell_px=24, pad=2)
    tex_size = atlas['tex_size']

    tri = X[faces]
    fnorm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    fnorm /= np.maximum(np.linalg.norm(fnorm, axis=1, keepdims=True), 1e-12)
    # Check outward normal convention vs centroid
    centre = X.mean(0)
    if np.mean(np.sum(fnorm * (tri.mean(1) - centre), axis=1)) < 0:
        fnorm = -fnorm
    obj_rad = float(np.sqrt(np.mean(np.sum((X - centre) ** 2, axis=1))))

    need_fb = int(refine_iters) > 0 and (face_maps is None or bary_maps is None)
    if depth_maps is None or need_fb:
        new_depths, new_faces, new_barys = [], [], []
        for v in range(K):
            zb, fm, bm = rasterize_depth_and_faces(
                X, faces, state['C'][v], state['g'][v],
                np.exp(state['lf'][v]) * width, (width / 2.0 + state['pp'][v] * width), (width, width),
            )
            new_depths.append(zb)
            new_faces.append(fm)
            new_barys.append(bm)
        if depth_maps is None:
            depth_maps = new_depths
        if face_maps is None:
            face_maps = new_faces
        if bary_maps is None:
            bary_maps = new_barys

    fids = atlas['face_ids']
    bary = atlas['bary']
    n_texels = len(fids)
    tri32 = tri.astype(np.float32)
    fnorm32 = fnorm.astype(np.float32)
    pts_3d = np.einsum('ni,nid->nd', bary.astype(np.float32), tri32[fids])
    nrm_3d = fnorm32[fids]

    # Erode masks to prevent background color bleeding near rim
    eroded_masks = [binary_erosion(m, iterations=2) for m in masks]
    inner_grad_masks = [binary_erosion(m, iterations=3) for m in masks]
    dist_inside = [cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) for m in masks]
    edge_w_maps = [np.minimum(d * np.float32(0.25), np.float32(1.0)) for d in dist_inside]
    imgs_f = [im.astype(np.float32) for im in images]

    # Per-view foreground RGB Sobel texture-sharpness map (excludes silhouette boundary jump)
    grad_maps = []
    for v in range(K):
        im_f = imgs_f[v]
        gx = cv2.Sobel(im_f, cv2.CV_32F, 1, 0, ksize=3) / 4.0
        gy = cv2.Sobel(im_f, cv2.CV_32F, 0, 1, ksize=3) / 4.0
        gmag = np.sqrt(np.mean(gx * gx + gy * gy, axis=2))
        gmag *= inner_grad_masks[v]
        gmag = cv2.GaussianBlur(gmag, (5, 5), 0.9) * masks[v]
        grad_maps.append(gmag)

    depth_tol = np.float32(max(0.015 * obj_rad, 0.015))

    # Pass 1: collect per-view visible luminance/cos_t/gradient (with exact triangle front-face + mask-bbox culling)
    X32 = X.astype(np.float32)
    luma_buf = np.full((K, n_texels), np.nan, np.float32)
    cos_buf = np.zeros((K, n_texels), np.float32)
    tex_grad = np.zeros(n_texels, np.float32)
    proj_cache = []
    rgb_cache = []
    for v in range(K):
        Cv = state['C'][v].astype(np.float32)
        gv = state['g'][v].astype(np.float32)
        f_px = np.float32(np.exp(state['lf'][v]) * width)
        pp_px = (np.array([width / 2.0, width / 2.0], np.float32) + state['pp'][v].astype(np.float32) * width)

        v_q = (X32 - Cv) @ gv.T
        tri_q = v_q[faces]
        fn_cam = fnorm32 @ gv.T
        tri_front = np.max(np.sum(fn_cam[:, None, :] * (-tri_q), axis=2), axis=1) > 0.0
        tri_z_ok = np.all(tri_q[:, :, 2] > 0.05, axis=1)
        # Fast exact 2D mask-bbox pruning using integral image of masks[v]
        t_keep = tri_front & tri_z_ok
        if np.any(t_keep):
            inv_tz = 1.0 / np.maximum(tri_q[t_keep, :, 2], 1e-4)
            tpx = f_px * tri_q[t_keep, :, 0] * inv_tz + pp_px[0]
            tpy = f_px * tri_q[t_keep, :, 1] * inv_tz + pp_px[1]
            tx0 = np.clip(np.floor(tpx.min(axis=1) - 1.0).astype(np.int32), 0, width - 1)
            tx1 = np.clip(np.ceil(tpx.max(axis=1) + 1.0).astype(np.int32), 0, width - 1)
            ty0 = np.clip(np.floor(tpy.min(axis=1) - 1.0).astype(np.int32), 0, width - 1)
            ty1 = np.clip(np.ceil(tpy.max(axis=1) + 1.0).astype(np.int32), 0, width - 1)
            sat = cv2.integral(masks[v].astype(np.uint8))
            fg_cnt = sat[ty1 + 1, tx1 + 1] - sat[ty0, tx1 + 1] - sat[ty1 + 1, tx0] + sat[ty0, tx0]
            t_keep_idx = np.flatnonzero(t_keep)
            t_keep[t_keep_idx] = fg_cnt > 0
        # Also allow faces crossing z=0.05 only if max z > 0.05 (unlikely for calibrated cameras, safe fallback)
        tri_part_z = tri_front & (~tri_z_ok) & (np.max(tri_q[:, :, 2], axis=1) > 0.05)
        t_keep |= tri_part_z

        cand = np.flatnonzero(t_keep[fids])
        if not len(cand):
            empty_i = np.empty(0, np.int32)
            empty_f = np.empty(0, np.float32)
            proj_cache.append((empty_i, empty_f, empty_f, empty_i, empty_i, empty_f, empty_i, empty_f, empty_f, empty_f, empty_f))
            rgb_cache.append(np.empty((0, 3), np.float32))
            continue

        pts_c = pts_3d[cand]
        q = pts_c @ gv.T
        q -= (Cv @ gv.T)
        nrm_cam_c = fn_cam[fids[cand]]
        q_norm = np.maximum(np.sqrt(np.sum(q * q, axis=1)), 1e-12)
        cos_t = -np.sum(nrm_cam_c * q, axis=1) / q_norm
        inv_qz = 1.0 / np.maximum(q[:, 2], 1e-4)
        px = f_px * q[:, 0] * inv_qz + pp_px[0]
        py = f_px * q[:, 1] * inv_qz + pp_px[1]
        ix = np.clip(np.round(px - 0.5).astype(np.int32), 0, width - 1)
        iy = np.clip(np.round(py - 0.5).astype(np.int32), 0, width - 1)
        in_bounds = (q[:, 2] > 0.05) & (px >= 1.0) & (px <= width - 2.0) & (py >= 1.0) & (py <= width - 2.0)
        vis = in_bounds & (q[:, 2] <= depth_maps[v][iy, ix] + depth_tol)
        in_eroded = vis & eroded_masks[v][iy, ix] & (cos_t > 0.20)
        loc_idx = np.flatnonzero(in_eroded)
        if len(loc_idx):
            idx = cand[loc_idx]
            px_i = px[loc_idx]
            py_i = py[loc_idx]
            ix_i = ix[loc_idx]
            iy_i = iy[loc_idx]
            cos_i = cos_t[loc_idx]
            rgb_v = _fast_remap_rgb(imgs_f[v], px_i - 0.5, py_i - 0.5)
            luma_buf[v, idx] = _rgb_to_luma(rgb_v)
            cos_buf[v, idx] = np.clip(cos_i, 0.0, 1.0)
            tex_grad[idx] = np.maximum(tex_grad[idx], grad_maps[v][iy_i, ix_i])
            rgb_cache.append(rgb_v.astype(np.float32, copy=False))
        else:
            idx = np.empty(0, np.int32)
            px_i = py_i = cos_i = np.empty(0, np.float32)
            ix_i = iy_i = np.empty(0, np.int32)
            rgb_cache.append(np.empty((0, 3), np.float32))

        loc_fb = np.flatnonzero(vis & (dist_inside[v][iy, ix] >= 1.5) & ((~eroded_masks[v][iy, ix]) | (cos_t <= 0.30)))
        if len(loc_fb):
            idx_fb = cand[loc_fb]
            px_fb = px[loc_fb]
            py_fb = py[loc_fb]
            dist_fb = dist_inside[v][iy[loc_fb], ix[loc_fb]].astype(np.float32)
            cos_fb = cos_t[loc_fb]
        else:
            idx_fb = np.empty(0, np.int32)
            px_fb = py_fb = dist_fb = cos_fb = np.empty(0, np.float32)
        proj_cache.append((idx, px_i, py_i, ix_i, iy_i, cos_i, idx_fb, px_fb, py_fb, dist_fb, cos_fb))

    # Estimate per-view linear luminance gain/bias against overlapping multi-view median
    gains = np.ones(K, float)
    biases = np.zeros(K, float)
    valid_luma = ~np.isnan(luma_buf)
    vis_cnt = np.sum(valid_luma, axis=0)
    overlap_cols = np.flatnonzero(vis_cnt >= 2)
    if len(overlap_cols) >= 64:
        # Subsample overlap columns if very large to keep median computation fast
        sub_cols = overlap_cols[::max(1, len(overlap_cols) // 60000)]
        y_sub = luma_buf[:, sub_cols]
        valid_sub = valid_luma[:, sub_cols]
        y_ref = _fast_col_nanmedian(y_sub)
        for v in range(K):
            valid_v = valid_sub[v]
            if np.sum(valid_v) < 32:
                continue
            yv = y_sub[v, valid_v]
            yr = y_ref[valid_v]
            wv = np.maximum(cos_buf[v, sub_cols[valid_v]].astype(float), 0.1) ** 2
            # Weak ridge toward (gain=1, bias=0) prevents ill-conditioning on uniform colors
            wsum = float(np.sum(wv))
            ym = float(np.sum(wv * yv) / wsum)
            rm = float(np.sum(wv * yr) / wsum)
            var_y = float(np.sum(wv * (yv - ym) ** 2) / wsum)
            cov_yr = float(np.sum(wv * (yv - ym) * (yr - rm)) / wsum)
            a_v = (cov_yr + 25.0) / (var_y + 25.0)
            a_v = float(np.clip(a_v, 0.65, 1.55))
            b_v = float(np.clip(rm - a_v * ym, -40.0, 40.0))
            gains[v] = a_v
            biases[v] = b_v
        # Keep overall global brightness anchored to median view
        med_g = float(np.median(gains))
        gains = gains / max(med_g, 1e-6)
        biases = biases - float(np.median(biases))

    # Compute normalized per-texel median luminance, best front-facing view, and multi-view spread
    for v in range(K):
        vv = valid_luma[v]
        if np.any(vv):
            luma_buf[v, vv] = np.clip(
                luma_buf[v, vv] * np.float32(gains[v]) + np.float32(biases[v]), 0.0, 255.0
            )
    y_med_all = np.zeros(n_texels, np.float32)
    best_v = np.zeros(n_texels, np.int32)
    best_cos_t = np.zeros(n_texels, np.float32)
    luma_std = np.zeros(n_texels, np.float32)
    has_any = vis_cnt >= 1
    if np.any(has_any):
        any_idx = np.flatnonzero(has_any)
        luma_a = luma_buf[:, any_idx]
        valid_a = valid_luma[:, any_idx]
        cos_a = cos_buf[:, any_idx]
        ym = _fast_col_nanmedian(luma_a)
        y_med_all[any_idx] = ym
        is_spec = (vis_cnt[None, any_idx] >= 3) & valid_a & ((luma_a - ym[None, :]) > 18.0)
        # Prefer non-specular views for best front-facing anchor; downscale speculars by 1e-3 as fallback
        cos_pref = np.where(~is_spec, cos_a, cos_a * np.float32(1e-3))
        bv = np.argmax(cos_pref, axis=0)
        best_v[any_idx] = bv
        best_cos_t[any_idx] = cos_a[bv, np.arange(len(any_idx))]
        valid_ns = valid_a & (~is_spec)
        ns_cnt = np.sum(valid_ns, axis=0)
        diff_ns = np.where(valid_ns, luma_a - ym[None, :], 0.0)
        luma_std[any_idx] = np.sqrt(np.sum(diff_ns * diff_ns, axis=0) / np.maximum(ns_cnt, 1))
        del luma_a, valid_a, cos_a, is_spec, cos_pref, valid_ns, diff_ns
    del luma_buf, cos_buf, valid_luma

    # Normalize rgb_cache in-place and populate best front-facing RGB per texel
    best_rgb = np.zeros((n_texels, 3), np.float32)
    for v in range(K):
        idx = proj_cache[v][0]
        if len(idx):
            rv = rgb_cache[v]
            rv *= np.float32(gains[v])
            rv += np.float32(biases[v])
            np.clip(rv, 0.0, 255.0, out=rv)
            sel_b = best_v[idx] == v
            if np.any(sel_b):
                best_rgb[idx[sel_b]] = rv[sel_b]

    # Pass 2: sharp-view-dominant, detail-aware, specular-rejected multi-view RGB fusion
    acc_rgb = np.zeros((n_texels, 3), np.float32)
    acc_w = np.zeros(n_texels, np.float32)
    fb_lists = []

    for v in range(K):
        idx, px_i, py_i, ix_i, iy_i, cos_i, idx_fb, px_fb, py_fb, dist_fb, cos_fb = proj_cache[v]
        if len(idx):
            rgb_v = rgb_cache[v]
            best_c = best_cos_t[idx]
            c2 = cos_i * cos_i
            c4 = c2 * c2
            ang_w = c4 * c4 * c2  # cos_i ** 10
            # Suppress shallow oblique views relative to the best front-facing view
            shallow = (best_c >= 0.45) & (cos_i < 0.72 * best_c)
            if np.any(shallow):
                ang_w[shallow] *= np.float32(0.15)

            edge_w = edge_w_maps[v][iy_i, ix_i]
            is_sharp = (best_c >= 0.45) & ((luma_std[idx] > 10.0) | (tex_grad[idx] > 12.0))

            w = ang_w * edge_w
            multi = vis_cnt[idx] >= 3
            if np.any(multi):
                yv = _rgb_to_luma(rgb_v[multi])
                excess = yv - y_med_all[idx[multi]]
                sw = np.ones(len(excess), np.float32)
                hi_ex = excess > 18.0
                if np.any(hi_ex):
                    sw[hi_ex] = 0.08 * np.exp(-((excess[hi_ex] - 18.0) / 10.0) ** 2)
                # Only penalize deep shadows when not near best front-facing angle on a sharp detail feature
                sh_ex = (excess < -30.0) & (~is_sharp[multi]) & (cos_i[multi] < 0.85 * best_c[multi])
                if np.any(sh_ex):
                    sw[sh_ex] = 0.25
                w[multi] *= sw

            # Near sharp edges with high multi-view variance/gradient, reject ghosted side-view colors
            s_idx = np.flatnonzero(is_sharp)
            if len(s_idx):
                diff_s = rgb_v[s_idx] - best_rgb[idx[s_idx]]
                col_diff = np.sqrt(np.mean(diff_s * diff_s, axis=1))
                over = col_diff > 12.0
                if np.any(over):
                    s_over = s_idx[over]
                    w[s_over] *= np.exp(-(((col_diff[over] - np.float32(12.0)) / np.float32(10.0)) ** 2))

            rgb_v *= w[:, None]
            acc_rgb[idx] += rgb_v
            acc_w[idx] += w

        fb_lists.append((idx_fb, px_fb, py_fb, dist_fb, cos_fb))

    has_w = acc_w > 1e-8
    fallback_rgb = np.zeros((n_texels, 3), np.float32)
    fallback_score = np.full(n_texels, -1.0, np.float32)
    if not np.all(has_w):
        for v, (idx_fb, px_fb, py_fb, dist_fb, cos_fb) in enumerate(fb_lists):
            if not len(idx_fb):
                continue
            need = ~has_w[idx_fb]
            if not np.any(need):
                continue
            cand_fb = idx_fb[need]
            sc = np.maximum(cos_fb[need], 0.05) * np.minimum(dist_fb[need] / 2.0, 1.0)
            better = sc > fallback_score[cand_fb]
            if np.any(better):
                upd = cand_fb[better]
                fallback_score[upd] = sc[better]
                rgb_fb = _bilinear_sample_rgb(
                    imgs_f[v], np.column_stack([px_fb[need][better] - 0.5, py_fb[need][better] - 0.5]), mask=masks[v]
                )
                fallback_rgb[upd] = np.clip(rgb_fb * gains[v] + biases[v], 0.0, 255.0)

    del rgb_cache, proj_cache, best_rgb, luma_std, tex_grad, fb_lists

    tex_colors = np.zeros((n_texels, 3), np.float32)
    tex_colors[has_w] = acc_rgb[has_w] / acc_w[has_w, None]
    has_fb = (~has_w) & (fallback_score > 0)
    tex_colors[has_fb] = fallback_rgb[has_fb]
    seen_mask = has_w | has_fb
    adj_cache = None
    if not np.all(seen_mask):
        adj_cache = _build_face_adjacency(faces)
        tex_colors = _propagate_unseen_face_colors(faces, fids, tex_colors, seen_mask, adj_cache=adj_cache)

    tex_img = np.zeros((tex_size, tex_size, 3), np.uint8)
    tex_img[atlas['tex_y'], atlas['tex_x']] = np.uint8(np.clip(np.round(tex_colors), 0, 255))

    # Closed-loop iterative 1-1 texture residual optimization against exposure-normalized input images
    bake_mae_before = None
    bake_mae_after = None
    n_ref = max(0, int(refine_iters))
    if face_maps is not None and bary_maps is not None:
        tex_idx_map = np.full((tex_size, tex_size), -1, np.int32)
        tex_idx_map[atlas['tex_y'], atlas['tex_x']] = np.arange(n_texels, dtype=np.int32)

        tri_c = tri32.mean(1)
        tx_parts, ty_parts, tgt_parts = [], [], []
        bp_tx_parts, bp_ty_parts, bp_pw_parts, bp_ef_parts, bp_pix_parts = [], [], [], [], []
        pix_offset = 0
        for v in range(K):
            fm = face_maps[v]
            bm = bary_maps[v]
            eval_m = (fm >= 0) & (dist_inside[v] >= 1.5)
            if not np.any(eval_m):
                continue
            ey, ex = np.nonzero(eval_m)
            ef = fm[ey, ex]
            eb = bm[ey, ex].astype(np.float32)
            uv_tri = atlas['face_uvs'][ef]
            tx = np.clip(
                (eb[:, 0] * uv_tri[:, 0, 0] + eb[:, 1] * uv_tri[:, 1, 0] + eb[:, 2] * uv_tri[:, 2, 0]) * tex_size - 0.5,
                0.0, tex_size - 1.000001,
            ).astype(np.float32)
            ty = np.clip(
                (eb[:, 0] * uv_tri[:, 0, 1] + eb[:, 1] * uv_tri[:, 1, 1] + eb[:, 2] * uv_tri[:, 2, 1]) * tex_size - 0.5,
                0.0, tex_size - 1.000001,
            ).astype(np.float32)
            tgt_rgb = np.clip(imgs_f[v][ey, ex] * gains[v] + biases[v], 0.0, 255.0).astype(np.float32)
            tx_parts.append(tx)
            ty_parts.append(ty)
            tgt_parts.append(tgt_rgb)

            if n_ref > 0:
                er_e = eroded_masks[v][ey, ex]
                if np.any(er_e):
                    vd_f = state['C'][v].astype(np.float32)[None, :] - tri_c
                    cos_f = np.clip(
                        np.sum(fnorm32 * vd_f, axis=1) / np.maximum(np.linalg.norm(vd_f, axis=1), 1e-12),
                        0.0, 1.0,
                    )
                    c2f = cos_f * cos_f
                    c4f = c2f * c2f
                    face_w = c4f * c4f  # cos_view_face ** 8
                    pix_w = face_w[ef] * er_e.astype(np.float32)
                    bp_idx = np.flatnonzero(pix_w > 1e-8)
                    if len(bp_idx):
                        bp_tx_parts.append(tx[bp_idx])
                        bp_ty_parts.append(ty[bp_idx])
                        bp_pw_parts.append(pix_w[bp_idx])
                        bp_ef_parts.append(ef[bp_idx])
                        bp_pix_parts.append((pix_offset + bp_idx).astype(np.int32))
            pix_offset += len(tx)

        if tx_parts:
            all_tx = np.concatenate(tx_parts)
            all_ty = np.concatenate(ty_parts)
            all_tgt = np.vstack(tgt_parts)
            has_bp = bool(bp_tx_parts)
            if has_bp:
                bp_tx = np.concatenate(bp_tx_parts)
                bp_ty = np.concatenate(bp_ty_parts)
                bp_pw = np.concatenate(bp_pw_parts)
                bp_ef = np.concatenate(bp_ef_parts)
                bp_pix = np.concatenate(bp_pix_parts)
                ix_b = bp_tx.astype(np.int32)
                iy_b = bp_ty.astype(np.int32)
                fx_b = bp_tx - ix_b
                fy_b = bp_ty - iy_b
                taps_x = (ix_b, ix_b + 1, ix_b, ix_b + 1)
                taps_y = (iy_b, iy_b, iy_b + 1, iy_b + 1)
                taps_w = (
                    (1.0 - fx_b) * (1.0 - fy_b),
                    fx_b * (1.0 - fy_b),
                    (1.0 - fx_b) * fy_b,
                    fx_b * fy_b,
                )
                tid_parts, wt_parts, pix_parts = [], [], []
                for tx_t, ty_t, w_t in zip(taps_x, taps_y, taps_w):
                    tid_t = tex_idx_map[ty_t, tx_t]
                    same = (tid_t >= 0) & (fids[np.maximum(tid_t, 0)] == bp_ef)
                    if np.any(same):
                        tid_parts.append(tid_t[same])
                        wt_parts.append((bp_pw[same] * w_t[same]).astype(np.float32))
                        pix_parts.append(bp_pix[same])
                if tid_parts:
                    all_tids = np.concatenate(tid_parts)
                    all_wts = np.concatenate(wt_parts)
                    all_pidx = np.concatenate(pix_parts)
                    w_acc = np.bincount(all_tids, weights=all_wts, minlength=n_texels).astype(np.float32)
                    upd = w_acc > 1e-6
                    seen_eff = seen_mask | upd
                    if not np.all(seen_eff) and adj_cache is None:
                        adj_cache = _build_face_adjacency(faces)
                else:
                    has_bp = False
                    upd = np.zeros(n_texels, bool)
            else:
                upd = np.zeros(n_texels, bool)
            del tx_parts, ty_parts, tgt_parts, bp_tx_parts, bp_ty_parts, bp_pw_parts, bp_ef_parts, bp_pix_parts

            def _eval_mae_and_err(tex_arr_u8):
                tex_f = tex_arr_u8.astype(np.float32)
                ren_all = _fast_remap_rgb(tex_f, all_tx, all_ty)
                err_all = all_tgt - ren_all
                return float(np.mean(np.abs(err_all))), err_all

            bake_mae_before, err_all = _eval_mae_and_err(tex_img)
            bake_mae_after = bake_mae_before
            if n_ref > 0 and has_bp and np.any(upd):
                inv_w_upd = np.float32(0.65) / w_acc[upd, None]
                for it in range(n_ref):
                    err_sel = err_all[all_pidx]
                    delta_upd = np.empty((int(np.sum(upd)), 3), np.float32)
                    for ch in range(3):
                        r_ch = np.bincount(
                            all_tids, weights=all_wts * err_sel[:, ch], minlength=n_texels
                        ).astype(np.float32)
                        delta_upd[:, ch] = r_ch[upd]
                    tex_colors[upd] = np.clip(tex_colors[upd] + inv_w_upd * delta_upd, 0.0, 255.0)
                    if not np.all(seen_eff):
                        tex_colors = _propagate_unseen_face_colors(
                            faces, fids, tex_colors, seen_eff, adj_cache=adj_cache
                        )
                    tex_img[atlas['tex_y'], atlas['tex_x']] = np.uint8(np.clip(np.round(tex_colors), 0, 255))
                    bake_mae_after, err_all = _eval_mae_and_err(tex_img)
        else:
            bake_mae_before = bake_mae_after = 0.0

    return dict(
        texture_image=Image.fromarray(tex_img),
        texture_array=tex_img,
        face_uvs=atlas['face_uvs'],
        tex_size=tex_size,
        depth_maps=depth_maps,
        coverage_fraction=float(np.mean(seen_mask)),
        view_gains=gains.tolist(),
        view_biases=biases.tolist(),
        bake_1to1_mae_before=bake_mae_before,
        bake_1to1_mae_after=bake_mae_after,
    )


def render_textured_mesh(X, faces, face_uvs, texture_array, C, g, f_px, pp_px, size=(512, 512), bg_rgb=(235., 239., 241.), face_map=None, bary_map=None):
    """Perspective-correct textured z-buffer renderer returning an RGB PIL Image."""
    if face_map is None or bary_map is None:
        _, face_map, bary_map = rasterize_depth_and_faces(X, faces, C, g, f_px, pp_px, size)
    image = _render_from_cached_maps(face_map, bary_map, face_uvs, texture_array, bg_rgb=bg_rgb)
    return Image.fromarray(np.uint8(np.clip(image, 0, 255)))


def render_textured_turntable(model, faces, face_uvs, texture_array, size=(768, 768)):
    """Render 0, 90, 180, 270 degree views of the textured 3D model."""
    turns = []
    # Normalize height to 1 for consistent framing regardless of mm scaling
    Y = model - model.mean(0)
    h_span = max(float(np.ptp(Y[:, 2])), 1e-8)
    Y = Y / h_span
    f_px = 900.0 * (size[0] / 1024.0)
    pp_px = [size[0] / 2.0, size[1] / 2.0]
    for angle in (0, 90, 180, 270):
        th = np.radians(angle)
        C = np.array([2.0 * np.sin(th), -2.0 * np.cos(th), 0.65])
        g = look_at(C, np.zeros(3), up=(0., 0., 1.))
        turns.append(render_textured_mesh(Y, faces, face_uvs, texture_array, C, g, f_px, pp_px, size=size))
    return turns


def export_textured_mesh(path, X, faces, face_uvs, texture_image, units_note='relative; no metric scale was supplied.'):
    """Export textured OBJ/MTL/PNG and self-contained glTF 2.0 binary (.glb) with embedded PNG texture."""
    path = Path(path)
    tex_path = path.parent / 'texture.png'
    texture_image.save(tex_path)

    # OBJ with per-face-corner UVs (top-left PIL v -> OBJ bottom-left 1-v)
    obj = [f'# Units: {units_note}', 'mtllib surface.mtl', 'usemtl surface']
    obj += ['v ' + ' '.join(f'{x:.10f}' for x in point) for point in X]
    uvs_flat = face_uvs.reshape(-1, 2)
    obj += [f'vt {u:.8f} {1.0 - v:.8f}' for u, v in uvs_flat]
    for fi, face in enumerate(faces):
        t0 = 3 * fi + 1
        obj.append(f'f {int(face[0])+1}/{t0} {int(face[1])+1}/{t0+1} {int(face[2])+1}/{t0+2}')
    path.with_suffix('.obj').write_text('\n'.join(obj) + '\n', encoding='ascii')

    (path.parent / 'surface.mtl').write_text(
        'newmtl surface\nKa 0.25 0.25 0.25\nKd 1.0 1.0 1.0\nKs 0.1 0.1 0.1\nNs 20\nmap_Kd texture.png\n',
        encoding='ascii',
    )

    # Self-contained glTF 2.0 binary (.glb) with angle-weighted smooth split normals (<45 deg crease)
    positions = np.asarray(X[faces].reshape(-1, 3), dtype='<f4')
    normals = np.asarray(_compute_smooth_split_normals(X, faces, crease_deg=45.0), dtype='<f4')
    texcoords = np.asarray(uvs_flat, dtype='<f4')

    png_buf = io.BytesIO()
    texture_image.save(png_buf, format='PNG')
    png_bytes = png_buf.getvalue()

    pos_off = 0
    pos_len = positions.nbytes
    nrm_off = pos_off + pos_len
    nrm_len = normals.nbytes
    uv_off = nrm_off + nrm_len
    uv_len = texcoords.nbytes
    img_off = uv_off + uv_len
    img_len = len(png_bytes)

    binary = positions.tobytes() + normals.tobytes() + texcoords.tobytes() + png_bytes
    binary += b'\0' * ((-len(binary)) % 4)

    gltf = dict(
        asset=dict(version='2.0', generator='Generic image reconstruction + Pha 4 texture'),
        scene=0,
        scenes=[dict(nodes=[0])],
        nodes=[dict(mesh=0, rotation=[-2**-.5, 0, 0, 2**-.5])],
        meshes=[dict(primitives=[dict(attributes=dict(POSITION=0, NORMAL=1, TEXCOORD_0=2), material=0, mode=4)])],
        samplers=[dict(magFilter=9729, minFilter=9987, wrapS=33071, wrapT=33071)],
        images=[dict(bufferView=3, mimeType='image/png')],
        textures=[dict(sampler=0, source=0)],
        materials=[dict(
            name='Surface',
            doubleSided=True,
            pbrMetallicRoughness=dict(
                baseColorTexture=dict(index=0),
                metallicFactor=0.0,
                roughnessFactor=0.75,
            ),
        )],
        buffers=[dict(byteLength=len(binary))],
        bufferViews=[
            dict(buffer=0, byteOffset=pos_off, byteLength=pos_len, target=34962),
            dict(buffer=0, byteOffset=nrm_off, byteLength=nrm_len, target=34962),
            dict(buffer=0, byteOffset=uv_off, byteLength=uv_len, target=34962),
            dict(buffer=0, byteOffset=img_off, byteLength=img_len),
        ],
        accessors=[
            dict(bufferView=0, componentType=5126, count=len(positions), type='VEC3',
                 min=positions.min(axis=0).tolist(), max=positions.max(axis=0).tolist()),
            dict(bufferView=1, componentType=5126, count=len(normals), type='VEC3'),
            dict(bufferView=2, componentType=5126, count=len(texcoords), type='VEC2'),
        ],
    )
    json_bytes = json.dumps(gltf, separators=(',', ':')).encode('utf-8')
    json_bytes += b' ' * ((-len(json_bytes)) % 4)
    total = 12 + 8 + len(json_bytes) + 8 + len(binary)
    content = (
        struct.pack('<4sII', b'glTF', 2, total)
        + struct.pack('<I4s', len(json_bytes), b'JSON') + json_bytes
        + struct.pack('<I4s', len(binary), b'BIN\0') + binary
    )
    path.with_suffix('.glb').write_bytes(content)
