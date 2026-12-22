"""Verification checks for Phase 4 & 1-1 dense audit: FD gradients, H_GN symmetry/PSD, and textured export."""
import copy
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from reconstruction.contact import ContactSystem
from reconstruction.dca import _GaussNewtonContext, _pack, _unpack
from reconstruction.dense_audit import audit_1to1, build_hard_penalty_problem, save_audit_visuals
from reconstruction.engine import arrays, objective, refresh_ray_anchors
from reconstruction.fields import field_coefficients
from reconstruction.mesh import sphere
from reconstruction.rotations import exp_rotation, look_at
from reconstruction.texture import (
    _bilinear_sample_rgb,
    _build_triangle_atlas,
    bake_texture,
    export_textured_mesh,
    rasterize_depth_and_faces,
    render_textured_mesh,
)
from reconstruction.weak_priors import pixel_normalized_shape_priors


def check_weighted_and_photometric_gradients():
    K, size = 3, 128
    X, faces = sphere(1)
    X = X * np.array([0.5, 0.55, 0.7])
    C = np.array([[3.0 * np.sin(k * 0.7), -3.0 * np.cos(k * 0.7), 0.4] for k in range(K)])
    g = np.array([look_at(C[k], np.zeros(3), up=(0., 0., 1.)) for k in range(K)])
    state = dict(X=X, C=C, g=g, lf=np.full(K, np.log(1.8)), pp=np.zeros((K, 2)), h=np.eye(3))
    yy, xx = np.mgrid[:size, :size]
    masks = np.array([((xx - size / 2)**2 / 26**2 + (yy - size / 2)**2 / 36**2) <= 1.0 for _ in range(K)])
    # Smooth color pattern images for differentiable FD check
    images = np.zeros((K, size, size, 3), np.uint8)
    for k in range(K):
        r = 128 + 80 * np.sin(xx / 10.0 + k * 0.2)
        gr = 128 + 80 * np.cos(yy / 11.0)
        b = 100 + 60 * np.sin((xx + yy) / 14.0)
        images[k] = np.clip(np.stack([r, gr, b], axis=-1), 0, 255).astype(np.uint8)

    a = arrays(images, masks, [], state, faces)
    a['field_coefficients'] = field_coefficients(a['fields'])
    a['anchor_to_initial_intrinsics'] = True
    rng = np.random.default_rng(11)
    a['out_face_weights'] = rng.uniform(1.0, 12.0, (K, len(faces)))
    a['target_weights'] = rng.uniform(0.5, 10.0, a['targets'].shape[:2])
    a['vertex_smooth_weights'] = rng.uniform(1.0, 8.0, len(X))
    a['photo_images'] = images.astype(float) / 255.0
    a['photo_obs_k'] = np.array([0, 1, 2, 0, 1], int)
    a['photo_obs_f'] = np.array([0, 5, 12, 20, 30], int)
    a['photo_obs_b'] = np.array([[0.3, 0.4, 0.3], [0.2, 0.5, 0.3], [0.4, 0.2, 0.4], [1/3]*3, [0.5, 0.25, 0.25]], float)
    a['photo_target_rgb'] = rng.uniform(0.2, 0.8, (5, 3))
    a['photo_obs_w'] = np.array([1.0, 2.0, 1.5, 1.0, 3.0])
    a['photo_weight'] = 2.0 / (size ** 2)
    a['photo_cauchy'] = 0.15

    loss, grad, stats = objective(state, a)
    assert stats['photo_observations'] == 5 and stats['photo_cost'] > 0
    worst = 0.0
    eps = 1e-7
    for key in ('X', 'C', 'g', 'lf', 'pp', 'h'):
        vals = grad[key]
        indices = [i for i in np.ndindex(vals.shape) if not (key == 'g' and i[0] == 0)]
        sampled = indices[::max(1, len(indices) // 10)]
        for idx in sampled:
            sp = copy.deepcopy(state)
            sm = copy.deepcopy(state)
            if key in ('g', 'h'):
                dp = np.zeros((K, 3) if key == 'g' else (3,))
                dp[idx] = eps
                sp[key] = exp_rotation(dp) @ state[key]
                sm[key] = exp_rotation(-dp) @ state[key]
            else:
                sp[key][idx] += eps
                sm[key][idx] -= eps
            err = abs((objective(sp, a)[0] - objective(sm, a)[0]) / (2 * eps) - vals[idx])
            worst = max(worst, err)
    assert worst < 2e-6, f'FD mismatch: {worst}'

    # Check H_GN symmetry and PSD
    gn = _GaussNewtonContext(state, a, grad)
    d1 = _unpack(rng.normal(0, 1, len(_pack(grad))), len(X), K)
    d2 = _unpack(rng.normal(0, 1, len(_pack(grad))), len(X), K)
    h1 = _pack(gn.apply_H(d1))
    h2 = _pack(gn.apply_H(d2))
    v1 = _pack(d1)
    v2 = _pack(d2)
    sym_err = abs(float(np.dot(v1, h2) - np.dot(v2, h1)))
    quad1 = float(np.dot(v1, h1))
    assert sym_err < 1e-12 and quad1 >= 0.0, (sym_err, quad1)
    print(f'PASS weighted + photometric FD gradient (max err {worst:.3e}) & H_GN symmetry ({sym_err:.3e})')

    # Check texture bake, audit_1to1, build_hard_penalty_problem & glTF export
    tex = bake_texture(X, faces, state, images, masks, size)
    audit = audit_1to1(state, a, images, masks, tex_bundle=tex)
    hard_b = build_hard_penalty_problem(state, a, images, masks, audit, penalty_mult=10.0)
    assert hard_b['out_face_weights'].shape == (K, len(faces))
    assert hard_b['targets'].shape[1] > a['targets'].shape[1]
    with tempfile.TemporaryDirectory() as tmp:
        out_p = Path(tmp) / 'mesh_textured'
        export_textured_mesh(out_p, X * 134.0, faces, tex['face_uvs'], tex['texture_image'], units_note='millimetres')
        save_audit_visuals(tmp, images, masks, audit)
        assert out_p.with_suffix('.glb').stat().st_size > 1000
        assert out_p.with_suffix('.obj').exists()
        assert (Path(tmp) / 'texture.png').exists()
        assert (Path(tmp) / 'audit_1to1_comparison.png').exists()
    im = render_textured_mesh(X, faces, tex['face_uvs'], tex['texture_array'], C[0], g[0], np.exp(state['lf'][0])*size, [size/2, size/2], (size, size))
    assert np.array(im).shape == (size, size, 3)
    print(f'PASS Phase 4 texture bake (cov={tex["coverage_fraction"]*100:.1f}%), audit_1to1, hard penalty & GLB export')


def check_v2_terms_and_masked_texture():
    """Verify FD gradients & H_GN symmetry/PSD for shared_focal_weight, edge_equalization_weight, vis_ray_weights, and masked texture bake."""
    K, size = 4, 128
    rng = np.random.default_rng(42)
    X0, faces = sphere(1)
    # Non-uniform stretch + gentle jitter away from piecewise ties while keeping mesh collision-free
    X = X0 * np.array([0.48, 0.58, 0.72]) + rng.normal(0.0, 0.006, X0.shape)
    C = np.array([[3.1 * np.sin(k * 1.1), -3.1 * np.cos(k * 1.1), 0.35 + 0.1 * (k % 2)] for k in range(K)])
    g = np.array([look_at(C[k], np.zeros(3), up=(0., 0., 1.)) for k in range(K)])
    lf = np.array([np.log(1.75), np.log(1.86), np.log(1.79), np.log(1.84)], float)
    pp = rng.normal(0.0, 0.015, (K, 2))
    state = dict(X=X, C=C, g=g, lf=lf, pp=pp, h=exp_rotation(np.array([0.04, -0.03, 0.02])))

    yy, xx = np.mgrid[:size, :size]
    masks = np.array([((xx - size / 2) ** 2 / 25 ** 2 + (yy - size / 2) ** 2 / 35 ** 2) <= 1.0 for _ in range(K)])
    # Pure cobalt foreground [40, 80, 160] surrounded by pure white background [255, 255, 255]
    images = np.full((K, size, size, 3), 255, np.uint8)
    for k in range(K):
        fg = masks[k]
        images[k, fg] = np.array([40, 80, 160], np.uint8)

    # Project several 3D surface points to build multi-view tracks + 1 outlier + 1 back-facing occluded ray
    front_pts = np.array([[0.0, -0.52, 0.12], [0.18, -0.46, -0.15], [-0.20, -0.44, 0.20], [0.0, 0.52, 0.05]])
    uv_views = []
    for k in range(K):
        qk = (front_pts - C[k]) @ g[k].T
        pxk = (np.exp(lf[k]) * qk[:, :2] / qk[:, 2:3] + pp[k] + 0.5) * size
        uv_views.append(pxk)
    pix_01_a = uv_views[0][:3]
    pix_01_b = uv_views[1][:3].copy()
    pix_01_b[2] += np.array([48.0, -42.0])  # Severe SIFT outlier -> Cauchy weight < 0.05 -> vis_ray_weights == 0
    pairs = [
        dict(view_a=0, view_b=1, inliers=3, pixels_a=pix_01_a, pixels_b=pix_01_b),
        dict(view_a=1, view_b=2, inliers=2, pixels_a=uv_views[1][:2], pixels_b=uv_views[2][:2]),
        dict(view_a=2, view_b=3, inliers=2, pixels_a=uv_views[2][2:4], pixels_b=uv_views[3][2:4]),
    ]

    a = arrays(images, masks, pairs, state, faces)
    a['field_coefficients'] = field_coefficients(a['fields'])
    a['anchor_to_initial_intrinsics'] = True
    a['cauchy_scale_pixels'] = 3.0
    a['shared_focal_weight'] = 4.0 / (size ** 2)
    a['edges'] = np.unique(np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1), axis=0)
    a['edge_equalization_weight'] = 4.0 / (size ** 2)
    a = refresh_ray_anchors(state, a, cauchy_scale_px=3.0)
    assert 'vis_ray_weights' in a and len(a['vis_ray_weights']) == len(a['ci'])
    assert np.any(a['vis_ray_weights'] == 0.0) and np.any(a['vis_ray_weights'] > 0.2)
    # Also assign positive fractional weights to exercise weighted visibility AL + GN paths
    a['vis_ray_weights'] = np.where(a['vis_ray_weights'] == 0.0, 0.0, rng.uniform(0.25, 0.95, len(a['ci'])))
    a['visibility_penalty'] = 3.0
    a['visibility_dual'] = rng.uniform(0.0, 0.4, len(a['ci']))

    dhat = 0.02
    cm = ContactSystem(X, faces, dhat=dhat, stiffness=1.0 / (dhat ** 2))
    assert abs(cm.stiffness - 1.0 / (dhat ** 2)) < 1e-12
    assert cm.audit(X)['intersecting_pairs'] == 0

    loss, grad, stats = objective(state, a)
    assert stats['edge_equalization'] > 0.0 and stats['intrinsic_cost'] > 0.0

    worst = 0.0
    eps = 1e-7
    for key in ('X', 'C', 'g', 'lf', 'pp', 'h'):
        vals = grad[key]
        indices = [i for i in np.ndindex(vals.shape) if not (key == 'g' and i[0] == 0)]
        sampled = indices if key in ('lf', 'pp', 'h') else indices[::max(1, len(indices) // 14)]
        for idx in sampled:
            sp = copy.deepcopy(state)
            sm = copy.deepcopy(state)
            if key in ('g', 'h'):
                dp = np.zeros((K, 3) if key == 'g' else (3,))
                dp[idx] = eps
                sp[key] = exp_rotation(dp) @ state[key]
                sm[key] = exp_rotation(-dp) @ state[key]
            else:
                sp[key][idx] += eps
                sm[key][idx] -= eps
            err = abs((objective(sp, a)[0] - objective(sm, a)[0]) / (2 * eps) - vals[idx])
            worst = max(worst, err)
    assert worst < 1e-8, f'v2 FD mismatch: {worst}'

    gn = _GaussNewtonContext(state, a, grad)
    n_dof = len(_pack(grad))
    for _ in range(4):
        v1 = rng.normal(0.0, 1.0, n_dof)
        v2 = rng.normal(0.0, 1.0, n_dof)
        h1 = _pack(gn.apply_H(_unpack(v1, len(X), K)))
        h2 = _pack(gn.apply_H(_unpack(v2, len(X), K)))
        sym_err = abs(float(np.dot(v1, h2) - np.dot(v2, h1))) / max(1.0, float(np.linalg.norm(v1) * np.linalg.norm(h2)))
        quad = float(np.dot(v1, h1))
        assert sym_err < 1e-12 and quad >= -1e-15, (sym_err, quad)

    # Verify masked bilinear sampling & rim-bleed-free texture bake against pure white [255,255,255] background
    fg0 = masks[0]
    rim_y, rim_x = np.nonzero(fg0 & ~np.roll(fg0, 1, axis=1))
    sampled_rim = _bilinear_sample_rgb(images[0].astype(float), np.column_stack([rim_x - 0.35, rim_y + 0.25]), mask=fg0)
    assert np.max(sampled_rim) <= 160.5, f'White background bled into masked bilinear sample: {sampled_rim.max()}'

    tex = bake_texture(X, faces, state, images, masks, size)
    active_texels = tex['texture_array'][tex['texture_array'].sum(axis=2) > 0]
    assert len(active_texels) > 0 and active_texels.max() <= 175, f'Unexpected white rim bleed in atlas: max={active_texels.max()}'
    audit2 = audit_1to1(state, a, images, masks, tex_bundle=tex)
    assert 'mean_gain_normalized_rgb_mae_255' in audit2['summary']
    assert 'gain_normalized_rgb_mae_255' in audit2['per_view'][0]
    print(f'PASS v2 FD gradient (max err {worst:.3e}), H_GN symmetry/PSD ({sym_err:.3e}), '
          f'refresh_ray_anchors, ContactSystem stiffness & rim-bleed-free masked texture bake')


def check_v3_terms_and_refined_bake():
    """Verify FD gradients (<1e-9) & H_GN symmetry/PSD (<1e-12) for v3 terms and refined bake_texture."""
    K, size = 4, 128
    rng = np.random.default_rng(123)
    X0, faces = sphere(1)
    # Asymmetric ellipsoid away from piecewise ties, extending slightly beyond masks for active outside loss
    X = X0 * np.array([0.62, 0.56, 0.44]) + rng.normal(0.0, 0.008, X0.shape)
    C = np.array([[3.0 * np.sin(k * 1.15), -3.0 * np.cos(k * 1.15), 0.40 + 0.08 * (k % 2)] for k in range(K)])
    g = np.array([look_at(C[k], np.zeros(3), up=(0., 0., 1.)) for k in range(K)])
    lf = np.array([np.log(1.78), np.log(1.84), np.log(1.80), np.log(1.82)], float)
    pp = rng.normal(0.0, 0.012, (K, 2))
    state = dict(X=X, C=C, g=g, lf=lf, pp=pp, h=exp_rotation(np.array([0.05, -0.04, 0.03])))

    yy, xx = np.mgrid[:size, :size]
    # Elliptical target masks rotated in aspect relative to X so both outside and inside silhouette terms are active
    masks = np.array([((xx - size / 2) ** 2 / 24 ** 2 + (yy - size / 2) ** 2 / 34 ** 2) <= 1.0 for _ in range(K)])
    images = np.full((K, size, size, 3), 245, np.uint8)
    for k in range(K):
        images[k, masks[k]] = np.array([65, 115, 175], np.uint8)

    a = arrays(images, masks, [], state, faces)
    a['field_coefficients'] = field_coefficients(a['fields'])
    a = pixel_normalized_shape_priors(a)
    a['silhouette_cauchy_pixels'] = 3.0
    a['non_cauchy_outside'] = True
    a['out_face_weights'] = rng.uniform(1.0, 4.0, (K, len(faces)))
    a['target_weights'] = rng.uniform(0.8, 3.0, a['targets'].shape[:2])
    a['mirror_prior_weight'] = 2.0 / (size ** 2)

    a['initial_C'] = C + rng.normal(0.0, 0.06, C.shape)
    a['initial_g'] = np.array([exp_rotation(rng.normal(0.0, 0.05, 3)) @ g[k] for k in range(K)])
    a['pose_anchor_weight'] = 1.0
    a['pose_rot_weight'] = 200.0 / (size ** 2)
    a['pose_center_weight'] = 15.0 / (size ** 2)

    n_sp = np.array([0.08, -0.05, 1.0], float)
    n_sp /= np.linalg.norm(n_sp)
    h_vals = X @ n_sp
    h_sorted = np.sort(h_vals)
    # Pick safe_offset cleanly between two sorted vertex heights so no vertex sits near the hinge
    cut_idx = max(2, len(h_sorted) // 5)
    d_off = float(0.5 * (h_sorted[cut_idx - 1] + h_sorted[cut_idx]))
    assert np.min(np.abs(h_vals - d_off)) > 1e-3
    a['support_plane'] = dict(
        valid=True,
        normal=n_sp.tolist(),
        point=(d_off * n_sp).tolist(),
        offset=float(d_off + 0.015),
        safe_offset=float(d_off),
    )
    a['support_plane_weight'] = 1000.0 / (size ** 2)

    loss, grad, stats = objective(state, a)
    assert stats['pose_anchor_cost'] > 0.0
    assert stats['support_plane'] > 0.0 and stats['support_plane_penetrating'] > 0
    assert stats['mirror_symmetry'] > 0.0
    assert stats['model_to_image_px'] > 0.0

    worst = 0.0
    eps = 1e-7
    for key in ('X', 'C', 'g', 'lf', 'pp', 'h'):
        vals = grad[key]
        indices = [i for i in np.ndindex(vals.shape) if not (key == 'g' and i[0] == 0)]
        sampled = indices if key in ('C', 'g', 'lf', 'pp', 'h') else indices[::max(1, len(indices) // 16)]
        for idx in sampled:
            sp = copy.deepcopy(state)
            sm = copy.deepcopy(state)
            if key in ('g', 'h'):
                dp = np.zeros((K, 3) if key == 'g' else (3,))
                dp[idx] = eps
                sp[key] = exp_rotation(dp) @ state[key]
                sm[key] = exp_rotation(-dp) @ state[key]
            else:
                sp[key][idx] += eps
                sm[key][idx] -= eps
            err = abs((objective(sp, a)[0] - objective(sm, a)[0]) / (2 * eps) - vals[idx])
            worst = max(worst, err)
    assert worst < 1e-9, f'v3 FD mismatch: {worst}'

    gn = _GaussNewtonContext(state, a, grad)
    assert gn.has_support_plane and gn.pose_ctr_coef > 0.0 and gn.pose_rot_coef > 0.0
    n_dof = len(_pack(grad))
    for _ in range(4):
        v1 = rng.normal(0.0, 1.0, n_dof)
        v2 = rng.normal(0.0, 1.0, n_dof)
        h1 = _pack(gn.apply_H(_unpack(v1, len(X), K)))
        h2 = _pack(gn.apply_H(_unpack(v2, len(X), K)))
        sym_err = abs(float(np.dot(v1, h2) - np.dot(v2, h1))) / max(1.0, float(np.linalg.norm(v1) * np.linalg.norm(h2)))
        quad = float(np.dot(v1, h1))
        assert sym_err < 1e-12 and quad >= -1e-15, (sym_err, quad)

    # Verify bake_texture(..., refine_iters=2) reduces or preserves 1-1 MAE
    atlas = _build_triangle_atlas(len(faces), cell_px=24, pad=2)
    pts_tex = np.einsum('ni,nid->nd', atlas['bary'], X[faces[atlas['face_ids']]])
    tex_gt = np.zeros((atlas['tex_size'], atlas['tex_size'], 3), np.uint8)
    r_c = 130.0 + 95.0 * np.sin(8.5 * pts_tex[:, 0]) * np.cos(7.5 * pts_tex[:, 1])
    g_c = 125.0 + 90.0 * np.cos(9.0 * pts_tex[:, 1] + 4.0 * pts_tex[:, 2])
    b_c = 120.0 + 85.0 * np.sin(7.0 * pts_tex[:, 2] - 5.0 * pts_tex[:, 0])
    tex_gt[atlas['tex_y'], atlas['tex_x']] = np.clip(np.column_stack([r_c, g_c, b_c]), 15, 240).astype(np.uint8)

    tex_imgs, tex_masks = [], []
    for k in range(K):
        f_px = float(np.exp(lf[k]) * size)
        pp_px = np.array([size / 2.0, size / 2.0]) + pp[k] * size
        _, fm, bm = rasterize_depth_and_faces(X, faces, C[k], g[k], f_px, pp_px, (size, size))
        ren = render_textured_mesh(X, faces, atlas['face_uvs'], tex_gt, C[k], g[k], f_px, pp_px,
                                   size=(size, size), bg_rgb=(250., 250., 250.), face_map=fm, bary_map=bm)
        tex_imgs.append(np.array(ren))
        tex_masks.append(fm >= 0)
    tex_imgs = np.array(tex_imgs)
    tex_masks = np.array(tex_masks)

    tex_ref = bake_texture(X, faces, state, tex_imgs, tex_masks, size, refine_iters=2)
    mae_b = tex_ref['bake_1to1_mae_before']
    mae_a = tex_ref['bake_1to1_mae_after']
    assert mae_b is not None and mae_a is not None
    assert mae_a <= mae_b, (mae_b, mae_a)
    print(f'PASS v3 FD gradient (max err {worst:.3e}), H_GN symmetry/PSD ({sym_err:.3e}), '
          f'and refined bake_texture (1-1 MAE {mae_b:.3f} -> {mae_a:.3f})')


if __name__ == '__main__':
    check_weighted_and_photometric_gradients()
    check_v2_terms_and_masked_texture()
    check_v3_terms_and_refined_bake()
