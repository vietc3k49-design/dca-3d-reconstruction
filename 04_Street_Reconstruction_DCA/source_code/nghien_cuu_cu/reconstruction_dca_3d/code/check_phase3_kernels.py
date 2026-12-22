"""Phase 3 kernel verification: exact AABB silhouette pruning, cKDTree symmetry, sparse Laplacian, and 2562-vertex memory/speed."""
import ctypes
import time
import tracemalloc
import numpy as np
from scipy.ndimage import distance_transform_edt

from reconstruction.contact import ContactSystem
from reconstruction.dca import _GaussNewtonContext, _pack, _unpack
from reconstruction.engine import arrays, objective, valid
from reconstruction.fields import field_coefficients
from reconstruction.losses import sample_field, silhouette_terms
from reconstruction.mesh import laplacian, sphere
from reconstruction.priors import symmetry
from reconstruction.rotations import look_at


def _brute_reverse_silhouette(pred, a):
    K, P, _ = pred.shape
    faces = a['faces']
    tri = pred[:, faces]
    bary = a['bary']
    T, S = len(faces), len(bary)
    samples = np.einsum('sj,ktjd->ktsd', bary, tri).reshape(K, T * S, 2)
    distance, field_gradient = sample_field(a['fields'], samples, a['width'], a.get('field_coefficients'))
    outside = np.maximum(distance - a['pixel_tolerance'], 0)
    c_sil = a.get('silhouette_cauchy_pixels')
    if c_sil is not None and c_sil > 0:
        cn = float(c_sil) / a['width']
        cn2 = cn * cn
        r2_out = (outside**2) / cn2
        w_out = 1. / (1. + r2_out)
        loss_out = float(np.mean(cn2 * np.log1p(r2_out)))
        gs = (2 * w_out * outside)[..., None] * field_gradient / (K * T * S)
    else:
        loss_out = float(np.mean(outside**2))
        gs = 2 * outside[..., None] * field_gradient / (K * T * S)
    gs = gs.reshape(K, T, S, 2)
    gt = np.einsum('ktsd,sj->ktjd', gs, bary)
    grad = np.zeros_like(pred)
    for corner in range(3):
        for v in range(K):
            np.add.at(grad[v], faces[:, corner], gt[v, :, corner])
    p = a['targets']
    M = p.shape[1]
    A, B, C = tri[:, :, 0], tri[:, :, 1], tri[:, :, 2]
    v0 = B - A
    v1 = C - A
    v2 = p[:, :, None, :] - A[:, None]
    den = v0[..., 0] * v1[..., 1] - v0[..., 1] * v1[..., 0]
    safe = np.where(np.abs(den) > 1e-14, den, 1.)
    u = (v2[..., 0] * v1[:, None, :, 1] - v2[..., 1] * v1[:, None, :, 0]) / safe[:, None]
    v = (v0[:, None, :, 0] * v2[..., 1] - v0[:, None, :, 1] * v2[..., 0]) / safe[:, None]
    inside = ((u >= 0) & (v >= 0) & (u + v <= 1) & (np.abs(den[:, None]) > 1e-14)).any(axis=-1)
    starts = tri
    ends = np.roll(tri, -1, axis=2)
    edge = ends - starts
    relative = p[:, :, None, None, :] - starts[:, None]
    t = np.clip(np.sum(relative * edge[:, None], axis=-1) / np.maximum(np.sum(edge**2, axis=-1)[:, None], 1e-15), 0, 1)
    closest = starts[:, None] + t[..., None] * edge[:, None]
    delta = closest - p[:, :, None, None, :]
    d2 = np.sum(delta**2, axis=-1)
    which = d2.reshape(K, M, -1).argmin(axis=-1)
    fi = which // 3
    ei = which % 3
    kk = np.arange(K)[:, None]
    mm = np.arange(M)[None]
    d = np.sqrt(d2[kk, mm, fi, ei])
    active = np.maximum(d - a['pixel_tolerance'], 0) * (~inside)
    selected_delta = delta[kk, mm, fi, ei]
    selected_t = t[kk, mm, fi, ei]
    if c_sil is not None and c_sil > 0:
        r2_in = (active**2) / cn2
        w_in = 1. / (1. + r2_in)
        loss_in = float(np.mean(cn2 * np.log1p(r2_in)))
        gd = (2 * w_in * active)[..., None] * selected_delta / np.maximum(d[..., None], 1e-15) / (K * M)
    else:
        loss_in = float(np.mean(active**2))
        gd = 2 * active[..., None] * selected_delta / np.maximum(d[..., None], 1e-15) / (K * M)
    va = faces[fi, ei]
    vb = faces[fi, (ei + 1) % 3]
    for view in range(K):
        np.add.at(grad[view], va[view], gd[view] * (1 - selected_t[view, :, None]))
        np.add.at(grad[view], vb[view], gd[view] * selected_t[view, :, None])
    return loss_out, loss_in, grad


def check_aabb_exactness():
    rng = np.random.default_rng(123)
    X, faces = sphere(3)  # 642 vertices, 1280 faces
    X = X * np.array([0.8, 1.2, 0.9]) + rng.normal(0, 0.02, X.shape)
    K, size, M = 4, 256, 180
    yy, xx = np.mgrid[:size, :size]
    masks = np.array([((xx - size / 2)**2 / 48**2 + (yy - size / 2)**2 / 72**2) <= 1.0 for _ in range(K)])
    fields = np.array([distance_transform_edt(~m).astype(np.float32) / size for m in masks])
    targets = rng.uniform(-0.32, 0.32, (K, M, 2))
    pred = rng.normal(0, 0.2, (K, len(X), 2))
    a = dict(
        faces=faces,
        fields=fields,
        field_coefficients=field_coefficients(fields),
        targets=targets,
        width=size,
        pixel_tolerance=1.0 / size,
        bary=np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [.5, .5, 0], [0, .5, .5], [.5, 0, .5], [1 / 3] * 3]),
    )
    for c_sil in (None, 10.0):
        a['silhouette_cauchy_pixels'] = c_sil
        lo1, li1, g1 = silhouette_terms(pred, a)
        lo2, li2, g2 = _brute_reverse_silhouette(pred, a)
        err_out = abs(lo1 - lo2)
        err_in = abs(li1 - li2)
        err_g = float(np.max(np.abs(g1 - g2)))
        assert err_out < 1e-14 and err_in < 1e-14 and err_g < 1e-13, (err_out, err_in, err_g)
    print(f'PASS AABB reverse silhouette exact match (642V/1280F): loss diff {err_in:.3e}, grad diff {err_g:.3e}')


def check_symmetry_and_laplacian():
    rng = np.random.default_rng(77)
    X, faces = sphere(3)
    X = X + rng.normal(0, 0.03, X.shape)
    H = np.eye(3)
    Q0 = np.diag([-1., 1., 1.])

    # Dense reference for symmetry
    centre = X.mean(0)
    Y0 = X - centre
    Q = H @ Q0 @ H.T
    Y = Y0 @ Q.T + centre
    delta = X[:, None] - Y[None]
    d2 = np.sum(delta**2, axis=-1)
    N = len(X)
    ia = np.arange(N); ja = d2.argmin(axis=1)
    jb = np.arange(N); ib = d2.argmin(axis=0)
    gx = np.zeros_like(X); gy = np.zeros_like(X)
    for ii, jj in [(ia, ja), (ib, jb)]:
        dr = delta[ii, jj] / N
        np.add.at(gx, ii, dr); np.add.at(gy, jj, -dr)
    raw = float((d2.min(1).mean() + d2.min(0).mean()) / 2)
    grad_ref = gx + gy @ Q + np.sum(gy @ (np.eye(3) - Q), axis=0) / N
    gh_ref = np.sum(np.cross(Y0 @ Q.T, gy) - np.cross(Y0, gy @ Q), axis=0)
    scale = float(np.mean(np.sum(Y0**2, axis=1))) + 1e-12
    grad_ref = grad_ref / scale - raw / (scale**2) * 2 * Y0 / N
    val_ref, gh_ref = raw / scale, gh_ref / scale

    val_kd, grad_kd, gh_kd = symmetry(X, H, Q0)
    assert abs(val_kd - val_ref) < 1e-14
    assert np.max(np.abs(grad_kd - grad_ref)) < 1e-14
    assert np.max(np.abs(gh_kd - gh_ref)) < 1e-14

    # Sparse vs dense Laplacian
    L_sp = laplacian(len(X), faces)
    adj = np.zeros((len(X), len(X)))
    for i, j in [(0, 1), (1, 2), (2, 0)]:
        adj[faces[:, i], faces[:, j]] = 1
        adj[faces[:, j], faces[:, i]] = 1
    L_dn = np.eye(len(X)) - adj / np.maximum(adj.sum(1, keepdims=True), 1)
    l_diff = float(np.max(np.abs(L_sp @ X - L_dn @ X)))
    assert l_diff < 1e-14, l_diff
    print(f'PASS cKDTree symmetry & sparse CSR Laplacian exact match (diff {l_diff:.3e})')


def benchmark_2562_memory_and_speed():
    K, size = 12, 512
    X, faces = sphere(4)  # 2562 vertices, 5120 faces
    X = X * np.array([0.65, 0.70, 1.0])
    C = np.array([[3.2 * np.sin(2 * np.pi * k / K), -3.2 * np.cos(2 * np.pi * k / K), 0.35] for k in range(K)])
    g = np.array([look_at(C[k], np.zeros(3), up=(0., 0., 1.)) for k in range(K)])
    state = dict(X=X, C=C, g=g, lf=np.full(K, np.log(2.0)), pp=np.zeros((K, 2)), h=np.eye(3))
    yy, xx = np.mgrid[:size, :size]
    masks = np.array([((xx - size / 2)**2 / 100**2 + (yy - size / 2)**2 / 150**2) <= 1.0 for _ in range(K)])
    images = np.full((K, size, size, 3), 240, np.uint8)
    a = arrays(images, masks, [], state, faces)
    assert a['targets'].shape == (K, 400, 2), a['targets'].shape
    a['field_coefficients'] = field_coefficients(a['fields'])
    a['contact_model'] = ContactSystem(X, faces)
    a['contact_weight'] = 1.0 / size**2
    assert valid(state, a)

    tracemalloc.start()
    t0 = time.perf_counter()
    loss, grad, stats = objective(state, a)
    t_obj = time.perf_counter() - t0
    gn = _GaussNewtonContext(state, a, grad)
    t1 = time.perf_counter()
    D_vec = _pack(gn.diag_dict)
    d_vec = gn.solve_subproblem(_pack(grad), D_vec, 0.5, max_cg=25)
    t_gn = time.perf_counter() - t1
    _, peak_py = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    print(f'PASS 2562V/5120F x 12 views @ 512px (M=400): objective={t_obj*1000:.1f}ms, GN+25CG={t_gn*1000:.1f}ms, '
          f'tracemalloc peak={peak_py/1024**2:.1f} MB, active_out_tris={len(gn.out_act_k)}/{K*len(faces)}')


if __name__ == '__main__':
    check_aabb_exactness()
    check_symmetry_and_laplacian()
    benchmark_2562_memory_and_speed()
