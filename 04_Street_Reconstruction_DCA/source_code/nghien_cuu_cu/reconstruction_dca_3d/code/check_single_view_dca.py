"""Verification suite for Single-View Road Geometry & Joint DCA (Sections 2-13 & Appendix B)."""
import numpy as np
from reconstruction.single_view_road_dca import (
    euler_to_g,
    g_to_euler_deg,
    project_points_rho,
    backproject_road_points,
    solve_orientation_from_vanishing_points,
    solve_triangle_closed_form,
    StreetSceneProblem,
    solve_single_view_dca,
    solve_single_view_block_dca,
)


def check_closed_form_and_orthographic_limit():
    """Verify Section 6 (Eq. 22), Section 7 (Eq. 24-26), and Section 4 (Eq. 15-16) limit R -> inf."""
    p = np.array([640.0, 360.0])
    psi_true, eps_true, phi_true = 20.0, 8.0, 1.0
    g_true = euler_to_g(np.radians(psi_true), np.radians(eps_true), np.radians(phi_true))
    s_true = 100.0

    # Test both finite R = 50 m and orthographic limit R = inf (rho = 0)
    for R_true in (50.0, np.inf):
        rho_true = 0.0 if np.isinf(R_true) else (1.0 / R_true)
        eta_true = rho_true / s_true

        # Vanishing points of e1, e2, e3 (Eq. 21)
        vps = []
        for i in range(3):
            ei = np.zeros(3)
            ei[i] = 1.0
            gi = g_true @ ei
            nu = np.array([
                s_true * gi[0] + p[0] * rho_true * gi[2],
                s_true * gi[1] + p[1] * rho_true * gi[2],
                rho_true * gi[2],
            ])
            vps.append(nu)

        A_true = np.array([-1.0, -0.8, 0.0])
        B_true = A_true + 1.25 * np.array([np.cos(0.4), np.sin(0.4), 0.0])
        alpha_true = 0.4
        L_true = 1.5
        O_true = (1.0 - alpha_true) * A_true + alpha_true * B_true + L_true * np.array([0.0, 0.0, 1.0])

        a_px, _, _ = project_points_rho(A_true, g_true, s_true, rho_true, p)
        b_px, _, _ = project_points_rho(B_true, g_true, s_true, rho_true, p)
        o_px, _, _ = project_points_rho(O_true, g_true, s_true, rho_true, p)

        g_rec, eta_rec = solve_orientation_from_vanishing_points(vps, p, foot_head_sample=(a_px, o_px))
        rot_err = np.linalg.norm(g_rec - g_true)
        assert rot_err < 1e-11, f"Orientation recovery error {rot_err} at R={R_true}"
        assert abs(eta_rec - eta_true) < 1e-12, f"eta error {abs(eta_rec - eta_true)} at R={R_true}"

        tri_sol = solve_triangle_closed_form(a_px, b_px, o_px, g_rec, eta_rec, p, L_known=L_true)
        assert abs(tri_sol['alpha'] - alpha_true) < 1e-11
        assert abs(tri_sol['s'] - s_true) < 1e-9
        assert abs(tri_sol['rho'] - rho_true) < 1e-11
        assert np.max(np.abs(tri_sol['A'] - A_true)) < 1e-9
        assert np.max(np.abs(tri_sol['B'] - B_true)) < 1e-9
        assert np.max(np.abs(tri_sol['O'] - O_true)) < 1e-9


def _build_synthetic_street_problem(seed: int = 42, outlier_fraction: float = 0.0):
    rng = np.random.default_rng(seed)
    p = np.array([512.0, 332.0])
    g_true = euler_to_g(np.radians(12.0), np.radians(8.5), np.radians(1.2))
    s_true = 85.0
    R_true = 28.0
    rho_true = 1.0 / R_true

    # 1. Line segments in 3 orthogonal families (along road e1, across e2, vertical e3)
    segments = []
    e_dirs = [np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])]
    for fam in range(3):
        for k in range(6):
            X0 = np.array([rng.uniform(-4.0, 14.0), rng.uniform(-3.5, 3.5), rng.uniform(0.0, 2.5)])
            if fam < 2:
                X0[2] = 0.0
            X1 = X0 + rng.uniform(1.8, 4.0) * e_dirs[fam]
            m1, _, _ = project_points_rho(X0, g_true, s_true, rho_true, p)
            m2, _, _ = project_points_rho(X1, g_true, s_true, rho_true, p)
            segments.append(dict(m1=m1, m2=m2, family=fam, is_outlier=False))

    # Inject gross outlier segments (like sagging cables, tilted flagpoles, branches)
    n_out = int(round(len(segments) * outlier_fraction))
    for i in range(n_out):
        cx, cy = rng.uniform(150.0, 880.0), rng.uniform(100.0, 560.0)
        ang = rng.uniform(0.35, 1.15)  # ~20-65 deg diagonal outlier
        d_px = 45.0 * np.array([np.cos(ang), np.sin(ang)])
        segments[i]['m1'] = np.array([cx - d_px[0], cy - d_px[1]])
        segments[i]['m2'] = np.array([cx + d_px[0], cy + d_px[1]])
        segments[i]['is_outlier'] = True

    # 2. Motorcycle triangles OAB
    tris_gt = [
        dict(A=np.array([-2.0, -0.6, 0.0]), B=np.array([-0.75, -0.58, 0.0]), alpha=0.45, L=1.50),
        dict(A=np.array([3.5, 1.2, 0.0]), B=np.array([4.75, 1.18, 0.0]), alpha=0.50, L=1.48),
        dict(A=np.array([9.0, -0.8, 0.0]), B=np.array([10.22, -0.78, 0.0]), alpha=0.48, L=1.46),
    ]
    triangles_obs = []
    for tr in tris_gt:
        O = (1.0 - tr['alpha']) * tr['A'] + tr['alpha'] * tr['B'] + np.array([0.0, 0.0, tr['L']])
        tr['O'] = O
        a_px, _, _ = project_points_rho(tr['A'], g_true, s_true, rho_true, p)
        b_px, _, _ = project_points_rho(tr['B'], g_true, s_true, rho_true, p)
        o_px, _, _ = project_points_rho(O, g_true, s_true, rho_true, p)
        triangles_obs.append(dict(
            a_px=a_px,
            b_px=b_px,
            o_px=o_px,
            wb_prior=(1.25, 0.06),
            L_prior=(1.48, 0.08),
            alpha_prior=(0.48, 0.25),
        ))

    # 3. Upright objects
    ups_gt = [
        dict(F=np.array([1.0, 3.2, 0.0]), H=2.4),
        dict(F=np.array([6.0, -3.1, 0.0]), H=2.2),
    ]
    uprights_obs = []
    for up in ups_gt:
        T = up['F'] + np.array([0.0, 0.0, up['H']])
        up['T'] = T
        f_px, _, _ = project_points_rho(up['F'], g_true, s_true, rho_true, p)
        h_px, _, _ = project_points_rho(T, g_true, s_true, rho_true, p)
        uprights_obs.append(dict(foot_px=f_px, head_px=h_px, H_prior=(up['H'], 0.15)))

    # 4. Road edges along e_1
    y_l_true, y_r_true = 3.1, -3.1
    x_l_true = np.array([-3.0, 1.0, 6.0, 12.0])
    x_r_true = np.array([-3.0, 1.5, 6.5, 12.5])
    l_pxs = [project_points_rho(np.array([x, y_l_true, 0.0]), g_true, s_true, rho_true, p)[0] for x in x_l_true]
    r_pxs = [project_points_rho(np.array([x, y_r_true, 0.0]), g_true, s_true, rho_true, p)[0] for x in x_r_true]
    road_edges_obs = dict(
        left_pixels=l_pxs,
        right_pixels=r_pxs,
        width_prior=(6.2, 0.25),
    )

    prob = StreetSceneProblem(
        p=p,
        line_segments=segments,
        triangles=triangles_obs,
        uprights=uprights_obs,
        road_edges=road_edges_obs,
    )
    scene_true = dict(
        triangles=tris_gt,
        uprights=ups_gt,
        road_edges=dict(y_left=y_l_true, y_right=y_r_true, x_left=x_l_true, x_right=x_r_true),
    )
    state_true = prob.pack_state(g_true, s_true, rho_true, scene_true)
    return prob, state_true


def check_analytic_jacobian():
    """Verify Appendix B Analytic Jacobian in the normal chart against central finite differences."""
    prob, state_true = _build_synthetic_street_problem(seed=7, outlier_fraction=0.25)
    rng = np.random.default_rng(19)
    d_pert = np.concatenate([
        rng.normal(0.0, 0.05, size=3),
        np.array([6.5, -0.006]),
        rng.normal(0.0, 0.25, size=prob.n_params - 5),
    ])
    state_test = prob.step_state(state_true, d_pert)
    _, J_an, _ = prob.residuals_and_jacobian(state_test, compute_jac=True)

    eps_fd = 1e-7
    J_fd = np.zeros_like(J_an)
    for j in range(prob.n_params):
        e = np.zeros(prob.n_params, dtype=float)
        e[j] = eps_fd
        r_plus, _, _ = prob.residuals_and_jacobian(prob.step_state(state_test, e), compute_jac=False)
        r_minus, _, _ = prob.residuals_and_jacobian(prob.step_state(state_test, -e), compute_jac=False)
        J_fd[:, j] = (r_plus - r_minus) / (2.0 * eps_fd)

    rel_err = np.max(np.abs(J_an - J_fd)) / max(np.max(np.abs(J_an)), 1.0)
    assert rel_err < 1e-8, f"Analytic Jacobian relative error too large: {rel_err:.3e}"
    return rel_err


def check_dca_vs_l2_and_block():
    """Verify Section 11: Joint DCA + Homotopy vs Plain L2 and Block-cyclic DCA under 30% outliers."""
    prob, state_true = _build_synthetic_street_problem(seed=42, outlier_fraction=0.33)
    psi_gt, eps_gt, phi_gt = g_to_euler_deg(state_true['g'])
    s_gt = state_true['s']

    # Perturbed start (10 deg heading, -3 deg pitch, +2 deg roll, s * 1.28, R * 0.55)
    rng = np.random.default_rng(101)
    d_init = np.concatenate([
        np.radians([2.5, -3.5, 9.0]),
        np.array([s_gt * 0.28, -state_true['rho'] * 0.40]),
        rng.normal(0.0, 0.65, size=prob.n_params - 5),
    ])
    init_state = prob.step_state(state_true, d_init)

    # 1. Plain Least Squares (c_scale = None)
    sol_l2 = solve_single_view_dca(prob, init_state, homotopy_scales=(None,), max_iters_per_stage=80)
    rot_err_l2 = float(np.degrees(np.arccos(np.clip((np.trace(sol_l2['state']['g'].T @ state_true['g']) - 1.0) * 0.5, -1.0, 1.0))))

    # 2. Block-cyclic DCA (Table 6 baseline)
    sol_blk = solve_single_view_block_dca(prob, init_state, c_scale=3.0, max_sweeps=60)
    rot_err_blk = float(np.degrees(np.arccos(np.clip((np.trace(sol_blk['state']['g'].T @ state_true['g']) - 1.0) * 0.5, -1.0, 1.0))))
    s_err_blk_pct = abs(sol_blk['s'] - s_gt) / s_gt * 100.0

    # 3. Joint DCA with Homotopy c = 30 -> 10 -> 3
    sol_dca = solve_single_view_dca(prob, init_state, homotopy_scales=(30.0, 10.0, 3.0), max_iters_per_stage=80)
    rot_err_dca = float(np.degrees(np.arccos(np.clip((np.trace(sol_dca['state']['g'].T @ state_true['g']) - 1.0) * 0.5, -1.0, 1.0))))
    s_err_dca_pct = abs(sol_dca['s'] - s_gt) / s_gt * 100.0

    assert rot_err_dca < 0.05, f"Joint DCA rotation error {rot_err_dca:.4f} deg >= 0.05 deg"
    assert s_err_dca_pct < 0.5, f"Joint DCA scale error {s_err_dca_pct:.4f}% >= 0.5%"
    assert rot_err_l2 > 2.0, f"Expected L2 to be corrupted by 33% outliers, got {rot_err_l2:.4f} deg"

    return dict(
        rot_err_l2_deg=rot_err_l2,
        rot_err_blk_deg=rot_err_blk,
        s_err_blk_pct=s_err_blk_pct,
        rot_err_dca_deg=rot_err_dca,
        s_err_dca_pct=s_err_dca_pct,
        dca_ms=sol_dca['elapsed_ms'],
    )


if __name__ == '__main__':
    check_closed_form_and_orthographic_limit()
    jac_rel_err = check_analytic_jacobian()
    comp = check_dca_vs_l2_and_block()
    print(f"PASS check_single_view_dca: jac_rel_err={jac_rel_err:.3e}, "
          f"DCA rot_err={comp['rot_err_dca_deg']:.5f} deg (vs L2 {comp['rot_err_l2_deg']:.2f} deg, "
          f"Block {comp['rot_err_blk_deg']:.2f} deg / dS={comp['s_err_blk_pct']:.1f}%), "
          f"time={comp['dca_ms']:.2f} ms")
