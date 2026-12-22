"""Single-view recovery of 3D road geometry and scene structure via Joint DCA.

Implements the complete mathematical model, closed-form initializers, analytic
Jacobian in the normal chart on SO(3), and Difference-of-Convex Algorithm (DCA)
with Cauchy IRLS and Graduated Non-Convexity (Homotopy c = 30 -> 10 -> 3) from:
  "Single-view recovery of road geometry: a family of projections uniform in the
   inverse viewing distance, its orthographic limit, and a nonconvex variational
   problem" (Sections 2-11 & Appendix B).
"""
from __future__ import annotations

import copy
import time
import numpy as np
from .rotations import exp_rotation as exp_so3


def hat(v: np.ndarray) -> np.ndarray:
    """Skew-symmetric cross-product matrix [v]_x for v in R^3."""
    vx, vy, vz = float(v[0]), float(v[1]), float(v[2])
    return np.array([
        [0.0, -vz, vy],
        [vz, 0.0, -vx],
        [-vy, vx, 0.0],
    ], dtype=float)


def euler_to_g(psi_rad: float, eps_rad: float, phi_rad: float) -> np.ndarray:
    """Construct camera orientation g in SO(3) from heading psi, elevation eps, roll phi (Eq. 3-4)."""
    sp, cp = np.sin(psi_rad), np.cos(psi_rad)
    se, ce = np.sin(eps_rad), np.cos(eps_rad)
    sf, cf = np.sin(phi_rad), np.cos(phi_rad)
    g0 = np.array([
        [sp, -cp, 0.0],
        [0.0, 0.0, -1.0],
        [cp, sp, 0.0],
    ], dtype=float)
    ox = np.array([
        [1.0, 0.0, 0.0],
        [0.0, ce, -se],
        [0.0, se, ce],
    ], dtype=float)
    oz = np.array([
        [cf, -sf, 0.0],
        [sf, cf, 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=float)
    return oz @ ox @ g0


def g_to_euler_deg(g: np.ndarray) -> tuple[float, float, float]:
    """Read (psi, eps, phi) in degrees off g in SO(3) for reporting (Section 2.1)."""
    eps = np.arcsin(np.clip(-float(g[2, 2]), -1.0, 1.0))
    psi = np.arctan2(float(g[2, 1]), float(g[2, 0]))
    phi = np.arctan2(float(g[0, 2]), -float(g[1, 2]))
    return float(np.degrees(psi)), float(np.degrees(eps)), float(np.degrees(phi))


def project_points_rho(X: np.ndarray, g: np.ndarray, s: float, rho: float, p: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project 3D scene points X (relative to X_C) using projection uniform in rho = 1/R (Eq. 6).

    Returns:
        m: (N, 2) projected pixel coordinates
        Y: (N, 3) camera-aligned coordinates g X
        den: (N,) perspective denominator 1 + rho * Y_3
    """
    X_arr = np.asarray(X, dtype=float)
    single = (X_arr.ndim == 1)
    if single:
        X_arr = X_arr[None, :]
    Y = X_arr @ g.T
    den = 1.0 + float(rho) * Y[:, 2]
    m = np.asarray(p, dtype=float)[None, :] + (float(s) * Y[:, :2]) / den[:, None]
    if single:
        return m[0], Y[0], float(den[0])
    return m, Y, den


def horizon_line_homogeneous(g: np.ndarray, eta: float, p: np.ndarray) -> np.ndarray:
    """Compute homogeneous horizon line chi (Eq. 9), uniform in eta = rho / s."""
    n = g[:, 2]  # g e_3
    px, py = float(p[0]), float(p[1])
    return np.array([
        eta * n[0],
        eta * n[1],
        n[2] - eta * (n[0] * px + n[1] * py),
    ], dtype=float)


def backproject_road_points(pixels: np.ndarray, g: np.ndarray, s: float, rho: float, p: np.ndarray, n_pi: np.ndarray | None = None, plane_z_offset: float = 0.0) -> np.ndarray:
    """Back-project image pixels m onto the road plane Pi (Z_world = 0, relative to X_C at Z = plane_z_offset)."""
    pts = np.asarray(pixels, dtype=float)
    single = (pts.ndim == 1)
    if single:
        pts = pts[None, :]
    eta = float(rho) / max(float(s), 1e-12)
    n_bar = g[:, 2] if n_pi is None else (g @ np.asarray(n_pi, dtype=float))
    dm = pts - np.asarray(p, dtype=float)[None, :]
    W_bar = np.column_stack([dm, np.zeros(len(pts), dtype=float)])
    D = np.column_stack([eta * dm, np.ones(len(pts), dtype=float)])
    num = W_bar @ n_bar + (float(s) * float(plane_z_offset) if n_pi is None else 0.0)
    den = D @ n_bar
    safe_den = np.where(np.abs(den) > 1e-12, den, np.sign(den + 1e-16) * 1e-12)
    Y_bar = W_bar - (num / safe_den)[:, None] * D
    X = (Y_bar @ g) / max(float(s), 1e-12)
    if n_pi is None:
        X[:, 2] = 0.0
    return X[0] if single else X


def solve_orientation_from_vanishing_points(
    vp_h: list[np.ndarray],
    p: np.ndarray,
    foot_head_sample: tuple[np.ndarray, np.ndarray] | None = None,
    enforce_look_down: bool = True,
) -> tuple[np.ndarray, float]:
    """Closed-form linear system (Eq. 22) for orientation g in SO(3) and eta from 3 vanishing points."""
    p = np.asarray(p, dtype=float)
    N_list = []
    vw_list = []
    for nu in vp_h:
        nu = np.asarray(nu, dtype=float)
        nu = nu / max(np.linalg.norm(nu), 1e-15)
        vw = float(nu[2])
        N_i = nu[:2] - p * vw
        N_list.append(N_i)
        vw_list.append(vw)

    # Solve sum_i u_i N_i N_i^T = I_2 and sum_i u_i vw_i N_i = 0 (5 equations in u_1, u_2, u_3)
    A_mat = np.zeros((5, 3), dtype=float)
    b_vec = np.array([1.0, 0.0, 1.0, 0.0, 0.0], dtype=float)
    for i in range(3):
        Nx, Ny = N_list[i]
        vw = vw_list[i]
        A_mat[0, i] = Nx * Nx
        A_mat[1, i] = Nx * Ny
        A_mat[2, i] = Ny * Ny
        A_mat[3, i] = vw * Nx
        A_mat[4, i] = vw * Ny

    u, _, _, _ = np.linalg.lstsq(A_mat[:3], b_vec[:3], rcond=None) if all(abs(v) < 1e-12 for v in vw_list) else np.linalg.lstsq(A_mat, b_vec, rcond=None)
    u = np.maximum(u, 1e-16)
    eta_sq = float(sum(u[i] * (vw_list[i] ** 2) for i in range(3)))
    eta = float(np.sqrt(max(eta_sq, 0.0)))

    g_raw = np.zeros((3, 3), dtype=float)
    if eta > 1e-10:
        for i in range(3):
            g_raw[:2, i] = np.sqrt(u[i]) * N_list[i]
            g_raw[2, i] = np.sqrt(u[i]) * vw_list[i] / eta
        # Sign rules for eta > 0 (Section 6.1):
        # 1. Choose sign_3: either look-down g_33 < 0 (road-focused) or physical image-up +e3 (g_23 < 0)
        if enforce_look_down:
            if g_raw[2, 2] > 0:
                g_raw[:, 2] *= -1.0
        else:
            if g_raw[1, 2] > 0:
                g_raw[:, 2] *= -1.0
            if g_raw[2, 0] < 0:
                g_raw[:, 0] *= -1.0
        # 2. Choose sign_1 by heading gauge (nu_1 oriented along +e_1 -> sign_1 = +1)
        # 3. Choose sign_2 so det(g) = +1
        if np.linalg.det(g_raw) < 0:
            g_raw[:, 1] *= -1.0
        U_svd, _, Vt_svd = np.linalg.svd(g_raw)
        g_raw = U_svd @ Vt_svd
        if np.linalg.det(g_raw) < 0:
            U_svd[:, -1] *= -1.0
            g_raw = U_svd @ Vt_svd
    else:
        # Sign rules for eta = 0 (Section 6.1):
        # Rows 1 and 2 are (g_1i, g_2i) = sign_i * sqrt(u_i) * N_i, and g_3 = g_1 x g_2
        for i in range(3):
            g_raw[:2, i] = np.sqrt(u[i]) * N_list[i]
        if foot_head_sample is not None:
            foot_px, head_px = foot_head_sample
            if np.dot(np.asarray(head_px) - np.asarray(foot_px), g_raw[:2, 2]) < 0:
                g_raw[:2, 2] *= -1.0
        elif not enforce_look_down and g_raw[1, 2] > 0:
            g_raw[:2, 2] *= -1.0
        g_raw[2, :] = np.cross(g_raw[0, :], g_raw[1, :])
        if (enforce_look_down and g_raw[2, 2] > 0) or (not enforce_look_down and g_raw[2, 0] < 0):
            g_raw[:2, 1] *= -1.0
            g_raw[2, :] = np.cross(g_raw[0, :], g_raw[1, :])

    return g_raw, eta


def solve_triangle_closed_form(
    a_px: np.ndarray,
    b_px: np.ndarray,
    o_px: np.ndarray,
    g: np.ndarray,
    eta: float,
    p: np.ndarray,
    L_known: float,
    plane_z_offset: float = 0.0,
) -> dict:
    """Closed-form 3x3 linear system for a motorcycle/rider triangle OAB (Eq. 24 & 26)."""
    p = np.asarray(p, dtype=float)
    n = g[:, 2]
    z_off = float(plane_z_offset)
    L_f = float(L_known)

    def _W_D_Ybar0(m):
        dm = np.asarray(m, dtype=float) - p
        W_b = np.array([dm[0], dm[1], 0.0], dtype=float)
        D_m = np.array([eta * dm[0], eta * dm[1], 1.0], dtype=float)
        nd = float(np.dot(n, D_m))
        safe_nd = nd if abs(nd) > 1e-12 else (1e-12 if nd >= 0.0 else -1e-12)
        Y_b0 = W_b - (float(np.dot(n, W_b)) / safe_nd) * D_m
        K_m = ((z_off / L_f) / safe_nd) * D_m
        return W_b, D_m, Y_b0, K_m

    _, _, Y_A0, K_A = _W_D_Ybar0(a_px)
    _, _, Y_B0, K_B = _W_D_Ybar0(b_px)
    W_O, D_O, _, _ = _W_D_Ybar0(o_px)

    if abs(z_off) < 1e-9:
        M = np.column_stack([Y_B0 - Y_A0, n, -D_O])
        rhs = W_O - Y_A0
        sol = np.linalg.solve(M, rhs)
        alpha, mu, tau = float(sol[0]), float(sol[1]), float(sol[2])
    else:
        alpha = 0.5
        mu = 0.0
        tau = 0.0
        for _ in range(8):
            K_mix = (1.0 - alpha) * K_A + alpha * K_B
            M = np.column_stack([Y_B0 - Y_A0 - mu * (K_B - K_A), n - K_mix, -D_O])
            rhs = W_O - Y_A0 - mu * alpha * (K_B - K_A)
            sol = np.linalg.solve(M, rhs)
            alpha_new = float(np.clip(sol[0], 0.0, 1.0))
            mu, tau = float(sol[1]), float(sol[2])
            if abs(alpha_new - alpha) < 1e-9:
                alpha = alpha_new
                break
            alpha = alpha_new
    if mu < 0:
        mu = abs(mu)
    s = mu / L_f
    rho = float(eta) * s
    Y_A = Y_A0 - mu * K_A
    Y_B = Y_B0 - mu * K_B
    A_3d = (g.T @ Y_A) / s
    B_3d = (g.T @ Y_B) / s
    A_3d[2] = 0.0
    B_3d[2] = 0.0
    O_3d = (1.0 - alpha) * A_3d + alpha * B_3d + L_f * np.array([0.0, 0.0, 1.0])
    return dict(
        alpha=float(np.clip(alpha, 0.0, 1.0)),
        mu=mu,
        tau=tau,
        s=s,
        rho=rho,
        R=(1.0 / rho if rho > 1e-12 else np.inf),
        hc=(z_off - g[2, 2] / rho if rho > 1e-12 else np.inf),
        A=A_3d,
        B=B_3d,
        O=O_3d,
    )


class StreetSceneProblem:
    """Problem P formulation with exact Analytic Jacobian in the normal chart on SO(3) (Appendix B)."""

    def __init__(
        self,
        p: np.ndarray,
        line_segments: list[dict],
        triangles: list[dict],
        uprights: list[dict] | None = None,
        road_edges: dict | None = None,
        sigma_px: float = 1.5,
        sigma_ang_deg: float = 0.8,
        allow_upward_pitch: bool = False,
        s_prior: tuple[float, float] | None = None,
        plane_z_offset: float = 0.0,
    ):
        self.p = np.asarray(p, dtype=float)
        self.line_segments = list(line_segments)
        self.triangles = list(triangles)
        self.uprights = list(uprights) if uprights is not None else []
        self.road_edges = road_edges
        self.sigma_px = float(sigma_px)
        self.sigma_ang = float(np.radians(sigma_ang_deg))
        self.allow_upward_pitch = bool(allow_upward_pitch)
        self.s_prior = s_prior
        self.plane_z_offset = float(plane_z_offset)
        self._z_off = np.array([0.0, 0.0, self.plane_z_offset], dtype=float)

        # Precompute line-segment geometry (midpoint m_bar, unit direction u, normal w = u^perp)
        self._seg_f = []
        self._seg_mbar = []
        self._seg_u = []
        self._seg_w = []
        self._seg_weight = []
        self._family_vecs = [
            np.array([1.0, 0.0, 0.0]),
            np.array([0.0, 1.0, 0.0]),
            np.array([0.0, 0.0, 1.0]),
        ]
        for seg in self.line_segments:
            m1 = np.asarray(seg['m1'], dtype=float)
            m2 = np.asarray(seg['m2'], dtype=float)
            dv = m2 - m1
            length = max(float(np.linalg.norm(dv)), 1e-12)
            u = dv / length
            w = np.array([-u[1], u[0]], dtype=float)
            self._seg_f.append(int(seg['family']))
            self._seg_mbar.append(0.5 * (m1 + m2))
            self._seg_u.append(u)
            self._seg_w.append(w)
            self._seg_weight.append(float(seg.get('weight', 1.0)))

        self._seg_f = np.asarray(self._seg_f, dtype=int)
        self._seg_mbar = np.asarray(self._seg_mbar, dtype=float).reshape(-1, 2)
        self._seg_u = np.asarray(self._seg_u, dtype=float).reshape(-1, 2)
        self._seg_w = np.asarray(self._seg_w, dtype=float).reshape(-1, 2)
        self._seg_weight = np.asarray(self._seg_weight, dtype=float)

        # Layout of scene parameter vector theta:
        # Global parameters: [omega_x, omega_y, omega_z, s, rho] -> indices 0..4
        # For each triangle j: [x_A, y_A, x_B, y_B, alpha, L] (6 vars)
        # For each upright k:  [x_F, y_F, H] (3 vars)
        # If road_edges provided: [y_left, y_right, x_left_0..M_L-1, x_right_0..M_R-1]
        idx = 5
        self.tri_offsets = []
        for _ in self.triangles:
            self.tri_offsets.append(idx)
            idx += 6
        self.up_offsets = []
        for _ in self.uprights:
            self.up_offsets.append(idx)
            idx += 3
        self.road_offset = None
        if self.road_edges is not None:
            self.road_offset = idx
            n_l = len(self.road_edges['left_pixels'])
            n_r = len(self.road_edges['right_pixels'])
            idx += 2 + n_l + n_r
        self.n_params = idx

    def pack_state(self, g: np.ndarray, s: float, rho: float, scene: dict) -> dict:
        """Create optimization state dictionary with g in SO(3) and flat parameter vector."""
        theta = np.zeros(self.n_params - 5, dtype=float)
        for j, off in enumerate(self.tri_offsets):
            tr = scene['triangles'][j]
            theta[off - 5:off - 5 + 6] = [
                tr['A'][0], tr['A'][1],
                tr['B'][0], tr['B'][1],
                tr['alpha'], tr['L'],
            ]
        for k, off in enumerate(self.up_offsets):
            up = scene['uprights'][k]
            theta[off - 5:off - 5 + 3] = [up['F'][0], up['F'][1], up['H']]
        if self.road_offset is not None:
            ro = self.road_offset - 5
            re_state = scene['road_edges']
            theta[ro] = re_state['y_left']
            theta[ro + 1] = re_state['y_right']
            n_l = len(re_state['x_left'])
            n_r = len(re_state['x_right'])
            theta[ro + 2:ro + 2 + n_l] = re_state['x_left']
            theta[ro + 2 + n_l:ro + 2 + n_l + n_r] = re_state['x_right']
        return dict(g=np.asarray(g, dtype=float).copy(), s=float(s), rho=float(rho), theta=theta)

    def unpack_scene(self, state: dict) -> dict:
        """Unpack flat scene vector theta into structured 3D coordinates."""
        th = state['theta']
        tris = []
        for j, off in enumerate(self.tri_offsets):
            base = off - 5
            xA, yA, xB, yB, alpha, L = th[base:base + 6]
            A = np.array([xA, yA, 0.0], dtype=float)
            B = np.array([xB, yB, 0.0], dtype=float)
            O = (1.0 - alpha) * A + alpha * B + np.array([0.0, 0.0, L], dtype=float)
            tris.append(dict(A=A, B=B, O=O, alpha=float(alpha), L=float(L)))
        ups = []
        for k, off in enumerate(self.up_offsets):
            base = off - 5
            xF, yF, H = th[base:base + 3]
            F = np.array([xF, yF, 0.0], dtype=float)
            T = np.array([xF, yF, H], dtype=float)
            ups.append(dict(F=F, T=T, H=float(H)))
        re_out = None
        if self.road_offset is not None:
            ro = self.road_offset - 5
            y_l = float(th[ro])
            y_r = float(th[ro + 1])
            n_l = len(self.road_edges['left_pixels'])
            n_r = len(self.road_edges['right_pixels'])
            x_l = th[ro + 2:ro + 2 + n_l].copy()
            x_r = th[ro + 2 + n_l:ro + 2 + n_l + n_r].copy()
            re_out = dict(y_left=y_l, y_right=y_r, x_left=x_l, x_right=x_r)
        return dict(triangles=tris, uprights=ups, road_edges=re_out)

    def is_feasible(self, state: dict) -> bool:
        """Check hard feasibility inequalities of Problem P (Table 1 & Section 11):
        s > 0, rho >= 0, physical camera attitude, and 1 + rho * g_3 X > 0.
        """
        g = state['g']
        s = state['s']
        rho = state['rho']
        if s <= 1e-6 or rho < 0.0:
            return False
        if self.allow_upward_pitch:
            if g[1, 2] >= -0.2 or g[2, 0] <= 0.1:
                return False
        else:
            if g[2, 2] >= -1e-5:
                return False
        sc = self.unpack_scene(state)
        pts = []
        for tr in sc['triangles']:
            pts.extend([tr['A'], tr['B'], tr['O']])
            if tr['L'] <= 0.2:
                return False
        for up in sc['uprights']:
            pts.extend([up['F'], up['T']])
            if up['H'] <= 0.1:
                return False
        if sc['road_edges'] is not None:
            re_s = sc['road_edges']
            for xl in re_s['x_left']:
                pts.append(np.array([xl, re_s['y_left'], 0.0]))
            for xr in re_s['x_right']:
                pts.append(np.array([xr, re_s['y_right'], 0.0]))
        if pts:
            X_all = np.asarray(pts, dtype=float) - self._z_off[None, :]
            den = 1.0 + rho * (X_all @ g[2, :])
            if np.any(den <= 0.05):
                return False
        return True

    def residuals_and_jacobian(self, state: dict, compute_jac: bool = True) -> tuple[np.ndarray, np.ndarray | None, dict]:
        """Evaluate all normalized residuals r(Theta) and exact Analytic Jacobian J (Appendix B, Eq. 35-37)."""
        g = state['g']
        s = float(state['s'])
        rho = float(state['rho'])
        th = state['theta']
        p = self.p
        sig_px = self.sigma_px
        sig_ang = self.sigma_ang

        res_list = []
        jac_rows = [] if compute_jac else None
        meta_slices = {}
        cur_row = 0

        def _add_point_obs(X_pt: np.ndarray, m_obs: np.ndarray, dX_cols: list[tuple[int, np.ndarray]], weight: float = 1.0):
            nonlocal cur_row
            Y = g @ (X_pt - self._z_off)
            den = 1.0 + rho * Y[2]
            m_pred = p + (s * Y[:2]) / den
            scale = weight / sig_px
            r_pt = (m_pred - m_obs) * scale
            res_list.append(r_pt)
            if compute_jac:
                J_pt = np.zeros((2, self.n_params), dtype=float)
                # Eq. (36): dm / dY, dm / ds, dm / drho
                inv_den = 1.0 / den
                inv_den2 = inv_den * inv_den
                dm_dY = np.array([
                    [s * inv_den, 0.0, -s * rho * Y[0] * inv_den2],
                    [0.0, s * inv_den, -s * rho * Y[1] * inv_den2],
                ], dtype=float)
                # Eq. (35): d(gX)/dw = -[Y]_x => dm/dw = -(dm/dY) [Y]_x
                J_pt[:, 0:3] = scale * (-dm_dY @ hat(Y))
                J_pt[:, 3] = scale * (Y[:2] * inv_den)
                J_pt[:, 4] = scale * (-s * Y[:2] * Y[2] * inv_den2)
                dm_dX = dm_dY @ g
                for col_idx, dX_dtheta in dX_cols:
                    J_pt[:, col_idx] += scale * (dm_dX @ dX_dtheta)
                jac_rows.append(J_pt)
            cur_row += 2

        e1 = np.array([1.0, 0.0, 0.0])
        e2 = np.array([0.0, 1.0, 0.0])
        e3 = np.array([0.0, 0.0, 1.0])

        # 1. Line-family angle residuals (Eq. 12 & Eq. 37, Appendix B)
        seg_start = cur_row
        q_fams = [g @ ef for ef in self._family_vecs]
        for i in range(len(self.line_segments)):
            fam = self._seg_f[i]
            q = q_fams[fam]
            mbar = self._seg_mbar[i]
            u = self._seg_u[i]
            w = self._seg_w[i]
            wt = self._seg_weight[i]
            pm = p - mbar
            e_vec = s * q[:2] + rho * q[2] * pm
            norm_e = max(float(np.linalg.norm(e_vec)), 1e-12)
            e_hat = e_vec / norm_e
            dot_ue = float(np.dot(u, e_hat))
            varsigma = 1.0 if dot_ue >= 0.0 else -1.0
            scale_a = (wt * varsigma) / sig_ang
            a_val = scale_a * float(np.dot(w, e_hat))
            res_list.append(np.array([a_val], dtype=float))
            if compute_jac:
                # Eq. (37): da = (varsigma / (sig_ang * |e|)) w^T (I - e_hat e_hat^T) de
                proj_w = (scale_a / norm_e) * (w - float(np.dot(w, e_hat)) * e_hat)
                de_dq = np.array([
                    [s, 0.0, rho * pm[0]],
                    [0.0, s, rho * pm[1]],
                ], dtype=float)
                da_dq = proj_w @ de_dq
                J_seg = np.zeros((1, self.n_params), dtype=float)
                J_seg[0, 0:3] = -da_dq @ hat(q)
                J_seg[0, 3] = float(np.dot(proj_w, q[:2]))
                J_seg[0, 4] = float(np.dot(proj_w, q[2] * pm))
                jac_rows.append(J_seg)
            cur_row += 1
        meta_slices['segments'] = (seg_start, cur_row)

        # 2. Motorcycle / Cyclist Triangles OAB (Section 4, 7 & Appendix B)
        tri_pt_start = cur_row
        for j, tr_obs in enumerate(self.triangles):
            off = self.tri_offsets[j]
            base = off - 5
            xA, yA, xB, yB, alpha, L = th[base:base + 6]
            A = np.array([xA, yA, 0.0], dtype=float)
            B = np.array([xB, yB, 0.0], dtype=float)
            O = (1.0 - alpha) * A + alpha * B + L * e3
            w_obs = float(tr_obs.get('weight', 1.0))

            _add_point_obs(A, np.asarray(tr_obs['a_px'], float), [(off, e1), (off + 1, e2)], weight=w_obs)
            _add_point_obs(B, np.asarray(tr_obs['b_px'], float), [(off + 2, e1), (off + 3, e2)], weight=w_obs)
            _add_point_obs(
                O,
                np.asarray(tr_obs['o_px'], float),
                [
                    (off, (1.0 - alpha) * e1),
                    (off + 1, (1.0 - alpha) * e2),
                    (off + 2, alpha * e1),
                    (off + 3, alpha * e2),
                    (off + 4, B - A),
                    (off + 5, e3),
                ],
                weight=w_obs,
            )
        meta_slices['triangle_points'] = (tri_pt_start, cur_row)

        # 3. Upright objects (pedestrians, poles, tree trunks on road/sidewalk)
        up_pt_start = cur_row
        for k, up_obs in enumerate(self.uprights):
            off = self.up_offsets[k]
            base = off - 5
            xF, yF, H = th[base:base + 3]
            F = np.array([xF, yF, 0.0], dtype=float)
            T = np.array([xF, yF, H], dtype=float)
            w_obs = float(up_obs.get('weight', 1.0))
            _add_point_obs(F, np.asarray(up_obs['foot_px'], float), [(off, e1), (off + 1, e2)], weight=w_obs)
            _add_point_obs(T, np.asarray(up_obs['head_px'], float), [(off, e1), (off + 1, e2), (off + 2, e3)], weight=w_obs)
        meta_slices['upright_points'] = (up_pt_start, cur_row)

        # 4. Parallel road edge lines along e_1 at y = y_left, y = y_right
        road_pt_start = cur_row
        if self.road_offset is not None:
            off = self.road_offset
            ro = off - 5
            y_l = float(th[ro])
            y_r = float(th[ro + 1])
            l_pxs = self.road_edges['left_pixels']
            r_pxs = self.road_edges['right_pixels']
            w_road = float(self.road_edges.get('weight', 1.0))
            n_l = len(l_pxs)
            n_r = len(r_pxs)
            for i_l, m_obs in enumerate(l_pxs):
                xl = float(th[ro + 2 + i_l])
                X_l = np.array([xl, y_l, 0.0], dtype=float)
                _add_point_obs(X_l, np.asarray(m_obs, float), [(off + 2 + i_l, e1), (off, e2)], weight=w_road)
            for i_r, m_obs in enumerate(r_pxs):
                xr = float(th[ro + 2 + n_l + i_r])
                X_r = np.array([xr, y_r, 0.0], dtype=float)
                _add_point_obs(X_r, np.asarray(m_obs, float), [(off + 2 + n_l + i_r, e1), (off + 1, e2)], weight=w_road)
        meta_slices['road_points'] = (road_pt_start, cur_row)

        # 5. Metric priors (Table 5: wheelbase, rider height,alpha centering, upright height, road width)
        prior_start = cur_row
        for j, tr_obs in enumerate(self.triangles):
            off = self.tri_offsets[j]
            base = off - 5
            xA, yA, xB, yB, alpha, L = th[base:base + 6]
            # Wheelbase length prior ||B - A|| ~ N(wb_0, sigma_wb^2)
            if tr_obs.get('wb_prior') is not None:
                wb0, sig_wb = tr_obs['wb_prior']
                dx, dy = xB - xA, yB - yA
                dist = max(float(np.hypot(dx, dy)), 1e-12)
                r_wb = (dist - float(wb0)) / float(sig_wb)
                res_list.append(np.array([r_wb], dtype=float))
                if compute_jac:
                    J_wb = np.zeros((1, self.n_params), dtype=float)
                    ux, uy = dx / (dist * float(sig_wb)), dy / (dist * float(sig_wb))
                    J_wb[0, off] = -ux
                    J_wb[0, off + 1] = -uy
                    J_wb[0, off + 2] = ux
                    J_wb[0, off + 3] = uy
                    jac_rows.append(J_wb)
                cur_row += 1
            # Rider height prior L ~ N(L_0, sigma_L^2)
            if tr_obs.get('L_prior') is not None:
                L0, sig_L = tr_obs['L_prior']
                r_L = (L - float(L0)) / float(sig_L)
                res_list.append(np.array([r_L], dtype=float))
                if compute_jac:
                    J_L = np.zeros((1, self.n_params), dtype=float)
                    J_L[0, off + 5] = 1.0 / float(sig_L)
                    jac_rows.append(J_L)
                cur_row += 1
            # Soft prior keeping alpha in [0, 1] near alpha_0
            alpha0, sig_a = tr_obs.get('alpha_prior', (0.5, 0.35))
            r_a = (alpha - float(alpha0)) / float(sig_a)
            res_list.append(np.array([r_a], dtype=float))
            if compute_jac:
                J_a = np.zeros((1, self.n_params), dtype=float)
                J_a[0, off + 4] = 1.0 / float(sig_a)
                jac_rows.append(J_a)
            cur_row += 1
            # Optional heading alignment of wheel axle along e_1
            if tr_obs.get('along_road_sigma') is not None:
                sig_lat = float(tr_obs['along_road_sigma'])
                r_lat = (yB - yA) / sig_lat
                res_list.append(np.array([r_lat], dtype=float))
                if compute_jac:
                    J_lat = np.zeros((1, self.n_params), dtype=float)
                    J_lat[0, off + 1] = -1.0 / sig_lat
                    J_lat[0, off + 3] = 1.0 / sig_lat
                    jac_rows.append(J_lat)
                cur_row += 1

        for k, up_obs in enumerate(self.uprights):
            if up_obs.get('H_prior') is not None:
                off = self.up_offsets[k]
                H = float(th[off - 5 + 2])
                H0, sig_H = up_obs['H_prior']
                r_H = (H - float(H0)) / float(sig_H)
                res_list.append(np.array([r_H], dtype=float))
                if compute_jac:
                    J_H = np.zeros((1, self.n_params), dtype=float)
                    J_H[0, off + 2] = 1.0 / float(sig_H)
                    jac_rows.append(J_H)
                cur_row += 1

        if self.road_offset is not None and self.road_edges.get('width_prior') is not None:
            off = self.road_offset
            ro = off - 5
            y_l, y_r = float(th[ro]), float(th[ro + 1])
            w0, sig_w = self.road_edges['width_prior']
            r_w = ((y_l - y_r) - float(w0)) / float(sig_w)
            res_list.append(np.array([r_w], dtype=float))
            if compute_jac:
                J_w = np.zeros((1, self.n_params), dtype=float)
                J_w[0, off] = 1.0 / float(sig_w)
                J_w[0, off + 1] = -1.0 / float(sig_w)
                jac_rows.append(J_w)
            cur_row += 1

        if self.s_prior is not None:
            s0, sig_s = self.s_prior
            r_s = (s - float(s0)) / float(sig_s)
            res_list.append(np.array([r_s], dtype=float))
            if compute_jac:
                J_s = np.zeros((1, self.n_params), dtype=float)
                J_s[0, 3] = 1.0 / float(sig_s)
                jac_rows.append(J_s)
            cur_row += 1

        meta_slices['priors'] = (prior_start, cur_row)

        r_all = np.concatenate(res_list) if res_list else np.empty(0, dtype=float)
        J_all = np.vstack(jac_rows) if (compute_jac and jac_rows) else None
        return r_all, J_all, meta_slices

    def cauchy_objective_and_weights(self, r: np.ndarray, c_scale: float | None, meta_slices: dict | None = None) -> tuple[float, np.ndarray]:
        """Compute Cauchy loss F(Theta) and IRLS weights w_i = 1 / (1 + r_i^2 / c^2) (Eq. 33)."""
        if c_scale is None or c_scale <= 0:
            return 0.5 * float(np.dot(r, r)), np.ones_like(r)
        c2 = float(c_scale) ** 2
        z = (r * r) / c2
        loss_vec = 0.5 * c2 * np.log1p(z)
        w = 1.0 / (1.0 + z)
        # Keep quadratic loss on soft Gaussian priors so scale anchors cannot be discarded as outliers
        if meta_slices is not None and 'priors' in meta_slices:
            p0, p1 = meta_slices['priors']
            loss_vec[p0:p1] = 0.5 * (r[p0:p1] ** 2)
            w[p0:p1] = 1.0
        return float(np.sum(loss_vec)), w

    def step_state(self, state: dict, d: np.ndarray) -> dict:
        """Apply tangent step d = (omega, ds, drho, dtheta) on SO(3) x R^2 x R^n (Section 11)."""
        omega = d[0:3]
        g_new = exp_so3(omega) @ state['g']
        s_new = float(state['s']) + float(d[3])
        rho_new = max(0.0, float(state['rho']) + float(d[4]))
        theta_new = state['theta'] + d[5:]
        return dict(g=g_new, s=s_new, rho=rho_new, theta=theta_new)


def solve_single_view_dca(
    problem: StreetSceneProblem,
    init_state: dict,
    homotopy_scales: tuple[float, ...] = (30.0, 10.0, 3.0),
    max_iters_per_stage: int = 80,
    tol: float = 1e-7,
) -> dict:
    """Solve Problem P via Joint DCA with local SO(3) polarization & Cauchy Homotopy (Section 11, Eq. 33-34)."""
    t0 = time.perf_counter()
    state = copy.deepcopy(init_state)
    history = []
    total_iters = 0

    for stage_idx, c_scale in enumerate(homotopy_scales):
        mu = 1e-2
        r, J, slices = problem.residuals_and_jacobian(state, compute_jac=True)
        F_cur, w = problem.cauchy_objective_and_weights(r, c_scale, slices)

        for it in range(max_iters_per_stage):
            total_iters += 1
            # Weighted Gauss-Newton system (Eq. 34):
            # min_d 0.5 * sum_i w_i (r_i + J_i d)^2 + 0.5 * mu * ||d||_D^2, D = diag(J^T W J)
            Jw = J * w[:, None]
            H_gn = J.T @ Jw
            grad = Jw.T @ r
            D_diag = np.maximum(np.diag(H_gn), 1e-8)

            accepted = False
            for _ in range(18):
                A_sys = H_gn + np.diag(mu * D_diag)
                rhs = -grad
                # Active-set handling for bound rho >= 0 (Section 11, page 16)
                if state['rho'] <= 1e-12 and grad[4] > 0.0:
                    A_sys[4, :] = 0.0
                    A_sys[:, 4] = 0.0
                    A_sys[4, 4] = 1.0
                    rhs[4] = 0.0

                try:
                    d = np.linalg.solve(A_sys, rhs)
                except np.linalg.LinAlgError:
                    d, _, _, _ = np.linalg.lstsq(A_sys, rhs, rcond=None)

                # If step pushes rho < 0, project onto active bound rho = 0 and resolve remaining variables
                if state['rho'] + d[4] < 0.0:
                    d4_clamp = -state['rho']
                    free_mask = np.ones(problem.n_params, dtype=bool)
                    free_mask[4] = False
                    rhs_free = rhs[free_mask] - A_sys[np.ix_(free_mask, [4])][:, 0] * d4_clamp
                    A_free = A_sys[np.ix_(free_mask, free_mask)]
                    d_free = np.linalg.solve(A_free, rhs_free)
                    d = np.zeros(problem.n_params, dtype=float)
                    d[4] = d4_clamp
                    d[free_mask] = d_free

                cand_state = problem.step_state(state, d)
                if not problem.is_feasible(cand_state):
                    mu *= 4.0
                    continue

                r_cand, J_cand, slices_cand = problem.residuals_and_jacobian(cand_state, compute_jac=True)
                F_cand, w_cand = problem.cauchy_objective_and_weights(r_cand, c_scale, slices_cand)
                d_norm_D2 = float(np.sum(D_diag * (d * d)))

                # Sufficient decrease condition: F(Theta_k (+) d) <= F(Theta_k) - 1e-4 * mu * ||d||_D^2
                if F_cand <= F_cur - 1e-4 * mu * d_norm_D2 + 1e-12:
                    state = cand_state
                    r, J, slices = r_cand, J_cand, slices_cand
                    F_cur, w = F_cand, w_cand
                    mu = max(mu / 3.0, 1e-9)
                    accepted = True
                    history.append(dict(
                        stage=stage_idx,
                        c_scale=float(c_scale) if c_scale is not None else None,
                        iter=total_iters,
                        F=float(F_cur),
                        mu=float(mu),
                        step_norm=float(np.linalg.norm(d)),
                    ))
                    break
                else:
                    mu *= 4.0

            if not accepted or np.linalg.norm(d) < tol:
                break

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    r_final, J_final, slices_final = problem.residuals_and_jacobian(state, compute_jac=True)
    _, w_final = problem.cauchy_objective_and_weights(r_final, homotopy_scales[-1], slices_final)
    psi_deg, eps_deg, phi_deg = g_to_euler_deg(state['g'])
    s_val, rho_val = float(state['s']), float(state['rho'])
    eta_val = rho_val / max(s_val, 1e-12)
    R_val = (1.0 / rho_val) if rho_val > 1e-12 else np.inf
    hc_val = (float(getattr(problem, 'plane_z_offset', 0.0)) - float(state['g'][2, 2]) / rho_val) if rho_val > 1e-12 else np.inf

    return dict(
        state=state,
        scene=problem.unpack_scene(state),
        psi_deg=psi_deg,
        eps_deg=eps_deg,
        phi_deg=phi_deg,
        s=s_val,
        rho=rho_val,
        eta=eta_val,
        focal_px=(1.0 / eta_val if eta_val > 1e-12 else np.inf),
        R_m=R_val,
        hc_m=hc_val,
        residuals=r_final,
        irls_weights=w_final,
        jacobian=J_final,
        slices=slices_final,
        history=history,
        total_iters=total_iters,
        elapsed_ms=elapsed_ms,
    )


def solve_single_view_block_dca(
    problem: StreetSceneProblem,
    init_state: dict,
    c_scale: float = 3.0,
    max_sweeps: int = 120,
) -> dict:
    """Block-cyclic DCA alternating camera (omega, s, rho) and scene theta (Table 6 baseline)."""
    t0 = time.perf_counter()
    state = copy.deepcopy(init_state)
    cam_idx = np.arange(5)
    scn_idx = np.arange(5, problem.n_params)

    for _ in range(max_sweeps):
        for blk in (cam_idx, scn_idx):
            r, J, slices = problem.residuals_and_jacobian(state, compute_jac=True)
            F_cur, w = problem.cauchy_objective_and_weights(r, c_scale, slices)
            J_b = J[:, blk]
            Jw_b = J_b * w[:, None]
            H_b = J_b.T @ Jw_b
            g_b = Jw_b.T @ r
            D_b = np.maximum(np.diag(H_b), 1e-8)
            mu = 1e-2
            for _ in range(8):
                d_sub = np.linalg.solve(H_b + np.diag(mu * D_b), -g_b)
                d_full = np.zeros(problem.n_params, dtype=float)
                d_full[blk] = d_sub
                cand = problem.step_state(state, d_full)
                if not problem.is_feasible(cand):
                    mu *= 4.0
                    continue
                r_c, _, sl_c = problem.residuals_and_jacobian(cand, compute_jac=False)
                F_c, _ = problem.cauchy_objective_and_weights(r_c, c_scale, sl_c)
                if F_c <= F_cur - 1e-4 * mu * float(np.sum(D_b * d_sub * d_sub)) + 1e-12:
                    state = cand
                    break
                mu *= 4.0

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    psi_deg, eps_deg, phi_deg = g_to_euler_deg(state['g'])
    return dict(
        state=state,
        scene=problem.unpack_scene(state),
        psi_deg=psi_deg,
        eps_deg=eps_deg,
        phi_deg=phi_deg,
        s=float(state['s']),
        rho=float(state['rho']),
        elapsed_ms=elapsed_ms,
    )
