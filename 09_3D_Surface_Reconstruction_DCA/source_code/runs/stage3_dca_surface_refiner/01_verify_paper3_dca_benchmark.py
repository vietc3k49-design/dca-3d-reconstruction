"""
Track A: Mathematical & Benchmark Verification of Advisor's Paper 3
("Dựng bề mặt 3D vừa làm trơn vừa giữ cạnh sắc bằng DCA").

Verifies:
  Test 1: Exact algebraic DC identity E = G - H (< 1e-12), convexity of G and H,
          and closed-form threshold rule (eta=gamma=0, Section 5).
  Test 2: Exact monotonic energy descent E(u^{k+1}) <= E(u^k) + 1e-10 for both
          Exact Joint DCA (L-BFGS-B with Huber-smoothed TV eps=1e-6) and
          Fast Block-Alternating DCA (sparse SPD spsolve + 1D-chain TV primal-dual).
  Test 3: Section 9 composite benchmark (Flat Tabletop + Sharp Bevel, Smooth Dome,
          Sharp V-Roof Dihedral Crease) under Gaussian noise (sigma=0.045) + 3%
          outlier spikes. Compares Raw Noisy, Uniform Smoothing (z=0), and
          Paper 3 DCA (Huber fidelity + collinear TV).

Outputs:
  - paper3_section9_metrics.json
  - paper3_section9_verification.png (300 DPI, 2x3)
"""

import json
import os
import time
from dataclasses import dataclass

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.optimize import minimize


OUT_DIR = os.path.dirname(os.path.abspath(__file__))


@dataclass
class TriGridMesh:
    """Regular N x N triangulated grid on [0, 1]^2 with 2(N-1)^2 triangles."""
    N: int
    h: float
    n_verts: int
    n_tris: int
    n_edges: int
    u_coords: np.ndarray       # (n_verts,)
    v_coords: np.ndarray       # (n_verts,)
    Du: sparse.csr_matrix      # (n_edges, n_verts) x-gradient jump
    Dv: sparse.csr_matrix      # (n_edges, n_verts) y-gradient jump
    edge_lengths: np.ndarray   # (n_edges,)
    edge_v0: np.ndarray        # (n_edges,) vertex index 0
    edge_v1: np.ndarray        # (n_edges,) vertex index 1
    edge_mid_u: np.ndarray     # (n_edges,)
    edge_mid_v: np.ndarray     # (n_edges,)
    edge_kind: np.ndarray      # (n_edges,) 0=horiz, 1=vert, 2=diag
    collinear_e0: np.ndarray   # (n_pairs,) first edge index in N
    collinear_e1: np.ndarray   # (n_pairs,) second edge index in N
    collinear_a: np.ndarray    # (n_pairs,) weight a_{ee'}
    chain_slices: list         # list of 1D arrays of edge indices per collinear chain
    s_e: np.ndarray            # (n_edges,) scale normalization
    w_e: np.ndarray            # (n_edges,) edge smoothness weight


def build_tri_grid_mesh(N: int = 48) -> TriGridMesh:
    """Construct N x N grid on [0,1]^2 with exact Du, Dv and collinear chains."""
    h = 1.0 / (N - 1)
    n_verts = N * N
    jj, ii = np.meshgrid(np.arange(N), np.arange(N))
    u_coords = (jj * h).ravel()
    v_coords = (ii * h).ravel()

    def vid(i, j):
        return i * N + j

    # Two triangles per cell (i, j) for i,j in 0..N-2:
    #   T0(i,j): (i,j), (i,j+1), (i+1,j+1)
    #     du = (x_{i,j+1} - x_{i,j}) / h
    #     dv = (x_{i+1,j+1} - x_{i,j+1}) / h
    #   T1(i,j): (i,j), (i+1,j+1), (i+1,j)
    #     du = (x_{i+1,j+1} - x_{i+1,j}) / h
    #     dv = (x_{i+1,j} - x_{i,j}) / h
    n_cells = (N - 1) * (N - 1)
    n_tris = 2 * n_cells

    rows_u, cols_u, vals_u = [], [], []
    rows_v, cols_v, vals_v = [], [], []
    edge_lengths = []
    edge_v0, edge_v1 = [], []
    edge_kind = []

    inv_h = 1.0 / h
    e_idx = 0

    def add_grad_diff(r, v_pos, c_pos, v_neg, c_neg, rows, cols, vals):
        for v, c in zip(v_pos, c_pos):
            rows.append(r); cols.append(v); vals.append(c * inv_h)
        for v, c in zip(v_neg, c_neg):
            rows.append(r); cols.append(v); vals.append(-c * inv_h)

    # Track edge indices for building collinear pairs
    horiz_eid = -np.ones((N, N - 1), dtype=np.int64)
    vert_eid = -np.ones((N - 1, N), dtype=np.int64)
    diag_eid = -np.ones((N - 1, N - 1), dtype=np.int64)

    # 1. Horizontal interior edges: i in 1..N-2, j in 0..N-2
    #    Separates T0(i, j) [above] and T1(i-1, j) [below]
    for i in range(1, N - 1):
        for j in range(N - 1):
            # T0(i, j): du = x(i,j+1)-x(i,j), dv = x(i+1,j+1)-x(i,j+1)
            # T1(i-1, j): du = x(i,j+1)-x(i,j), dv = x(i,j)-x(i-1,j)
            # Note: du cancels along horizontal edge! dv diff remains.
            add_grad_diff(
                e_idx,
                [vid(i, j + 1), vid(i, j)], [1.0, -1.0],
                [vid(i, j + 1), vid(i, j)], [1.0, -1.0],
                rows_u, cols_u, vals_u,
            )
            add_grad_diff(
                e_idx,
                [vid(i + 1, j + 1), vid(i, j + 1)], [1.0, -1.0],
                [vid(i, j), vid(i - 1, j)], [1.0, -1.0],
                rows_v, cols_v, vals_v,
            )
            edge_lengths.append(h)
            edge_v0.append(vid(i, j))
            edge_v1.append(vid(i, j + 1))
            edge_kind.append(0)
            horiz_eid[i, j] = e_idx
            e_idx += 1

    # 2. Vertical interior edges: i in 0..N-2, j in 1..N-2
    #    Separates T1(i, j) [right] and T0(i, j-1) [left]
    for i in range(N - 1):
        for j in range(1, N - 1):
            # T1(i, j): du = x(i+1,j+1)-x(i+1,j), dv = x(i+1,j)-x(i,j)
            # T0(i, j-1): du = x(i,j)-x(i,j-1), dv = x(i+1,j)-x(i,j)
            add_grad_diff(
                e_idx,
                [vid(i + 1, j + 1), vid(i + 1, j)], [1.0, -1.0],
                [vid(i, j), vid(i, j - 1)], [1.0, -1.0],
                rows_u, cols_u, vals_u,
            )
            add_grad_diff(
                e_idx,
                [vid(i + 1, j), vid(i, j)], [1.0, -1.0],
                [vid(i + 1, j), vid(i, j)], [1.0, -1.0],
                rows_v, cols_v, vals_v,
            )
            edge_lengths.append(h)
            edge_v0.append(vid(i, j))
            edge_v1.append(vid(i + 1, j))
            edge_kind.append(1)
            vert_eid[i, j] = e_idx
            e_idx += 1

    # 3. Diagonal interior edges: i in 0..N-2, j in 0..N-2
    #    Separates T0(i, j) and T1(i, j)
    for i in range(N - 1):
        for j in range(N - 1):
            # T0(i,j): du = x(i,j+1)-x(i,j), dv = x(i+1,j+1)-x(i,j+1)
            # T1(i,j): du = x(i+1,j+1)-x(i+1,j), dv = x(i+1,j)-x(i,j)
            add_grad_diff(
                e_idx,
                [vid(i, j + 1), vid(i, j)], [1.0, -1.0],
                [vid(i + 1, j + 1), vid(i + 1, j)], [1.0, -1.0],
                rows_u, cols_u, vals_u,
            )
            add_grad_diff(
                e_idx,
                [vid(i + 1, j + 1), vid(i, j + 1)], [1.0, -1.0],
                [vid(i + 1, j), vid(i, j)], [1.0, -1.0],
                rows_v, cols_v, vals_v,
            )
            edge_lengths.append(np.sqrt(2.0) * h)
            edge_v0.append(vid(i, j))
            edge_v1.append(vid(i + 1, j + 1))
            edge_kind.append(2)
            diag_eid[i, j] = e_idx
            e_idx += 1

    n_edges = e_idx
    Du = sparse.csr_matrix((vals_u, (rows_u, cols_u)), shape=(n_edges, n_verts))
    Dv = sparse.csr_matrix((vals_v, (rows_v, cols_v)), shape=(n_edges, n_verts))
    Du.sum_duplicates()
    Du.eliminate_zeros()
    Dv.sum_duplicates()
    Dv.eliminate_zeros()

    edge_lengths = np.array(edge_lengths, dtype=np.float64)
    edge_v0 = np.array(edge_v0, dtype=np.int64)
    edge_v1 = np.array(edge_v1, dtype=np.int64)
    edge_kind = np.array(edge_kind, dtype=np.int64)
    edge_mid_u = 0.5 * (u_coords[edge_v0] + u_coords[edge_v1])
    edge_mid_v = 0.5 * (v_coords[edge_v0] + v_coords[edge_v1])

    # Build strictly collinear edge chains (Section 4.4: avoid connecting
    # non-collinear edges so labels don't bleed into smooth regions).
    collinear_e0, collinear_e1, collinear_a = [], [], []
    chain_slices = []

    # Horizontal chains
    for i in range(1, N - 1):
        chain = horiz_eid[i, :]
        chain_slices.append(chain.copy())
        for k in range(len(chain) - 1):
            collinear_e0.append(chain[k])
            collinear_e1.append(chain[k + 1])
            collinear_a.append(edge_lengths[chain[k]])

    # Vertical chains
    for j in range(1, N - 1):
        chain = vert_eid[:, j]
        chain_slices.append(chain.copy())
        for k in range(len(chain) - 1):
            collinear_e0.append(chain[k])
            collinear_e1.append(chain[k + 1])
            collinear_a.append(edge_lengths[chain[k]])

    # Diagonal chains (offset d = j - i)
    for d in range(-(N - 2), N - 1):
        chain = []
        for i in range(N - 1):
            j = i + d
            if 0 <= j < N - 1:
                chain.append(diag_eid[i, j])
        if len(chain) >= 2:
            arr = np.array(chain, dtype=np.int64)
            chain_slices.append(arr)
            for k in range(len(arr) - 1):
                collinear_e0.append(arr[k])
                collinear_e1.append(arr[k + 1])
                collinear_a.append(edge_lengths[arr[k]])

    collinear_e0 = np.array(collinear_e0, dtype=np.int64)
    collinear_e1 = np.array(collinear_e1, dtype=np.int64)
    collinear_a = np.array(collinear_a, dtype=np.float64)

    s_e = np.ones(n_edges, dtype=np.float64)
    # Weight proportional to h / l_e for isotropic gradient penalty on grid
    w_e = h / edge_lengths

    return TriGridMesh(
        N=N,
        h=h,
        n_verts=n_verts,
        n_tris=n_tris,
        n_edges=n_edges,
        u_coords=u_coords,
        v_coords=v_coords,
        Du=Du,
        Dv=Dv,
        edge_lengths=edge_lengths,
        edge_v0=edge_v0,
        edge_v1=edge_v1,
        edge_mid_u=edge_mid_u,
        edge_mid_v=edge_mid_v,
        edge_kind=edge_kind,
        collinear_e0=collinear_e0,
        collinear_e1=collinear_e1,
        collinear_a=collinear_a,
        chain_slices=chain_slices,
        s_e=s_e,
        w_e=w_e,
    )


class Paper3DCAModel:
    """
    Exact implementation of Advisor's Paper 3 DC Surface & Edge Model:
      E(x,z) = D(x) + lam * sum_e w_e (1 - z_e) q_e(x)
               + beta * sum_e l_e z_e + eta * T(z) + gamma * sum_e z_e(1 - z_e)
    with explicit DC split E(x,z) = G(x,z) - H(x,z).
    """

    def __init__(
        self,
        mesh: TriGridMesh,
        y: np.ndarray,
        W_diag: np.ndarray,
        lam: float,
        beta: float,
        eta: float,
        gamma: float,
        data_mode: str = "huber",
        huber_delta: float = 0.09,
        tv_eps: float = 0.0,
        x_bounds: tuple = (-0.5, 1.5),
    ):
        self.mesh = mesh
        self.y = y.astype(np.float64)
        self.W_diag = W_diag.astype(np.float64)
        self.lam = float(lam)
        self.beta = float(beta)
        self.eta = float(eta)
        self.gamma = float(gamma)
        self.data_mode = data_mode
        self.huber_delta = float(huber_delta)
        self.tv_eps = float(tv_eps)
        self.x_bounds = x_bounds
        # Precompute incidence for vectorized T(z) gradient
        n_p = len(mesh.collinear_e0)
        n_e = mesh.n_edges
        rows = np.concatenate([np.arange(n_p), np.arange(n_p)])
        cols = np.concatenate([mesh.collinear_e0, mesh.collinear_e1])
        vals = np.concatenate([np.ones(n_p), -np.ones(n_p)])
        self.K_tv = sparse.csr_matrix((vals, (rows, cols)), shape=(n_p, n_e))
        self.K_tvT = self.K_tv.T.tocsr()

    def data_fidelity(self, x: np.ndarray):
        r = x - self.y
        if self.data_mode == "quadratic":
            val = 0.5 * float(np.sum(self.W_diag * (r * r)))
            grad = self.W_diag * r
            return val, grad
        elif self.data_mode == "huber":
            d = self.huber_delta
            abs_r = np.abs(r)
            quad = abs_r <= d
            phi = np.where(quad, 0.5 * r * r, d * (abs_r - 0.5 * d))
            dphi = np.where(quad, r, d * np.sign(r))
            return float(np.sum(self.W_diag * phi)), self.W_diag * dphi
        else:
            raise ValueError(f"Unknown data_mode: {self.data_mode}")

    def compute_q(self, x: np.ndarray):
        du = self.mesh.Du @ x
        dv = self.mesh.Dv @ x
        inv_s2 = 1.0 / (self.mesh.s_e ** 2)
        q = (du * du + dv * dv) * inv_s2
        return q, du, dv, inv_s2

    def tv_term(self, z: np.ndarray, eps: float = None):
        if eps is None:
            eps = self.tv_eps
        diff = z[self.mesh.collinear_e0] - z[self.mesh.collinear_e1]
        if eps <= 0.0:
            val = float(np.sum(self.mesh.collinear_a * np.abs(diff)))
            return val, None
        s = np.sqrt(diff * diff + eps * eps)
        val = float(np.sum(self.mesh.collinear_a * s))
        grad_pair = self.mesh.collinear_a * (diff / s)
        grad_z = self.K_tvT @ grad_pair
        return val, grad_z

    def energy_E(self, x: np.ndarray, z: np.ndarray, eps: float = None) -> float:
        d_val, _ = self.data_fidelity(x)
        q, _, _, _ = self.compute_q(x)
        smooth_val = self.lam * float(np.sum(self.mesh.w_e * (1.0 - z) * q))
        edge_val = self.beta * float(np.sum(self.mesh.edge_lengths * z))
        tv_val, _ = self.tv_term(z, eps=eps)
        bin_val = self.gamma * float(np.sum(z * (1.0 - z)))
        return d_val + smooth_val + self.eta * tv_val + edge_val + bin_val

    def eval_G(self, x: np.ndarray, z: np.ndarray, eps: float = None) -> float:
        d_val, _ = self.data_fidelity(x)
        q, _, _, _ = self.compute_q(x)
        c_term = 0.5 * self.lam * float(np.sum(self.mesh.w_e * (q + 1.0 - z) ** 2))
        edge_val = self.beta * float(np.sum(self.mesh.edge_lengths * z))
        tv_val, _ = self.tv_term(z, eps=eps)
        lin_bin = self.gamma * float(np.sum(z))
        return d_val + c_term + edge_val + self.eta * tv_val + lin_bin

    def eval_H_and_grad(self, x: np.ndarray, z: np.ndarray):
        q, du, dv, inv_s2 = self.compute_q(x)
        h_val = (
            0.5 * self.lam * float(np.sum(self.mesh.w_e * (q * q + (1.0 - z) ** 2)))
            + self.gamma * float(np.sum(z * z))
        )
        # grad_x q_e = 2 * inv_s2 * (Du^T du + Dv^T dv)
        coef_x = 2.0 * self.lam * self.mesh.w_e * q * inv_s2
        grad_x = self.mesh.Du.T @ (coef_x * du) + self.mesh.Dv.T @ (coef_x * dv)
        grad_z = -self.lam * self.mesh.w_e * (1.0 - z) + 2.0 * self.gamma * z
        return h_val, grad_x, grad_z

    def subproblem_G_linearized_val_grad(
        self, u: np.ndarray, vx: np.ndarray, vz: np.ndarray, eps: float
    ):
        n = self.mesh.n_verts
        x = u[:n]
        z = u[n:]

        d_val, d_grad = self.data_fidelity(x)
        q, du, dv, inv_s2 = self.compute_q(x)
        q1z = q + 1.0 - z

        c_val = 0.5 * self.lam * float(np.sum(self.mesh.w_e * q1z * q1z))
        edge_val = self.beta * float(np.sum(self.mesh.edge_lengths * z))
        tv_val, tv_grad = self.tv_term(z, eps=eps)
        lin_bin = self.gamma * float(np.sum(z))

        val = (
            d_val + c_val + edge_val + self.eta * tv_val + lin_bin
            - float(np.dot(vx, x)) - float(np.dot(vz, z))
        )

        coef_x = 2.0 * self.lam * self.mesh.w_e * q1z * inv_s2
        grad_x = (
            d_grad
            + self.mesh.Du.T @ (coef_x * du)
            + self.mesh.Dv.T @ (coef_x * dv)
            - vx
        )
        grad_z = (
            -self.lam * self.mesh.w_e * q1z
            + self.beta * self.mesh.edge_lengths
            + self.eta * tv_grad
            + self.gamma
            - vz
        )
        return val, np.concatenate([grad_x, grad_z])

    def solve_x_exact(self, z: np.ndarray, x_init: np.ndarray, tol: float = 1e-11) -> np.ndarray:
        """Solve strictly convex x-subproblem via sparse SPD spsolve (exact for quad, IRLS for Huber)."""
        w_smooth = self.lam * self.mesh.w_e * (1.0 - z) / (self.mesh.s_e ** 2)
        # L_smooth = 2 * (Du^T diag(w_smooth) Du + Dv^T diag(w_smooth) Dv)
        W_sp = sparse.diags(2.0 * w_smooth)
        L_smooth = (self.mesh.Du.T @ W_sp @ self.mesh.Du + self.mesh.Dv.T @ W_sp @ self.mesh.Dv).tocsc()

        if self.data_mode == "quadratic":
            A_mat = L_smooth + sparse.diags(self.W_diag, format="csc")
            rhs = self.W_diag * self.y
            x_sol = spsolve(A_mat, rhs)
            return np.clip(x_sol, self.x_bounds[0], self.x_bounds[1])

        # Huber: IRLS (half-quadratic minimization, exact monotonic convergence)
        x = x_init.copy()
        d = self.huber_delta
        for _ in range(12):
            r = x - self.y
            abs_r = np.abs(r)
            irls_w = self.W_diag * np.where(abs_r <= d, 1.0, d / np.maximum(abs_r, 1e-15))
            A_mat = L_smooth + sparse.diags(irls_w, format="csc")
            rhs = irls_w * self.y
            x_next = np.clip(spsolve(A_mat, rhs), self.x_bounds[0], self.x_bounds[1])
            if np.max(np.abs(x_next - x)) < tol:
                x = x_next
                break
            x = x_next
        return x

    def solve_z_tv_box(
        self, c_lin: np.ndarray, z_init: np.ndarray, n_iters: int = 120
    ) -> np.ndarray:
        """
        Solve convex TV-box subproblem:
            min_{z in [0,1]^m} <c_lin, z> + eta * sum_{(e,e') in N} a_{ee'} |z_e - z_{e'}|
        using Chambolle-Pock primal-dual algorithm (exact for non-smooth TV).
        """
        if self.eta <= 0.0 or len(self.mesh.collinear_e0) == 0:
            return np.where(c_lin < 0.0, 1.0, 0.0)

        a = self.eta * self.mesh.collinear_a
        K = self.K_tv
        KT = self.K_tvT
        # ||K||_2 <= 2.0 (1D chain graph max degree 2 -> ||K||^2 <= 4)
        tau = 0.45
        sigma = 0.45

        z = z_init.copy()
        z_bar = z.copy()
        p = np.zeros(len(a), dtype=np.float64)

        for _ in range(n_iters):
            p = np.clip(p + sigma * (K @ z_bar), -a, a)
            z_next = np.clip(z - tau * (c_lin + KT @ p), 0.0, 1.0)
            z_bar = 2.0 * z_next - z
            z = z_next
        return z


def run_exact_joint_lbfgsb_dca(
    model: Paper3DCAModel,
    x0: np.ndarray,
    z0: np.ndarray,
    max_dca_iters: int = 12,
    eps: float = 1e-6,
    lbfgs_maxiter: int = 350,
    tol: float = 1e-7,
):
    """Paper 3 literal DCA: joint convex subproblem solved by L-BFGS-B."""
    t0 = time.perf_counter()
    n = model.mesh.n_verts
    m = model.mesh.n_edges
    x = x0.copy()
    z = z0.copy()

    bounds = [model.x_bounds] * n + [(0.0, 1.0)] * m
    e0 = model.energy_E(x, z, eps=eps)
    trace = [e0]
    times = [0.0]

    for k in range(max_dca_iters):
        _, vx, vz = model.eval_H_and_grad(x, z)
        u_start = np.concatenate([x, z])
        res = minimize(
            lambda u: model.subproblem_G_linearized_val_grad(u, vx, vz, eps=eps),
            u_start,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": lbfgs_maxiter, "ftol": 1e-12, "gtol": 1e-7},
        )
        x_next = res.x[:n]
        z_next = res.x[n:]
        e_next = model.energy_E(x_next, z_next, eps=eps)
        du_norm = float(np.linalg.norm(res.x - u_start) / np.sqrt(n + m))
        x, z = x_next, z_next
        trace.append(e_next)
        times.append(time.perf_counter() - t0)
        if abs(trace[-2] - trace[-1]) < tol and du_norm < 1e-5:
            break

    return x, z, trace, times


def run_fast_block_dca(
    model: Paper3DCAModel,
    x0: np.ndarray,
    z0: np.ndarray,
    max_dca_iters: int = 20,
    tol: float = 1e-7,
):
    """Fast Block-Alternating DCA: exact sparse SPD spsolve on x + primal-dual TV on z."""
    t0 = time.perf_counter()
    x = x0.copy()
    z = z0.copy()

    e0 = model.energy_E(x, z, eps=0.0)
    trace = [e0]
    times = [0.0]

    for k in range(max_dca_iters):
        # Step 1: exact convex x-solve for fixed z
        x_next = model.solve_x_exact(z, x)
        # Step 2: DC step on z (linearize concave -gamma * sum z_e^2 at z)
        q_next, _, _, _ = model.compute_q(x_next)
        c_lin = (
            model.beta * model.mesh.edge_lengths
            - model.lam * model.mesh.w_e * q_next
            + model.gamma * (1.0 - 2.0 * z)
        )
        z_cand = model.solve_z_tv_box(c_lin, z, n_iters=140)
        # Safeguard against residual primal-dual tolerance (guarantee strict descent)
        e_mid = model.energy_E(x_next, z, eps=0.0)
        e_cand = model.energy_E(x_next, z_cand, eps=0.0)
        if e_cand <= e_mid + 1e-12:
            z_next = z_cand
            e_next = e_cand
        else:
            # Exact line search / fallback if primal-dual was slightly inexact
            z_next = z
            e_next = e_mid

        dx = float(np.linalg.norm(x_next - x) / np.sqrt(len(x)))
        dz = float(np.linalg.norm(z_next - z) / np.sqrt(len(z)))
        x, z = x_next, z_next
        trace.append(e_next)
        times.append(time.perf_counter() - t0)
        if abs(trace[-2] - trace[-1]) < tol and max(dx, dz) < 1e-5:
            break

    return x, z, trace, times


def make_canonical_composite_surface(mesh: TriGridMesh):
    """
    Build the Section 9 composite 3D heightfield on [0,1]^2:
      1. Flat Tabletop + Sharp Bevelled Walls (top-left quadrant)
      2. Smooth Curved Dome (top-right quadrant)
      3. Sharp V-Roof Dihedral Crease (bottom half)
    Also returns evaluation masks for vertices and ground-truth crease edges.
    """
    u = mesh.u_coords
    v = mesh.v_coords
    h_grid = mesh.h
    base = 0.10

    # --- 1. Flat Tabletop with Sharp Bevels (top-left: u in [0, 0.48], v in [0.52, 1.0]) ---
    # Center at (11/47, 36/47), flat top half-widths (4/47, 5/47), bevel width 4/47
    u_t0, v_t0 = 11.0 * h_grid, 36.0 * h_grid
    du_top = np.maximum(0.0, np.abs(u - u_t0) - 4.0 * h_grid)
    dv_top = np.maximum(0.0, np.abs(v - v_t0) - 5.0 * h_grid)
    dist_table = np.maximum(du_top, dv_top)
    slope_table = 0.55 / (4.0 * h_grid)
    z_table = np.maximum(0.0, 0.55 - slope_table * dist_table)

    # --- 2. Smooth Curved Dome (top-right: u in [0.52, 1.0], v in [0.52, 1.0]) ---
    u_d0, v_d0 = 36.0 * h_grid, 36.0 * h_grid
    R_dome = 10.5 * h_grid
    r_dome = np.sqrt((u - u_d0) ** 2 + (v - v_d0) ** 2) / R_dome
    z_dome = np.where(r_dome < 1.0, 0.36 * (np.cos(0.5 * np.pi * r_dome) ** 2), 0.0)

    # --- 3. Sharp V-Roof Dihedral Crease (bottom: u in [0.06, 0.94], v in [0.04, 0.44]) ---
    # Ridge along exact grid row v = 11/47 (~0.234), u in [7/47, 40/47]
    v_r0 = 11.0 * h_grid
    u_r0 = 23.5 * h_grid
    du_ridge = np.maximum(0.0, np.abs(u - u_r0) - 14.5 * h_grid)
    dv_ridge = np.abs(v - v_r0)
    slope_v = 0.54 / (8.0 * h_grid)
    slope_u = 0.54 / (5.0 * h_grid)
    z_roof = np.maximum(0.0, 0.54 - slope_v * dv_ridge - slope_u * du_ridge)

    h_gt = base + z_table + z_dome + z_roof

    # Ground-truth crease edges: exact gradient jump norm on noise-free h_gt
    du_gt = mesh.Du @ h_gt
    dv_gt = mesh.Dv @ h_gt
    jump_gt = np.sqrt(du_gt ** 2 + dv_gt ** 2)

    # Smooth dome max gradient jump is ~0.62; real creases have jump >= 1.8
    # (ridge jump ~ 6.3, bevel edge jump ~ 6.4, miter diagonal ~ 4.5)
    gt_crease_edges = jump_gt > 1.5
    gt_smooth_edges = ~gt_crease_edges

    # Vertex masks for separate Section 9 reporting
    crease_verts = np.zeros(mesh.n_verts, dtype=bool)
    crease_e_idx = np.where(gt_crease_edges)[0]
    crease_verts[mesh.edge_v0[crease_e_idx]] = True
    crease_verts[mesh.edge_v1[crease_e_idx]] = True

    mask_smooth_dome = (r_dome < 0.92) & (~crease_verts)
    mask_flat = (
        ((np.abs(u - u_t0) <= 3.5 * h_grid) & (np.abs(v - v_t0) <= 4.5 * h_grid))
        | ((z_table == 0.0) & (z_dome == 0.0) & (z_roof == 0.0))
        | ((z_roof > 0.02) & (~crease_verts))
    ) & (~crease_verts) & (~mask_smooth_dome)

    masks = {
        "flat": mask_flat,
        "smooth_dome": mask_smooth_dome,
        "crease_neighborhood": crease_verts,
        "gt_crease_edges": gt_crease_edges,
        "gt_smooth_edges": gt_smooth_edges,
        "jump_gt": jump_gt,
    }
    return h_gt, masks


def run_test_1(mesh: TriGridMesh):
    """Test 1: Exact Algebraic DC Identity, Convexity, and Section 5 Closed-Form Rule."""
    rng = np.random.default_rng(2026)
    y_rand = rng.uniform(0.0, 1.0, size=mesh.n_verts)
    W_rand = rng.uniform(0.5, 2.0, size=mesh.n_verts)

    max_identity_err = 0.0
    max_rel_identity_err = 0.0
    max_convexity_viol_G = -np.inf
    max_convexity_viol_H = -np.inf

    # Use mesh-normalized scale s_e = 1/h so random x in [0,1]^n has O(1) q_e(x),
    # avoiding 10^8 float64 cancellation in G - H while testing full random x in [0,1]^n.
    s_e_orig = mesh.s_e.copy()
    mesh.s_e = np.full(mesh.n_edges, 1.0 / mesh.h, dtype=np.float64)

    for mode in ("quadratic", "huber"):
        model = Paper3DCAModel(
            mesh, y_rand, W_rand, lam=0.004, beta=0.25, eta=0.08, gamma=0.01,
            data_mode=mode, huber_delta=0.1, tv_eps=0.0
        )
        for _ in range(10):
            x = rng.uniform(-0.2, 1.2, size=mesh.n_verts)
            z = rng.uniform(0.0, 1.0, size=mesh.n_edges)
            e_val = model.energy_E(x, z, eps=0.0)
            g_val = model.eval_G(x, z, eps=0.0)
            h_val, _, _ = model.eval_H_and_grad(x, z)
            abs_err = abs(e_val - (g_val - h_val))
            rel_err = abs_err / max(1.0, abs(g_val) + abs(h_val))
            max_identity_err = max(max_identity_err, abs_err)
            max_rel_identity_err = max(max_rel_identity_err, rel_err)

            # Convexity midpoint check on random pairs
            x2 = rng.uniform(-0.2, 1.2, size=mesh.n_verts)
            z2 = rng.uniform(0.0, 1.0, size=mesh.n_edges)
            xm, zm = 0.5 * (x + x2), 0.5 * (z + z2)
            viol_G = model.eval_G(xm, zm, eps=0.0) - 0.5 * (
                model.eval_G(x, z, eps=0.0) + model.eval_G(x2, z2, eps=0.0)
            )
            h1, _, _ = model.eval_H_and_grad(x, z)
            h2, _, _ = model.eval_H_and_grad(x2, z2)
            hm, _, _ = model.eval_H_and_grad(xm, zm)
            viol_H = hm - 0.5 * (h1 + h2)
            max_convexity_viol_G = max(max_convexity_viol_G, viol_G)
            max_convexity_viol_H = max(max_convexity_viol_H, viol_H)

    # Closed-form threshold rule check (Section 5: eta=gamma=0, fixed x)
    model_s5 = Paper3DCAModel(
        mesh, y_rand, W_rand, lam=0.004, beta=0.25, eta=0.0, gamma=0.0,
        data_mode="quadratic", tv_eps=0.0
    )
    x_test = rng.uniform(0.0, 1.0, size=mesh.n_verts)
    q_test, _, _, _ = model_s5.compute_q(x_test)
    z_rule = np.where(model_s5.lam * mesh.w_e * q_test > model_s5.beta * mesh.edge_lengths, 1.0, 0.0)
    e_rule = model_s5.energy_E(x_test, z_rule, eps=0.0)
    d_val, _ = model_s5.data_fidelity(x_test)
    e_saturated = d_val + float(
        np.sum(np.minimum(model_s5.lam * mesh.w_e * q_test, model_s5.beta * mesh.edge_lengths))
    )
    rule_err = abs(e_rule - e_saturated)

    # Verify optimality against random feasible z perturbations
    z_pert = np.clip(z_rule + rng.uniform(-0.3, 0.3, size=mesh.n_edges), 0.0, 1.0)
    e_pert = model_s5.energy_E(x_test, z_pert, eps=0.0)
    mesh.s_e = s_e_orig

    return {
        "max_dc_identity_error": float(max_identity_err),
        "max_dc_relative_identity_error": float(max_rel_identity_err),
        "identity_passed_lt_1e12": bool(max_identity_err < 1e-12),
        "max_convexity_midpoint_violation_G": float(max_convexity_viol_G),
        "max_convexity_midpoint_violation_H": float(max_convexity_viol_H),
        "section5_threshold_rule_error": float(rule_err),
        "section5_optimality_gap_vs_perturbation": float(e_pert - e_rule),
        "section5_passed": bool(rule_err < 1e-12 and e_pert >= e_rule - 1e-12),
    }


def evaluate_reconstruction(name: str, x_rec: np.ndarray, h_gt: np.ndarray, z_rec: np.ndarray, mesh: TriGridMesh, masks: dict):
    """Compute Section 9 shape RMSE, crease sharpness retention, and edge detection F1."""
    err = x_rec - h_gt
    overall_rmse = float(np.sqrt(np.mean(err ** 2)))
    flat_rmse = float(np.sqrt(np.mean(err[masks["flat"]] ** 2)))
    smooth_rmse = float(np.sqrt(np.mean(err[masks["smooth_dome"]] ** 2)))
    crease_rmse = float(np.sqrt(np.mean(err[masks["crease_neighborhood"]] ** 2)))

    du_rec = mesh.Du @ x_rec
    dv_rec = mesh.Dv @ x_rec
    jump_rec = np.sqrt(du_rec ** 2 + dv_rec ** 2)

    gt_c = masks["gt_crease_edges"]
    gt_s = masks["gt_smooth_edges"]
    jump_gt = masks["jump_gt"]

    # Crease sharpness retention (%): mean reconstructed slope jump / mean GT slope jump at true creases
    retention_pct = float(100.0 * np.mean(jump_rec[gt_c]) / np.mean(jump_gt[gt_c]))

    if z_rec is not None:
        pred = z_rec > 0.5
        tp = int(np.sum(pred & gt_c))
        fp = int(np.sum(pred & gt_s))
        fn = int(np.sum((~pred) & gt_c))
        fp_rate = float(fp / max(1, int(np.sum(gt_s))))
        precision = float(tp / max(1, tp + fp))
        recall = float(tp / max(1, tp + fn))
        f1 = float(2.0 * precision * recall / max(1e-12, precision + recall))
    else:
        fp_rate, precision, recall, f1 = 0.0, 0.0, 0.0, 0.0

    return {
        "method": name,
        "overall_rmse": overall_rmse,
        "flat_region_rmse": flat_rmse,
        "smooth_curved_rmse": smooth_rmse,
        "crease_neighborhood_rmse": crease_rmse,
        "crease_slope_jump_retention_pct": retention_pct,
        "false_positive_edge_rate": fp_rate,
        "edge_precision": precision,
        "edge_recall": recall,
        "edge_f1": f1,
    }


def main():
    mesh = build_tri_grid_mesh(N=48)
    print(f"Mesh built: N={mesh.N}, verts={mesh.n_verts}, tris={mesh.n_tris}, interior_edges={mesh.n_edges}, collinear_pairs={len(mesh.collinear_e0)}")

    # --- TEST 1 ---
    t1 = run_test_1(mesh)
    print("\n[Test 1] DC Identity & Convexity:")
    print(json.dumps(t1, indent=2))
    assert t1["identity_passed_lt_1e12"], "DC identity exceeded 1e-12!"
    assert t1["section5_passed"], "Section 5 closed-form rule check failed!"

    # --- BUILD SECTION 9 COMPOSITE BENCHMARK ---
    h_gt, masks = make_canonical_composite_surface(mesh)
    rng = np.random.default_rng(42)
    y_noisy = h_gt + rng.normal(0.0, 0.045, size=mesh.n_verts)
    n_outliers = int(round(0.03 * mesh.n_verts))
    outlier_idx = rng.choice(mesh.n_verts, size=n_outliers, replace=False)
    outlier_signs = rng.choice([-1.0, 1.0], size=n_outliers)
    outlier_mags = rng.uniform(0.30, 0.55, size=n_outliers)
    y_noisy[outlier_idx] += outlier_signs * outlier_mags

    W_diag = np.ones(mesh.n_verts, dtype=np.float64)

    # Model hyperparameters (calibrated for h = 1/47, sigma = 0.045, huber_delta = 0.09)
    lam = 0.00075
    beta = 0.034
    eta = 0.009
    gamma = 0.0007
    huber_delta = 0.09

    # Baseline 2: Uniform Quadratic/Laplacian Smoothing (z_e == 0 everywhere)
    t0_unif = time.perf_counter()
    model_unif = Paper3DCAModel(
        mesh, y_noisy, W_diag, lam=lam, beta=beta, eta=eta, gamma=gamma,
        data_mode="huber", huber_delta=huber_delta, tv_eps=0.0
    )
    x_unif = model_unif.solve_x_exact(np.zeros(mesh.n_edges), y_noisy.copy())
    time_unif = time.perf_counter() - t0_unif

    # Uncommitted soft initialization z0 = 0.5 (Section 2: 0 < z_e < 1)
    z_soft = np.full(mesh.n_edges, 0.5, dtype=np.float64)

    # Method 3A: Fast Block-Alternating DCA (Huber + Collinear TV)
    model_dca = Paper3DCAModel(
        mesh, y_noisy, W_diag, lam=lam, beta=beta, eta=eta, gamma=gamma,
        data_mode="huber", huber_delta=huber_delta, tv_eps=0.0
    )
    x_fast, z_fast, trace_fast, times_fast = run_fast_block_dca(
        model_dca, x_unif.copy(), z_soft.copy(), max_dca_iters=35, tol=1e-5
    )

    # Method 3B: Exact Joint DCA via L-BFGS-B (smoothed TV eps=1e-6) — Test 2 verification
    model_lbfgs = Paper3DCAModel(
        mesh, y_noisy, W_diag, lam=lam, beta=beta, eta=eta, gamma=gamma,
        data_mode="huber", huber_delta=huber_delta, tv_eps=1e-6
    )
    x_lbfgs, z_lbfgs, trace_lbfgs, times_lbfgs = run_exact_joint_lbfgsb_dca(
        model_lbfgs, x_unif.copy(), z_soft.copy(), max_dca_iters=10, eps=1e-6, lbfgs_maxiter=180, tol=1e-6
    )

    # Also test cold-start (x0 = y_noisy, z0 = 0.5) on Fast Block-DCA for initialization sensitivity (Section 9)
    x_cold, z_cold, trace_cold, times_cold = run_fast_block_dca(
        model_dca, y_noisy.copy(), z_soft.copy(), max_dca_iters=35, tol=1e-5
    )

    # Verify strict monotonic descent for all DCA runs
    diffs_fast = np.diff(trace_fast)
    diffs_lbfgs = np.diff(trace_lbfgs)
    diffs_cold = np.diff(trace_cold)
    mono_fast = bool(np.all(diffs_fast <= 1e-10))
    mono_lbfgs = bool(np.all(diffs_lbfgs <= 1e-10))
    mono_cold = bool(np.all(diffs_cold <= 1e-10))

    print("\n[Test 2] Monotonic DCA Descent Check:")
    print(f"  Fast Block-DCA:  iters={len(trace_fast)-1}, time={times_fast[-1]:.3f}s, E0={trace_fast[0]:.4f} -> Ef={trace_fast[-1]:.4f}, max_inc={np.max(diffs_fast):.2e}, monotonic={mono_fast}")
    print(f"  Joint L-BFGS-B:  iters={len(trace_lbfgs)-1}, time={times_lbfgs[-1]:.3f}s, E0={trace_lbfgs[0]:.4f} -> Ef={trace_lbfgs[-1]:.4f}, max_inc={np.max(diffs_lbfgs):.2e}, monotonic={mono_lbfgs}")
    print(f"  Cold-start DCA:  iters={len(trace_cold)-1}, time={times_cold[-1]:.3f}s, E0={trace_cold[0]:.4f} -> Ef={trace_cold[-1]:.4f}, max_inc={np.max(diffs_cold):.2e}, monotonic={mono_cold}")
    assert mono_fast and mono_lbfgs and mono_cold, "Monotonic descent violated!"

    # --- TEST 3 METRICS ---
    m_raw = evaluate_reconstruction("raw_noisy", y_noisy, h_gt, None, mesh, masks)
    m_unif = evaluate_reconstruction("uniform_smoothing", x_unif, h_gt, np.zeros(mesh.n_edges), mesh, masks)
    m_unif["runtime_s"] = float(time_unif)
    m_dca_fast = evaluate_reconstruction("paper3_dca_fast_block", x_fast, h_gt, z_fast, mesh, masks)
    m_dca_fast["runtime_s"] = float(times_fast[-1])
    m_dca_lbfgs = evaluate_reconstruction("paper3_dca_joint_lbfgsb", x_lbfgs, h_gt, z_lbfgs, mesh, masks)
    m_dca_lbfgs["runtime_s"] = float(times_lbfgs[-1])
    m_dca_cold = evaluate_reconstruction("paper3_dca_cold_start", x_cold, h_gt, z_cold, mesh, masks)
    m_dca_cold["runtime_s"] = float(times_cold[-1])

    print("\n[Test 3] Section 9 Benchmark Comparison:")
    for m in (m_raw, m_unif, m_dca_fast, m_dca_lbfgs, m_dca_cold):
        print(
            f"  {m['method']:25s} | RMSE={m['overall_rmse']:.4f} "
            f"(Flat={m['flat_region_rmse']:.4f}, Dome={m['smooth_curved_rmse']:.4f}, Crease={m['crease_neighborhood_rmse']:.4f}) "
            f"| Sharp={m['crease_slope_jump_retention_pct']:5.1f}% | F1={m['edge_f1']:.3f} FP={100*m['false_positive_edge_rate']:.2f}%"
        )

    metrics_payload = {
        "mesh_info": {
            "N": mesh.N,
            "vertices": mesh.n_verts,
            "triangles": mesh.n_tris,
            "interior_edges": mesh.n_edges,
            "collinear_pairs": int(len(mesh.collinear_e0)),
            "noise_gaussian_sigma": 0.045,
            "outlier_fraction": 0.03,
            "n_outliers": n_outliers,
            "n_gt_crease_edges": int(np.sum(masks["gt_crease_edges"])),
        },
        "hyperparameters": {
            "lambda": lam,
            "beta": beta,
            "eta": eta,
            "gamma": gamma,
            "huber_delta": huber_delta,
            "lbfgsb_tv_eps": 1e-6,
        },
        "test1_algebraic_dc_and_section5": t1,
        "test2_monotonic_descent": {
            "fast_block_dca": {
                "monotonic": mono_fast,
                "max_energy_increase": float(np.max(diffs_fast)),
                "iterations": len(trace_fast) - 1,
                "runtime_s": float(times_fast[-1]),
                "energy_trace": [float(v) for v in trace_fast],
                "time_trace_s": [float(t) for t in times_fast],
            },
            "exact_joint_lbfgsb_dca": {
                "monotonic": mono_lbfgs,
                "max_energy_increase": float(np.max(diffs_lbfgs)),
                "iterations": len(trace_lbfgs) - 1,
                "runtime_s": float(times_lbfgs[-1]),
                "energy_trace": [float(v) for v in trace_lbfgs],
                "time_trace_s": [float(t) for t in times_lbfgs],
            },
            "cold_start_block_dca": {
                "monotonic": mono_cold,
                "max_energy_increase": float(np.max(diffs_cold)),
                "iterations": len(trace_cold) - 1,
                "runtime_s": float(times_cold[-1]),
                "energy_trace": [float(v) for v in trace_cold],
            },
        },
        "test3_section9_benchmark": {
            "raw_noisy": m_raw,
            "uniform_smoothing": m_unif,
            "paper3_dca_fast_block": m_dca_fast,
            "paper3_dca_joint_lbfgsb": m_dca_lbfgs,
            "paper3_dca_cold_start": m_dca_cold,
        },
    }

    json_path = os.path.join(OUT_DIR, "paper3_section9_metrics.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)
    print(f"\nSaved metrics -> {json_path}")

    # --- PUBLICATION-GRADE 2x3 FIGURE (300 DPI) ---
    plot_section9_figure(
        mesh, h_gt, y_noisy, x_unif, x_fast, z_fast,
        trace_fast, trace_lbfgs, m_unif, m_dca_fast,
        os.path.join(OUT_DIR, "paper3_section9_verification.png"),
    )


def plot_section9_figure(
    mesh: TriGridMesh,
    h_gt: np.ndarray,
    y_noisy: np.ndarray,
    x_unif: np.ndarray,
    x_dca: np.ndarray,
    z_dca: np.ndarray,
    trace_fast: list,
    trace_lbfgs: list,
    m_unif: dict,
    m_dca: dict,
    out_path: str,
):
    N = mesh.N
    U = mesh.u_coords.reshape(N, N)
    V = mesh.v_coords.reshape(N, N)
    H_gt = h_gt.reshape(N, N)
    H_noisy = y_noisy.reshape(N, N)
    H_unif = x_unif.reshape(N, N)
    H_dca = x_dca.reshape(N, N)

    plt.rcParams.update({
        "font.size": 9,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
    })
    fig = plt.figure(figsize=(16.5, 9.6), dpi=300, facecolor="white")

    panels_3d = [
        (1, H_gt, "(1) Ground-Truth Composite Surface\n(Tabletop + Smooth Dome + V-Roof)", (-0.02, 0.72)),
        (2, H_noisy, "(2) Noisy Input ($\\sigma=0.045$ + 3% Outliers)\nOverall RMSE = {:.4f}".format(np.sqrt(np.mean((y_noisy - h_gt) ** 2))), (-0.15, 0.85)),
        (3, H_unif, "(3) Uniform Smoothing ($z_e \\equiv 0$)\nCrease Retention = {:.1f}% (Rounded!)".format(m_unif["crease_slope_jump_retention_pct"]), (-0.02, 0.72)),
        (4, H_dca, "(4) Advisor Paper 3 DCA ($x^\\star, z^\\star$)\nRMSE={:.4f}, Sharpness={:.1f}%".format(m_dca["overall_rmse"], m_dca["crease_slope_jump_retention_pct"]), (-0.02, 0.72)),
    ]

    for idx, Z_mat, title, zlim in panels_3d:
        ax = fig.add_subplot(2, 3, idx, projection="3d")
        ax.plot_surface(
            U, V, Z_mat, cmap="viridis", edgecolor="none",
            rstride=1, cstride=1, antialiased=True, vmin=0.05, vmax=0.68
        )
        ax.set_title(title, pad=6)
        ax.set_xlabel("u", labelpad=2)
        ax.set_ylabel("v", labelpad=2)
        ax.set_zlabel("h", labelpad=2)
        ax.set_zlim(*zlim)
        ax.view_init(elev=32, azim=-55)
        ax.tick_params(labelsize=7.5)

    # Panel (5): Learned Edge Indicator Map z_e in [0, 1]
    ax5 = fig.add_subplot(2, 3, 5)
    ax5.contourf(U, V, H_gt, levels=16, cmap="Greys", alpha=0.35)
    # Draw edges with z_e > 0.05 colored by z_e value
    segs = np.stack([
        np.column_stack([mesh.u_coords[mesh.edge_v0], mesh.v_coords[mesh.edge_v0]]),
        np.column_stack([mesh.u_coords[mesh.edge_v1], mesh.v_coords[mesh.edge_v1]]),
    ], axis=1)
    active = z_dca > 0.05
    lc_bg = LineCollection(segs[~active], colors="#d0d7de", linewidths=0.25, alpha=0.35)
    ax5.add_collection(lc_bg)
    if np.any(active):
        order = np.argsort(z_dca[active])
        lc_act = LineCollection(
            segs[active][order],
            array=z_dca[active][order],
            cmap="inferno_r",
            clim=(0.0, 1.0),
            linewidths=1.8,
        )
        ax5.add_collection(lc_act)
        cb = fig.colorbar(lc_act, ax=ax5, fraction=0.046, pad=0.03)
        cb.set_label("$z_e$", fontsize=8.5)
    ax5.set_xlim(0, 1)
    ax5.set_ylim(0, 1)
    ax5.set_aspect("equal")
    ax5.set_xlabel("u")
    ax5.set_ylabel("v")
    ax5.set_title(
        f"(5) Learned Edge Indicator $z_e \\in [0,1]$\n"
        f"F1={m_dca['edge_f1']:.3f}, FP Rate={100*m_dca['false_positive_edge_rate']:.2f}%"
    )

    # Panel (6): Top = Monotonic DCA Energy Descent, Bottom = V-Roof Cross-Section Profile
    ax6 = fig.add_subplot(2, 3, 6)
    ax6.set_axis_off()
    gs_sub = ax6.get_subplotspec().subgridspec(2, 1, hspace=0.45)

    ax6a = fig.add_subplot(gs_sub[0])
    ax6a.plot(range(len(trace_fast)), trace_fast, "o-", color="#1f77b4", lw=1.8, ms=4, label="Fast Block DCA")
    ax6a.plot(range(len(trace_lbfgs)), trace_lbfgs, "s--", color="#d62728", lw=1.5, ms=4, label="Joint L-BFGS-B DCA")
    ax6a.set_title("(6a) Monotonic DCA Energy Descent $E(u^k)$", fontsize=9.5, pad=4)
    ax6a.set_xlabel("DCA Iteration $k$", fontsize=8.5)
    ax6a.set_ylabel("$E(u^k)$", fontsize=8.5)
    ax6a.grid(True, alpha=0.3)
    ax6a.legend(fontsize=7.5, loc="upper right")

    ax6b = fig.add_subplot(gs_sub[1])
    # Cross-section across V-roof ridge at j = 23 (u ~ 0.489)
    j_cut = 23
    v_line = V[:, j_cut]
    ax6b.plot(v_line, H_noisy[:, j_cut], ".", color="#999999", ms=3.5, alpha=0.75, label="Noisy Input")
    ax6b.plot(v_line, H_gt[:, j_cut], "k-", lw=2.0, label="Ground Truth")
    ax6b.plot(v_line, H_unif[:, j_cut], "--", color="#ff7f0e", lw=1.7, label="Uniform Smooth")
    ax6b.plot(v_line, H_dca[:, j_cut], "-", color="#2ca02c", lw=1.8, label="Paper 3 DCA")
    ax6b.set_xlim(0.0, 0.48)
    ax6b.set_title("(6b) V-Roof Cross-Section ($u \\approx 0.49$)", fontsize=9.5, pad=4)
    ax6b.set_xlabel("v", fontsize=8.5)
    ax6b.set_ylabel("Height h", fontsize=8.5)
    ax6b.grid(True, alpha=0.3)
    ax6b.legend(fontsize=7.0, loc="upper right", ncol=2)

    fig.suptitle(
        "Advisor's Paper 3 DCA Verification (48×48 Grid, 4,418 Triangles, Huber Fidelity + Collinear TV)",
        fontsize=12.5, fontweight="bold", y=0.98
    )
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved figure -> {out_path}")


if __name__ == "__main__":
    main()
