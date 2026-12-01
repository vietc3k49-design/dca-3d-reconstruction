"""Subagent 3 Module: Decoupled Paper-V5 Geometry + ABPG-g SH2 Hybrid Accelerator,
Non-Monotone Damping Controller, and Adaptive EMA Convergence Stopper.

Stage 2 v3 architecture combining Paper 2 GPU-QP2, Paper V5 secant-gated momentum
with O'Donoghue-Candes Adaptive Restart on 13D non-convex geometry, and true
ABPG-g (gamma = 2, Algorithm 4 of Hanzely-Richtarik-Xiao ``acc_Breg_prox_grad.pdf``)
with Adaptive Restart on the 24D SH2 convex quadratic subproblem:

  13D ``params`` layout (non-convex, V5 secant-gated + O'Donoghue-Candes RS):
    - Columns 0:3   -> xyz position                 (coord_w = 1.00, carry = True)
    - Columns 3:6   -> log-scales [-13.0, max_scale] (coord_w = 0.70, carry = False)
    - Columns 6:9   -> axis-angle / rotation         (coord_w = 0.75, carry = False)
    - Column  9     -> opacity logit [-8.0, 4.6]     (coord_w = 0.70, carry = False)
    - Columns 10:13 -> RGB/SH-DC logits [-8.0, 4.6]  (coord_w = 1.00, carry = True)

  24D ``sh_rest`` layout (``[N, 8, 3]``, convex quadratic wrt fixed footprints):
    - Bounded within ``[-bound_sh, bound_sh]`` (default ``0.85``)
    - Driven by ABPG-g (gamma = 2) mirror sequence ``(x_sh_prev, z_sh, y_sh_curr)``
      with adaptive gain ``G_sh``, local secant guard (discrete Eq. 34), and
      O'Donoghue-Candes directional Adaptive Restart.

Also provides:
  - ``AbpgNonMonotoneDampingController``: ABPG-aware LM damping schedule that skips
    damping shrinkage on groups where an Adaptive Restart occurred.
  - ``AdaptiveEmaConvergenceStopper``: EMA-smoothed convergence stopper with CPU
    best-checkpoint retention and ``on_densify()`` reset support.
"""

from __future__ import annotations

import argparse
import json
import math
from typing import Any

import torch


def _broadcast_like(tensor: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Move ``tensor`` to ``target``'s device/dtype and align trailing/leading dims if needed."""
    t = tensor.to(device=target.device, dtype=target.dtype)
    if t.shape == target.shape:
        return t
    if t.ndim == 1 and target.ndim == 3 and t.shape[0] == target.shape[0]:
        return t.view(-1, 1, 1)
    if t.ndim == 2 and target.ndim == 3 and t.shape[:2] == target.shape[:2]:
        return t.unsqueeze(-1)
    if t.ndim == 2 and target.ndim == 2 and t.shape[0] > 1 and t.shape[0] != target.shape[0]:
        return t[:1]
    return t


class DecoupledV5AbpgHybridAccelerator:
    """Decoupled V5 Geometry (13D) + ABPG-g SH2 (24D) Hybrid Accelerator on GPU/CPU.

    Uses Paper-V5 secant-gated momentum + residual gradient correction + KKT interior
    taper + O'Donoghue-Candes Adaptive Restart on the 13D non-convex parameters, and
    Algorithm 4 ABPG-g (gamma = 2) + discrete secant guard + Adaptive Restart on the
    24D SH2 view-dependent appearance coefficients.

    Attributes:
        last_restart_triggered: True if 13D RS or SH2 ABPG RS triggered in the latest
            ``update_after_qp_step`` call.
        group_restart_triggered: True if 13D RS or SH2 ABPG RS triggered at any step
            within the current group (cleared on ``reset``, ``on_new_batch``, and
            ``on_group_outcome``).
    """

    def __init__(
        self,
        params_init: torch.Tensor,
        sh_init: torch.Tensor,
        bound_lo13: torch.Tensor,
        bound_hi13: torch.Tensor,
        bound_sh: float = 0.85,
        a: float = 0.22,
        gamma_v5: float = 0.38,
        cross_batch_carry: float = 0.24,
        enable: bool = True,
        enable_geom_v5: bool | None = None,
        enable_sh_abpg: bool | None = None,
        enable_adaptive_restart: bool | None = None,
        rho_sh: float = 1.35,
        g_sh_min: float = 0.25,
        g_sh_max: float = 2.0,
        theta_sh_min: float = 0.12,
    ) -> None:
        dev = params_init.device
        dtype = params_init.dtype

        self.bound_lo13: torch.Tensor = bound_lo13.detach().to(device=dev, dtype=dtype).clone()
        self.bound_hi13: torch.Tensor = bound_hi13.detach().to(device=dev, dtype=dtype).clone()
        self.bound_sh: float = float(bound_sh)
        self.a: float = float(a)
        self.gamma_v5: float = float(gamma_v5)
        self.cross_batch_carry: float = float(cross_batch_carry)

        self.enable: bool = bool(enable)
        self.enable_geom_v5: bool = (
            bool(enable) if enable_geom_v5 is None else bool(enable_geom_v5)
        )
        self.enable_sh_abpg: bool = (
            bool(enable) if enable_sh_abpg is None else bool(enable_sh_abpg)
        )
        self.enable_adaptive_restart: bool = (
            bool(enable) if enable_adaptive_restart is None else bool(enable_adaptive_restart)
        )

        self.rho_sh: float = max(1.01, float(rho_sh))
        self.g_sh_min: float = max(1e-4, float(g_sh_min))
        self.g_sh_max: float = max(self.g_sh_min, float(g_sh_max))
        self.theta_sh_min: float = max(1e-4, min(1.0, float(theta_sh_min)))

        # Per-coordinate safety weights on [1, 13] (opens scale 3:6 & opacity 9 to 0.70).
        self.coord_w13: torch.Tensor = torch.tensor(
            [[1.00, 1.00, 1.00, 0.70, 0.70, 0.70, 0.75, 0.75, 0.75, 0.70, 1.00, 1.00, 1.00]],
            device=dev,
            dtype=dtype,
        )
        self.cross_carry_mask13: torch.Tensor = torch.tensor(
            [[1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0]],
            device=dev,
            dtype=dtype,
        )
        self.w_sh: float = 1.00

        # 13D geometry state
        self.x_prev: torch.Tensor = params_init.detach().clone()
        self.y_curr: torch.Tensor = params_init.detach().clone()
        self.y_prev_eval: torch.Tensor | None = None
        self.grad_prev: torch.Tensor | None = None
        self.vel_13: torch.Tensor = torch.zeros_like(params_init)

        # 24D SH2 ABPG-g (gamma = 2) state
        self.x_sh_prev: torch.Tensor = sh_init.detach().clone()
        self.z_sh: torch.Tensor = sh_init.detach().clone()
        self.sh_prev: torch.Tensor = self.x_sh_prev
        self.y_sh_curr: torch.Tensor = sh_init.detach().clone()
        self.y_sh_prev_eval: torch.Tensor | None = None
        self.sh_grad_prev: torch.Tensor | None = None
        self.vel_sh: torch.Tensor = torch.zeros_like(sh_init)

        self.theta_sh: float = 1.0
        self.G_sh: float = 1.0
        self.sh_step_k: int = 0
        self._pending_z_next: torch.Tensor | None = None

        self.hold_k: int = 0
        self.has_prev_step: bool = False
        self.has_cross_carry: bool = False
        self.max_log_scale: float = -4.0

        self.mom_scale: float = 1.0
        self.consec_rejects: int = 0
        self.consec_accepts: int = 0
        self.total_extrapolations: int = 0
        self.total_resets: int = 0
        self.geom_rs_restarts: int = 0
        self.abpg_sh_restarts: int = 0
        self.abpg_sh_gain_bumps: int = 0
        self.last_secant_brake_frac: float = 0.0
        self.last_restart_triggered: bool = False
        self.group_restart_triggered: bool = False

    def _coord_weights_for(self, target: torch.Tensor) -> torch.Tensor | float:
        if target.ndim == 2 and target.shape[1] == 13:
            return self.coord_w13.to(device=target.device, dtype=target.dtype)
        return 1.0

    def _carry_mask_for(self, target: torch.Tensor) -> torch.Tensor | float:
        if target.ndim == 2 and target.shape[1] == 13:
            return self.cross_carry_mask13.to(device=target.device, dtype=target.dtype)
        return 1.0

    def _clamp_params(self, params: torch.Tensor, max_log_scale: float) -> torch.Tensor:
        lo = _broadcast_like(self.bound_lo13, params)
        hi = _broadcast_like(self.bound_hi13, params)
        out = torch.clamp(params, lo, hi)
        if out.ndim == 2 and out.shape[1] == 13:
            out[:, 3:6] = torch.clamp(out[:, 3:6], -13.0, float(max_log_scale))
        return out

    def _reset_sh_cycle(
        self,
        sh_state: torch.Tensor,
        *,
        reset_gain: bool = False,
        bump_gain: bool = False,
        clamp_min_one: bool = False,
    ) -> None:
        self.x_sh_prev = sh_state.detach().clone()
        self.z_sh = sh_state.detach().clone()
        self.sh_prev = self.x_sh_prev
        self.y_sh_curr = sh_state.detach().clone()
        self.y_sh_prev_eval = None
        self.sh_grad_prev = None
        self.vel_sh = torch.zeros_like(sh_state)
        self.theta_sh = 1.0
        self.sh_step_k = 0
        self._pending_z_next = None
        if reset_gain:
            self.G_sh = 1.0
        elif bump_gain and self.enable_sh_abpg:
            self.G_sh = min(self.G_sh * self.rho_sh, self.g_sh_max)
        elif clamp_min_one and self.enable_sh_abpg:
            self.G_sh = min(self.g_sh_max, max(1.0, self.G_sh))

    @torch.no_grad()
    def reset(
        self,
        params: torch.Tensor,
        sh_rest: torch.Tensor,
        max_log_scale: float = -4.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Reset all 13D and 24D SH2 history to ``(params, sh_rest)`` (phase start or densify)."""
        self.x_prev = params.detach().clone()
        self.y_curr = params.detach().clone()
        self.y_prev_eval = None
        self.grad_prev = None
        self.vel_13 = torch.zeros_like(params)

        self._reset_sh_cycle(sh_rest, reset_gain=True)

        self.hold_k = 0
        self.has_prev_step = False
        self.has_cross_carry = False
        self.max_log_scale = float(max_log_scale)
        self.mom_scale = 1.0
        self.consec_accepts = 0
        self.consec_rejects = 0
        self.last_restart_triggered = False
        self.group_restart_triggered = False
        return self.y_curr, self.y_sh_curr

    @torch.no_grad()
    def on_new_batch(
        self,
        params: torch.Tensor,
        sh_rest: torch.Tensor,
        trust_c13: torch.Tensor,
        trust_c_sh: float,
        max_log_scale: float,
        allow_carry: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Prepare start-of-batch iterate ``(y_curr, y_sh_curr)`` across a minibatch boundary."""
        self.max_log_scale = float(max_log_scale)
        self.grad_prev = None
        self.sh_grad_prev = None
        self.y_prev_eval = None
        self.y_sh_prev_eval = None
        self._pending_z_next = None
        self.hold_k = 0
        self.last_restart_triggered = False
        self.group_restart_triggered = False

        # 13D Geometry
        diff13 = 0.0
        if not self.enable_geom_v5:
            self.x_prev = params.detach().clone()
            self.y_curr = params.detach().clone()
            self.vel_13 = torch.zeros_like(params)
        else:
            if self.x_prev.shape != params.shape:
                self.x_prev = params.detach().clone()
                self.vel_13 = torch.zeros_like(params)
                self.has_prev_step = False
            if allow_carry and self.has_prev_step and self.cross_batch_carry > 0.0:
                tc13 = torch.clamp(_broadcast_like(trust_c13, params), min=1e-9)
                carry13 = (
                    self.mom_scale
                    * self.cross_batch_carry
                    * self.vel_13
                    * self._carry_mask_for(params)
                )
                carry13 = torch.clamp(carry13, -0.20 * tc13, 0.20 * tc13)
                self.y_curr = self._clamp_params(params + carry13, max_log_scale).detach().clone()
                diff13 = float((self.y_curr - params).abs().max().item()) if params.numel() > 0 else 0.0
            else:
                self.y_curr = params.detach().clone()

        # 24D SH2
        diff_sh = 0.0
        if not self.enable_sh_abpg:
            self._reset_sh_cycle(sh_rest)
        else:
            shape_changed = (
                self.x_sh_prev.shape != sh_rest.shape
                or self.z_sh.shape != sh_rest.shape
            )
            if not allow_carry or shape_changed:
                self._reset_sh_cycle(sh_rest, clamp_min_one=not allow_carry)
            else:
                if sh_rest.numel() > 0 and self.sh_step_k > 0:
                    shift = sh_rest - self.x_sh_prev
                    self.x_sh_prev = sh_rest.detach().clone()
                    self.sh_prev = self.x_sh_prev
                    self.z_sh = torch.clamp(self.z_sh + shift, -self.bound_sh, self.bound_sh)
                    self.y_sh_curr = torch.clamp(
                        (1.0 - self.theta_sh) * self.x_sh_prev + self.theta_sh * self.z_sh,
                        -self.bound_sh,
                        self.bound_sh,
                    )
                    diff_sh = (
                        float((self.y_sh_curr - sh_rest).abs().max().item())
                        if sh_rest.numel() > 0
                        else 0.0
                    )
                else:
                    self._reset_sh_cycle(sh_rest)

        self.has_cross_carry = (diff13 > 1e-7) or (diff_sh > 1e-7)
        return self.y_curr, self.y_sh_curr

    @torch.no_grad()
    def compute_sh_next(
        self,
        y_sh_eval: torch.Tensor,
        grad_sh: torch.Tensor | None,
        curv_sh: torch.Tensor | None,
        lam: float,
        trust_c_sh: float,
        use_sh: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute next 24D SH2 iterate via baseline 1D Box-QP or ABPG-g (Algorithm 4)."""
        if not use_sh or grad_sh is None or curv_sh is None or y_sh_eval.numel() == 0:
            self._pending_z_next = None
            return y_sh_eval.detach().clone(), torch.zeros_like(y_sh_eval)

        curv_b = _broadcast_like(curv_sh, y_sh_eval)
        b_t = float(self.bound_sh)
        c_t = max(0.0, float(trust_c_sh))

        if not self.enable_sh_abpg:
            zero = torch.zeros_like(y_sh_eval)
            lo_raw = torch.minimum(zero, torch.clamp(-b_t - y_sh_eval, min=-c_t))
            hi_raw = torch.maximum(zero, torch.clamp(b_t - y_sh_eval, max=c_t))
            denom = torch.clamp(curv_b + float(lam) * torch.clamp(curv_b, min=1e-8), min=1e-12)
            d_sh = torch.clamp(-grad_sh / denom, lo_raw, hi_raw)
            sh_next = torch.clamp(y_sh_eval + d_sh, -b_t, b_t)
            self._pending_z_next = None
            return sh_next, sh_next - y_sh_eval

        Q_sh = torch.clamp((1.0 + float(lam)) * torch.clamp(curv_b, min=1e-8), min=1e-12)
        if (
            self.z_sh.shape != y_sh_eval.shape
            or self.z_sh.device != y_sh_eval.device
            or self.z_sh.dtype != y_sh_eval.dtype
        ):
            self.z_sh = y_sh_eval.detach().clone()
        if (
            self.x_sh_prev.shape != y_sh_eval.shape
            or self.x_sh_prev.device != y_sh_eval.device
            or self.x_sh_prev.dtype != y_sh_eval.dtype
        ):
            self.x_sh_prev = y_sh_eval.detach().clone()
            self.sh_prev = self.x_sh_prev

        theta = float(self.theta_sh)
        G_cur = float(self.G_sh)
        dz_lim = float(c_t) / max(theta, 0.12)
        dz_raw = -grad_sh / torch.clamp(theta * G_cur * Q_sh, min=1e-12)
        dz = torch.clamp(dz_raw, -dz_lim, dz_lim)
        z_next = torch.clamp(self.z_sh + dz, -b_t, b_t)
        x_sh_next = torch.clamp((1.0 - theta) * self.x_sh_prev + theta * z_next, -b_t, b_t)
        step_sh = x_sh_next - y_sh_eval
        self._pending_z_next = z_next
        return x_sh_next, step_sh

    @torch.no_grad()
    def update_after_qp_step(
        self,
        x_next: torch.Tensor,
        sh_next: torch.Tensor,
        y_eval: torch.Tensor,
        y_sh_eval: torch.Tensor,
        grad_y: torch.Tensor,
        grad_sh: torch.Tensor | None,
        diag_floor13: torch.Tensor,
        curv_sh: torch.Tensor | None,
        lam: float,
        trust_c13: torch.Tensor,
        trust_c_sh: float,
        step13: torch.Tensor,
        step_sh: torch.Tensor | None,
        same_batch_next: bool,
        max_log_scale: float,
        use_sh: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Update decoupled 13D V5+RS geometry and 24D SH2 ABPG-g+RS extrapolated iterates."""
        del trust_c_sh, step_sh  # retained in signature for full v2 API compatibility
        self.max_log_scale = float(max_log_scale)
        lam_f = float(lam)

        geom_restarted = False
        sh_restarted = False
        did_accel = False

        # --- 13D non-convex geometry: V5 secant-gated + O'Donoghue-Candes RS ---
        if self.enable_geom_v5:
            did_accel = True
            m_eff = self.mom_scale if same_batch_next else 0.0
            beta_sched = min(1.0 - self.a, 0.40 + 0.10 * min(self.hold_k, 4))

            tc13 = torch.clamp(_broadcast_like(trust_c13, x_next), min=1e-9)
            taper = torch.clamp(1.0 - step13.abs() / (0.85 * tc13), 0.0, 1.0)

            has_matching_prev = self.has_prev_step and self.x_prev.shape == x_next.shape
            raw_dx = (x_next - self.x_prev) if has_matching_prev else step13
            consistent = (raw_dx * step13) > 0.0
            dx = torch.where(consistent, raw_dx, torch.zeros_like(raw_dx))
            dx = torch.clamp(dx, -tc13, tc13)

            df13 = torch.clamp(_broadcast_like(diag_floor13, x_next), min=1e-8)
            Q_maj = (1.0 + lam_f) * df13

            if (
                self.grad_prev is not None
                and self.y_prev_eval is not None
                and self.grad_prev.shape == grad_y.shape
                and self.y_prev_eval.shape == y_eval.shape
            ):
                dy = y_eval - self.y_prev_eval
                dg = grad_y - self.grad_prev
                q_sec = (dg * dy) / (dy * dy + 1e-12)
                r_hat = torch.clamp(1.0 - torch.clamp(q_sec, min=0.0) / Q_maj, 0.0, 0.88)
                steep = q_sec > (1.15 * Q_maj)
                r_hat = torch.where(steep | (~consistent), torch.zeros_like(r_hat), r_hat)
                dx = torch.where(steep, torch.zeros_like(dx), dx)
                self.last_secant_brake_frac = float(steep.float().mean().item())
            else:
                r_hat = torch.where(
                    consistent, torch.full_like(x_next, 0.55), torch.zeros_like(x_next)
                )
                self.last_secant_brake_frac = 0.0

            v5_corr = torch.clamp(
                -self.gamma_v5 * r_hat * (grad_y / Q_maj), -0.32 * tc13, 0.32 * tc13
            )
            w13 = self._coord_weights_for(x_next)
            delta13 = m_eff * w13 * taper * (beta_sched * dx + self.a * v5_corr)
            delta13 = torch.clamp(delta13, -0.60 * tc13, 0.60 * tc13)
            y_next = self._clamp_params(x_next + delta13, max_log_scale)

            # O'Donoghue-Candes Adaptive Restart (skip on step 0: hold_k == 0)
            dot_13 = 0.0
            if (
                self.enable_adaptive_restart
                and has_matching_prev
                and self.hold_k >= 1
            ):
                dot_13 = float(((grad_y * (x_next - self.x_prev)).to(torch.float64)).sum().item())

            if dot_13 > 0.0:
                y_next = self._clamp_params(x_next, max_log_scale)
                self.vel_13 = torch.zeros_like(x_next)
                self.x_prev = x_next.detach().clone()
                self.y_curr = y_next.detach().clone()
                self.y_prev_eval = None
                self.grad_prev = None
                self.hold_k = 0
                self.geom_rs_restarts += 1
                self.total_resets += 1
                geom_restarted = True
            else:
                self.vel_13 = dx.detach().clone()
                self.x_prev = x_next.detach().clone()
                self.y_curr = y_next.detach().clone()
                self.y_prev_eval = y_eval.detach().clone() if same_batch_next else None
                self.grad_prev = grad_y.detach().clone() if same_batch_next else None
                self.hold_k += 1
        else:
            self.vel_13 = torch.zeros_like(x_next)
            self.x_prev = x_next.detach().clone()
            self.y_curr = x_next.detach().clone()
            self.y_prev_eval = None
            self.grad_prev = None
            self.last_secant_brake_frac = 0.0
            self.hold_k += 1

        # --- 24D SH2 convex quadratic: ABPG-g (gamma = 2, Algorithm 4) + RS ---
        if (
            use_sh
            and self.enable_sh_abpg
            and grad_sh is not None
            and curv_sh is not None
            and sh_next.numel() > 0
        ):
            did_accel = True
            theta = float(self.theta_sh)
            G_cur = float(self.G_sh)
            Q_sh = torch.clamp(
                (1.0 + lam_f) * torch.clamp(_broadcast_like(curv_sh, sh_next), min=1e-8),
                min=1e-12,
            )

            # 1. Local secant gain check (discrete Eq. 34 guard)
            gain_bumped = False
            if (
                self.sh_grad_prev is not None
                and self.y_sh_prev_eval is not None
                and self.sh_grad_prev.shape == grad_sh.shape
                and self.y_sh_prev_eval.shape == y_sh_eval.shape
            ):
                dy_sh = y_sh_eval - self.y_sh_prev_eval
                dg_sh = grad_sh - self.sh_grad_prev
                den = float(((G_cur * Q_sh * dy_sh * dy_sh).to(torch.float64)).sum().item())
                if den > 1e-12:
                    num = float(((dg_sh * dy_sh).clamp(min=0.0).to(torch.float64)).sum().item())
                    ratio = num / den
                    if ratio > 1.85:
                        G_cur = min(
                            self.g_sh_max,
                            max(
                                G_cur * self.rho_sh,
                                min(G_cur * (self.rho_sh * self.rho_sh), G_cur * ratio),
                            ),
                        )
                        self.abpg_sh_gain_bumps += 1
                        gain_bumped = True

            # 2. O'Donoghue-Candes Adaptive Restart check
            dot_sh = 0.0
            if (
                self.enable_adaptive_restart
                and self.sh_step_k >= 1
                and self.x_sh_prev.shape == sh_next.shape
            ):
                dot_sh = float(
                    ((grad_sh * (sh_next - self.x_sh_prev)).to(torch.float64)).sum().item()
                )

            if dot_sh > 0.0:
                self.x_sh_prev = sh_next.detach().clone()
                self.z_sh = sh_next.detach().clone()
                self.y_sh_curr = sh_next.detach().clone()
                self.sh_prev = self.x_sh_prev
                self.vel_sh = torch.zeros_like(sh_next)
                self.y_sh_prev_eval = None
                self.sh_grad_prev = None
                self.theta_sh = 1.0
                self.G_sh = (
                    G_cur if gain_bumped else min(G_cur * self.rho_sh, self.g_sh_max)
                )
                self.sh_step_k = 0
                self.abpg_sh_restarts += 1
                self.total_resets += 1
                sh_restarted = True
            else:
                z_comm = (
                    self._pending_z_next
                    if (
                        self._pending_z_next is not None
                        and self._pending_z_next.shape == sh_next.shape
                    )
                    else sh_next
                )
                self.z_sh = z_comm.detach().clone()
                prev_sh = (
                    self.x_sh_prev if self.x_sh_prev.shape == sh_next.shape else sh_next
                )
                self.vel_sh = (sh_next - prev_sh).detach().clone()
                self.x_sh_prev = sh_next.detach().clone()
                self.sh_prev = self.x_sh_prev

                M_next = (
                    min(G_cur, self.g_sh_max)
                    if gain_bumped
                    else max(G_cur / self.rho_sh, self.g_sh_min)
                )
                a_q = G_cur / max(M_next * theta * theta, 1e-12)
                theta_next = (-1.0 + math.sqrt(1.0 + 4.0 * a_q)) / (2.0 * a_q)
                theta_next = max(self.theta_sh_min, min(1.0, theta_next))

                self.G_sh = M_next
                self.theta_sh = theta_next
                self.sh_step_k += 1

                if same_batch_next:
                    self.y_sh_curr = torch.clamp(
                        (1.0 - theta_next) * self.x_sh_prev + theta_next * self.z_sh,
                        -self.bound_sh,
                        self.bound_sh,
                    )
                else:
                    self.y_sh_curr = self.x_sh_prev.detach().clone()

                self.y_sh_prev_eval = y_sh_eval.detach().clone() if same_batch_next else None
                self.sh_grad_prev = grad_sh.detach().clone() if same_batch_next else None

            self._pending_z_next = None
        else:
            if use_sh and sh_next.numel() > 0:
                y_sh_clamped = torch.clamp(sh_next, -self.bound_sh, self.bound_sh)
            else:
                y_sh_clamped = sh_next.detach().clone()
            self.vel_sh = torch.zeros_like(sh_next)
            self.x_sh_prev = sh_next.detach().clone()
            self.z_sh = sh_next.detach().clone()
            self.sh_prev = self.x_sh_prev
            self.y_sh_curr = y_sh_clamped.detach().clone()
            self.y_sh_prev_eval = None
            self.sh_grad_prev = None
            self.theta_sh = 1.0
            self.sh_step_k = 0
            self._pending_z_next = None

        self.has_prev_step = True
        self.has_cross_carry = False
        self.last_restart_triggered = bool(geom_restarted or sh_restarted)
        if self.last_restart_triggered:
            self.group_restart_triggered = True
        if did_accel:
            self.total_extrapolations += 1
        return self.y_curr, self.y_sh_curr

    @torch.no_grad()
    def on_group_outcome(
        self,
        accepted: bool,
        x_state: torch.Tensor,
        sh_state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Adapt ``mom_scale`` on group accept/reject and rollback state on reject."""
        self.last_restart_triggered = False
        self.group_restart_triggered = False

        if accepted:
            self.consec_accepts += 1
            self.consec_rejects = 0
            if self.consec_accepts >= 2:
                self.mom_scale = min(1.0, self.mom_scale * 1.2)
            return self.y_curr, self.y_sh_curr

        self.x_prev = x_state.detach().clone()
        self.y_curr = x_state.detach().clone()
        self.y_prev_eval = None
        self.grad_prev = None
        self.vel_13 = torch.zeros_like(x_state)
        self.has_prev_step = False
        self.has_cross_carry = False
        self.hold_k = 0

        self._reset_sh_cycle(sh_state, bump_gain=True)

        self.consec_rejects += 1
        self.consec_accepts = 0
        self.total_resets += 1
        self.mom_scale = max(0.25, self.mom_scale * 0.55)
        return self.y_curr, self.y_sh_curr

    def get_state_stats(self) -> dict[str, Any]:
        """Return lightweight serializable statistics of the accelerator state."""
        return {
            "enable": bool(self.enable),
            "enable_geom_v5": bool(self.enable_geom_v5),
            "enable_sh_abpg": bool(self.enable_sh_abpg),
            "enable_adaptive_restart": bool(self.enable_adaptive_restart),
            "a": float(self.a),
            "gamma_v5": float(self.gamma_v5),
            "cross_batch_carry": float(self.cross_batch_carry),
            "w_sh": float(self.w_sh),
            "bound_sh": float(self.bound_sh),
            "rho_sh": float(self.rho_sh),
            "g_sh_min": float(self.g_sh_min),
            "g_sh_max": float(self.g_sh_max),
            "theta_sh_min": float(self.theta_sh_min),
            "theta_sh": float(self.theta_sh),
            "G_sh": float(self.G_sh),
            "sh_step_k": int(self.sh_step_k),
            "mom_scale": float(self.mom_scale),
            "hold_k": int(self.hold_k),
            "has_cross_carry": bool(self.has_cross_carry),
            "last_secant_brake_frac": float(self.last_secant_brake_frac),
            "last_restart_triggered": bool(self.last_restart_triggered),
            "group_restart_triggered": bool(self.group_restart_triggered),
            "total_extrapolations": int(self.total_extrapolations),
            "total_resets": int(self.total_resets),
            "geom_rs_restarts": int(self.geom_rs_restarts),
            "abpg_sh_restarts": int(self.abpg_sh_restarts),
            "abpg_sh_gain_bumps": int(self.abpg_sh_gain_bumps),
        }


# Backward-compatible alias for v2 callers
V5SecantHybridExtrapolator = DecoupledV5AbpgHybridAccelerator


class AbpgNonMonotoneDampingController:
    """LM damping controller integrated with ABPG-g / Adaptive Restart signals.

    When ``enable_abpg=True``:
      - Defaults: ``lam_init=2.15, lam_min=1.45, lam_max=1e4, rho_up=1.55, rho_down=1.25``.
      - On ``accepted=True`` without restart: ``lam = max(lam_min, lam / rho_down)``.
      - On ``accepted=True`` with ``had_restart=True``: holds ``lam`` fixed so restart
        regains stability without immediately loosening trust damping.
      - On ``accepted=False``: ``lam = min(lam_max, lam * rho_up)``.

    When ``enable_abpg=False``:
      - Preserves the exact Stage 2 v2 schedule:
        ``lam_init=2.45, lam_min=1.95, lam_max=1e6, rho_up=1.75`` (with ``0.82`` shrink
        when ``lam > lam_init`` and ``0.88`` shrink at ``end_of_hold=True``).
    """

    def __init__(
        self,
        enable_abpg: bool = True,
        lam_init: float | None = None,
        lam_min: float | None = None,
        lam_max: float | None = None,
        rho_up: float | None = None,
        rho_down: float | None = None,
    ) -> None:
        self.enable_abpg: bool = bool(enable_abpg)
        if self.enable_abpg:
            self.lam_init: float = 2.15 if lam_init is None else float(lam_init)
            self.lam_min: float = 1.45 if lam_min is None else float(lam_min)
            self.lam_max: float = 1e4 if lam_max is None else float(lam_max)
            self.rho_up: float = 1.55 if rho_up is None else float(rho_up)
            self.rho_down: float = 1.25 if rho_down is None else float(rho_down)
            self._custom_rho_down: bool = True
        else:
            self.lam_init = 2.45 if lam_init is None else float(lam_init)
            self.lam_min = 1.95 if lam_min is None else float(lam_min)
            self.lam_max = 1e6 if lam_max is None else float(lam_max)
            self.rho_up = 1.75 if rho_up is None else float(rho_up)
            self._custom_rho_down = rho_down is not None
            self.rho_down = (1.0 / 0.88) if rho_down is None else float(rho_down)

        self.lam: float = self.lam_init
        self.accept_count: int = 0
        self.reject_count: int = 0
        self.restart_holds: int = 0
        self.lam_shrinks: int = 0
        self.lam_bumps: int = 0
        self.lam_min_observed: float = self.lam
        self.lam_max_observed: float = self.lam

    def reset(
        self,
        lam_init: float | None = None,
        lam_min: float | None = None,
    ) -> float:
        """Reset damping value and counters (optionally updating phase bounds)."""
        if lam_init is not None:
            self.lam_init = float(lam_init)
        if lam_min is not None:
            self.lam_min = float(lam_min)
        self.lam = self.lam_init
        self.accept_count = 0
        self.reject_count = 0
        self.restart_holds = 0
        self.lam_shrinks = 0
        self.lam_bumps = 0
        self.lam_min_observed = self.lam
        self.lam_max_observed = self.lam
        return self.lam

    def on_group_outcome(
        self,
        accepted: bool,
        end_of_hold: bool = False,
        had_restart: bool = False,
    ) -> float:
        """Update and return LM damping ``lam`` after a group accept/reject check."""
        prev_lam = self.lam
        if accepted:
            self.accept_count += 1
            if self.enable_abpg:
                if had_restart:
                    self.restart_holds += 1
                else:
                    self.lam = max(self.lam_min, self.lam / self.rho_down)
            else:
                if self._custom_rho_down:
                    if self.lam > self.lam_init or end_of_hold:
                        self.lam = max(self.lam_min, self.lam / self.rho_down)
                else:
                    if self.lam > self.lam_init:
                        self.lam = max(self.lam_min, self.lam * 0.82)
                    elif end_of_hold:
                        self.lam = max(self.lam_min, self.lam * 0.88)
            if self.lam < prev_lam:
                self.lam_shrinks += 1
        else:
            self.reject_count += 1
            self.lam = min(self.lam_max, self.lam * self.rho_up)
            if self.lam > prev_lam:
                self.lam_bumps += 1

        self.lam_min_observed = min(self.lam_min_observed, self.lam)
        self.lam_max_observed = max(self.lam_max_observed, self.lam)
        return self.lam

    def get_stats(self) -> dict[str, Any]:
        """Return lightweight serializable statistics of the damping controller."""
        return {
            "enable_abpg": bool(self.enable_abpg),
            "lam": float(self.lam),
            "lam_init": float(self.lam_init),
            "lam_min": float(self.lam_min),
            "lam_max": float(self.lam_max),
            "rho_up": float(self.rho_up),
            "rho_down": float(self.rho_down),
            "accept_count": int(self.accept_count),
            "reject_count": int(self.reject_count),
            "restart_holds": int(self.restart_holds),
            "lam_shrinks": int(self.lam_shrinks),
            "lam_bumps": int(self.lam_bumps),
            "lam_min_observed": float(self.lam_min_observed),
            "lam_max_observed": float(self.lam_max_observed),
        }


class AdaptiveEmaConvergenceStopper:
    """EMA-smoothed epsilon-convergence stopper with CPU best-checkpoint retention.

    Smooths noisy minibatch monitor losses via exponential moving average (``ema_alpha``)
    so stochastic batch jitter does not continuously reset ``patience``, while gating early
    stopping on both ``phase_step >= min_updates`` and ``best_psnr >= min_psnr_db``.
    Supports ``on_densify()`` to clear pre-densify checkpoints cleanly.
    """

    def __init__(
        self,
        phase_name: str,
        min_updates: int,
        max_updates: int,
        eps: float,
        patience: int = 2,
        ema_alpha: float = 0.40,
        min_psnr_db: float = 0.0,
        psnr_targets: tuple[float, ...] = (30.0, 32.0, 34.0, 35.56, 36.5, 37.5),
        global_hit_times: dict[Any, dict[str, Any]] | None = None,
    ) -> None:
        self.phase_name: str = str(phase_name)
        self.min_updates: int = int(min_updates)
        self.max_updates: int = int(max_updates)
        self.eps: float = float(eps)
        self.patience: int = int(patience)
        self.ema_alpha: float = float(ema_alpha)
        self.min_psnr_db: float = float(min_psnr_db)
        self.psnr_targets: tuple[float, ...] = tuple(float(t) for t in psnr_targets)

        self.best_loss: float = float("inf")
        self.best_step: int = -1
        self.best_psnr: float = float("-inf")
        self.best_params_cpu: torch.Tensor | None = None
        self.best_sh_cpu: torch.Tensor | None = None

        self.prev_loss: float | None = None
        self.prev_ema_loss: float | None = None
        self.best_ema_loss: float = float("inf")

        self.consec_eps: int = 0
        self.densify_resets: int = 0
        self.history: list[dict[str, Any]] = []
        self.hit_times: dict[Any, dict[str, Any]] = (
            global_hit_times if global_hit_times is not None else {}
        )

    @torch.no_grad()
    def on_densify(self) -> None:
        """Clear checkpoint and EMA baseline after mid-phase densification."""
        self.best_loss = float("inf")
        self.best_psnr = float("-inf")
        self.best_step = -1
        self.prev_loss = None
        self.prev_ema_loss = None
        self.best_ema_loss = float("inf")
        self.consec_eps = 0
        self.best_params_cpu = None
        self.best_sh_cpu = None
        self.densify_resets += 1

    @torch.no_grad()
    def record_and_check(
        self,
        phase_step: int,
        global_step: int,
        wall_s: float,
        monitor_loss: float,
        monitor_psnr: float,
        params: torch.Tensor,
        sh_rest: torch.Tensor,
        n_splats: int,
        acc_groups: int,
        rej_groups: int,
    ) -> dict[str, Any]:
        """Record monitor stats, retain CPU best ``(params, sh_rest)``, and evaluate stop rule."""
        phase_step_i = int(phase_step)
        global_step_i = int(global_step)
        wall_f = float(wall_s)
        loss_f = float(monitor_loss)
        psnr_f = float(monitor_psnr)

        if self.prev_ema_loss is None:
            ema_loss = loss_f
        else:
            ema_loss = self.ema_alpha * loss_f + (1.0 - self.ema_alpha) * self.prev_ema_loss

        if self.prev_loss is None:
            rel_delta_raw = float("inf")
        else:
            rel_delta_raw = abs(loss_f - self.prev_loss) / max(1e-8, float(self.prev_loss))

        if self.prev_ema_loss is None:
            rel_delta_ema = float("inf")
        else:
            rel_delta_ema = abs(ema_loss - self.prev_ema_loss) / max(
                1e-8, float(self.prev_ema_loss)
            )

        best_ema_before = self.best_ema_loss
        if math.isinf(best_ema_before):
            best_gain_ema = float("inf")
        else:
            best_gain_ema = max(0.0, best_ema_before - ema_loss) / max(
                1e-8, float(best_ema_before)
            )

        is_best = bool((loss_f < self.best_loss) or (psnr_f > self.best_psnr))
        if is_best:
            if loss_f < self.best_loss:
                self.best_loss = loss_f
            if psnr_f > self.best_psnr:
                self.best_psnr = psnr_f
            self.best_step = phase_step_i
            self.best_params_cpu = params.detach().to(device="cpu", dtype=torch.float32).clone()
            self.best_sh_cpu = sh_rest.detach().to(device="cpu", dtype=torch.float32).clone()

        self.prev_loss = loss_f
        self.prev_ema_loss = ema_loss
        if ema_loss < self.best_ema_loss:
            self.best_ema_loss = ema_loss

        for target in self.psnr_targets:
            if (
                target not in self.hit_times
                and str(target) not in self.hit_times
                and psnr_f >= target
            ):
                self.hit_times[target] = {
                    "wall_s": wall_f,
                    "global_step": global_step_i,
                    "phase_name": self.phase_name,
                    "phase_step": phase_step_i,
                    "psnr": psnr_f,
                }

        if (
            phase_step_i >= self.min_updates
            and self.best_psnr >= self.min_psnr_db
            and rel_delta_ema <= self.eps
            and best_gain_ema <= self.eps
        ):
            self.consec_eps += 1
        else:
            self.consec_eps = 0

        should_stop = False
        stop_reason: str | None = None
        if phase_step_i >= self.min_updates and self.consec_eps >= self.patience:
            should_stop = True
            stop_reason = "epsilon_converged"
        elif phase_step_i >= self.max_updates:
            should_stop = True
            stop_reason = "max_updates_cap"

        record = {
            "phase_name": self.phase_name,
            "phase_step": phase_step_i,
            "global_step": global_step_i,
            "wall_s": wall_f,
            "monitor_loss": loss_f,
            "ema_loss": ema_loss,
            "monitor_psnr": psnr_f,
            "n_splats": int(n_splats),
            "acc_groups": int(acc_groups),
            "rej_groups": int(rej_groups),
            "rel_delta": rel_delta_ema,
            "rel_delta_raw": rel_delta_raw,
            "rel_delta_ema": rel_delta_ema,
            "best_delta": best_gain_ema,
            "best_gain_ema": best_gain_ema,
            "consecutive_eps": int(self.consec_eps),
            "is_best": is_best,
            "best_loss": self.best_loss,
            "best_ema_loss": self.best_ema_loss,
            "best_psnr": self.best_psnr,
            "should_stop": should_stop,
            "stop_reason": stop_reason,
        }
        self.history.append(record)

        return {
            "should_stop": should_stop,
            "stop_reason": stop_reason,
            "ema_loss": ema_loss,
            "rel_delta": rel_delta_ema,
            "rel_delta_raw": rel_delta_raw,
            "rel_delta_ema": rel_delta_ema,
            "best_delta": best_gain_ema,
            "best_gain_ema": best_gain_ema,
            "consecutive_eps": int(self.consec_eps),
            "is_best": is_best,
            "best_loss": self.best_loss,
            "best_ema_loss": self.best_ema_loss,
            "best_psnr": self.best_psnr,
        }

    def get_best_state_on(
        self,
        device: torch.device,
        fallback_params: torch.Tensor,
        fallback_sh: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Restore best recorded ``(params, sh_rest)`` onto ``device``, or fall back."""
        best_p = (
            fallback_params
            if self.best_params_cpu is None
            else self.best_params_cpu.to(device=device, dtype=fallback_params.dtype).clone()
        )
        best_s = (
            fallback_sh
            if self.best_sh_cpu is None
            else self.best_sh_cpu.to(device=device, dtype=fallback_sh.dtype).clone()
        )
        return best_p, best_s


def _run_self_test() -> dict[str, Any]:
    """Run CPU-only mathematical and behavioral verification of Stage 2 v3 module."""
    torch.manual_seed(42)

    # ------------------------------------------------------------------
    # Test 1: Fixed-point exactness (< 1e-7) on 1D, 26D, 13D+24D SH2 (ABPG-g),
    #         and box-constrained KKT boundaries (both 13D & SH2 ABPG-g)
    # ------------------------------------------------------------------
    fp_results: dict[str, float] = {}
    for label, p_star, sh_star, lo, hi, mls in [
        (
            "1D",
            torch.tensor([0.75], dtype=torch.float64),
            torch.tensor([[[0.10, -0.15, 0.20]] * 8], dtype=torch.float64),
            torch.tensor([-10.0], dtype=torch.float64),
            torch.tensor([10.0], dtype=torch.float64),
            -4.0,
        ),
        (
            "26D_vec",
            torch.linspace(-1.5, 1.5, 26, dtype=torch.float64),
            torch.zeros((0,), dtype=torch.float64),
            torch.full((26,), -5.0, dtype=torch.float64),
            torch.full((26,), 5.0, dtype=torch.float64),
            -4.0,
        ),
        (
            "13D_plus_24D_SH2_ABPG",
            torch.cat(
                [
                    torch.tensor([[0.2, -0.3, 0.4, -6.0, -5.5, -5.0, 0.1, -0.2, 0.3, 1.2, 0.5, -0.5, 0.0]]),
                    torch.tensor([[-0.4, 0.1, -0.2, -6.5, -5.2, -4.8, -0.1, 0.2, -0.1, 0.4, -0.8, 0.3, 0.7]]),
                ],
                dim=0,
            ).to(torch.float64),
            torch.linspace(-0.25, 0.25, 48, dtype=torch.float64).view(2, 8, 3),
            torch.tensor([-10.0] * 3 + [-9.5] * 3 + [-10.0] * 3 + [-8.0] * 4, dtype=torch.float64),
            torch.tensor([10.0] * 3 + [-4.0] * 3 + [10.0] * 3 + [4.6] * 4, dtype=torch.float64),
            -4.0,
        ),
    ]:
        ext_fp = DecoupledV5AbpgHybridAccelerator(p_star, sh_star, lo, hi, enable=True)
        h_p = torch.full_like(p_star, 4.0)
        h_sh = torch.full_like(sh_star, 4.0) if sh_star.numel() > 0 else None
        trust_p = torch.full_like(p_star, 2.0)
        y_p, y_sh = ext_fp.y_curr, ext_fp.y_sh_curr
        grad_p = h_p * (y_p - p_star)
        step_p = -grad_p / (10.0 * h_p)
        x_next_p = y_p + step_p

        if sh_star.numel() > 0:
            assert h_sh is not None
            grad_sh = h_sh * (y_sh - sh_star)
            curv_sh = 10.0 * h_sh
            sh_next, step_sh = ext_fp.compute_sh_next(
                y_sh_eval=y_sh,
                grad_sh=grad_sh,
                curv_sh=curv_sh,
                lam=0.0,
                trust_c_sh=0.2,
                use_sh=True,
            )
        else:
            grad_sh = None
            curv_sh = None
            step_sh = None
            sh_next = sh_star

        y_after, y_sh_after = ext_fp.update_after_qp_step(
            x_next=x_next_p,
            sh_next=sh_next,
            y_eval=y_p,
            y_sh_eval=y_sh,
            grad_y=grad_p,
            grad_sh=grad_sh,
            diag_floor13=10.0 * h_p,
            curv_sh=curv_sh,
            lam=0.0,
            trust_c13=trust_p,
            trust_c_sh=0.2,
            step13=step_p,
            step_sh=step_sh,
            same_batch_next=True,
            max_log_scale=mls,
            use_sh=(sh_star.numel() > 0),
        )
        err_p = float((y_after - p_star).abs().max().item())
        err_sh = float((y_sh_after - sh_star).abs().max().item()) if sh_star.numel() > 0 else 0.0
        assert err_p < 1e-7 and err_sh < 1e-7, (
            f"{label} fixed-point error too high: err_p={err_p}, err_sh={err_sh}"
        )
        fp_results[label] = max(err_p, err_sh)

    # Box-constrained KKT fixed-point test (13D optimum on lower bound + SH2 ABPG optimum on lower/upper bounds)
    p_box_star = torch.tensor([0.0], dtype=torch.float64)
    p_box_unc = torch.tensor([-0.5], dtype=torch.float64)
    sh_box_star = torch.full((1, 8, 3), -0.85, dtype=torch.float64)
    sh_box_star[:, 4:, :] = 0.85
    sh_box_unc = torch.full((1, 8, 3), -1.40, dtype=torch.float64)
    sh_box_unc[:, 4:, :] = 1.40
    ext_box = DecoupledV5AbpgHybridAccelerator(
        p_box_star,
        sh_box_star,
        torch.tensor([0.0], dtype=torch.float64),
        torch.tensor([5.0], dtype=torch.float64),
        bound_sh=0.85,
        enable=True,
    )
    grad_box = 4.0 * (ext_box.y_curr - p_box_unc)
    x_box_next = torch.clamp(ext_box.y_curr - grad_box / 20.0, 0.0, 5.0)
    grad_sh_box = 4.0 * (ext_box.y_sh_curr - sh_box_unc)
    curv_sh_box = torch.full_like(sh_box_star, 20.0)
    sh_box_next, step_sh_box = ext_box.compute_sh_next(
        y_sh_eval=ext_box.y_sh_curr,
        grad_sh=grad_sh_box,
        curv_sh=curv_sh_box,
        lam=0.0,
        trust_c_sh=0.2,
        use_sh=True,
    )
    y_box_after, y_sh_box_after = ext_box.update_after_qp_step(
        x_next=x_box_next,
        sh_next=sh_box_next,
        y_eval=ext_box.y_curr,
        y_sh_eval=ext_box.y_sh_curr,
        grad_y=grad_box,
        grad_sh=grad_sh_box,
        diag_floor13=torch.tensor([20.0], dtype=torch.float64),
        curv_sh=curv_sh_box,
        lam=0.0,
        trust_c13=torch.tensor([2.0], dtype=torch.float64),
        trust_c_sh=0.2,
        step13=(x_box_next - ext_box.y_curr),
        step_sh=step_sh_box,
        same_batch_next=True,
        max_log_scale=-4.0,
        use_sh=True,
    )
    box_err_p = float((y_box_after - p_box_star).abs().max().item())
    box_err_sh = float((y_sh_box_after - sh_box_star).abs().max().item())
    assert box_err_p < 1e-7 and box_err_sh < 1e-7, (
        f"Box KKT fixed-point failed: p={box_err_p}, sh={box_err_sh}"
    )
    fp_results["box_kkt_13d_and_sh2"] = max(box_err_p, box_err_sh)

    # ------------------------------------------------------------------
    # Test 2: Bounded ill-conditioned 24D SH2 (r = 0.95) convex quadratic:
    #         plain proximal (enable_sh_abpg=False) vs ABPG-g (enable_sh_abpg=True)
    #         assert speedup >= 3.0x AND zero overshoot instability (Adaptive Restart)
    # ------------------------------------------------------------------
    def run_sh_quad(
        r_modes: torch.Tensor,
        hold: int,
        enable_sh_abpg: bool,
        enable_rs: bool = True,
        bound_sh_val: float = 0.85,
        init_offset: float = 0.70,
        tol: float = 1e-6,
        max_steps: int = 1200,
    ) -> dict[str, Any]:
        sh_star = torch.linspace(-0.20, 0.20, 24, dtype=torch.float64).view(1, 8, 3)
        sh0 = torch.clamp(sh_star + init_offset, -bound_sh_val, bound_sh_val)
        p0 = torch.zeros((1, 13), dtype=torch.float64)
        p0[:, 3:6] = -6.0
        p_lo = torch.tensor([-10.0] * 3 + [-9.5] * 3 + [-10.0] * 3 + [-8.0] * 4, dtype=torch.float64)
        p_hi = torch.tensor([10.0] * 3 + [-4.0] * 3 + [10.0] * 3 + [4.6] * 4, dtype=torch.float64)
        p_tc = torch.full((1, 13), 4.0, dtype=torch.float64)
        p_df = torch.ones((1, 13), dtype=torch.float64)

        Q_sh = torch.ones((1, 8, 3), dtype=torch.float64)
        mu_sh = (1.0 - r_modes.view(1, 8, 3)) * Q_sh

        ext = DecoupledV5AbpgHybridAccelerator(
            p0,
            sh0,
            p_lo,
            p_hi,
            bound_sh=bound_sh_val,
            enable=True,
            enable_geom_v5=False,
            enable_sh_abpg=enable_sh_abpg,
            enable_adaptive_restart=enable_rs,
        )
        sh_curr = sh0.clone()
        init_loss = float(0.5 * (mu_sh * (sh0 - sh_star) ** 2).sum().item())
        max_loss = init_loss
        steps_taken = max_steps
        for k in range(1, max_steps + 1):
            if hold > 0 and (k - 1) % hold == 0 and k > 1:
                ext.on_new_batch(p0, sh_curr, p_tc, 4.0, -4.0, allow_carry=False)
            y_sh = ext.y_sh_curr
            g_sh = mu_sh * (y_sh - sh_star)
            sh_next, step_sh = ext.compute_sh_next(
                y_sh_eval=y_sh,
                grad_sh=g_sh,
                curv_sh=Q_sh,
                lam=0.0,
                trust_c_sh=4.0,
                use_sh=True,
            )
            same_next = True if hold <= 0 else (k % hold != 0)
            ext.update_after_qp_step(
                x_next=p0,
                sh_next=sh_next,
                y_eval=ext.y_curr,
                y_sh_eval=y_sh,
                grad_y=torch.zeros_like(p0),
                grad_sh=g_sh,
                diag_floor13=p_df,
                curv_sh=Q_sh,
                lam=0.0,
                trust_c13=p_tc,
                trust_c_sh=4.0,
                step13=torch.zeros_like(p0),
                step_sh=step_sh,
                same_batch_next=same_next,
                max_log_scale=-4.0,
                use_sh=True,
            )
            sh_curr = sh_next
            loss_k = float(0.5 * (mu_sh * (sh_curr - sh_star) ** 2).sum().item())
            assert math.isfinite(loss_k), "Non-finite SH2 loss encountered"
            max_loss = max(max_loss, loss_k)
            if float((sh_curr - sh_star).abs().max().item()) <= tol:
                steps_taken = k
                break
        return {
            "steps": steps_taken,
            "init_loss": init_loss,
            "max_loss": max_loss,
            "final_err": float((sh_curr - sh_star).abs().max().item()),
            "abpg_sh_restarts": ext.abpg_sh_restarts,
            "abpg_sh_gain_bumps": ext.abpg_sh_gain_bumps,
        }

    sh_speedup_checks: dict[str, Any] = {}
    for label, r_vec, hold_val in [
        ("24D_SH_r0.95_continuous", torch.full((24,), 0.95, dtype=torch.float64), 0),
        ("24D_SH_r0.95_hold6", torch.full((24,), 0.95, dtype=torch.float64), 6),
        ("24D_SH_mixed_r0.85_0.96_hold6", torch.linspace(0.85, 0.96, 24, dtype=torch.float64), 6),
        ("24D_SH_hetero_r0.00_0.96_hold6", torch.linspace(0.00, 0.96, 24, dtype=torch.float64), 6),
    ]:
        res_plain = run_sh_quad(r_vec, hold=hold_val, enable_sh_abpg=False, enable_rs=False)
        res_abpg = run_sh_quad(r_vec, hold=hold_val, enable_sh_abpg=True, enable_rs=True)
        sp = res_plain["steps"] / float(res_abpg["steps"])
        assert sp >= 3.0, (
            f"{label} speedup {sp:.3f}x < 3.00x "
            f"(plain={res_plain['steps']}, abpg={res_abpg['steps']})"
        )
        assert res_abpg["max_loss"] <= res_abpg["init_loss"] * 1.05, (
            f"{label} overshoot instability: max_loss={res_abpg['max_loss']} > init={res_abpg['init_loss']}"
        )
        assert res_abpg["final_err"] <= 1e-6, f"{label} failed to converge: {res_abpg['final_err']}"
        sh_speedup_checks[label] = {
            "steps_plain": res_plain["steps"],
            "steps_abpg": res_abpg["steps"],
            "speedup": round(sp, 3),
            "restarts": res_abpg["abpg_sh_restarts"],
            "gain_bumps": res_abpg["abpg_sh_gain_bumps"],
            "overshoot_ratio": round(res_abpg["max_loss"] / max(1e-12, res_abpg["init_loss"]), 4),
        }

    # Verify SH2 Adaptive Restart actively fires on overshoot and suppresses oscillation
    res_rs_active = run_sh_quad(
        torch.full((24,), 0.70, dtype=torch.float64),
        hold=0,
        enable_sh_abpg=True,
        enable_rs=True,
        tol=1e-6,
        max_steps=400,
    )
    assert res_rs_active["abpg_sh_restarts"] >= 1, (
        f"Expected SH2 Adaptive Restart to fire on r=0.70 overshoot, got {res_rs_active['abpg_sh_restarts']}"
    )
    assert res_rs_active["max_loss"] <= res_rs_active["init_loss"] * 1.05
    assert res_rs_active["final_err"] <= 1e-6

    # ------------------------------------------------------------------
    # Test 3a: Bounded 13D ill-conditioned quadratic (r = 0.90, hold = 6) >= 1.5x
    #          and 13D Adaptive Restart verification
    # ------------------------------------------------------------------
    def run_13d_quad(
        r_val: float,
        hold: int,
        enable_geom_v5: bool,
        enable_rs: bool = True,
        tol: float = 1e-6,
        max_steps: int = 1200,
    ) -> dict[str, Any]:
        p_star = torch.tensor(
            [[0.15, -0.25, 0.30, -6.50, -6.20, -6.00, 0.10, -0.15, 0.20, 0.50, -0.30, 0.20, 0.10]],
            dtype=torch.float64,
        )
        p0 = p_star + 1.5
        lo = torch.tensor([-10.0] * 3 + [-9.5] * 3 + [-10.0] * 3 + [-8.0] * 4, dtype=torch.float64)
        hi = torch.tensor([10.0] * 3 + [-4.0] * 3 + [10.0] * 3 + [4.6] * 4, dtype=torch.float64)
        Q_diag = torch.ones((1, 13), dtype=torch.float64)
        mu = (1.0 - r_val) * Q_diag
        tc = torch.full((1, 13), 4.0, dtype=torch.float64)
        sh_z = torch.zeros((0,), dtype=torch.float64)

        ext = DecoupledV5AbpgHybridAccelerator(
            p0,
            sh_z,
            lo,
            hi,
            enable=True,
            enable_geom_v5=enable_geom_v5,
            enable_sh_abpg=False,
            enable_adaptive_restart=enable_rs,
        )
        x_curr = p0.clone()
        steps_taken = max_steps
        init_loss = float(0.5 * (mu * (p0 - p_star) ** 2).sum().item())
        max_loss = init_loss
        for k in range(1, max_steps + 1):
            if hold > 0 and (k - 1) % hold == 0 and k > 1:
                ext.on_new_batch(x_curr, sh_z, tc, 1.0, -4.0, allow_carry=False)
            y = ext.y_curr
            g = mu * (y - p_star)
            x_next = ext._clamp_params(y - g / Q_diag, -4.0)
            step = x_next - y
            same_next = True if hold <= 0 else (k % hold != 0)
            ext.update_after_qp_step(
                x_next=x_next,
                sh_next=sh_z,
                y_eval=y,
                y_sh_eval=sh_z,
                grad_y=g,
                grad_sh=None,
                diag_floor13=Q_diag,
                curv_sh=None,
                lam=0.0,
                trust_c13=tc,
                trust_c_sh=1.0,
                step13=step,
                step_sh=None,
                same_batch_next=same_next,
                max_log_scale=-4.0,
                use_sh=False,
            )
            x_curr = x_next
            loss_k = float(0.5 * (mu * (x_curr - p_star) ** 2).sum().item())
            max_loss = max(max_loss, loss_k)
            if float((x_curr - p_star).abs().max().item()) <= tol:
                steps_taken = k
                break
        return {
            "steps": steps_taken,
            "final_err": float((x_curr - p_star).abs().max().item()),
            "geom_rs_restarts": ext.geom_rs_restarts,
            "max_loss": max_loss,
            "init_loss": init_loss,
        }

    res_13d_plain = run_13d_quad(0.90, hold=6, enable_geom_v5=False, enable_rs=False)
    res_13d_v5 = run_13d_quad(0.90, hold=6, enable_geom_v5=True, enable_rs=True)
    sp_13d = res_13d_plain["steps"] / float(res_13d_v5["steps"])
    assert sp_13d >= 1.5, (
        f"13D r=0.90 hold=6 speedup {sp_13d:.3f}x < 1.50x "
        f"(plain={res_13d_plain['steps']}, v5={res_13d_v5['steps']})"
    )
    assert res_13d_v5["final_err"] <= 1e-6

    # Explicit 13D O'Donoghue-Candes RS trigger test (step 0 ignored, step 1 opposing gradient triggers RS)
    p_rs0 = torch.tensor([[1.0] * 3 + [-5.0] * 3 + [0.0] * 7], dtype=torch.float64)
    sh_rs0 = torch.zeros((0,), dtype=torch.float64)
    lo_13_d = torch.tensor([-10.0] * 3 + [-9.5] * 3 + [-10.0] * 3 + [-8.0] * 4, dtype=torch.float64)
    hi_13_d = torch.tensor([10.0] * 3 + [-4.0] * 3 + [10.0] * 3 + [4.6] * 4, dtype=torch.float64)
    ext_13rs = DecoupledV5AbpgHybridAccelerator(p_rs0, sh_rs0, lo_13_d, hi_13_d, enable=True)
    df_13rs = torch.ones_like(p_rs0)
    tc_13rs = torch.full_like(p_rs0, 4.0)
    # Step 0 (hold_k == 0): grad_y opposing step would not restart because hold_k == 0
    x_rs1 = p_rs0 - 0.5
    ext_13rs.update_after_qp_step(
        x_next=x_rs1,
        sh_next=sh_rs0,
        y_eval=ext_13rs.y_curr,
        y_sh_eval=sh_rs0,
        grad_y=-torch.ones_like(p_rs0),
        grad_sh=None,
        diag_floor13=df_13rs,
        curv_sh=None,
        lam=0.0,
        trust_c13=tc_13rs,
        trust_c_sh=1.0,
        step13=x_rs1 - ext_13rs.y_curr,
        step_sh=None,
        same_batch_next=True,
        max_log_scale=-4.0,
        use_sh=False,
    )
    assert ext_13rs.geom_rs_restarts == 0 and ext_13rs.last_restart_triggered is False
    # Step 1 (hold_k == 1): momentum carried x_rs2 < x_rs1, while gradient flipped negative (dot > 0)
    y_rs1 = ext_13rs.y_curr.clone()
    x_rs2 = x_rs1 - 0.4
    y_rs2, _ = ext_13rs.update_after_qp_step(
        x_next=x_rs2,
        sh_next=sh_rs0,
        y_eval=y_rs1,
        y_sh_eval=sh_rs0,
        grad_y=-torch.ones_like(p_rs0),
        grad_sh=None,
        diag_floor13=df_13rs,
        curv_sh=None,
        lam=0.0,
        trust_c13=tc_13rs,
        trust_c_sh=1.0,
        step13=x_rs2 - y_rs1,
        step_sh=None,
        same_batch_next=True,
        max_log_scale=-4.0,
        use_sh=False,
    )
    assert ext_13rs.geom_rs_restarts == 1 and ext_13rs.last_restart_triggered is True
    assert ext_13rs.hold_k == 0 and torch.allclose(y_rs2, ext_13rs._clamp_params(x_rs2, -4.0))

    # ------------------------------------------------------------------
    # Test 3b: Secant steepness brake (q_sec = 4 * Q_maj) & piecewise jump stability
    # ------------------------------------------------------------------
    p_brk = torch.tensor([[1.0] * 3 + [-5.0] * 3 + [0.0] * 7], dtype=torch.float32)
    sh_brk = torch.zeros((1, 8, 3), dtype=torch.float32)
    lo_13 = torch.tensor([-10.0] * 3 + [-9.5] * 3 + [-10.0] * 3 + [-8.0] * 4, dtype=torch.float32)
    hi_13 = torch.tensor([10.0] * 3 + [-4.0] * 3 + [10.0] * 3 + [4.6] * 4, dtype=torch.float32)
    tc_13 = torch.full((1, 13), 2.0, dtype=torch.float32)
    Q_maj_brk = torch.full((1, 13), 10.0, dtype=torch.float32)

    ext_brk = DecoupledV5AbpgHybridAccelerator(p_brk, sh_brk, lo_13, hi_13, enable=True)
    y0_brk = ext_brk.y_curr.clone()
    g0_brk = torch.ones_like(p_brk)
    s0_brk = -0.1 * torch.ones_like(p_brk)
    x1_brk = y0_brk + s0_brk
    ext_brk.update_after_qp_step(
        x_next=x1_brk,
        sh_next=sh_brk,
        y_eval=y0_brk,
        y_sh_eval=sh_brk,
        grad_y=g0_brk,
        grad_sh=None,
        diag_floor13=Q_maj_brk,
        curv_sh=None,
        lam=0.0,
        trust_c13=tc_13,
        trust_c_sh=0.1,
        step13=s0_brk,
        step_sh=None,
        same_batch_next=True,
        max_log_scale=-4.0,
        use_sh=False,
    )
    y1_brk = ext_brk.y_curr.clone()
    dy_brk = y1_brk - y0_brk
    g1_brk = g0_brk + 4.0 * Q_maj_brk * dy_brk
    s1_brk = -0.15 * torch.ones_like(p_brk)
    x2_brk = y1_brk + s1_brk
    y2_brk, _ = ext_brk.update_after_qp_step(
        x_next=x2_brk,
        sh_next=sh_brk,
        y_eval=y1_brk,
        y_sh_eval=sh_brk,
        grad_y=g1_brk,
        grad_sh=None,
        diag_floor13=Q_maj_brk,
        curv_sh=None,
        lam=0.0,
        trust_c13=tc_13,
        trust_c_sh=0.1,
        step13=s1_brk,
        step_sh=None,
        same_batch_next=True,
        max_log_scale=-4.0,
        use_sh=False,
    )
    assert ext_brk.last_secant_brake_frac == 1.0, (
        f"Expected full secant brake on q_sec=4*Q_maj, got {ext_brk.last_secant_brake_frac}"
    )
    assert float((y2_brk - x2_brk).abs().max().item()) < 1e-7, "Secant brake must zero momentum"

    # Piecewise sharp-jump stability test (curvature jumps 1x -> 18x near origin)
    x_pw = torch.tensor([1.0], dtype=torch.float64)
    ext_pw = DecoupledV5AbpgHybridAccelerator(
        x_pw,
        torch.zeros((0,), dtype=torch.float64),
        torch.tensor([-5.0], dtype=torch.float64),
        torch.tensor([5.0], dtype=torch.float64),
        enable=True,
    )
    max_abs_pw = 0.0
    for k in range(1, 61):
        y_pw = ext_pw.y_curr
        h_true = 18.0 if float(y_pw.abs().item()) <= 0.3 else 1.0
        g_pw = h_true * y_pw
        q_est = torch.tensor([10.0], dtype=torch.float64)
        step_pw = torch.clamp(-g_pw / q_est, -0.25, 0.25)
        x_next_pw = torch.clamp(y_pw + step_pw, -5.0, 5.0)
        ext_pw.update_after_qp_step(
            x_next=x_next_pw,
            sh_next=torch.zeros((0,), dtype=torch.float64),
            y_eval=y_pw,
            y_sh_eval=torch.zeros((0,), dtype=torch.float64),
            grad_y=g_pw,
            grad_sh=None,
            diag_floor13=q_est,
            curv_sh=None,
            lam=0.0,
            trust_c13=torch.tensor([0.5], dtype=torch.float64),
            trust_c_sh=0.1,
            step13=step_pw,
            step_sh=None,
            same_batch_next=(k % 6 != 0),
            max_log_scale=-4.0,
            use_sh=False,
        )
        max_abs_pw = max(max_abs_pw, float(x_next_pw.abs().item()))
        assert math.isfinite(float(x_next_pw.item()))
    assert max_abs_pw <= 1.25 and float(ext_pw.x_prev.abs().item()) < 0.05

    # Verify enable=False, on_group_outcome accept/reject adaptation
    p_init = torch.zeros((2, 13), dtype=torch.float32)
    p_init[:, 3:6] = -5.0
    sh_init = torch.zeros((2, 8, 3), dtype=torch.float32)
    ext_off = DecoupledV5AbpgHybridAccelerator(p_init, sh_init, lo_13, hi_13, enable=False)
    y_off, y_sh_off = ext_off.update_after_qp_step(
        p_init + 0.1,
        sh_init + 0.05,
        p_init,
        sh_init,
        torch.ones_like(p_init),
        torch.ones_like(sh_init),
        torch.ones_like(p_init),
        torch.ones_like(sh_init),
        0.1,
        tc_13.squeeze(0),
        0.2,
        torch.full_like(p_init, 0.1),
        torch.full_like(sh_init, 0.05),
        True,
        -4.0,
    )
    assert torch.allclose(y_off, p_init + 0.1) and torch.allclose(y_sh_off, sh_init + 0.05)
    assert ext_off.get_state_stats()["total_extrapolations"] == 0

    ext_adapt = DecoupledV5AbpgHybridAccelerator(p_init, sh_init, lo_13, hi_13, enable=True)
    g_before_rej = ext_adapt.G_sh
    ext_adapt.on_group_outcome(False, p_init, sh_init)
    assert abs(ext_adapt.mom_scale - 0.55) < 1e-6 and ext_adapt.total_resets == 1
    assert abs(ext_adapt.G_sh - min(g_before_rej * ext_adapt.rho_sh, ext_adapt.g_sh_max)) < 1e-6
    ext_adapt.on_group_outcome(True, p_init, sh_init)
    assert abs(ext_adapt.mom_scale - 0.55) < 1e-6
    ext_adapt.on_group_outcome(True, p_init, sh_init)
    assert abs(ext_adapt.mom_scale - 0.66) < 1e-6

    # ------------------------------------------------------------------
    # Test 3c: AbpgNonMonotoneDampingController verification
    # ------------------------------------------------------------------
    ctrl_abpg = AbpgNonMonotoneDampingController(enable_abpg=True)
    assert abs(ctrl_abpg.lam - 2.15) < 1e-9
    # Accept with restart holds lam constant
    lam_hold = ctrl_abpg.on_group_outcome(accepted=True, end_of_hold=False, had_restart=True)
    assert abs(lam_hold - 2.15) < 1e-9
    # Accept without restart shrinks by rho_down=1.25 down to lam_min=1.45
    lam_s1 = ctrl_abpg.on_group_outcome(accepted=True, end_of_hold=False, had_restart=False)
    assert abs(lam_s1 - (2.15 / 1.25)) < 1e-9
    for _ in range(10):
        ctrl_abpg.on_group_outcome(accepted=True, end_of_hold=True, had_restart=False)
    assert abs(ctrl_abpg.lam - 1.45) < 1e-9
    # Reject bumps by rho_up=1.55
    lam_rej = ctrl_abpg.on_group_outcome(accepted=False)
    assert abs(lam_rej - (1.45 * 1.55)) < 1e-9
    ctrl_abpg.reset()
    assert abs(ctrl_abpg.lam - 2.15) < 1e-9 and ctrl_abpg.get_stats()["accept_count"] == 0

    ctrl_v2 = AbpgNonMonotoneDampingController(enable_abpg=False)
    assert abs(ctrl_v2.lam - 2.45) < 1e-9
    assert abs(ctrl_v2.on_group_outcome(accepted=True, end_of_hold=False) - 2.45) < 1e-9
    assert abs(ctrl_v2.on_group_outcome(accepted=True, end_of_hold=True) - (2.45 * 0.88)) < 1e-9
    lam_v2_rej = ctrl_v2.on_group_outcome(accepted=False)
    assert abs(lam_v2_rej - (2.45 * 0.88 * 1.75)) < 1e-9
    lam_v2_fast = ctrl_v2.on_group_outcome(accepted=True, end_of_hold=False)
    assert abs(lam_v2_fast - (lam_v2_rej * 0.82)) < 1e-9

    # ------------------------------------------------------------------
    # Test 3d: AdaptiveEmaConvergenceStopper + on_densify() verification
    # ------------------------------------------------------------------
    global_hits: dict[Any, dict[str, Any]] = {}
    stopper_ema = AdaptiveEmaConvergenceStopper(
        phase_name="phase_ema",
        min_updates=10,
        max_updates=25,
        eps=0.018,
        patience=3,
        ema_alpha=0.40,
        min_psnr_db=35.0,
        psnr_targets=(30.0, 34.0, 35.56),
        global_hit_times=global_hits,
    )
    stopper_raw_equiv = AdaptiveEmaConvergenceStopper(
        phase_name="phase_raw",
        min_updates=10,
        max_updates=25,
        eps=0.018,
        patience=3,
        ema_alpha=1.0,
        min_psnr_db=35.0,
    )

    ema_stop_step: int | None = None
    ema_stop_reason: str | None = None
    best_p_expected = p_init.clone()
    best_sh_expected = sh_init.clone()
    best_loss_expected = float("inf")
    best_psnr_expected = float("-inf")

    for step in range(1, 26):
        base = 0.100 if step >= 13 else (0.100 + 0.900 * math.exp(-0.55 * step))
        jitter = 0.03 * (1.0 if step % 2 == 0 else -1.0)
        loss_v = base * (1.0 + jitter)
        psnr_v = 29.0 + 0.6 * min(step, 12) + (0.08 if jitter < 0 else -0.08)
        p_cur = p_init + float(step) * 0.01
        sh_cur = sh_init + float(step) * 0.005

        if (loss_v < best_loss_expected) or (psnr_v > best_psnr_expected):
            best_loss_expected = min(best_loss_expected, loss_v)
            best_psnr_expected = max(best_psnr_expected, psnr_v)
            best_p_expected = p_cur.clone()
            best_sh_expected = sh_cur.clone()

        raw_res = stopper_raw_equiv.record_and_check(
            step, step * 5, float(step), loss_v, psnr_v, p_cur, sh_cur, 2, step, 0
        )
        assert raw_res["stop_reason"] != "epsilon_converged", (
            "Raw unsmoothed check should fail to converge under +-3% noise"
        )

        ema_res = stopper_ema.record_and_check(
            step, step * 5, float(step), loss_v, psnr_v, p_cur, sh_cur, 2, step, 0
        )
        if ema_res["should_stop"]:
            ema_stop_step = step
            ema_stop_reason = ema_res["stop_reason"]
            break

    assert ema_stop_reason == "epsilon_converged", (
        f"Expected epsilon_converged, got {ema_stop_reason}"
    )
    assert ema_stop_step is not None and 13 <= ema_stop_step < 25, (
        f"Unexpected stop step {ema_stop_step}"
    )

    restored_p, restored_sh = stopper_ema.get_best_state_on(
        torch.device("cpu"), fallback_params=p_init, fallback_sh=sh_init
    )
    assert stopper_ema.best_params_cpu is not None and stopper_ema.best_sh_cpu is not None
    assert torch.allclose(restored_p, best_p_expected)
    assert torch.allclose(restored_sh, best_sh_expected)
    assert 30.0 in global_hits and 35.56 in global_hits

    # Verify on_densify() clears checkpoint and EMA history
    ema_best_psnr = round(stopper_ema.best_psnr, 4)
    stopper_ema.on_densify()
    assert stopper_ema.best_params_cpu is None and stopper_ema.best_sh_cpu is None
    assert stopper_ema.prev_ema_loss is None and stopper_ema.consec_eps == 0
    assert stopper_ema.densify_resets == 1

    # Verify min_psnr_db gating & max_updates_cap
    stopper_cap = AdaptiveEmaConvergenceStopper(
        "cap_test", min_updates=2, max_updates=3, eps=1.0, patience=1, min_psnr_db=40.0
    )
    res_cap: dict[str, Any] = {}
    for s_idx in range(1, 4):
        res_cap = stopper_cap.record_and_check(
            s_idx, s_idx, float(s_idx), 0.1, 32.0, p_init, sh_init, 2, s_idx, 0
        )
    assert res_cap["should_stop"] is True and res_cap["stop_reason"] == "max_updates_cap"

    return {
        "status": "PASS",
        "fixed_point_max_errs": fp_results,
        "sh2_abpg_speedup_checks": sh_speedup_checks,
        "sh2_rs_overshoot_suppression": {
            "steps": res_rs_active["steps"],
            "restarts": res_rs_active["abpg_sh_restarts"],
            "gain_bumps": res_rs_active["abpg_sh_gain_bumps"],
        },
        "geom_13d_r0.90_hold6": {
            "steps_plain": res_13d_plain["steps"],
            "steps_v5": res_13d_v5["steps"],
            "speedup": round(sp_13d, 3),
            "geom_rs_restarts": res_13d_v5["geom_rs_restarts"],
        },
        "geom_13d_explicit_rs": "PASS",
        "secant_brake_q4": "PASS",
        "piecewise_sharp_jump_stable": "PASS",
        "damping_controller": "PASS",
        "ema_stopper_and_on_densify": {
            "stop_reason": ema_stop_reason,
            "stop_step": ema_stop_step,
            "best_psnr": ema_best_psnr,
            "densify_resets": stopper_ema.densify_resets,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Subagent 3: DecoupledV5AbpgHybridAccelerator, "
            "AbpgNonMonotoneDampingController & AdaptiveEmaConvergenceStopper"
        )
    )
    parser.add_argument("--self-test", action="store_true", help="Run CPU-only verification suite")
    args = parser.parse_args()

    if args.self_test:
        report = _run_self_test()
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
