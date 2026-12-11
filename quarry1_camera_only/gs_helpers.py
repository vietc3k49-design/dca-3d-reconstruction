"""Shared CUDA refinement, PLY export and SSIM helpers for RGB-seeded splats.

The selected routines are from the existing Quarry1 online streaming and
Stage 2b V5 projects. No LiDAR loading, pose input or seeding is included.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import torch

_STAGE2 = Path(__file__).resolve().parents[1] / "stage2_v3_bregman_abpg_v5"
sys.path.insert(0, str(_STAGE2))
from mod_02_nvrtc_bregman_sh2_engine import (
    FastGpuQP2BregmanSh2Engine, build_morton_pairs_fast_gpu,
    export_world_ply_sh2, sep_gauss_blur,
)
from mod_03_abpg_bregman_v5_hybrid import (
    AbpgNonMonotoneDampingController, DecoupledV5AbpgHybridAccelerator,
)

# Adapted unchanged from mod_04_stage2_v3_ab_runner.py.
def _compute_diag13_from_bpair(
    torch_mod: Any,
    B_pair: Any,
    pair_i: Any,
    pair_j: Any,
    n_splats: int,
) -> Any:
    diag_pair = torch_mod.clamp(torch_mod.diagonal(B_pair, dim1=1, dim2=2), min=1e-8)
    diag13 = torch_mod.empty((n_splats, 13), dtype=torch_mod.float32, device=B_pair.device)
    diag13[pair_i.long()] = diag_pair[:, 0:13]
    valid_j = pair_j >= 0
    if torch_mod.any(valid_j):
        diag13[pair_j[valid_j].long()] = diag_pair[valid_j, 13:26]
    return diag13

V5_HYBRID_PARAMS: dict[str, Any] = dict(
    a=0.34,
    gamma_v5=0.50,
    cross_batch_carry=0.35,
    rho_sh=1.35,
    g_sh_max=2.5,
    theta_sh_min=0.10,
    enable=True,
    enable_geom_v5=True,
    enable_sh_abpg=True,
    enable_adaptive_restart=True,
)

def _compute_ssim_gpu(
    pred_hwc: torch.Tensor,
    gt_hwc: torch.Tensor,
    kh: torch.Tensor,
    kv: torch.Tensor,
) -> float:
    """Exact 11x11 Gaussian SSIM (sigma=1.5, C1=1e-4, C2=9e-4) on `[1, H, W, 3]` float32 in [0, 1]."""
    p_bchw = pred_hwc.permute(0, 3, 1, 2).contiguous()
    g_bchw = gt_hwc.permute(0, 3, 1, 2).contiguous()
    cat = torch.cat([p_bchw, g_bchw, p_bchw * p_bchw, g_bchw * g_bchw, p_bchw * g_bchw], dim=0)
    bl = sep_gauss_blur(cat, kh, kv)
    mu_x, mu_y, mu_xx, mu_yy, mu_xy = bl.split(1, dim=0)
    sig_x2 = mu_xx - mu_x * mu_x
    sig_y2 = mu_yy - mu_y * mu_y
    sig_xy = mu_xy - mu_x * mu_y
    c1, c2 = 1e-4, 9e-4
    ssim_map = ((2.0 * mu_x * mu_y + c1) * (2.0 * sig_xy + c2)) / torch.clamp(
        (mu_x * mu_x + mu_y * mu_y + c1) * (sig_x2 + sig_y2 + c2), min=1e-12
    )
    return float(ssim_map.to(torch.float64).mean().item())


def _clamp_min_axis_normal_thickness(params: torch.Tensor, max_normal_log_scale: float) -> None:
    """In-place O(N) guard keeping each surfel's thinnest axis <= `max_normal_log_scale`."""
    scales = params[:, 3:6]
    min_axis = torch.argmin(scales, dim=1)
    row_idx = torch.arange(params.shape[0], device=params.device)
    params[row_idx, 3 + min_axis] = torch.clamp(
        params[row_idx, 3 + min_axis],
        max=float(max_normal_log_scale),
    )

def step_c_local_v5_optimization(
    eng: FastGpuQP2BregmanSh2Engine,
    global_params: torch.Tensor,
    global_sh: torch.Tensor,
    active_idx: torch.Tensor,
    window_ids: list[int],
    vres_train: dict[str, Any],
    updates_per_kf: int,
    cam_extent: float,
    sigma_n_cap_m: float,
    max_log_scale_base: float,
    trust_c: torch.Tensor,
    c_sh: float,
    rho: float,
    bound_lo: torch.Tensor,
) -> bool:
    """
    Step C (Backend Local Paper-V5 Optimization):
      Run `updates_per_kf` QP2 + SH2 ABPG + Bregman KL steps on active subset over `window_ids`,
      computing curvature on step 0 and reusing it on subsequent steps, with finite-loss
      group rollback guard. Writes updated active splats back into `global_params`/`global_sh`.
    """
    n_act = int(active_idx.numel())
    if n_act < 4 or int(updates_per_kf) <= 0 or len(window_ids) == 0:
        return True

    device = global_params.device
    act_p = global_params[active_idx].clone().contiguous()
    act_sh = global_sh[active_idx].clone().contiguous()

    max_sh_init = float(act_sh.abs().max().item()) if act_sh.numel() > 0 else 0.0
    bound_sh = max(0.85, max_sh_init + 0.15)
    cur_max_s = float(act_p[:, 3:6].max().item())
    max_log_scale = max(float(max_log_scale_base), cur_max_s + 0.05)
    max_normal_log_scale = math.log(max(float(sigma_n_cap_m) / float(cam_extent), 1e-7))

    bound_hi = torch.tensor(
        [+1e30] * 3 + [max_log_scale] * 3 + [+1e30] * 3 + [11.0] + [3.5] * 3,
        dtype=torch.float32,
        device=device,
    )

    pair_i, pair_j, partner_of = build_morton_pairs_fast_gpu(act_p)
    extrap = DecoupledV5AbpgHybridAccelerator(
        act_p,
        act_sh,
        bound_lo,
        bound_hi,
        bound_sh=bound_sh,
        **V5_HYBRID_PARAMS,
    )
    damp = AbpgNonMonotoneDampingController(enable_abpg=True, lam_init=1.90, lam_min=1.20)
    y_curr, y_sh = extrap.reset(act_p, act_sh, max_log_scale)

    batch_ids = list(window_ids)
    micro_size = min(4, len(batch_ids))
    micro_curv = min(2, micro_size) if n_act > 50000 else micro_size
    bg_rgb = (0.0, 0.0, 0.0)

    x_save = act_p.clone()
    sh_save = act_sh.clone()
    f_save: float | None = None
    x_end = x_save
    sh_end = sh_save
    qp_ok = True

    B_pair_cached: torch.Tensor | None = None
    diag13_cached: torch.Tensor | None = None
    curv_sh_cached: torch.Tensor | None = None

    for sub in range(int(updates_per_kf)):
        need_curv = sub == 0
        same_batch_next = sub < (int(updates_per_kf) - 1)
        y_eval = y_curr
        y_sh_eval = y_sh

        res_bw = eng.batch_step(
            y_eval,
            y_sh_eval,
            vres_train,
            batch_ids,
            bg_rgb=bg_rgb,
            alpha_weight=0.0,
            use_sh=True,
            reg_sh=0.0,
            need_grad=True,
            need_curv=need_curv,
            pair_i=pair_i,
            pair_j=pair_j,
            partner_of=partner_of,
            rho_cross=rho,
            micro_size=(micro_curv if need_curv else micro_size),
        )
        if sub == 0:
            f_save = float(res_bw["loss"])

        if need_curv:
            B_pair_cached = res_bw["B_pair"]
            raw_d13 = _compute_diag13_from_bpair(torch, B_pair_cached, pair_i, pair_j, n_act)
            floor_d13 = torch.clamp(raw_d13, min=1e-6)
            idx_r = torch.arange(13, device=device)
            B_pair_cached[:, idx_r, idx_r] = torch.maximum(
                B_pair_cached[:, idx_r, idx_r], 0.60 * floor_d13[pair_i.long()]
            )
            valid_j = pair_j >= 0
            if torch.any(valid_j):
                vj_idx = torch.nonzero(valid_j, as_tuple=False).squeeze(-1)
                B_pair_cached[vj_idx[:, None], idx_r[None, :] + 13, idx_r[None, :] + 13] = torch.maximum(
                    B_pair_cached[vj_idx[:, None], idx_r[None, :] + 13, idx_r[None, :] + 13],
                    0.60 * floor_d13[pair_j[vj_idx].long()],
                )
            diag13_cached = _compute_diag13_from_bpair(torch, B_pair_cached, pair_i, pair_j, n_act)
            if res_bw["curv_sh"] is not None:
                curv_sh_cached = torch.clamp(res_bw["curv_sh"], min=1e-5)
            else:
                curv_sh_cached = None

        assert B_pair_cached is not None and diag13_cached is not None
        step13, _, _, fail_flag = eng.solve_step(
            B_pair=B_pair_cached,
            params=y_eval,
            grad13=res_bw["grad13"],
            sh_rest=y_sh_eval,
            grad_sh=res_bw["grad_sh"],
            curv_sh=curv_sh_cached,
            pair_i=pair_i,
            pair_j=pair_j,
            trust_c13=trust_c,
            bound_lo13=bound_lo,
            bound_hi13=bound_hi,
            lam=float(damp.lam),
            trust_c_sh=c_sh,
            bound_sh=bound_sh,
            use_sh=False,
            bregman_op=True,
        )
        sh_next, step_sh = extrap.compute_sh_next(
            y_sh_eval,
            res_bw["grad_sh"],
            curv_sh_cached,
            lam=float(damp.lam),
            trust_c_sh=c_sh,
            use_sh=True,
        )

        if int(fail_flag) != 0:
            qp_ok = False
            del res_bw
            break

        x_next = y_eval + step13
        x_next[:, 3:6] = torch.clamp(x_next[:, 3:6], -13.0, max_log_scale)
        _clamp_min_axis_normal_thickness(x_next, max_normal_log_scale)
        x_next[:, 9] = torch.clamp(x_next[:, 9], -11.0, 11.0)
        x_next[:, 10:13] = torch.clamp(x_next[:, 10:13], -2.5, 3.5)
        sh_next = torch.clamp(sh_next, -bound_sh, bound_sh)

        y_curr, y_sh = extrap.update_after_qp_step(
            x_next=x_next,
            sh_next=sh_next,
            y_eval=y_eval,
            y_sh_eval=y_sh_eval,
            grad_y=res_bw["grad13"],
            grad_sh=res_bw["grad_sh"],
            diag_floor13=diag13_cached,
            curv_sh=curv_sh_cached,
            lam=float(damp.lam),
            trust_c13=trust_c,
            trust_c_sh=c_sh,
            step13=step13,
            step_sh=step_sh,
            same_batch_next=same_batch_next,
            max_log_scale=max_log_scale,
            use_sh=True,
        )
        x_end = x_next
        sh_end = sh_next
        del res_bw

    if qp_ok:
        f_end = float(
            eng.batch_step(
                x_end,
                sh_end,
                vres_train,
                batch_ids,
                bg_rgb=bg_rgb,
                alpha_weight=0.0,
                use_sh=True,
                reg_sh=0.0,
                need_grad=False,
                need_curv=False,
                micro_size=micro_size,
            )["loss"]
        )
    else:
        f_end = float("inf")

    accepted = bool(f_save is not None and math.isfinite(f_end) and f_end <= f_save)
    if accepted:
        global_params[active_idx] = x_end
        global_sh[active_idx] = sh_end
    else:
        global_params[active_idx] = x_save
        global_sh[active_idx] = sh_save

    del (
        act_p,
        act_sh,
        bound_hi,
        pair_i,
        pair_j,
        partner_of,
        extrap,
        damp,
        y_curr,
        y_sh,
        x_save,
        sh_save,
        x_end,
        sh_end,
        B_pair_cached,
        diag13_cached,
        curv_sh_cached,
    )
    return accepted
