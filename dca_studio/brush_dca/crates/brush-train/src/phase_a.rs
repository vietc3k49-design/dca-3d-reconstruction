// DCA Studio fork, modified for DCA selection and training experiments.
//! Phase-A deterministic candidate selection for Gaussian splat densification.
//!
//! Standalone, `std`-only module providing selection modes over dense candidate weights:
//! - `"topk"`: deterministic descending selection by weight (tie-broken by original index).
//! - `"dca"`: spatial diversity-aware selection via Difference-of-Convex (DC) optimization over the
//!   capped simplex `{x in [0, 1]^m : sum(x) = k}` with:
//!   1. Scores normalized by the mean of strictly positive finite weights.
//!   2. Two half-cell-shifted sparse 3D spatial grids scaled relative to robust scene extent.
//!   3. Convex group quadratic overlap penalty across both shifted grids.
//!   4. Negative squared integrality penalty linearized via DC outer iterations.
//!   5. Projected gradient inner solver with `O(m)` capped-simplex projection and exact quadratic
//!      line search, followed by deterministic exact-`k` rounding.
//! - `choose_free`: variable-cardinality box-constrained (`[0, 1]^m`) DC selection with
//!   `ln(weights)` gain, `ln(2)` per-split cost, shifted-grid overlap (`robust_diag / 64`),
//!   coordinate descent (or projected V6 with BRUSH_FREE_V6=1) on the convex subproblems,
//!   and positive-marginal-gain binary rounding.
//!
//! Every inner and outer iteration runs in `O(N)` time with preallocated flat buffers and zero
//! hash-map iteration, guaranteeing strict determinism and low allocation overhead.

use std::cmp::Ordering;
use std::collections::HashMap;

#[path = "free_v6.rs"]
mod free_v6;

/// Spatial grid cell size as a fraction of the robust 3D scene diagonal (10th–90th percentile).
/// Produces ~32 cells across the robust scene extent, grouping locally overlapping splats while
/// keeping distinct regions independent.
const GRID_CELL_FRACTION: f64 = 1.0 / 32.0;

/// Lower/upper quantile trim fraction (`1 / 10` = 10%–90%) for robust per-axis scene extent,
/// preventing isolated floater splats from inflating the spatial grid cell size.
const ROBUST_TRIM_DIVISOR: usize = 10;

/// Minimum scene diagonal below which coordinates are treated as collapsed and `cell_size = 1.0`.
const MIN_SCENE_SCALE: f64 = 1e-12;

/// Clamp bound for quantized grid coordinates before casting to `i32` to prevent overflow on
/// extreme outlier positions.
const COORD_CLAMP_LIMIT: f64 = 1e9;

/// Weight `lambda` of the convex group quadratic overlap penalty averaged across the two shifted
/// grids:
/// `P_overlap(x) = (lambda / 4) * sum_{t in {0, 1}} sum_{c in G_t} (sum_{j in c} x_j)^2`.
/// Because positive scores are normalized to mean `1.0`, the extra marginal penalty for picking a
/// second candidate in the same cell (in both grids) relative to an unoccupied cell is `lambda`.
const OVERLAP_PENALTY_WEIGHT: f64 = 0.40;

/// Weight `mu` of the negative squared integrality term `-h(x) = -(mu / 2) * sum_i x_i^2`,
/// linearized at outer DC iterate `x^(r)` as `<mu * x^(r), x>`.
/// Keeping `0 < mu < lambda` ensures negative curvature (`-2 * mu`) along intra-cluster swaps
/// (driving duplicates to `{0, 1}`) while keeping inter-cluster trade-offs convex
/// (`2 * (lambda - mu) > 0`).
const INTEGRALITY_PENALTY_WEIGHT: f64 = 0.30;

/// Maximum number of DC outer linearization iterations.
const DCA_OUTER_ITERS: usize = 6;

/// Maximum number of projected-gradient iterations per DC outer subproblem.
const PG_INNER_ITERS: usize = 16;

/// Early-stopping infinity-norm tolerance between consecutive DC outer iterates.
const OUTER_CONV_TOL: f64 = 1e-5;

/// Early-stopping infinity-norm tolerance between consecutive PG inner iterates.
const INNER_CONV_TOL: f64 = 1e-6;

/// Upper clamp for the Barzilai-Borwein trial step size (always safeguarded by exact quadratic
/// line search `tau in [0, 1]`, allowing rapid intra-cluster separation when curvature is zero).
const BB_STEP_MAX: f64 = 1e4;

/// Maximum safeguarded Newton + bisection iterations for `O(m)` capped-simplex projection.
const SIMPLEX_PROJ_MAX_ITERS: usize = 64;

/// Relative sum tolerance for capped-simplex projection `|sum(x) - k| <= tol * max(1, k)`.
const SIMPLEX_PROJ_TOL: f64 = 1e-9;

/// Warm-start bonus per grid for the highest-scoring candidate in each occupied spatial cell,
/// used solely to break symmetric saddle points in the initial iterate `x^(0)` without altering
/// the DC objective.
const WARM_START_CELL_BEST_BONUS: f64 = 0.25;

/// Microscopic deterministic index tie-breaker applied only to the initial warm-start iterate
/// `x^(0)` so exact-tie candidates within a cell do not stall at a symmetric saddle point.
const WARM_START_TIE_EPS: f64 = 1e-3;

/// Spatial grid cell size as a fraction of the robust 3D scene diagonal (10th–90th percentile)
/// for variable-cardinality box DCA (`choose_free`).
const FREE_GRID_CELL_FRACTION: f64 = 1.0 / 64.0;

/// Per-split log cost `ln(2)` in variable-cardinality box DCA (`choose_free`).
const PER_SPLIT_COST: f64 = std::f64::consts::LN_2;

/// Maximum number of outer DC linearization iterations for `choose_free`.
const FREE_DCA_OUTER_ITERS: usize = 8;

/// Maximum number of Gauss-Seidel coordinate-descent sweeps per convex subproblem in `choose_free`.
const FREE_CD_INNER_ITERS: usize = 16;

/// Maximum bounded local 1-flip refinement passes during binary rounding in `choose_free`.
const FREE_ROUND_LOCAL_PASSES: usize = 2;

/// Sentinel group id marking candidates with non-finite 3D coordinates (excluded from grid overlap).
const INVALID_GROUP: u32 = u32::MAX;

/// Selects up to `k` unique indices with strictly positive finite weights according to `mode`.
///
/// - `mode`: `"topk"` (deterministic descending) or `"dca"` (spatial overlap-aware DC selection).
/// - `weights`: dense slice of length `N`; zero, negative, and non-finite entries are excluded.
/// - `xyz`: flattened `N * 3` coordinates used only when `mode` is `"dca"` (empty for `"topk"`).
///   If `"dca"` is requested with `xyz.len() < weights.len() * 3`, falls back cleanly to `"topk"`.
/// - `k`: target number of unique positive indices to select. Returns exactly `k` indices whenever
///   at least `k` positive finite weights exist, or all positive indices otherwise.
#[must_use]
pub fn choose(mode: &str, weights: &[f32], xyz: &[f32], k: usize) -> Vec<i32> {
    if k == 0 || weights.is_empty() {
        return Vec::new();
    }

    let (cand_idx, cand_w) = collect_positive(weights);
    let m = cand_idx.len();
    if m == 0 {
        return Vec::new();
    }

    let target_k = k.min(m);
    if target_k == m || target_k == 1 {
        // When selecting all positive candidates or a single candidate, no pairwise overlap exists
        // and the optimal set is identical to deterministic descending `topk`.
        return choose_topk(&cand_idx, &cand_w, target_k);
    }

    if mode.eq_ignore_ascii_case("dca") {
        if xyz.len() >= weights.len().saturating_mul(3) {
            choose_dca(&cand_idx, &cand_w, xyz, target_k)
        } else {
            choose_topk(&cand_idx, &cand_w, target_k)
        }
    } else if mode.eq_ignore_ascii_case("topk") {
        choose_topk(&cand_idx, &cand_w, target_k)
    } else {
        panic!("unsupported phase_a selection mode: {mode}");
    }
}

/// Variable-cardinality, cap-free candidate selection via box-constrained (`[0, 1]^m`) DC
/// optimization with `ln(weights)` gain, `ln(2)` per-split cost, shifted-grid quadratic overlap
/// (`beta = 0.40`, cell size = `robust_diag / 64`), and integrality penalty (`mu = 0.30`).
///
/// - `weights`: dense slice of length `N` containing `abs_norm_grad / threshold`; zero, negative,
///   and non-finite entries are excluded.
/// - `xyz`: flattened `N * 3` coordinates. If `xyz.len() < weights.len() * 3`, selects all
///   candidates with strictly positive net gain `ln(w) - ln(2) > 0` in deterministic descending
///   weight order.
/// - Returns unique candidate indices with strictly positive binary marginal gains (no forced picks).
#[must_use]
pub fn choose_free(weights: &[f32], xyz: &[f32]) -> Vec<i32> {
    if weights.is_empty() {
        return Vec::new();
    }

    let (pos_idx, pos_w) = collect_positive(weights);
    if pos_idx.is_empty() {
        return Vec::new();
    }

    // Exact dominance reduction: candidates with `ln(w) - ln(2) <= 0` can never have a positive
    // binary marginal gain under non-negative overlap penalties, so fixing `x_i = 0` is exact.
    // Retain all positive candidates (`pos_idx`) for robust scene scale estimation.
    let mut active_idx = Vec::new();
    let mut net_gain = Vec::new();
    for (&orig, &w) in pos_idx.iter().zip(pos_w.iter()) {
        let g = w.ln() - PER_SPLIT_COST;
        if g.is_finite() && g > 0.0 {
            active_idx.push(orig);
            net_gain.push(g);
        }
    }

    let m = active_idx.len();
    if m == 0 {
        return Vec::new();
    }
    if m == 1 {
        return vec![active_idx[0] as i32];
    }

    let use_v6 = std::env::var("BRUSH_FREE_V6").as_deref() == Ok("1");
    // V6 uses simultaneous coordinate updates. Skip the Gauss-Seidel order unless
    // it is needed for the missing-positions fallback.
    let mut gain_order: Vec<usize> = (0..m).collect();
    if !use_v6 || xyz.len() < weights.len().saturating_mul(3) {
        gain_order.sort_unstable_by(|&a, &b| {
            net_gain[b]
                .total_cmp(&net_gain[a])
                .then_with(|| active_idx[a].cmp(&active_idx[b]))
        });
    }

    if xyz.len() < weights.len().saturating_mul(3) {
        return gain_order.into_iter().map(|i| active_idx[i] as i32).collect();
    }

    // 1. Robust 3D scene scale (10%–90% trimmed diagonal over all positive candidates) and
    //    two half-cell-shifted sparse grids with `cell_size = robust_diag / 64`.
    let (origin, scene_scale) = robust_scene_origin_and_scale(&pos_idx, xyz);
    let cell_size = if scene_scale > MIN_SCENE_SCALE {
        scene_scale * FREE_GRID_CELL_FRACTION
    } else {
        1.0
    };
    let inv_cell = 1.0 / cell_size;

    let grid0 = build_shifted_grid(&active_idx, xyz, origin, inv_cell, 0.0);
    let grid1 = build_shifted_grid(&active_idx, xyz, origin, inv_cell, 0.5);

    // 2. Box DC optimization over `x in [0, 1]^m` minimizing:
    //    F(x) = -sum_i (ln(w_i) - ln(2)) x_i
    //           + (beta / 4) * sum_{t in {0,1}} sum_{c in G_t} [(sum_{j in c} x_j)^2 - sum_{j in c} x_j]
    //           + (mu / 2) * sum_i x_i (1 - x_i)
    //    = g(x) - h(x), with h(x) = (mu / 2) * ||x||_2^2 linearized at x^(r).
    //    On {0, 1}^m, F(x) equals the exact pairwise overlap objective with zero self-penalty.
    if use_v6 {
        let (x, stats) = free_v6::solve(&net_gain, &grid0, &grid1);
        eprintln!(
            "FREEV6,{m},{},{},{},{},{}",
            stats.outer_steps, stats.accepted_steps, stats.secant_steps, stats.inertial_steps, stats.restarts
        );
        return round_free_positive_marginal(&x, &net_gain, &active_idx, &grid0, &grid1);
    }
    let beta = OVERLAP_PENALTY_WEIGHT;
    let half_beta = 0.5 * beta;
    let quarter_beta = 0.25 * beta;
    let mu = INTEGRALITY_PENALTY_WEIGHT;

    // Start linearization at neutral midpoint `0.5` (unbiased `mu * (x_lin - 0.5) = 0`) while
    // starting CD iterate at `0.0` so descending `gain_order` sweeps deterministically grant
    // first-claim priority to highest-gain candidates in every cell.
    let mut x = vec![0.0_f64; m];
    let mut x_lin = vec![0.5_f64; m];
    let mut x_prev_outer = vec![0.0_f64; m];
    let mut lin_rhs = vec![0.0_f64; m];
    let mut sum0 = vec![0.0_f64; grid0.num_groups];
    let mut sum1 = vec![0.0_f64; grid1.num_groups];

    for outer in 0..FREE_DCA_OUTER_ITERS {
        if outer > 0 {
            x_prev_outer.copy_from_slice(&x);
            x_lin.copy_from_slice(&x);
            // Recompute group sums from `x` each outer iteration to eliminate floating-point drift.
            accumulate_group_sums(&x, &grid0.group_of, &mut sum0);
            accumulate_group_sums(&x, &grid1.group_of, &mut sum1);
        }

        for i in 0..m {
            let d = f64::from(
                u8::from(grid0.group_of[i] != INVALID_GROUP)
                    + u8::from(grid1.group_of[i] != INVALID_GROUP),
            );
            lin_rhs[i] = net_gain[i] + quarter_beta * d + mu * (x_lin[i] - 0.5);
        }

        // Exact Gauss-Seidel coordinate descent on the strictly-bounded convex subproblem.
        for _inner in 0..FREE_CD_INNER_ITERS {
            let mut max_delta = 0.0_f64;
            for &i in &gain_order {
                let g0 = grid0.group_of[i];
                let g1 = grid1.group_of[i];
                let x_old = x[i];

                let mut s_other = 0.0_f64;
                let mut d_count = 0_u8;
                if g0 != INVALID_GROUP {
                    s_other += (sum0[g0 as usize] - x_old).max(0.0);
                    d_count += 1;
                }
                if g1 != INVALID_GROUP {
                    s_other += (sum1[g1 as usize] - x_old).max(0.0);
                    d_count += 1;
                }

                let x_new = if d_count > 0 {
                    let denom = half_beta * f64::from(d_count);
                    ((lin_rhs[i] - half_beta * s_other) / denom).clamp(0.0, 1.0)
                } else if lin_rhs[i] > 0.0 {
                    1.0
                } else {
                    0.0
                };

                let delta = x_new - x_old;
                if delta != 0.0 {
                    x[i] = x_new;
                    if g0 != INVALID_GROUP {
                        sum0[g0 as usize] = (sum0[g0 as usize] + delta).max(0.0);
                    }
                    if g1 != INVALID_GROUP {
                        sum1[g1 as usize] = (sum1[g1 as usize] + delta).max(0.0);
                    }
                    let abs_d = delta.abs();
                    if abs_d > max_delta {
                        max_delta = abs_d;
                    }
                }
            }

            if max_delta <= INNER_CONV_TOL {
                break;
            }
        }

        if outer > 0 {
            let mut max_outer_diff = 0.0_f64;
            for i in 0..m {
                let diff = (x[i] - x_prev_outer[i]).abs();
                if diff > max_outer_diff {
                    max_outer_diff = diff;
                }
            }
            if max_outer_diff <= OUTER_CONV_TOL {
                break;
            }
        }
    }

    // 3. Deterministic binary rounding accepting strictly positive marginal gains only.
    round_free_positive_marginal(&x, &net_gain, &active_idx, &grid0, &grid1)
}

/// Deterministically rounds continuous box-DCA weights `x in [0, 1]^m` into a binary selection
/// containing only candidates with strictly positive marginal gain (no forced picks), followed by
/// bounded local 1-flip refinement to guarantee binary local optimality.
fn round_free_positive_marginal(
    x: &[f64],
    net_gain: &[f64],
    active_idx: &[usize],
    grid0: &SpatialGrid,
    grid1: &SpatialGrid,
) -> Vec<i32> {
    let m = active_idx.len();
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_unstable_by(|&a, &b| {
        x[b].total_cmp(&x[a])
            .then_with(|| net_gain[b].total_cmp(&net_gain[a]))
            .then_with(|| active_idx[a].cmp(&active_idx[b]))
    });

    let half_beta = 0.5 * OVERLAP_PENALTY_WEIGHT;
    let mut picked = vec![false; m];
    let mut cnt0 = vec![0_u32; grid0.num_groups];
    let mut cnt1 = vec![0_u32; grid1.num_groups];

    // Primary greedy addition pass in descending continuous-DCA order.
    for &i in &order {
        let g0 = grid0.group_of[i];
        let g1 = grid1.group_of[i];
        let n0 = if g0 == INVALID_GROUP { 0.0 } else { f64::from(cnt0[g0 as usize]) };
        let n1 = if g1 == INVALID_GROUP { 0.0 } else { f64::from(cnt1[g1 as usize]) };
        if net_gain[i] - half_beta * (n0 + n1) > 0.0 {
            picked[i] = true;
            if g0 != INVALID_GROUP {
                cnt0[g0 as usize] += 1;
            }
            if g1 != INVALID_GROUP {
                cnt1[g1 as usize] += 1;
            }
        }
    }

    // Bounded 1-flip prune/add polish so every picked candidate has strictly positive marginal
    // gain and every unpicked candidate has non-positive marginal gain.
    for _ in 0..FREE_ROUND_LOCAL_PASSES {
        let mut changed = false;

        for &i in order.iter().rev() {
            if !picked[i] {
                continue;
            }
            let g0 = grid0.group_of[i];
            let g1 = grid1.group_of[i];
            let n0 = if g0 == INVALID_GROUP {
                0.0
            } else {
                f64::from(cnt0[g0 as usize].saturating_sub(1))
            };
            let n1 = if g1 == INVALID_GROUP {
                0.0
            } else {
                f64::from(cnt1[g1 as usize].saturating_sub(1))
            };
            if net_gain[i] - half_beta * (n0 + n1) <= 0.0 {
                picked[i] = false;
                if g0 != INVALID_GROUP {
                    cnt0[g0 as usize] -= 1;
                }
                if g1 != INVALID_GROUP {
                    cnt1[g1 as usize] -= 1;
                }
                changed = true;
            }
        }

        if !changed {
            break;
        }

        for &i in &order {
            if picked[i] {
                continue;
            }
            let g0 = grid0.group_of[i];
            let g1 = grid1.group_of[i];
            let n0 = if g0 == INVALID_GROUP { 0.0 } else { f64::from(cnt0[g0 as usize]) };
            let n1 = if g1 == INVALID_GROUP { 0.0 } else { f64::from(cnt1[g1 as usize]) };
            if net_gain[i] - half_beta * (n0 + n1) > 0.0 {
                picked[i] = true;
                if g0 != INVALID_GROUP {
                    cnt0[g0 as usize] += 1;
                }
                if g1 != INVALID_GROUP {
                    cnt1[g1 as usize] += 1;
                }
            }
        }
    }

    let mut out = Vec::new();
    for &i in &order {
        if picked[i] {
            out.push(active_idx[i] as i32);
        }
    }
    out
}

/// Extracts indices and `f64` values of all strictly positive finite weights.
fn collect_positive(weights: &[f32]) -> (Vec<usize>, Vec<f64>) {
    let mut cand_idx = Vec::new();
    let mut cand_w = Vec::new();
    for (i, &w) in weights.iter().enumerate() {
        if w.is_finite() && w > 0.0 {
            cand_idx.push(i);
            cand_w.push(f64::from(w));
        }
    }
    (cand_idx, cand_w)
}

/// Deterministic descending selection by weight, breaking ties by ascending original index.
/// Runs in `O(m + k log k)` time.
fn choose_topk(cand_idx: &[usize], cand_w: &[f64], k: usize) -> Vec<i32> {
    let m = cand_idx.len();
    let mut order: Vec<usize> = (0..m).collect();
    let cmp = |&a: &usize, &b: &usize| -> Ordering {
        cand_w[b]
            .total_cmp(&cand_w[a])
            .then_with(|| cand_idx[a].cmp(&cand_idx[b]))
    };

    if k < m {
        order.select_nth_unstable_by(k, cmp);
        order.truncate(k);
    }
    order.sort_unstable_by(cmp);
    order.into_iter().map(|i| cand_idx[i] as i32).collect()
}

/// Runs DC optimization with two shifted sparse spatial grids and capped-simplex PG inner steps.
fn choose_dca(cand_idx: &[usize], cand_w: &[f64], xyz: &[f32], k: usize) -> Vec<i32> {
    let m = cand_idx.len();

    // 1. Normalize positive scores by their arithmetic mean so penalties are scale-invariant.
    let mean_w = cand_w.iter().sum::<f64>() / (m as f64);
    let inv_mean = if mean_w.is_finite() && mean_w > 0.0 {
        1.0 / mean_w
    } else {
        1.0
    };
    let mut scores = Vec::with_capacity(m);
    for &w in cand_w {
        scores.push(w * inv_mean);
    }

    // 2. Robust 3D scene scale (10%–90% per-axis trimmed diagonal) and 2 shifted sparse grids.
    let (origin, scene_scale) = robust_scene_origin_and_scale(cand_idx, xyz);
    let cell_size = if scene_scale > MIN_SCENE_SCALE {
        scene_scale * GRID_CELL_FRACTION
    } else {
        1.0
    };
    let inv_cell = 1.0 / cell_size;

    let grid0 = build_shifted_grid(cand_idx, xyz, origin, inv_cell, 0.0);
    let grid1 = build_shifted_grid(cand_idx, xyz, origin, inv_cell, 0.5);

    // Lipschitz upper bound of the convex overlap gradient:
    // L = (lambda / 2) * (max_size_0 + max_size_1).
    let lip = 0.5 * OVERLAP_PENALTY_WEIGHT * ((grid0.max_cell_size + grid1.max_cell_size) as f64);
    let alpha_min = 1.0 / (lip + 1.0);

    // 3. Preallocate flat working buffers (reused across all outer and inner iterations).
    let mut x = init_warm_start(&scores, cand_idx, &grid0, &grid1, k);
    let mut lin_gain = vec![0.0_f64; m];
    let mut grad = vec![0.0_f64; m];
    let mut trial_v = vec![0.0_f64; m];
    let mut z = vec![0.0_f64; m];
    let mut x_prev_outer = vec![0.0_f64; m];

    let mut sum0 = vec![0.0_f64; grid0.num_groups];
    let mut sum1 = vec![0.0_f64; grid1.num_groups];
    let mut dsum0 = vec![0.0_f64; grid0.num_groups];
    let mut dsum1 = vec![0.0_f64; grid1.num_groups];

    let half_lambda = 0.5 * OVERLAP_PENALTY_WEIGHT;

    // Initialize group sums for `x^(0)`.
    accumulate_group_sums(&x, &grid0.group_of, &mut sum0);
    accumulate_group_sums(&x, &grid1.group_of, &mut sum1);

    // 4. Outer DC iterations: linearize h(x) = (mu / 2) * ||x||_2^2 at x^(r).
    for _outer in 0..DCA_OUTER_ITERS {
        x_prev_outer.copy_from_slice(&x);

        for i in 0..m {
            lin_gain[i] = scores[i] + INTEGRALITY_PENALTY_WEIGHT * x[i];
        }

        // Initial trial step size scaled to average cell occupancy, safeguarded by line search.
        let avg_occ = (m as f64)
            / (0.5 * ((grid0.num_groups.max(1) + grid1.num_groups.max(1)) as f64));
        let mut alpha = (1.0 / (OVERLAP_PENALTY_WEIGHT * avg_occ + 1.0)).clamp(alpha_min, BB_STEP_MAX);

        // Inner projected-gradient loop on convex subproblem over capped simplex C_k.
        for _inner in 0..PG_INNER_ITERS {
            // Gradient: grad_i = -lin_gain_i + (lambda / 2) * (S_{0, g0(i)} + S_{1, g1(i)}).
            for i in 0..m {
                let s0 = group_val(&sum0, grid0.group_of[i]);
                let s1 = group_val(&sum1, grid1.group_of[i]);
                let g = half_lambda * (s0 + s1) - lin_gain[i];
                grad[i] = g;
                trial_v[i] = x[i] - alpha * g;
            }

            // O(m) projection onto capped simplex {z in [0, 1]^m : sum(z) = k}.
            project_capped_simplex(&trial_v, k, &mut z);

            // Compute direction d = z - x, directional derivative <g, d>, and group deltas.
            dsum0.fill(0.0);
            dsum1.fill(0.0);
            let mut g_dot_d = 0.0_f64;
            let mut d_norm_sq = 0.0_f64;
            for i in 0..m {
                let d = z[i] - x[i];
                g_dot_d += grad[i] * d;
                d_norm_sq += d * d;
                let g0 = grid0.group_of[i];
                if g0 != INVALID_GROUP {
                    dsum0[g0 as usize] += d;
                }
                let g1 = grid1.group_of[i];
                if g1 != INVALID_GROUP {
                    dsum1[g1 as usize] += d;
                }
            }

            if d_norm_sq <= 1e-18 || g_dot_d >= 0.0 {
                break;
            }

            // Quadratic curvature d^T A d = (lambda / 2) * (||dsum0||^2 + ||dsum1||^2).
            let mut curv = 0.0_f64;
            for &ds in &dsum0 {
                curv += ds * ds;
            }
            for &ds in &dsum1 {
                curv += ds * ds;
            }
            curv *= half_lambda;

            // Exact quadratic line search tau* in [0, 1] guarantees monotone subproblem descent.
            let tau = if curv <= 1e-18 {
                1.0
            } else {
                (-g_dot_d / curv).clamp(0.0, 1.0)
            };

            let mut max_step = 0.0_f64;
            for i in 0..m {
                let delta = tau * (z[i] - x[i]);
                x[i] = (x[i] + delta).clamp(0.0, 1.0);
                let abs_d = delta.abs();
                if abs_d > max_step {
                    max_step = abs_d;
                }
            }

            // Incrementally update group sums in O(num_groups) <= O(m).
            for (s, &ds) in sum0.iter_mut().zip(dsum0.iter()) {
                *s += tau * ds;
            }
            for (s, &ds) in sum1.iter_mut().zip(dsum1.iter()) {
                *s += tau * ds;
            }

            // Update Barzilai-Borwein step size for next inner iteration.
            alpha = if curv <= 1e-18 {
                BB_STEP_MAX
            } else {
                (d_norm_sq / curv).clamp(alpha_min, BB_STEP_MAX)
            };

            if max_step <= INNER_CONV_TOL {
                break;
            }
        }

        // Check outer DC convergence.
        let mut max_outer_diff = 0.0_f64;
        for i in 0..m {
            let diff = (x[i] - x_prev_outer[i]).abs();
            if diff > max_outer_diff {
                max_outer_diff = diff;
            }
        }
        if max_outer_diff <= OUTER_CONV_TOL {
            break;
        }
    }

    // 5. Round continuous DC solution to exact `k` unique positive indices.
    round_exact_k(&x, &scores, cand_idx, k)
}

/// Compact sparse-grid assignment for one shifted grid (built once in `O(m)`).
struct SpatialGrid {
    group_of: Vec<u32>,
    num_groups: usize,
    max_cell_size: usize,
}

/// Computes a robust 3D origin (10th percentile per axis) and robust diagonal extent
/// (10th–90th percentile span per axis) in `O(m)` time with a single reusable buffer.
fn robust_scene_origin_and_scale(cand_idx: &[usize], xyz: &[f32]) -> ([f64; 3], f64) {
    let m = cand_idx.len();
    let mut buf = Vec::with_capacity(m);
    let mut origin = [0.0_f64; 3];
    let mut robust_spans = [0.0_f64; 3];
    let mut full_spans = [0.0_f64; 3];

    for axis in 0..3 {
        buf.clear();
        let mut min_v = f64::INFINITY;
        let mut max_v = f64::NEG_INFINITY;
        for &orig in cand_idx {
            let v = f64::from(xyz[orig * 3 + axis]);
            if v.is_finite() {
                buf.push(v);
                if v < min_v {
                    min_v = v;
                }
                if v > max_v {
                    max_v = v;
                }
            }
        }
        let n = buf.len();
        if n == 0 {
            continue;
        }
        full_spans[axis] = max_v - min_v;

        let trim = n / ROBUST_TRIM_DIVISOR;
        let lo_idx = trim;
        let hi_idx = (n - 1).saturating_sub(trim);

        let (_, lo_ref, _) = buf.select_nth_unstable_by(lo_idx, f64::total_cmp);
        let lo_val = *lo_ref;
        let hi_val = if hi_idx > lo_idx {
            let (_, hi_ref, _) = buf[lo_idx + 1..].select_nth_unstable_by(
                hi_idx - (lo_idx + 1),
                f64::total_cmp,
            );
            *hi_ref
        } else {
            lo_val
        };

        origin[axis] = lo_val;
        robust_spans[axis] = (hi_val - lo_val).max(0.0);
    }

    let robust_diag =
        (robust_spans[0] * robust_spans[0] + robust_spans[1] * robust_spans[1] + robust_spans[2] * robust_spans[2])
            .sqrt();
    if robust_diag > MIN_SCENE_SCALE {
        return (origin, robust_diag);
    }

    let full_diag =
        (full_spans[0] * full_spans[0] + full_spans[1] * full_spans[1] + full_spans[2] * full_spans[2]).sqrt();
    (origin, full_diag)
}

/// Quantizes candidate 3D positions into a shifted sparse grid and compacts occupied cells into
/// dense group ids `0..num_groups`. Never iterates over the temporary `HashMap`.
fn build_shifted_grid(
    cand_idx: &[usize],
    xyz: &[f32],
    origin: [f64; 3],
    inv_cell: f64,
    shift: f64,
) -> SpatialGrid {
    let m = cand_idx.len();
    let mut group_of = vec![INVALID_GROUP; m];
    let mut cell_to_group: HashMap<(i32, i32, i32), u32> = HashMap::with_capacity(m.min(4096));
    let mut cell_counts: Vec<usize> = Vec::new();

    for (i, &orig) in cand_idx.iter().enumerate() {
        let base = orig * 3;
        let x = f64::from(xyz[base]);
        let y = f64::from(xyz[base + 1]);
        let z = f64::from(xyz[base + 2]);
        if !(x.is_finite() && y.is_finite() && z.is_finite()) {
            continue;
        }

        let key = (
            quantize_coord(x - origin[0], inv_cell, shift),
            quantize_coord(y - origin[1], inv_cell, shift),
            quantize_coord(z - origin[2], inv_cell, shift),
        );

        let gid = *cell_to_group.entry(key).or_insert_with(|| {
            let next = cell_counts.len() as u32;
            cell_counts.push(0);
            next
        });
        group_of[i] = gid;
        cell_counts[gid as usize] += 1;
    }

    let max_cell_size = cell_counts.iter().copied().max().unwrap_or(0);
    SpatialGrid {
        group_of,
        num_groups: cell_counts.len(),
        max_cell_size,
    }
}

#[inline]
fn quantize_coord(delta: f64, inv_cell: f64, shift: f64) -> i32 {
    let scaled = (delta * inv_cell + shift).floor();
    scaled.clamp(-COORD_CLAMP_LIMIT, COORD_CLAMP_LIMIT) as i32
}

#[inline]
fn group_val(sums: &[f64], gid: u32) -> f64 {
    if gid == INVALID_GROUP {
        0.0
    } else {
        sums[gid as usize]
    }
}

fn accumulate_group_sums(x: &[f64], group_of: &[u32], sums: &mut [f64]) {
    sums.fill(0.0);
    for (&xi, &gid) in x.iter().zip(group_of.iter()) {
        if gid != INVALID_GROUP {
            sums[gid as usize] += xi;
        }
    }
}

/// Builds a deterministic feasible warm start `x^(0) in C_k` that gives the top-scoring candidate
/// in each occupied cell a clean head-start, preventing symmetric clusters of identical scores
/// from stalling at an unstable saddle point.
fn init_warm_start(
    scores: &[f64],
    cand_idx: &[usize],
    grid0: &SpatialGrid,
    grid1: &SpatialGrid,
    k: usize,
) -> Vec<f64> {
    let m = scores.len();
    let best0 = best_candidate_per_cell(scores, cand_idx, grid0);
    let best1 = best_candidate_per_cell(scores, cand_idx, grid1);

    let inv_m = 1.0 / (m as f64);
    let mut v0 = Vec::with_capacity(m);
    for i in 0..m {
        let mut val = scores[i] + WARM_START_TIE_EPS * (1.0 - (i as f64) * inv_m);
        let g0 = grid0.group_of[i];
        if g0 == INVALID_GROUP || best0[g0 as usize] == i {
            val += WARM_START_CELL_BEST_BONUS;
        }
        let g1 = grid1.group_of[i];
        if g1 == INVALID_GROUP || best1[g1 as usize] == i {
            val += WARM_START_CELL_BEST_BONUS;
        }
        v0.push(val);
    }

    let mut x0 = vec![0.0_f64; m];
    project_capped_simplex(&v0, k, &mut x0);
    x0
}

fn best_candidate_per_cell(scores: &[f64], cand_idx: &[usize], grid: &SpatialGrid) -> Vec<usize> {
    let mut best = vec![usize::MAX; grid.num_groups];
    for (i, &gid) in grid.group_of.iter().enumerate() {
        if gid == INVALID_GROUP {
            continue;
        }
        let slot = &mut best[gid as usize];
        if *slot == usize::MAX {
            *slot = i;
        } else {
            let cur = *slot;
            let better = scores[i]
                .total_cmp(&scores[cur])
                .then_with(|| cand_idx[cur].cmp(&cand_idx[i]))
                == Ordering::Greater;
            if better {
                *slot = i;
            }
        }
    }
    best
}

/// Projects `v` onto the capped simplex `{x in [0, 1]^m : sum_i x_i = k}` in `O(m)` time with
/// zero heap allocations by solving `f(theta) = sum_i clamp(v_i - theta, 0, 1) = k` via
/// safeguarded Newton + bisection.
fn project_capped_simplex(v: &[f64], k: usize, out: &mut [f64]) {
    let m = v.len();
    debug_assert_eq!(out.len(), m, "projection output length must match input");

    let target = k as f64;
    let mut v_min = f64::INFINITY;
    let mut v_max = f64::NEG_INFINITY;
    for &vi in v {
        if vi < v_min {
            v_min = vi;
        }
        if vi > v_max {
            v_max = vi;
        }
    }

    // f(lo) = m >= target, f(hi) = 0 <= target.
    let mut lo = v_min - 1.0;
    let mut hi = v_max;
    let mut theta = 0.5 * (lo + hi);
    let sum_tol = SIMPLEX_PROJ_TOL * target.max(1.0);

    for iter in 0..SIMPLEX_PROJ_MAX_ITERS {
        let mut sum = 0.0_f64;
        let mut free_count = 0_usize;
        for &vi in v {
            let shifted = vi - theta;
            if shifted >= 1.0 {
                sum += 1.0;
            } else if shifted > 0.0 {
                sum += shifted;
                free_count += 1;
            }
        }

        let diff = sum - target;
        if diff.abs() <= sum_tol {
            break;
        }

        if diff > 0.0 {
            lo = theta;
        } else {
            hi = theta;
        }

        if hi - lo <= 1e-13 * (1.0 + lo.abs() + hi.abs()) {
            theta = 0.5 * (lo + hi);
            break;
        }

        // Safeguarded Newton step on piecewise-linear `f(theta)` with periodic bisection fallback.
        let use_bisect = free_count == 0 || (iter & 3) == 3;
        let next = if use_bisect {
            0.5 * (lo + hi)
        } else {
            let cand = theta + diff / (free_count as f64);
            if cand > lo && cand < hi {
                cand
            } else {
                0.5 * (lo + hi)
            }
        };
        theta = next;
    }

    for (dst, &vi) in out.iter_mut().zip(v.iter()) {
        *dst = (vi - theta).clamp(0.0, 1.0);
    }
}

/// Deterministically rounds continuous capped-simplex weights `x` to exact `k` unique indices,
/// breaking ties by descending normalized score and ascending original index.
fn round_exact_k(x: &[f64], scores: &[f64], cand_idx: &[usize], k: usize) -> Vec<i32> {
    let m = cand_idx.len();
    let mut order: Vec<usize> = (0..m).collect();
    let cmp = |&a: &usize, &b: &usize| -> Ordering {
        x[b].total_cmp(&x[a])
            .then_with(|| scores[b].total_cmp(&scores[a]))
            .then_with(|| cand_idx[a].cmp(&cand_idx[b]))
    };

    if k < m {
        order.select_nth_unstable_by(k, cmp);
        order.truncate(k);
    }
    order.sort_unstable_by(cmp);
    order.into_iter().map(|i| cand_idx[i] as i32).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    fn assert_valid_selection(selected: &[i32], weights: &[f32], expected_len: usize) {
        assert_eq!(
            selected.len(),
            expected_len,
            "selected length must equal expected k"
        );
        let mut seen = HashSet::with_capacity(selected.len());
        for &idx in selected {
            assert!(idx >= 0, "selected index must be non-negative");
            let u = idx as usize;
            assert!(u < weights.len(), "selected index must be in bounds");
            assert!(
                weights[u].is_finite() && weights[u] > 0.0,
                "selected index must have strictly positive finite weight"
            );
            assert!(seen.insert(idx), "selected indices must be unique");
        }
    }

    #[test]
    fn topk_deterministic_descending_and_tie_break() {
        let weights = [0.0, 2.5, 5.0, 2.5, -1.0, 5.0, 1.0];
        let got = choose("topk", &weights, &[], 4);
        assert_eq!(
            got,
            vec![2, 5, 1, 3],
            "topk must sort descending by weight and tie-break by ascending index"
        );
        assert_eq!(
            choose("topk", &weights, &[], 4),
            got,
            "topk must be strictly deterministic"
        );
    }

    #[test]
    fn zero_negative_nan_inf_excluded() {
        let weights = [0.0, -3.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.25, 0.75];
        let xyz = [
            0.0, 0.0, 0.0, // 0
            1.0, 0.0, 0.0, // 1
            0.0, 1.0, 0.0, // 2
            0.0, 0.0, 1.0, // 3
            1.0, 1.0, 0.0, // 4
            0.0, 0.0, 0.0, // 5
            2.0, 0.0, 0.0, // 6
        ];

        let topk = choose("topk", &weights, &[], 5);
        assert_eq!(topk, vec![6, 5], "topk must exclude zero/non-positive/non-finite weights");
        assert_valid_selection(&topk, &weights, 2);

        let dca = choose("dca", &weights, &xyz, 5);
        assert_eq!(dca, vec![6, 5], "dca must exclude zero/non-positive/non-finite weights");
        assert_valid_selection(&dca, &weights, 2);
    }

    #[test]
    fn edge_cases_empty_and_zero_k() {
        assert!(choose("topk", &[], &[], 3).is_empty(), "empty weights must return empty");
        assert!(choose("dca", &[], &[], 3).is_empty(), "empty weights in dca must return empty");
        assert!(choose("topk", &[1.0, 2.0], &[], 0).is_empty(), "k=0 must return empty");
        assert!(
            choose("dca", &[0.0, 0.0], &[0.0; 6], 2).is_empty(),
            "all-zero weights must return empty"
        );
        assert_eq!(
            choose("dca", &[0.5, 2.0, 1.0], &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0], 1),
            vec![1],
            "k=1 in dca must pick highest positive weight"
        );
    }

    #[test]
    fn dca_overlap_diversion_clustered_vs_distant() {
        // Indices 0..4 form a tight cluster with slightly higher weights than distant indices 4..8.
        // With k = 3:
        // - `topk` picks three points from the tight cluster: [0, 1, 2].
        // - `dca` keeps the best point from the cluster (0) and diverts the remaining two picks
        //   to spatially separated points (4..8).
        let weights = [1.24, 1.22, 1.20, 1.18, 1.05, 1.04, 1.03, 1.02];
        let xyz = [
            0.000, 0.000, 0.000, // 0: tight cluster
            0.001, 0.000, 0.000, // 1: tight cluster
            0.000, 0.001, 0.000, // 2: tight cluster
            0.001, 0.001, 0.000, // 3: tight cluster
            1.000, 0.000, 0.000, // 4: distant
            0.000, 1.000, 0.000, // 5: distant
            0.000, 0.000, 1.000, // 6: distant
            1.000, 1.000, 1.000, // 7: distant
        ];

        let topk = choose("topk", &weights, &[], 3);
        assert_eq!(topk, vec![0, 1, 2], "topk should select top-3 inside the tight cluster");

        let dca = choose("dca", &weights, &xyz, 3);
        assert_valid_selection(&dca, &weights, 3);
        let cluster_picks = dca.iter().filter(|&&idx| idx < 4).count();
        let distant_picks = dca.iter().filter(|&&idx| idx >= 4).count();
        assert_eq!(
            cluster_picks, 1,
            "dca must keep the single strongest point from the crowded cluster"
        );
        assert!(
            dca.contains(&0),
            "dca must select the highest-weight representative from the cluster"
        );
        assert_eq!(
            distant_picks, 2,
            "dca must divert the remaining picks to spatially separated regions"
        );
    }

    #[test]
    fn dca_overlap_diversion_exact_ties_in_cluster() {
        // Identical weights inside a tight cluster must still keep 1 representative and divert 2.
        let weights = [1.2, 1.2, 1.2, 1.2, 1.0, 1.0, 1.0, 1.0];
        let xyz = [
            0.0, 0.0, 0.0, // 0
            0.0, 0.0, 0.0, // 1
            0.0, 0.0, 0.0, // 2
            0.0, 0.0, 0.0, // 3
            1.0, 0.0, 0.0, // 4
            0.0, 1.0, 0.0, // 5
            0.0, 0.0, 1.0, // 6
            1.0, 1.0, 1.0, // 7
        ];

        let dca = choose("dca", &weights, &xyz, 3);
        assert_valid_selection(&dca, &weights, 3);
        let cluster_picks = dca.iter().filter(|&&idx| idx < 4).count();
        assert_eq!(
            cluster_picks, 1,
            "dca must not drop or over-pick an exact-tie high-score cluster"
        );
        assert!(dca.contains(&0), "dca must deterministically pick index 0 for the tied cluster");
    }

    #[test]
    fn dca_dominant_cluster_retains_multiple_picks() {
        // When a cluster's normalized score advantage exceeds the overlap penalty, dca should
        // still allocate multiple picks to it rather than imposing a hard 1-per-cell cap.
        let weights = [4.0, 3.9, 3.8, 1.0, 1.0, 1.0, 1.0];
        let xyz = [
            0.000, 0.000, 0.000, // 0
            0.001, 0.000, 0.000, // 1
            0.000, 0.001, 0.000, // 2
            1.000, 0.000, 0.000, // 3
            0.000, 1.000, 0.000, // 4
            0.000, 0.000, 1.000, // 5
            1.000, 1.000, 1.000, // 6
        ];

        let dca = choose("dca", &weights, &xyz, 3);
        assert_valid_selection(&dca, &weights, 3);
        let cluster_picks = dca.iter().filter(|&&idx| idx < 3).count();
        assert!(
            cluster_picks >= 2,
            "strongly dominant cluster should retain multiple picks under soft quadratic overlap"
        );
    }

    #[test]
    fn dca_shifted_grid_catches_cell_boundary_pair() {
        // Build a scene with known unit robust extent [0, 1]^3 so grid0 boundary lies at multiples
        // of cell_size = sqrt(3) / 32. Place a near-tied pair symmetrically across a grid0 cell
        // boundary so grid0 separates them, while half-cell-shifted grid1 groups them together.
        let cell = (3.0_f32).sqrt() / 32.0;
        let boundary = 4.0 * cell;
        let eps = 0.05 * cell;

        let weights = [
            1.15, // 0: just left of grid0 boundary
            1.14, // 1: just right of grid0 boundary (same cell in shifted grid1)
            1.05, // 2: distant
            1.04, // 3: distant
            0.20, 0.20, 0.20, 0.20, // 4..8: corner anchors
        ];
        let xyz = [
            boundary - eps, 0.5, 0.5, // 0
            boundary + eps, 0.5, 0.5, // 1
            0.85, 0.15, 0.15, // 2
            0.15, 0.85, 0.85, // 3
            0.0, 0.0, 0.0, // 4
            1.0, 0.0, 0.0, // 5
            0.0, 1.0, 0.0, // 6
            1.0, 1.0, 1.0, // 7
        ];

        let dca = choose("dca", &weights, &xyz, 2);
        assert_valid_selection(&dca, &weights, 2);
        assert!(
            !(dca.contains(&0) && dca.contains(&1)),
            "half-cell-shifted second grid must penalize pairs straddling a primary cell boundary"
        );
        assert!(
            dca.contains(&0),
            "stronger point of the boundary pair should still be retained"
        );
    }

    #[test]
    fn dca_scale_translation_and_outlier_invariance() {
        let mut weights = vec![1.24, 1.22, 1.20, 1.18, 1.06, 1.05, 1.04, 1.03];
        let mut xyz = vec![
            0.000, 0.000, 0.000,
            0.001, 0.000, 0.000,
            0.000, 0.001, 0.000,
            0.001, 0.001, 0.000,
            1.000, 0.000, 0.000,
            0.000, 1.000, 0.000,
            0.000, 0.000, 1.000,
            1.000, 1.000, 1.000,
        ];
        // Add low-weight background points so 10%–90% quantiles represent the core scene.
        for i in 0..12 {
            weights.push(0.10 + 0.001 * (i as f32));
            let t = (i as f32) / 11.0;
            xyz.extend_from_slice(&[t, 1.0 - t, (t * 0.5) + 0.25]);
        }

        let base = choose("dca", &weights, &xyz, 3);

        // Uniform scale + large translation should preserve identical selection.
        let mut transformed = Vec::with_capacity(xyz.len());
        for p in 0..weights.len() {
            let base = p * 3;
            transformed.push(xyz[base] * 17.5 + 120.0);
            transformed.push(xyz[base + 1] * 17.5 - 45.0);
            transformed.push(xyz[base + 2] * 17.5 + 300.0);
        }
        let moved = choose("dca", &weights, &transformed, 3);
        assert_eq!(
            moved, base,
            "dca selection must be invariant to uniform scaling and translation"
        );

        // Adding a single extreme spatial outlier with tiny weight should not break diversion.
        weights.push(0.01);
        xyz.extend_from_slice(&[1e5, -1e5, 1e5]);
        let with_outlier = choose("dca", &weights, &xyz, 3);
        assert_eq!(
            with_outlier, base,
            "robust scene scale must resist extreme spatial outliers"
        );
    }

    #[test]
    fn dca_degenerate_and_fallback_inputs() {
        let weights = [1.0, 3.0, 2.0, 4.0];

        // Empty xyz with dca safely falls back to topk.
        assert_eq!(
            choose("dca", &weights, &[], 2),
            vec![3, 1],
            "dca with missing xyz must fall back to topk"
        );

        // Coincident xyz: all in one cell, must still return exact k deterministically.
        let same_xyz = [5.0; 12];
        assert_eq!(
            choose("dca", &weights, &same_xyz, 2),
            vec![3, 1],
            "dca with coincident coordinates must return deterministic top-k"
        );

        // Non-finite xyz entries must not produce NaNs or panics.
        let bad_xyz = [
            f32::NAN, 0.0, 0.0,
            1.0, f32::INFINITY, 0.0,
            0.0, 1.0, 0.0,
            0.0, 0.0, 1.0,
        ];
        let got = choose("dca", &weights, &bad_xyz, 2);
        assert_valid_selection(&got, &weights, 2);
    }

    #[test]
    fn capped_simplex_projection_exactness() {
        let v = [2.5, 0.4, -1.0, 0.9, 0.4, 1.8, -0.2, 0.6];
        let mut out = vec![0.0_f64; v.len()];
        for k in 1..v.len() {
            project_capped_simplex(&v, k, &mut out);
            let sum: f64 = out.iter().sum();
            assert!(
                (sum - (k as f64)).abs() <= 1e-7,
                "projected simplex sum must equal k={k}, got {sum}"
            );
            for &x in &out {
                assert!(
                    (0.0..=1.0).contains(&x),
                    "projected coordinates must lie in [0, 1], got {x}"
                );
            }
        }
    }

    #[test]
    fn dca_large_scale_deterministic_smoke() {
        let n = 10_000_usize;
        let k = 1_500_usize;
        let mut weights = vec![0.0_f32; n];
        let mut xyz = vec![0.0_f32; n * 3];

        // Deterministic LCG synthetic scene with mixed zeros and dense clusters.
        let mut state = 0x1234_5678_9abc_def0_u64;
        let mut next_f32 = || -> f32 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 40) as f32) / ((1_u32 << 24) as f32)
        };

        for (i, w) in weights.iter_mut().enumerate() {
            if i % 3 != 0 {
                *w = 0.05 + next_f32();
            }
            let base = i * 3;
            if i < 200 {
                // Dense cluster
                xyz[base] = 0.002 * next_f32();
                xyz[base + 1] = 0.002 * next_f32();
                xyz[base + 2] = 0.002 * next_f32();
            } else {
                xyz[base] = next_f32();
                xyz[base + 1] = next_f32();
                xyz[base + 2] = next_f32();
            }
        }

        let r1 = choose("dca", &weights, &xyz, k);
        let r2 = choose("dca", &weights, &xyz, k);
        assert_valid_selection(&r1, &weights, k);
        assert_eq!(r1, r2, "large-scale dca run must be bit-for-bit deterministic");
    }

    #[test]
    fn dca_score_scale_invariance_and_lower_overlap_objective() {
        let weights = [1.24_f32, 1.22, 1.20, 1.18, 1.05, 1.04, 1.03, 1.02];
        let xyz = [
            0.000_f32, 0.000, 0.000,
            0.001, 0.000, 0.000,
            0.000, 0.001, 0.000,
            0.001, 0.001, 0.000,
            1.000, 0.000, 0.000,
            0.000, 1.000, 0.000,
            0.000, 0.000, 1.000,
            1.000, 1.000, 1.000,
        ];

        let base = choose("dca", &weights, &xyz, 3);
        let tiny: Vec<f32> = weights.iter().map(|&w| w * 1e-6).collect();
        let huge: Vec<f32> = weights.iter().map(|&w| w * 1e6).collect();
        assert_eq!(
            choose("dca", &tiny, &xyz, 3),
            base,
            "mean-normalized dca must be invariant to tiny weight scaling"
        );
        assert_eq!(
            choose("dca", &huge, &xyz, 3),
            base,
            "mean-normalized dca must be invariant to large weight scaling"
        );

        // Verify dca achieves strictly lower binary DC objective than topk on the clustered scene.
        let topk = choose("topk", &weights, &[], 3);
        let (cand_idx, cand_w) = collect_positive(&weights);
        let mean_w = cand_w.iter().sum::<f64>() / (cand_w.len() as f64);
        let scores: Vec<f64> = cand_w.iter().map(|&w| w / mean_w).collect();
        let (origin, scale) = robust_scene_origin_and_scale(&cand_idx, &xyz);
        let inv_cell = 1.0 / (scale * GRID_CELL_FRACTION);
        let g0 = build_shifted_grid(&cand_idx, &xyz, origin, inv_cell, 0.0);
        let g1 = build_shifted_grid(&cand_idx, &xyz, origin, inv_cell, 0.5);

        let eval_obj = |picked: &[i32]| -> f64 {
            let mut x = vec![0.0_f64; cand_idx.len()];
            for &idx in picked {
                x[idx as usize] = 1.0;
            }
            let mut s0 = vec![0.0_f64; g0.num_groups];
            let mut s1 = vec![0.0_f64; g1.num_groups];
            accumulate_group_sums(&x, &g0.group_of, &mut s0);
            accumulate_group_sums(&x, &g1.group_of, &mut s1);
            let lin: f64 = scores.iter().zip(&x).map(|(&s, &xi)| -s * xi).sum();
            let ov: f64 = 0.25
                * OVERLAP_PENALTY_WEIGHT
                * (s0.iter().map(|&v| v * v).sum::<f64>() + s1.iter().map(|&v| v * v).sum::<f64>());
            let integ: f64 = -0.5 * INTEGRALITY_PENALTY_WEIGHT * x.iter().map(|&xi| xi * xi).sum::<f64>();
            lin + ov + integ
        };

        assert!(
            eval_obj(&base) < eval_obj(&topk),
            "dca selection must achieve strictly lower DC objective than topk under cluster overlap"
        );
    }

    #[test]
    fn dca_intermediate_cluster_splits_budget() {
        // Score gap ~0.57 exceeds 1x lambda (0.40) but is below 2x lambda (0.80), so optimal k=3
        // allocates 2 picks to the cluster and diverts the 3rd pick to a distant region.
        let weights = [1.80_f32, 1.79, 1.78, 1.77, 1.00, 1.00, 1.00, 1.00];
        let xyz = [
            0.000_f32, 0.000, 0.000,
            0.001, 0.000, 0.000,
            0.000, 0.001, 0.000,
            0.001, 0.001, 0.000,
            1.000, 0.000, 0.000,
            0.000, 1.000, 0.000,
            0.000, 0.000, 1.000,
            1.000, 1.000, 1.000,
        ];

        let dca = choose("dca", &weights, &xyz, 3);
        assert_valid_selection(&dca, &weights, 3);
        let cluster_picks = dca.iter().filter(|&&idx| idx < 4).count();
        assert_eq!(
            cluster_picks, 2,
            "intermediate-advantage cluster should take 2 picks and divert the 3rd to a distant point"
        );
    }

    fn assert_free_local_optimality(selected: &[i32], weights: &[f32], xyz: &[f32]) {
        let mut seen = HashSet::with_capacity(selected.len());
        for &idx in selected {
            assert!(idx >= 0, "selected index must be non-negative");
            let u = idx as usize;
            assert!(u < weights.len(), "selected index must be in bounds");
            assert!(
                weights[u].is_finite() && weights[u] > 2.0,
                "selected index must have finite weight > 2.0 (positive net gain)"
            );
            assert!(seen.insert(u), "selected indices must be unique");
        }

        let (pos_idx, _) = collect_positive(weights);
        if pos_idx.is_empty() || xyz.len() < weights.len().saturating_mul(3) {
            return;
        }
        let (origin, scale) = robust_scene_origin_and_scale(&pos_idx, xyz);
        let cell_size = if scale > MIN_SCENE_SCALE {
            scale * FREE_GRID_CELL_FRACTION
        } else {
            1.0
        };
        let inv_cell = 1.0 / cell_size;
        let g0 = build_shifted_grid(&pos_idx, xyz, origin, inv_cell, 0.0);
        let g1 = build_shifted_grid(&pos_idx, xyz, origin, inv_cell, 0.5);

        let mut cnt0 = vec![0_u32; g0.num_groups];
        let mut cnt1 = vec![0_u32; g1.num_groups];
        for (i, &orig) in pos_idx.iter().enumerate() {
            if seen.contains(&orig) {
                if g0.group_of[i] != INVALID_GROUP {
                    cnt0[g0.group_of[i] as usize] += 1;
                }
                if g1.group_of[i] != INVALID_GROUP {
                    cnt1[g1.group_of[i] as usize] += 1;
                }
            }
        }

        let half_beta = 0.5 * OVERLAP_PENALTY_WEIGHT;
        for (i, &orig) in pos_idx.iter().enumerate() {
            let net = f64::from(weights[orig]).ln() - PER_SPLIT_COST;
            let is_picked = seen.contains(&orig);
            let n0 = if g0.group_of[i] == INVALID_GROUP {
                0.0
            } else {
                let c = cnt0[g0.group_of[i] as usize];
                f64::from(if is_picked { c - 1 } else { c })
            };
            let n1 = if g1.group_of[i] == INVALID_GROUP {
                0.0
            } else {
                let c = cnt1[g1.group_of[i] as usize];
                f64::from(if is_picked { c - 1 } else { c })
            };
            let marginal = net - half_beta * (n0 + n1);
            if is_picked {
                assert!(
                    marginal > 0.0,
                    "picked index {orig} must have strictly positive marginal gain, got {marginal}"
                );
            } else {
                assert!(
                    marginal <= 0.0,
                    "unpicked index {orig} must have non-positive marginal gain, got {marginal}"
                );
            }
        }
    }

    #[test]
    fn choose_free_empty_excluded_and_no_forced_picks() {
        assert!(choose_free(&[], &[]).is_empty(), "empty weights must return empty");
        let excluded = [0.0_f32, -2.5, f32::NAN, f32::INFINITY, f32::NEG_INFINITY];
        let xyz_excl = [0.0_f32; 15];
        assert!(
            choose_free(&excluded, &xyz_excl).is_empty(),
            "zero/negative/non-finite weights must return empty"
        );

        // Weights <= 2.0 have ln(w) - ln(2) <= 0, so no candidate may be forced.
        let below_or_eq = [0.5_f32, 1.0, 1.5, 1.999, 2.0];
        let xyz = [
            0.0, 0.0, 0.0,
            1.0, 0.0, 0.0,
            0.0, 1.0, 0.0,
            0.0, 0.0, 1.0,
            1.0, 1.0, 1.0,
        ];
        assert!(
            choose_free(&below_or_eq, &xyz).is_empty(),
            "choose_free must not force picks when no candidate has positive net gain"
        );
    }

    #[test]
    fn choose_free_isolated_variable_cardinality_and_tie_break() {
        let weights = [1.5_f32, 2.5, 4.0, 2.5, 2.0, 3.0];
        let xyz = [
            0.0, 0.0, 0.0, // 0: below 2.0
            1.0, 0.0, 0.0, // 1: isolated, > 2.0
            0.0, 1.0, 0.0, // 2: isolated, > 2.0
            0.0, 0.0, 1.0, // 3: isolated, > 2.0 (tie with 1)
            1.0, 1.0, 0.0, // 4: exactly 2.0 -> excluded
            1.0, 1.0, 1.0, // 5: isolated, > 2.0
        ];
        let got = choose_free(&weights, &xyz);
        assert_eq!(
            got,
            vec![2, 5, 1, 3],
            "isolated candidates above threshold must all be selected in deterministic order"
        );
        assert_free_local_optimality(&got, &weights, &xyz);
    }

    #[test]
    fn choose_free_cluster_suppression_and_dominant_multi_pick() {
        // Tight cluster at origin + distant anchors so robust diagonal is sqrt(3).
        // Moderate weights 2.50..2.47: net_gain ~ 0.223 < beta (0.40) => only 1 pick in cluster.
        let mod_weights = [2.50_f32, 2.49, 2.48, 2.47, 0.2, 0.2, 0.2, 0.2];
        let xyz = [
            0.000_f32, 0.000, 0.000, // 0
            0.001, 0.000, 0.000, // 1
            0.000, 0.001, 0.000, // 2
            0.001, 0.001, 0.000, // 3
            1.000, 0.000, 0.000, // 4
            0.000, 1.000, 0.000, // 5
            0.000, 0.000, 1.000, // 6
            1.000, 1.000, 1.000, // 7
        ];
        let got_mod = choose_free(&mod_weights, &xyz);
        assert_eq!(
            got_mod,
            vec![0],
            "moderate-weight tight cluster should pick only its strongest representative"
        );
        assert_free_local_optimality(&got_mod, &mod_weights, &xyz);

        // Dominant weights 4.00..3.97: net_gain ~ 0.693 in (0.40, 0.80) => exactly 2 picks.
        let dom_weights = [4.00_f32, 3.99, 3.98, 3.97, 0.2, 0.2, 0.2, 0.2];
        let got_dom = choose_free(&dom_weights, &xyz);
        assert_eq!(
            got_dom,
            vec![0, 1],
            "dominant tight cluster with net_gain in (beta, 2*beta) should pick exactly 2"
        );
        assert_free_local_optimality(&got_dom, &dom_weights, &xyz);
    }

    #[test]
    fn choose_free_shifted_grid_cell_64_boundary() {
        // 8 points spanning [0, 1]^3 => trim = 8 / 10 = 0 => robust_diag = sqrt(3),
        // cell_size = sqrt(3) / 64.
        let cell = (3.0_f32).sqrt() / 64.0;
        let boundary = 4.0 * cell;
        let eps = 0.05 * cell;

        // Pair (0, 1) straddles a grid0 boundary (same cell in shifted grid1 -> penalty 0.20).
        // With weights 2.30, 2.28 (net_gain ~ 0.14 < 0.20), only 0 should be picked.
        // Pair (2, 3) is separated by 1.5 * cell (< diag/32, > diag/64), so under /64 both
        // grids separate them and both 2 and 3 must be picked.
        let weights = [2.30_f32, 2.28, 2.30, 2.28, 0.2, 0.2, 0.2, 0.2];
        let xyz = [
            boundary - eps, 0.5, 0.5, // 0
            boundary + eps, 0.5, 0.5, // 1
            0.50, 0.2, 0.2, // 2
            0.50 + 1.5 * cell, 0.2, 0.2, // 3
            0.0, 0.0, 0.0, // 4
            1.0, 0.0, 0.0, // 5
            0.0, 1.0, 0.0, // 6
            1.0, 1.0, 1.0, // 7
        ];

        let got = choose_free(&weights, &xyz);
        assert!(got.contains(&0), "stronger point of boundary pair must be picked");
        assert!(
            !got.contains(&1),
            "shifted grid1 must suppress second point straddling a diag/64 grid0 boundary"
        );
        assert!(
            got.contains(&2) && got.contains(&3),
            "points 1.5 * (diag/64) apart must both be picked under diag/64 grid resolution"
        );
        assert_free_local_optimality(&got, &weights, &xyz);
    }

    #[test]
    fn choose_free_chain_beats_greedy_and_positive_marginals() {
        // 3-point chain A(0) - B(1) - C(2) where B overlaps A in grid1 and C in grid0 (0.20 each),
        // while A and C do not overlap. net_gain(B) = 0.35, net_gain(A) = net_gain(C) = 0.30.
        // Optimal binary set is {A, C} (gain 0.60 > 0.35), beating greedy {B}.
        let cell = (3.0_f32).sqrt() / 64.0;
        let weights = [2.70_f32, 2.84, 2.70, 0.1, 0.1, 0.1, 0.1];
        let xyz = [
            3.7 * cell, 0.5, 0.5, // 0 (A): grid0=3, grid1=4
            4.2 * cell, 0.5, 0.5, // 1 (B): grid0=4, grid1=4
            4.7 * cell, 0.5, 0.5, // 2 (C): grid0=4, grid1=5
            0.0, 0.0, 0.0, // 3
            1.0, 0.0, 0.0, // 4
            0.0, 1.0, 0.0, // 5
            1.0, 1.0, 1.0, // 6
        ];

        let got = choose_free(&weights, &xyz);
        assert_eq!(
            got,
            vec![0, 2],
            "box DCA should choose {{A, C}} over greedy {{B}} on overlapping shifted-grid chain"
        );
        assert_free_local_optimality(&got, &weights, &xyz);
    }

    #[test]
    fn choose_free_scale_translation_outlier_and_degenerate_inputs() {
        let mut weights = vec![2.50_f32, 2.48, 2.46, 3.20, 2.60, 0.2, 0.2, 0.2];
        let mut xyz = vec![
            0.000_f32, 0.000, 0.000,
            0.001, 0.000, 0.000,
            0.000, 0.001, 0.000,
            1.000, 0.000, 0.000,
            0.000, 1.000, 0.000,
            0.000, 0.000, 1.000,
            1.000, 1.000, 1.000,
            0.500, 0.500, 0.500,
        ];
        for i in 0..12 {
            weights.push(0.10 + 0.001 * (i as f32));
            let t = (i as f32) / 11.0;
            xyz.extend_from_slice(&[t, 1.0 - t, t * 0.5 + 0.25]);
        }

        let base = choose_free(&weights, &xyz);
        assert_free_local_optimality(&base, &weights, &xyz);

        let mut transformed = Vec::with_capacity(xyz.len());
        for p in 0..weights.len() {
            let b = p * 3;
            transformed.push(xyz[b] * 13.0 + 75.0);
            transformed.push(xyz[b + 1] * 13.0 - 40.0);
            transformed.push(xyz[b + 2] * 13.0 + 210.0);
        }
        assert_eq!(
            choose_free(&weights, &transformed),
            base,
            "choose_free must be invariant to uniform scaling and translation"
        );

        weights.push(0.05);
        xyz.extend_from_slice(&[1e5, -1e5, 1e5]);
        assert_eq!(
            choose_free(&weights, &xyz),
            base,
            "choose_free robust scale must resist extreme spatial outliers"
        );

        // Missing xyz falls back to all positive-net-gain candidates in descending order.
        let simple_w = [1.5_f32, 3.0, 2.0, 4.0];
        assert_eq!(choose_free(&simple_w, &[]), vec![3, 1]);

        // Coincident xyz with weights [2.5, 2.5, 2.5] picks exactly index 0.
        let coinc_w = [2.5_f32, 2.5, 2.5];
        assert_eq!(choose_free(&coinc_w, &[5.0_f32; 9]), vec![0]);

        // Non-finite xyz must not panic or produce NaNs.
        let bad_xyz = [
            f32::NAN, 0.0, 0.0,
            1.0, f32::INFINITY, 0.0,
            0.0, 1.0, 0.0,
            0.0, 0.0, 1.0,
        ];
        let got_bad = choose_free(&simple_w, &bad_xyz);
        assert_eq!(got_bad, vec![3, 1]);
    }

    #[test]
    fn choose_free_large_scale_deterministic_smoke() {
        let n = 5_000_usize;
        let mut weights = vec![0.0_f32; n];
        let mut xyz = vec![0.0_f32; n * 3];

        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next_f32 = || -> f32 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 40) as f32) / ((1_u32 << 24) as f32)
        };

        for (i, w) in weights.iter_mut().enumerate() {
            if i % 4 != 0 {
                *w = 0.5 + 3.5 * next_f32();
            }
            let base = i * 3;
            if i < 150 {
                xyz[base] = 0.002 * next_f32();
                xyz[base + 1] = 0.002 * next_f32();
                xyz[base + 2] = 0.002 * next_f32();
            } else {
                xyz[base] = next_f32();
                xyz[base + 1] = next_f32();
                xyz[base + 2] = next_f32();
            }
        }

        let r1 = choose_free(&weights, &xyz);
        let r2 = choose_free(&weights, &xyz);
        assert_eq!(r1, r2, "choose_free must be bit-for-bit deterministic");
        assert!(!r1.is_empty(), "synthetic scene with weights up to 4.0 must select candidates");
        assert_free_local_optimality(&r1, &weights, &xyz);
    }
}
