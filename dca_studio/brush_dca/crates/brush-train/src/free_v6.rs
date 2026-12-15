//! Projected V6 steps for DCA Free's fixed shifted-grid box subproblems.

use super::{
    FREE_CD_INNER_ITERS, FREE_DCA_OUTER_ITERS, INNER_CONV_TOL, INTEGRALITY_PENALTY_WEIGHT,
    INVALID_GROUP, OUTER_CONV_TOL, OVERLAP_PENALTY_WEIGHT, SpatialGrid, accumulate_group_sums,
    group_val,
};

const HALF_BETA: f64 = 0.5 * OVERLAP_PENALTY_WEIGHT;
const QUARTER_BETA: f64 = 0.25 * OVERLAP_PENALTY_WEIGHT;
const MIN_SECANT_DENOM: f64 = 1e-18;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct FreeV6Stats {
    pub outer_steps: u64,
    pub accepted_steps: u64,
    pub secant_steps: u64,
    pub inertial_steps: u64,
    pub restarts: u64,
}

struct Quadratic<'a> {
    grids: [&'a SpatialGrid; 2],
    sums: [Vec<f64>; 2],
    diagonal: Vec<f64>,
    inverse_diagonal: Vec<f64>,
}

impl<'a> Quadratic<'a> {
    fn new(grids: [&'a SpatialGrid; 2], len: usize) -> Self {
        let mut sums = grids.map(|grid| vec![0.0; grid.num_groups]);
        for (grid, sizes) in grids.iter().zip(sums.iter_mut()) {
            for &group in &grid.group_of {
                if group != INVALID_GROUP {
                    sizes[group as usize] += 1.0;
                }
            }
        }

        // Each Hessian row sums the occupancies of the two cells containing the
        // candidate. This positive diagonal majorizes the group Hessian by Cauchy-Schwarz.
        let diagonal: Vec<f64> = (0..len)
            .map(|i| {
                let cell_rows = group_val(&sums[0], grids[0].group_of[i])
                    + group_val(&sums[1], grids[1].group_of[i]);
                HALF_BETA * cell_rows.max(1.0)
            })
            .collect();
        let inverse_diagonal = diagonal.iter().map(|value| value.recip()).collect();
        Self {
            grids,
            sums,
            diagonal,
            inverse_diagonal,
        }
    }

    fn update_sums(&mut self, point: &[f64]) {
        for (grid, sums) in self.grids.iter().zip(self.sums.iter_mut()) {
            accumulate_group_sums(point, &grid.group_of, sums);
        }
    }

    fn value(&mut self, point: &[f64], rhs: &[f64]) -> f64 {
        self.update_sums(point);
        let squared_sums = self.sums.iter().flatten().map(|sum| sum * sum).sum::<f64>();
        let linear = point.iter().zip(rhs).map(|(x, b)| x * b).sum::<f64>();
        QUARTER_BETA * squared_sums - linear
    }

    fn gradient(&mut self, point: &[f64], rhs: &[f64], gradient: &mut [f64]) {
        self.update_sums(point);
        for i in 0..point.len() {
            let local_sums = group_val(&self.sums[0], self.grids[0].group_of[i])
                + group_val(&self.sums[1], self.grids[1].group_of[i]);
            gradient[i] = HALF_BETA * local_sums - rhs[i];
        }
    }

    fn secant_ratio(
        &self,
        y: &[f64],
        gradient: &[f64],
        previous_y: &[f64],
        previous_gradient: &[f64],
    ) -> Option<f64> {
        let mut numerator = 0.0;
        let mut denominator = 0.0;
        for i in 0..y.len() {
            let dy = y[i] - previous_y[i];
            numerator += (gradient[i] - previous_gradient[i]) * dy;
            denominator += self.diagonal[i] * dy * dy;
        }
        if numerator.is_finite() && denominator.is_finite() && denominator > MIN_SECANT_DENOM {
            Some((numerator / denominator).clamp(-1.0, 1.0))
        } else {
            None
        }
    }
}

pub(super) fn solve(
    net_gain: &[f64],
    grid0: &SpatialGrid,
    grid1: &SpatialGrid,
) -> (Vec<f64>, FreeV6Stats) {
    let m = net_gain.len();
    let mut stats = FreeV6Stats::default();
    // The diagonal and its reciprocal depend only on the fixed candidate grid.
    let mut quadratic = Quadratic::new([grid0, grid1], m);
    let mut x = vec![0.0; m];
    let mut outer_x = vec![0.0; m];
    let mut rhs = vec![0.0; m];
    let mut y = vec![0.0; m];
    let mut gradient = vec![0.0; m];
    let mut previous_y = vec![0.0; m];
    let mut previous_gradient = vec![0.0; m];
    let mut next_x = vec![0.0; m];

    for outer in 0..FREE_DCA_OUTER_ITERS {
        stats.outer_steps += 1;
        outer_x.copy_from_slice(&x);
        for i in 0..m {
            let membership = f64::from(
                u8::from(grid0.group_of[i] != INVALID_GROUP)
                    + u8::from(grid1.group_of[i] != INVALID_GROUP),
            );
            let linearization = if outer == 0 { 0.5 } else { x[i] };
            rhs[i] = net_gain[i]
                + QUARTER_BETA * membership
                + INTEGRALITY_PENALTY_WEIGHT * (linearization - 0.5);
        }

        // Reuse Q across outer iterations, with fresh gradient history for each surrogate.
        let mut current_value = quadratic.value(&x, &rhs);
        y.copy_from_slice(&x);
        let mut accelerated = false;
        let mut history_len = 0;
        for _ in 0..FREE_CD_INNER_ITERS {
            let (next_value, step_norm) = loop {
                quadratic.gradient(&y, &rhs, &mut gradient);
                let mut step_norm = 0.0_f64;
                for i in 0..m {
                    // Projection under a positive diagonal metric is coordinate-wise clipping.
                    next_x[i] =
                        (y[i] - gradient[i] * quadratic.inverse_diagonal[i]).clamp(0.0, 1.0);
                    step_norm = step_norm.max((next_x[i] - x[i]).abs());
                }
                let trial_value = quadratic.value(&next_x, &rhs);
                if !accelerated || (trial_value <= current_value && step_norm > INNER_CONV_TOL) {
                    break (trial_value, step_norm);
                }

                // Retry from the last feasible iterate with cleared V6 history.
                stats.restarts += 1;
                accelerated = false;
                history_len = 0;
                y.copy_from_slice(&x);
            };
            if !next_value.is_finite() || next_value > current_value || step_norm <= INNER_CONV_TOL
            {
                break;
            }
            stats.accepted_steps += 1;
            stats.inertial_steps += u64::from(accelerated);

            let ratio = if history_len > 0 {
                quadratic.secant_ratio(&y, &gradient, &previous_y, &previous_gradient)
            } else {
                None
            };
            stats.secant_steps += u64::from(ratio.is_some());
            let theta = 0.5 * (1.0 - ratio.unwrap_or(0.0));
            let a = 3.0 / (history_len as f64 + 4.0);
            previous_y.copy_from_slice(&y);
            previous_gradient.copy_from_slice(&gradient);
            history_len += 1;

            accelerated = false;
            for i in 0..m {
                // Use the realized projected displacement for the V6 correction at box bounds.
                let displacement = y[i] - next_x[i];
                let momentum = (1.0 - a) * (next_x[i] - x[i]);
                y[i] = (next_x[i] + momentum - a * theta * displacement).clamp(0.0, 1.0);
                accelerated |= y[i] != next_x[i];
            }
            std::mem::swap(&mut x, &mut next_x);
            current_value = next_value;
        }

        if outer > 0
            && x.iter()
                .zip(&outer_x)
                .all(|(new, old)| (new - old).abs() <= OUTER_CONV_TOL)
        {
            break;
        }
    }

    (x, stats)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid(group_of: Vec<u32>, num_groups: usize) -> SpatialGrid {
        SpatialGrid {
            group_of,
            num_groups,
            max_cell_size: 0,
        }
    }

    #[test]
    fn uses_fixed_grid_curvature_deterministically() {
        let first = grid(vec![0, 0, 1, 1, INVALID_GROUP], 2);
        let second = grid(vec![0, 1, 1, 1, INVALID_GROUP], 2);
        let gains = [0.42, 0.33, 0.29, 0.18, 0.20];
        let (x, stats) = solve(&gains, &first, &second);
        assert_eq!((x.clone(), stats), solve(&gains, &first, &second));
        assert!(x.iter().all(|xi| (0.0..=1.0).contains(xi)));
        assert!(stats.accepted_steps > 0, "{stats:?}");
        assert!(stats.inertial_steps > 0, "{stats:?}");
        assert!(stats.secant_steps > 0, "{stats:?}");

        let mut quadratic = Quadratic::new([&first, &second], gains.len());
        let rhs = [0.62, 0.53, 0.49, 0.38, 0.20];
        let y0 = [0.1, 0.2, 0.0, 0.3, 0.4];
        let y1 = [0.2, 0.1, 0.05, 0.3, 0.4];
        let mut p0 = [0.0; 5];
        let mut p1 = [0.0; 5];
        quadratic.gradient(&y0, &rhs, &mut p0);
        quadratic.gradient(&y1, &rhs, &mut p1);
        let ratio = quadratic.secant_ratio(&y1, &p1, &y0, &p0).unwrap();
        assert!((ratio - 6.0 / 37.0).abs() < 1e-12, "{ratio}");
        assert_eq!(quadratic.secant_ratio(&y0, &p0, &y0, &p0), None);
    }

    #[test]
    fn retries_stalled_inertial_trial() {
        let first = grid(vec![0, 1], 2);
        let second = grid(vec![0, 1], 2);
        let gains = [0.01, 0.07];
        let (x, stats) = solve(&gains, &first, &second);
        assert!(stats.restarts > 0, "{stats:?}");
        assert!((x[0] - 0.6).abs() < 0.011, "{x:?}");
        assert_eq!(x[1], 1.0);
    }
}
