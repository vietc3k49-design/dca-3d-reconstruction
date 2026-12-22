import Std

/- Algebraic checks for the 214-page thesis. All variable scalar expressions
   are over exact rationals. Geometric and analytical premises are explicit. -/
namespace ThesisLeanAudit

-- PDF p. 19 and p. 85: algebraic consequence of majorization and acceptance.
theorem accepted_model_descent (current next model penalty : Rat)
    (majorizes : next + penalty ≤ model) (accepted : model ≤ current) :
    penalty ≤ current - next := by
  grind

-- Bài 02, §5.3: the exact unconstrained DC step cancels the two
-- linear terms in D_G(x,y) + D_H(y,x).
theorem bregman_linear_terms_cancel (gx gy hx hy pg ph x y : Rat)
    (optimality : pg = ph) :
    gx - gy - pg * (x-y) + (hy - hx - ph * (y-x)) =
      (gx - hx) - (gy - hy) := by
  grind

-- PDF p. 19: the lower bound for the Hessian is strictly positive.
theorem positive_curvature_margin (m damping curvature lip : Rat)
    (h : lip < m + damping * curvature) :
    0 < m - lip + damping * curvature := by
  grind

-- PDF p. 53: order of lambda/(1+lambda) after multiplication by its
-- positive denominators. The spectral formula is a premise of this check.
theorem quadratic_factor_cross_product (a b : Rat) (hab : a < b) :
    a * (1 + b) < b * (1 + a) := by
  grind

-- PDF p. 57, Table 3. Here a/b = 1-t. Using the explicit adjugate of
-- b*A + a*B keeps both coordinates and their common denominator exact.
private def iterateQuadratic (a b : Int) : Nat → Int × Int × Int
  | 0 => (1, 1, 1)
  | k + 1 =>
    let (u, v, denom) := iterateQuadratic a b k
    let diagonal1 := 2*b + 9*a
    let diagonal2 := 2*b + 3*a
    (diagonal2 * 9*a*u - 3*a*b*v,
      diagonal1 * 3*a*v - 9*a*b*u,
      (diagonal1*diagonal2 - b*b) * denom)

private def withinNormThreshold (a b : Int) (k : Nat) : Bool :=
  let (u, v, denom) := iterateQuadratic a b k
  -- Compare the squared relative A-norm with 10^(-16).
  decide (10^16 * (2*u*u + 2*u*v + 2*v*v) ≤ 6*denom*denom)

set_option maxRecDepth 4096 in
theorem table3_stopping_brackets :
    [(withinNormThreshold 1 1 123, withinNormThreshold 1 1 124),
      (withinNormThreshold 1 2 66, withinNormThreshold 1 2 67),
      (withinNormThreshold 1 10 18, withinNormThreshold 1 10 19),
      (withinNormThreshold 0 1 0, withinNormThreshold 0 1 1)] =
      List.replicate 4 (false, true) := by
  decide +kernel

-- PDF p. 80: the two convexity inequalities in the V5 Lyapunov proof
-- give the claimed coefficients once the squared norm is expanded.
theorem v5_energy_coefficients (k s e eNext a b pSquared : Rat)
    (hk : 0 ≤ k) (hs : 0 ≤ s) (ha : eNext ≤ a) (hb : eNext - e ≤ b) :
    2*s*((k+6)*(k+3)*eNext - (k+5)*(k+2)*e)
      - 2*s*(k+6)*(2*a + (k+1)*b - 3*s*pSquared)
      - s^2*(k+6)^2*pSquared ≤ -8*s*e - s^2*k*(k+6)*pSquared := by
  have hk1 : 0 ≤ k + 1 := by grind
  have hk6 : 0 ≤ k + 6 := by grind
  have ha' : 0 ≤ a - eNext := by grind
  have hb' : 0 ≤ b - (eNext - e) := by grind
  have h : 0 ≤ 2*s*(k+6)*(2*(a-eNext) + (k+1)*(b-(eNext-e))) := by
    have h1 := Rat.mul_nonneg hk1 hb'
    have h2 : 0 ≤ 2*(a-eNext) + (k+1)*(b-(eNext-e)) := by grind
    have h3 : 0 ≤ (2 : Rat) * s := by grind
    exact Rat.mul_nonneg (Rat.mul_nonneg h3 hk6) h2
  grind

-- PDF p. 21: sign of the numerator in the derivative of B, given the
-- trigonometric facts 0 ≤ sin(u) ≤ u and 0 ≤ cos(u) used in the proof.
theorem log_support_derivative_numerator (u s c : Rat)
    (hs : 0 ≤ s) (hu : s ≤ u) (hc : 0 ≤ c) :
    0 ≤ u * (1 + c * c) - 2 * s * c := by
  have h₁ : 0 ≤ (u - s) * (1 + c * c) := by
    apply Rat.mul_nonneg
    · grind
    · have : 0 ≤ c * c := Rat.mul_nonneg hc hc
      grind
  have h₂ : 0 ≤ s * ((1 - c) * (1 - c)) := by
    apply Rat.mul_nonneg hs
    rcases (Rat.le_total (a := 0) (b := 1 - c)) with h | h
    · exact Rat.mul_nonneg h h
    · have hneg : 0 ≤ -(1 - c) := by grind
      have hsq := Rat.mul_nonneg hneg hneg
      grind
  grind

-- PDF pp. 145, 182: scalar contractions of the QP variational inequality.
theorem qp_descent_from_variational_inequality (gradientTerm curvatureTerm : Rat)
    (zeroIsFeasible : 0 ≤ -gradientTerm - curvatureTerm) :
    gradientTerm ≤ -curvatureTerm ∧
      gradientTerm + curvatureTerm / 2 ≤ -curvatureTerm / 2 := by
  grind

-- PDF p. 203: the algebraic DC splitting of one edge term.
theorem edge_dc_identity (q z : Rat) :
    (1 - z) * q = ((q + 1 - z)^2 - q^2 - (1 - z)^2) / 2 := by
  grind

-- PDF p. 203: numerator of 1 - phi'' after multiplying by the positive
-- denominator. The derivative formula itself is an analytical premise.
theorem cauchy_curvature_numerator (t : Rat) :
    (1 + t^2)^2 - (1 - t^2) = t^2 * (3 + t^2) := by
  grind

-- Counterexample illustrating the explicit majorization condition on
-- pp. 146 and 183. For f(x)=2*x^2 at x=1, g=4 and Q=1, the QP
-- minimizer d=-4 reduces its model and increases the objective.
theorem positive_qp_does_not_imply_nonlinear_descent :
    let x : Rat := 1
    let d : Rat := -4
    let q : Rat := 1
    let g : Rat := 4
    0 < q ∧ g + q * d = 0 ∧ g * d + q * d^2 / 2 < 0 ∧
      2 * x^2 < 2 * (x + d)^2 := by
  grind

-- PDF pp. 3–4 and the accompanying protocol. Arithmetic only.
theorem experiment_totals :
    24 * 6 * 2 * 3 = (864 : Nat) ∧
    24 + 22 + 24 + 24 + 1 + 0 = (95 : Nat) := by
  decide

-- Destination article numbers inspected in the PDF annotations on pp. 36–38.
-- Figures use the old order for their labels and the new order for their links.
theorem figure_links_mismatch :
    List.zipWith (fun actual expected : Nat => actual != expected)
      [2, 1, 7, 8, 2, 3, 1, 7, 9, 4, 6, 5]
      [4, 3, 3, 4, 4, 5, 3, 3, 2, 8, 7, 9] =
      List.replicate 12 true := by
  decide

end ThesisLeanAudit
