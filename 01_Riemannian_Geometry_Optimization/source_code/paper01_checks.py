"""Small deterministic numerical checks for Paper 01. Run with Python and NumPy.
E1 stores every iterate, E2 one terminal record per fit, E3 every iterate.
Trial counts include infeasible proposals. No external input or model files.
"""
import csv
from pathlib import Path
import numpy as np

METHODS = ("Euclidean", "Shannon", "Burg")
LOSSES = ("quadratic", "KL(x,b)", "KL(b,x)")
POTENTIAL = dict(zip(METHODS, ("quadratic", "KL(x,b)", "Burg")))


def divergence(loss, y, x):
    """Bregman remainder of the selected loss, independent of affine terms."""
    d = y - x
    if loss == "quadratic":
        return 0.5 * (d @ d)
    r = d / x
    if loss == "KL(x,b)":
        return x @ ((1 + r) * np.log1p(r) - r)
    if loss == "Burg":
        return np.sum(r - np.log1p(r))
    raise ValueError(loss)


def objective(loss, x, b):
    if loss == "KL(b,x)":
        return divergence("KL(x,b)", b, x)
    return divergence(loss, x, b)


def trajectory(loss, method, b, start, cap, A=None):
    # A=None is the identity. For the coupled case b=A@target.
    def project(u):
        return u if A is None else A @ u

    x = start.copy()
    f0 = objective(loss, project(x), b)
    value = f0
    trials = 0
    eta = 0.
    for k in range(2501):
        yield k, trials, eta, x, value / f0
        if value <= 1e-8 * f0:
            return
        if k == 2500:
            raise RuntimeError("Reached iteration limit")
        z = project(x)
        if loss == "quadratic":
            p = z - b
        elif loss == "KL(x,b)":
            p = np.log(z / b)
        else:
            p = 1 - b / z
        if A is not None:
            p = A.T @ p
        for j in range(50):
            eta = cap * 2.**(-j)
            trials += 1
            if method == "Euclidean":
                y = x - eta * p
            elif method == "Shannon":
                y = x * np.exp(-eta * p)
            else:
                denom = 1 / x + eta * p
                if np.any(denom <= 0):
                    continue
                y = 1 / denom
            # Exact separable constraint on the primal subproblem.
            y = np.maximum(y, 1/16)
            # Evaluate both Bregman remainders directly, without differencing losses.
            w = project(y)
            if loss == "KL(b,x)":
                r = (w - z) / z
                df = b @ (r - np.log1p(r))
            else:
                df = divergence(loss, w, z)
            dh = divergence(POTENTIAL[method], y, x)
            if eta * df <= 0.8 * dh:
                new_value = objective(loss, w, b)
                assert 0 <= new_value < value
                value, x = new_value, y
                break
        else:
            raise RuntimeError("Backtracking failed")


def curvature():
    x0 = np.array([1.0, 1.0], dtype=float)
    A = np.array([[2.0, 1.0], [1.0, 2.0]], dtype=float)
    B = np.diag([9.0, 3.0]).astype(float)
    a_norm0 = float(np.sqrt(x0 @ (A @ x0)))

    methods = [
        ("t=0", 0.0),
        ("t=0.5", 0.5),
        ("t=0.9", 0.9),
        ("t=1", 1.0),
    ]

    rows = []
    for method, t in methods:
        P = t * B
        lhs = A + B - P
        rhs = B - P
        iteration_matrix = np.linalg.solve(lhs, rhs)
        spectral_radius = float(np.max(np.abs(np.linalg.eigvals(iteration_matrix))))

        x = x0.copy()
        converged = False
        for step in range(501):
            rel_a_norm = float(np.sqrt(max(float(x @ (A @ x)), 0.0))) / a_norm0
            rows.append(
                (
                    method,
                    int(step),
                    float(x[0]),
                    float(x[1]),
                    float(rel_a_norm),
                    spectral_radius,
                )
            )
            if rel_a_norm <= 1e-8:
                converged = True
                break
            if step < 500:
                x = np.linalg.solve(lhs, rhs @ x)

        assert converged, f"{method} did not converge within 500 steps"

    return rows


def run():
    rows = []
    for method in METHODS:
        for k, trials, eta, x, gap in trajectory(
                "quadratic", method, np.array([.25, 2.]), np.array([.70, 1.60]), 1.):
            rows.append(("E1", "quadratic", method, 0, 1., k, trials, eta, *x, gap, ""))
        print("E1", method, k, trials, gap)

    b = 2.**np.linspace(-2., 2., 16)
    ratios = 2.**np.linspace(-1., 1., 16)
    for op, A in (("I", None), ("mix", (3*np.eye(16) + np.roll(np.eye(16), 1, axis=0))/4)):
        obs = b if A is None else A @ b
        for cap in (1., .75):
            for loss in LOSSES:
                for method in METHODS:
                    counts = []
                    for i in range(16):
                        x0 = b * np.roll(ratios, i)
                        for terminal in trajectory(loss, method, obs, x0, cap, A):
                            pass
                        k, trials, eta, x, gap = terminal
                        rows.append(("E2-"+op, loss, method, i, cap, k, trials, eta, "", "", gap, ""))
                        counts.append((k, trials))
                    print("E2-"+op, cap, loss, method, np.median(counts, axis=0),
                          np.min(counts, axis=0), np.max(counts, axis=0))

    for method, k, x, y, gap, rho in curvature():
        rows.append(("E3", "quadratic-A", method, 0, "", k, "", "", x, y, gap, rho))
        if gap <= 1e-8:
            print("E3", method, k, gap, rho)
    out = Path(__file__).resolve().parents[1] / "results" / "paper01_checks.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("experiment", "objective", "method", "shift", "cap", "step",
                         "trials", "last_eta", "x1", "x2", "relative_gap_or_A_norm", "rho"))
        writer.writerows(rows)


if __name__ == "__main__":
    run()

