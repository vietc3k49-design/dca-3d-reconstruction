"""Paired smooth-convex benchmark for V8.1-SR and A-RDCA."""

import argparse
import csv
from dataclasses import dataclass
from math import sqrt
from pathlib import Path
from time import perf_counter_ns

import numpy as np


TARGETS = (1e-3, 1e-4, 1e-6)
V8_TABLE = {
    "Q10": (5, 7, 11), "Q100": (12, 18, 33.5), "Q1000": (20.5, 40, 77),
    "RotQ1000": (23, 41.5, 88), "Q200-1000": (26, 45.5, 102.5),
    "Two-level": (1, 2, 2), "Spike": (2, 2, 2), "Logcosh": (20, 27, 46),
    "Local": (2, 3.5, 6), "Flat": (5, 7, 13),
}


@dataclass(frozen=True)
class Problem:
    name: str
    eigenvalues: np.ndarray
    hessian: np.ndarray | None = None

    def value(self, x):
        if self.hessian is not None:
            return 0.5 * float(x @ (self.hessian @ x))
        if self.name == "Logcosh":
            return 0.005 * float(x @ x) + float(
                (self.eigenvalues - 0.01) @ (np.logaddexp(x, -x) - np.log(2.0))
            )
        if self.name in ("Local", "Flat"):
            scale = 0.25 if self.name == "Local" else 1.0
            # Rationalize sqrt(1 + (x / scale)**2) - 1 near the optimum.
            phi = 0.5 * (x * (x / scale) / (np.hypot(1.0, x / scale) + 1.0)) ** 2
            if self.name == "Local":
                return 0.005 * float(x @ x) + 0.99 * float(phi.sum())
            return float(self.eigenvalues @ phi)
        return 0.5 * float(x @ (self.eigenvalues * x))

    def gradient(self, x):
        if self.hessian is not None:
            return self.hessian @ x
        if self.name == "Logcosh":
            return 0.01 * x + (self.eigenvalues - 0.01) * np.tanh(x)
        if self.name == "Local":
            return 0.01 * x + 0.99 * x * (1.0 - 1.0 / np.hypot(1.0, x / 0.25))
        if self.name == "Flat":
            return self.eigenvalues * x * (1.0 - 1.0 / np.hypot(1.0, x))
        return self.eigenvalues * x


def build_problems():
    problems = [Problem(f"Q{condition}", np.geomspace(1.0, 1.0 / condition, 50))
                for condition in (10, 100, 1000)]
    for name, dimension, seed in (("RotQ1000", 50, 801), ("Q200-1000", 200, 802)):
        matrix = np.random.default_rng(seed).standard_normal((dimension, dimension))
        rotation, triangular = np.linalg.qr(matrix)
        rotation *= np.sign(np.diag(triangular))
        spectrum = np.geomspace(1.0, 0.001, dimension)
        hessian = (rotation * spectrum) @ rotation.T
        problems.append(Problem(name, spectrum, hessian))
    problems += [Problem("Two-level", np.repeat([0.001, 1.0], [25, 25])),
                 Problem("Spike", np.repeat([0.001, 1.0], [49, 1]))]
    problems += [Problem(name, np.geomspace(1.0, 0.01, 50))
                 for name in ("Logcosh", "Local", "Flat")]
    return problems


class ValueOracle:
    def __init__(self, problem):
        self.problem = problem
        self.calls = 0
        self.orthogonal_probes = 0

    def __call__(self, x):
        self.calls += 1
        return self.problem.value(x)


def subspace_trial(value, y, p, p2, fy, fref, memory, spectral_start):
    ell = float(np.clip(2.0 * (fref - fy + p2) / p2, 0.0, 1.0))
    if not memory:
        trial = y - p / max(1e-6, ell)
        ftrial = value(trial)
        q = spectral_start
        while q < 1.0:
            candidate = y - p / q
            fcandidate = value(candidate)
            if fcandidate <= fref and fy - fcandidate >= p2 / (2.0 * q):
                if fcandidate < ftrial:
                    return candidate, fcandidate
                break
            q = min(2.0 * q, 1.0)
        return trial, ftrial

    S, V = (np.column_stack(columns) for columns in zip(*memory))
    U, singular_values, Rt = np.linalg.svd(S, full_matrices=False)
    keep = singular_values > 1e-7 * singular_values[0]
    U = U[:, keep]
    K = (V @ Rt[keep].T) / singular_values[keep]
    block = U.T @ K
    block = (block + block.T) * 0.5
    d = U.T @ p
    residual = p - U @ d
    zeta = np.linalg.norm(residual)
    if zeta > 1e-5 * sqrt(p2):
        e = residual / zeta
        cross = K.T @ e
        pe = float(p @ e)
        if zeta >= 0.1 * sqrt(p2):
            eta = (ell * p2 - d @ (block @ d) - 2.0 * zeta * (d @ cross)) / zeta**2
        else:
            t = max(sqrt(p2), 1e-5 * max(1.0, np.linalg.norm(y)))
            eta = 2.0 * (value(y + t * e) - fy - t * pe) / t**2
            value.orthogonal_probes += 1
        extended = np.empty((block.shape[0] + 1, block.shape[1] + 1))
        extended[:-1, :-1] = block
        extended[:-1, -1] = extended[-1, :-1] = cross
        extended[-1, -1] = np.clip(eta, 0.0, 1.0)
        block = extended
        U = np.column_stack((U, e))
    eigenvalues, basis = np.linalg.eigh(block)
    lifted = U @ basis
    trial = y - lifted @ ((lifted.T @ p) / np.clip(eigenvalues, 1e-6, 1.0))
    return trial, value(trial)


def certified_weight(A, b, p2, R, T, D, fraction):
    a = []
    J = (A + b) * (D - p2 / 2.0)  # L=1, A+b=b*b.
    C = p2 * b + R - D
    for remainder, linear in ((J, C), (J + A * T + b * p2 / 2.0, C - p2 / 2.0)):
        root = sqrt(linear * linear + 2.0 * p2 * remainder)
        if linear > 0.0:
            extension = 2.0 * remainder / (root + linear)
        else:
            extension = (root - linear) / p2
        a.append(min(4.0 * b, b + extension))
    return a[0] + fraction * (a[1] - a[0])


@dataclass(frozen=True)
class Method:
    name: str
    analytic: bool = False
    max_weight: bool = False


METHODS = [Method("V8-H"), Method("A-RDCA adaptive matched"),
           Method("A-RDCA adaptive a7", max_weight=True),
           Method("A-RDCA cosh matched", analytic=True),
           Method("A-RDCA cosh a7", analytic=True, max_weight=True)]


def optimize(problem, x0, initial_value, method, audit):
    value = ValueOracle(problem)
    x = z = x0
    fx = initial_value
    A = 0.0
    previous = None
    memory = []
    hits = {}
    accepted = 0
    trace = []
    start = perf_counter_ns()
    for iteration in range(1, 1501):
        b = 0.5 * (1.0 + sqrt(1.0 + 4.0 * A))
        y = (A * x + b * z) / (A + b)
        p = problem.gradient(y)
        p2 = float(p @ p)
        fy = value(y)
        xnext = y - p
        fnext = value(xnext)
        pair_passed = False
        q = 1.0
        if previous is not None:
            old_y, old_p, old_f = previous
            s, v = y - old_y, p - old_p
            length = np.linalg.norm(s)
            sv = float(s @ v)
            if length > 1e-14 * max(1.0, np.linalg.norm(y)) and sv > 0.0:
                if not method.analytic:
                    # The spectral fallback can use a positive pair even when
                    # the consistency diagnostic clears the subspace memory.
                    q = float(np.clip(1.1 * (v @ v) / sv, 1e-8, 1.0))
                observed = fy - old_f
                predicted = float((p + old_p) @ s) / 2.0
                pair_passed = abs(observed - predicted) <= 1e-3 * (
                    abs(observed) + abs(predicted) + abs(sv) + 1e-30
                )
                if pair_passed and not method.analytic:
                    memory.append((s / length, v / length))
                    memory = memory[-8:]
            if not pair_passed:
                memory.clear()

        if method.analytic:
            # Eq. (5), theta=1, G=0, h(x)=0.1*sum(cosh(x_i)-1).
            reflected = np.arcsinh(np.sinh(y) + 10.0 * p)
            trial = 2.0 * y - reflected
            ftrial = value(trial)
            if audit:
                assert np.allclose(0.1 * (np.sinh(reflected) - np.sinh(y)), p, atol=1e-10)
        elif p2 > 0.0:
            trial, ftrial = subspace_trial(value, y, p, p2, fy, fnext, memory, q)
        else:
            trial, ftrial = y, fy
        if ftrial < fnext:
            xnext, fnext = trial, ftrial
            accepted += 1

        for target in TARGETS:
            if target not in hits and fnext <= target * initial_value:
                hits[target] = (iteration, value.calls, fnext / initial_value,
                                accepted, value.orthogonal_probes)

        D = fy - fnext
        R = float(p @ (y - z))
        T = fx - fy - float(p @ (x - y))
        fraction = 1.0 if method.max_weight else (0.25 if pair_passed else 0.0)
        a = certified_weight(A, b, p2, R, max(0.0, T), max(p2 / 2.0, D), fraction) if p2 else b
        znext = z - a * p
        if audit:
            potential = A * fx + 0.5 * float(z @ z)
            next_potential = (A + a) * fnext + 0.5 * float(znext @ znext)
            q7 = p2 * a**2 / 2.0 + (a - b) * R - (A + a) * D - A * T - a * p2 / 2.0
            assert T >= -1e-10 * max(1.0, fx, fy)
            assert D >= p2 / 2.0 - 1e-10 * max(1.0, fy)
            assert q7 <= 1e-9 * max(1.0, potential), (problem.name, method.name, iteration, q7)
            assert next_potential <= potential + 1e-9 * max(1.0, potential)
            trace.append((fnext, a, A + a, q7))
        if len(hits) == len(TARGETS) or p2 == 0.0:
            break
        A, x, fx, z, previous = A + a, xnext, fnext, znext, (y, p, fy)
    return hits, perf_counter_ns() - start, trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repeats', type=int, default=7)
    parser.add_argument('--output', type=Path, default=Path(__file__).parent)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('--repeats must be positive')
    args.output.mkdir(parents=True, exist_ok=True)
    rows, times = [], []
    for problem in build_problems():
        for seed in range(20270161, 20270173):
            x0 = np.random.default_rng(seed).standard_normal(problem.eigenvalues.size)
            if problem.name == 'Logcosh':
                x0 *= 4.0
            initial_value = problem.value(x0)
            assert initial_value > 0.0 and problem.value(np.zeros_like(x0)) == 0.0
            audited = [optimize(problem, x0, initial_value, method, audit=True) for method in METHODS]
            assert audited[0][0] == audited[1][0] and audited[0][2] == audited[1][2]
            durations = {method.name: [] for method in METHODS}
            timed = [METHODS[0], *METHODS[2:]]
            for repeat in range(args.repeats):
                offset = (seed + repeat) % len(timed)
                for method in timed[offset:] + timed[:offset]:
                    hits, duration, _ = optimize(problem, x0, initial_value, method, audit=False)
                    assert hits == audited[METHODS.index(method)][0]
                    durations[method.name].append(duration)
                    times.append(dict(case=problem.name, seed=seed, method=method.name,
                                      repeat=repeat + 1, elapsed_ns=duration))
            for method, (hits, _, trace) in zip(METHODS, audited):
                elapsed = durations[method.name]
                median_ms = float(np.median(elapsed)) / 1e6 if elapsed else ''
                for target in TARGETS:
                    reached = target in hits
                    n, nf, gap, proposals, probes = hits.get(target, (len(trace), '', '', '', ''))
                    rows.append(dict(case=problem.name, seed=seed, method=method.name,
                                     target=target, reached=reached, gradient_calls=n,
                                     objective_calls=nf, gap=gap, candidate_accepted=proposals,
                                     orthogonal_probes=probes,
                                     median_ms_to_1e_minus_6=median_ms))
        medians = [float(np.median([r['gradient_calls'] for r in rows if r['case'] == problem.name
                                   and r['method'] == 'V8-H' and r['target'] == target]))
                   for target in TARGETS]
        print(f'{problem.name}: V8-H {medians}, paper {V8_TABLE[problem.name]}', flush=True)
    for filename, data in (('results.csv', rows), ('timing.csv', times)):
        with (args.output / filename).open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=data[0])
            writer.writeheader()
            writer.writerows(data)


if __name__ == '__main__':
    main()
