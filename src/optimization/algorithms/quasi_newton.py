"""BFGS and limited-memory BFGS with guarded inverse updates."""

from time import perf_counter

import numpy as np

from ..interfaces import IterationMetrics, SmoothProblem, SolverResult, Vector


def _two_loop(gradient, pairs):
    vector = gradient.copy()
    coefficients = []
    for s, y, rho in reversed(pairs):
        alpha = rho * (s @ vector)
        coefficients.append(alpha)
        vector -= alpha * y
    if pairs:
        s, y, _ = pairs[-1]
        vector *= (s @ y) / (y @ y)
    for (s, y, rho), alpha in zip(pairs, reversed(coefficients), strict=True):
        vector += (alpha - rho * (y @ vector)) * s
    return vector


def solve_quasi_newton(
    problem: SmoothProblem,
    initial: Vector,
    *,
    method: str,
    memory: int = 10,
    max_iterations: int = 1000,
    tolerance: float = 1e-7,
) -> SolverResult:
    """Use Armijo backtracking and skip pairs without positive curvature."""
    if (
        method not in ("bfgs", "lbfgs")
        or memory < 1
        or max_iterations < 0
        or not np.isfinite(tolerance)
        or tolerance < 0
    ):
        raise ValueError("invalid quasi-Newton parameters")
    if method == "bfgs" and problem.dimension > 2000:
        raise ValueError("dense BFGS is restricted to at most 2000 variables")
    from collections import deque

    x = np.array(initial, dtype=float, copy=True)
    if x.shape != (problem.dimension,) or not np.isfinite(x).all():
        raise ValueError("invalid initial point")
    started = perf_counter()
    g = problem.gradient(x)
    value = problem.value(x)
    inverse = np.eye(problem.dimension) if method == "bfgs" else None
    pairs = deque(maxlen=memory)
    history = []
    status = "budget_exhausted"
    for k in range(max_iterations + 1):
        norm = float(np.linalg.norm(g))
        if not np.isfinite([value, norm]).all():
            status = "numerical_failure"
            break
        history.append(
            IterationMetrics(k, value, k + 1, perf_counter() - started, norm)
        )
        if norm <= tolerance:
            status = "converged"
            break
        if k == max_iterations:
            break
        direction = -(inverse @ g if inverse is not None else _two_loop(g, pairs))
        if not np.isfinite(direction).all() or g @ direction >= 0:
            direction = -g
        slope = g @ direction
        step = 1.0
        for _ in range(70):
            candidate = x + step * direction
            if np.isfinite(candidate).all():
                next_value = problem.value(candidate)
                if next_value <= value + 1e-4 * step * slope:
                    break
            step *= 0.5
        else:
            status = "numerical_failure"
            break
        next_g = problem.gradient(candidate)
        s, y = candidate - x, next_g - g
        curvature = s @ y
        if curvature > 1e-12 * np.linalg.norm(s) * np.linalg.norm(y):
            rho = 1 / curvature
            if inverse is not None:
                hy = inverse @ y
                inverse += (rho + rho**2 * (y @ hy)) * np.outer(s, s)
                inverse -= rho * (np.outer(hy, s) + np.outer(s, hy))
            else:
                pairs.append((s, y, rho))
        x, g, value = candidate, next_g, next_value
    return SolverResult(x, status, tuple(history), perf_counter() - started)
