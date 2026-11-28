"""Proximal gradient (ISTA for L1) and FISTA."""

from collections.abc import Callable
from time import perf_counter

import numpy as np

from ..interfaces import IterationMetrics, SolverResult, Vector


def solve_proximal(
    value: Callable[[Vector], float],
    gradient: Callable[[Vector], Vector],
    prox: Callable[[Vector, float], Vector],
    initial: Vector,
    *,
    lipschitz: float,
    accelerated: bool = False,
    max_iterations: int = 1000,
    tolerance: float = 1e-8,
) -> SolverResult:
    """Apply the proximal gradient map with optional FISTA extrapolation."""
    if (
        not np.isfinite(lipschitz)
        or lipschitz <= 0
        or max_iterations < 0
        or not np.isfinite(tolerance)
        or tolerance < 0
    ):
        raise ValueError("invalid Lipschitz bound or stopping criteria")
    x = np.array(initial, dtype=float, copy=True)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("initial iterate must be a finite vector")
    y = x.copy()
    momentum = 1.0
    started = perf_counter()
    history = [IterationMetrics(0, value(x), 0, 0)]
    status = "budget_exhausted"
    step = 1 / lipschitz
    for k in range(1, max_iterations + 1):
        updated = prox(y - step * gradient(y), step)
        if not np.isfinite(updated).all():
            status = "numerical_failure"
            break
        objective = value(updated)
        if not np.isfinite(objective):
            status = "numerical_failure"
            break
        residual = float(np.linalg.norm((y - updated) / step))
        history.append(
            IterationMetrics(k, objective, k, perf_counter() - started, residual)
        )
        next_momentum = (1 + np.sqrt(1 + 4 * momentum**2)) / 2 if accelerated else 1.0
        y = updated + (momentum - 1) / next_momentum * (updated - x)
        x, momentum = updated, next_momentum
        if residual <= tolerance:
            status = "converged"
            break
    return SolverResult(x, status, tuple(history), perf_counter() - started)
