"""Finite-sum stochastic methods with sample-gradient accounting."""

from time import perf_counter

import numpy as np

from ..interfaces import IterationMetrics, SolverResult, Vector
from ..problems.regression import Regression


def solve_stochastic(
    problem: Regression,
    initial: Vector,
    *,
    method: str,
    learning_rate: float,
    batch_size: int = 1,
    sample_budget: int = 10_000,
    seed: int = 42,
) -> SolverResult:
    """Optimize a smooth empirical objective with a hard sample-gradient budget."""
    if method not in ("sgd", "momentum", "svrg", "adam") or problem.l1:
        raise ValueError("unsupported stochastic method or nonsmooth penalty")
    if (
        not np.isfinite(learning_rate)
        or learning_rate <= 0
        or batch_size < 1
        or sample_budget < 0
    ):
        raise ValueError("invalid stochastic method parameters")
    x = np.array(initial, dtype=float, copy=True)
    if x.shape != (problem.dimension,) or not np.isfinite(x).all():
        raise ValueError("invalid initial point")
    rng = np.random.default_rng(seed)
    started = perf_counter()
    history = [
        IterationMetrics(0, problem.value(x), 0, 0, sample_gradient_evaluations=0)
    ]
    velocity = np.zeros_like(x)
    variance = np.zeros_like(x)
    samples = problem.samples
    period = max(1, samples // batch_size)
    k = calls = used = 0
    status = "budget_exhausted"
    while True:
        refresh = method == "svrg" and k % period == 0
        extra = (2 if method == "svrg" else 1) * batch_size + (
            samples if refresh else 0
        )
        if used + extra > sample_budget:
            break
        if refresh:
            snapshot = x.copy()
            reference = problem.gradient(snapshot)
            used += samples
            calls += 1
        indices = rng.integers(samples, size=batch_size)
        gradient = problem.gradient(x, indices)
        calls += 1
        used += batch_size
        if method == "svrg":
            gradient = gradient - problem.gradient(snapshot, indices) + reference
            calls += 1
            used += batch_size
        elif method == "momentum":
            velocity = 0.9 * velocity + gradient
            gradient = velocity
        elif method == "adam":
            velocity = 0.9 * velocity + 0.1 * gradient
            variance = 0.999 * variance + 0.001 * gradient**2
            gradient = (velocity / (1 - 0.9 ** (k + 1))) / (
                np.sqrt(variance / (1 - 0.999 ** (k + 1))) + 1e-8
            )
        candidate = x - learning_rate * gradient
        if not np.isfinite(candidate).all():
            status = "numerical_failure"
            break
        objective = problem.value(candidate)
        if not np.isfinite(objective):
            status = "numerical_failure"
            break
        x = candidate
        k += 1
        history.append(
            IterationMetrics(
                k,
                objective,
                calls,
                perf_counter() - started,
                sample_gradient_evaluations=used,
            )
        )
    return SolverResult(x, status, tuple(history), perf_counter() - started)
