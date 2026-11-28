"""Gradient methods with explicit gradient accounting."""

from time import perf_counter

import numpy as np

from ..interfaces import IterationMetrics, SmoothProblem, SolverResult, Vector

METHODS = ("gd", "armijo", "heavy_ball", "nesterov", "triple_momentum")


def triple_parameters(lipschitz: float, strong_convexity: float) -> tuple[float, ...]:
    """Return alpha, beta, gamma and delta for Triple Momentum."""
    if not np.isfinite(lipschitz) or not 0 < strong_convexity <= lipschitz:
        raise ValueError("require finite 0 < strong_convexity <= lipschitz")
    rho = 1 - np.sqrt(strong_convexity / lipschitz)
    if rho == 1:
        raise ValueError("condition number too large for Triple Momentum in float64")
    return (
        (1 + rho) / lipschitz,
        rho**2 / (2 - rho),
        rho**2 / ((1 + rho) * (2 - rho)),
        rho**2 / (1 - rho**2),
    )


def solve_first_order(
    problem: SmoothProblem,
    initial: Vector,
    *,
    method: str,
    lipschitz: float,
    strong_convexity: float = 0,
    max_iterations: int = 1000,
    tolerance: float = 1e-8,
) -> SolverResult:
    """Use one gradient per update, stopping on its norm at the oracle point."""
    if method not in METHODS:
        raise ValueError(f"unknown first-order method: {method}")
    if not np.isfinite(lipschitz) or lipschitz <= 0:
        raise ValueError("lipschitz must be finite and positive")
    if (
        method in ("heavy_ball", "nesterov", "triple_momentum")
        and not 0 < strong_convexity <= lipschitz
    ):
        raise ValueError("acceleration requires 0 < strong_convexity <= lipschitz")
    state = np.array(initial, dtype=float, copy=True)
    if state.shape != (problem.dimension,) or not np.all(np.isfinite(state)):
        raise ValueError("invalid initial point")
    if max_iterations < 0 or not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("invalid stopping criteria")

    started = perf_counter()
    previous = state.copy()
    alpha, beta, gamma, delta = 1 / lipschitz, 0, 0, 0
    if method == "heavy_ball":
        root_l, root_mu = np.sqrt(lipschitz), np.sqrt(strong_convexity)
        alpha = 4 / (root_l + root_mu) ** 2
        beta = ((root_l - root_mu) / (root_l + root_mu)) ** 2
    elif method == "nesterov":
        gamma = (np.sqrt(lipschitz) - np.sqrt(strong_convexity)) / (
            np.sqrt(lipschitz) + np.sqrt(strong_convexity)
        )
        beta = gamma
    elif method == "triple_momentum":
        alpha, beta, gamma, delta = triple_parameters(lipschitz, strong_convexity)

    history = [IterationMetrics(0, problem.value(state), 0, 0)]
    solution = state.copy()
    status = "budget_exhausted"
    for iteration in range(1, max_iterations + 1):
        direction = state - previous
        oracle = state + gamma * direction
        if not np.all(np.isfinite(oracle)):
            status = "numerical_failure"
            break
        gradient = problem.gradient(oracle)
        norm = float(np.linalg.norm(gradient))
        if not np.isfinite(norm):
            status = "numerical_failure"
            break
        if norm <= tolerance:
            solution_trial = oracle
            status = "converged"
        else:
            if method == "armijo":
                trial = 1.0
                baseline = history[-1].objective
                for _ in range(80):
                    candidate = state - trial * gradient
                    if np.all(np.isfinite(candidate)):
                        candidate_value = problem.value(candidate)
                        if np.isfinite(candidate_value):
                            decrease = baseline - candidate_value
                            required = 1e-4 * trial * norm**2
                            rounding = (
                                4
                                * np.finfo(float).eps
                                * max(abs(baseline), abs(candidate_value))
                            )
                            if max(abs(decrease), required) <= rounding:
                                # The descent lemma guarantees Armijo at 1/L.
                                trial = 1 / lipschitz
                                break
                            if decrease >= required:
                                break
                    trial *= 0.5
                else:
                    status = "numerical_failure"
                    break
                alpha = trial
            updated = state + beta * direction - alpha * gradient
            solution_trial = updated + delta * (updated - state)
            if not np.all(np.isfinite(solution_trial)):
                status = "numerical_failure"
                break
            previous, state = state, updated

        value = problem.value(solution_trial)
        if not np.isfinite(value):
            status = "numerical_failure"
            break
        solution = solution_trial
        history.append(
            IterationMetrics(
                iteration,
                value,
                iteration,
                perf_counter() - started,
                norm if status == "converged" else None,
            )
        )
        if status == "converged":
            break
    return SolverResult(solution, status, tuple(history), perf_counter() - started)
