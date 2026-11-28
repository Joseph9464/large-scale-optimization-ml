"""Dense-reference LASSO splitting with cached quadratic proximal solves."""

from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve

from ..interfaces import IterationMetrics, SolverResult, Vector
from ..operators.proximal import soft_threshold
from ..problems.regression import Regression


def solve_splitting(
    problem: Regression,
    initial: Vector,
    *,
    method: str,
    rho: float = 1,
    max_iterations: int = 1000,
    tolerance: float = 1e-7,
) -> SolverResult:
    """Solve dense LASSO with scaled ADMM or Douglas–Rachford."""
    if method not in ("admm", "douglas_rachford"):
        raise ValueError("unknown splitting method")
    if problem.logistic or sparse.issparse(problem.design):
        raise ValueError("splitting implementation expects dense squared loss")
    if (
        not np.isfinite(rho)
        or rho <= 0
        or max_iterations < 0
        or not np.isfinite(tolerance)
        or tolerance < 0
    ):
        raise ValueError("invalid splitting parameters")
    initial = np.array(initial, dtype=float, copy=True)
    if initial.shape != (problem.dimension,) or not np.isfinite(initial).all():
        raise ValueError("invalid initial point")
    started = perf_counter()
    design = problem.design
    gram = design.T @ design / problem.samples
    gram.flat[:: problem.dimension + 1] += rho + problem.l2
    factor = cho_factor(gram)
    linear = design.T @ problem.target / problem.samples

    def prox_smooth(point):
        return cho_solve(factor, linear + rho * point)

    x = z = state = initial
    dual = np.zeros_like(x)
    history = [IterationMetrics(0, problem.value(x), 0, 0)]
    status = "budget_exhausted"
    for k in range(1, max_iterations + 1):
        if method == "admm":
            x = prox_smooth(z - dual)
            updated = soft_threshold(x + dual, problem.l1 / rho)
            dual = dual + x - updated
            primal = float(np.linalg.norm(x - updated))
            dual_residual = float(rho * np.linalg.norm(updated - z))
            residual = max(primal, dual_residual)
            z = updated
        else:
            x = prox_smooth(state)
            z = soft_threshold(2 * x - state, problem.l1 / rho)
            state = state + z - x
            primal = dual_residual = None
            residual = float(np.linalg.norm(z - x))
        objective = problem.value(z)
        if not np.isfinite([objective, residual]).all():
            status = "numerical_failure"
            break
        history.append(
            IterationMetrics(
                k,
                objective,
                0,
                perf_counter() - started,
                residual,
                primal_residual=primal,
                dual_residual=dual_residual,
            )
        )
        if residual <= tolerance:
            status = "converged"
            break
    return SolverResult(z, status, tuple(history), perf_counter() - started)
