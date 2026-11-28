import numpy as np
import pytest
from scipy import sparse
from scipy.optimize import check_grad, minimize

from optimization.algorithms.first_order import (
    METHODS,
    solve_first_order,
    triple_parameters,
)
from optimization.algorithms.proximal import solve_proximal
from optimization.algorithms.quasi_newton import solve_quasi_newton
from optimization.algorithms.splitting import solve_splitting
from optimization.algorithms.stochastic import solve_stochastic
from optimization.operators.proximal import project_box, soft_threshold
from optimization.problems.imaging import Imaging
from optimization.problems.quadratic import generate_quadratic
from optimization.problems.regression import Regression


@pytest.mark.parametrize("method", METHODS)
def test_first_order_on_known_optimum(method):
    q = generate_quadratic(12, condition_number=10)
    result = solve_first_order(
        q,
        np.zeros(12),
        method=method,
        lipschitz=10,
        strong_convexity=1,
        max_iterations=500,
    )
    assert result.status == "converged"
    assert q.objective_gap(result.solution) < 1e-14
    assert result.history[-1].gradient_evaluations <= 500


def test_triple_momentum_first_update_uses_output_extrapolation():
    q = generate_quadratic(3, condition_number=4)
    alpha, beta, gamma, delta = triple_parameters(4, 1)
    np.testing.assert_allclose(
        [alpha, beta, gamma, delta], [3 / 8, 1 / 6, 1 / 9, 1 / 3]
    )
    result = solve_first_order(
        q,
        np.zeros(3),
        method="triple_momentum",
        lipschitz=4,
        strong_convexity=1,
        max_iterations=1,
    )
    np.testing.assert_allclose(result.solution, (1 + delta) * alpha * q.linear)


@pytest.mark.parametrize("method", ["bfgs", "lbfgs"])
def test_quasi_newton(method):
    q = generate_quadratic(12, condition_number=30)
    result = solve_quasi_newton(q, np.zeros(12), method=method)
    assert q.objective_gap(result.solution) < 1e-12


def test_dense_and_sparse_ridge():
    rng = np.random.default_rng(19)
    matrix = rng.normal(size=(50, 9))
    target = rng.normal(size=50)
    dense = Regression(matrix, target, l2=0.5)
    csr = Regression(sparse.csr_matrix(matrix), target, l2=0.5)
    np.testing.assert_allclose(
        csr.ridge_reference(), dense.ridge_reference(), atol=1e-11
    )
    x = np.arange(9, dtype=float)
    np.testing.assert_allclose(dense.gradient(x), csr.gradient(x))
    assert check_grad(dense.value, dense.gradient, x) < 1e-4


@pytest.mark.parametrize("method", ["ista", "fista", "admm", "douglas_rachford"])
def test_lasso_soft_threshold_reference(method):
    design = np.eye(4) * 2
    problem = Regression(design, np.array([2.0, -4.0, 0.5, 1.0]), l1=0.6)
    exact = soft_threshold(design.T @ problem.target / 4, problem.l1)
    if method in ("ista", "fista"):
        result = solve_proximal(
            problem.value,
            problem.gradient,
            lambda x, step: soft_threshold(x, step * problem.l1),
            np.zeros(4),
            lipschitz=1,
            accelerated=method == "fista",
        )
    else:
        result = solve_splitting(problem, np.zeros(4), method=method)
    assert result.status == "converged"
    np.testing.assert_allclose(result.solution, exact, atol=2e-7)
    if method == "admm":
        assert result.history[-1].primal_residual <= 1e-7
        assert result.history[-1].dual_residual <= 1e-7


@pytest.mark.parametrize("method", ["sgd", "momentum", "svrg", "adam"])
def test_stochastic_reproducible_and_budgeted(method):
    rng = np.random.default_rng(1)
    x = rng.normal(size=(40, 5))
    problem = Regression(x, (x[:, 0] > 0).astype(float), logistic=True, l2=0.1)
    opts = {
        "method": method,
        "learning_rate": 0.02,
        "batch_size": 5,
        "sample_budget": 4000,
        "seed": 2,
    }
    first = solve_stochastic(problem, np.zeros(5), **opts)
    second = solve_stochastic(problem, np.zeros(5), **opts)
    np.testing.assert_array_equal(first.solution, second.solution)
    assert first.history[-1].sample_gradient_evaluations <= 4000
    assert first.history[-1].objective < first.history[0].objective
    ref = minimize(problem.value, np.zeros(5), jac=problem.gradient, method="BFGS")
    assert first.history[-1].objective >= ref.fun - 1e-8


def test_logistic_stability_and_gradient():
    problem = Regression(np.array([[1.0], [-1.0]]), np.array([0.0, 1.0]), logistic=True)
    assert np.isfinite(problem.value(np.array([1000.0])))
    np.testing.assert_allclose(problem.gradient(np.array([1000.0])), [1])
    assert check_grad(problem.value, problem.gradient, np.array([0.2])) < 1e-7


def test_projection_and_imaging_reference():
    np.testing.assert_array_equal(
        project_box(np.array([-2.0, 0, 2]), -1, 1), [-1, 0, 1]
    )
    image = np.arange(9).reshape(3, 3) / 9
    problem = Imaging(image, np.ones_like(image, dtype=bool), 0.1)
    exact = soft_threshold(-problem.gradient(np.zeros(9)), 0.1)
    result = solve_proximal(
        problem.value,
        problem.gradient,
        lambda x, step: soft_threshold(x, step * 0.1),
        np.zeros(9),
        lipschitz=1,
        accelerated=True,
    )
    np.testing.assert_allclose(result.solution, exact, atol=1e-12)


def test_invalid_methods_and_nonfinite_gradient():
    class BadOracle:
        dimension = 1

        def value(self, point):
            return float(point[0] ** 2)

        def gradient(self, point):
            return np.array([np.nan])

    result = solve_first_order(BadOracle(), np.zeros(1), method="gd", lipschitz=2)
    assert result.status == "numerical_failure"
    np.testing.assert_allclose(result.solution, 0)
    with pytest.raises(ValueError, match="invalid Lipschitz"):
        solve_proximal(
            BadOracle().value,
            BadOracle().gradient,
            lambda x, _: x,
            np.zeros(1),
            lipschitz=2,
            tolerance=np.nan,
        )
    with pytest.raises(ValueError, match="strong_convexity"):
        triple_parameters(1, 2)


def test_armijo_uses_safe_step_when_objective_decrease_is_unresolvable():
    class ShiftedQuadratic:
        dimension = 1

        def value(self, point):
            return float(1e16 + 5 * point[0] ** 2)

        def gradient(self, point):
            return 10 * point

    run = solve_first_order(
        ShiftedQuadratic(),
        np.array([1e-4]),
        method="armijo",
        lipschitz=10,
        max_iterations=2,
    )
    assert run.status == "converged"
    np.testing.assert_allclose(run.solution, 0, atol=1e-15)
