import numpy as np
import pytest
from scipy.linalg import solve

from optimization.problems.quadratic import Quadratic, generate_quadratic


@pytest.mark.parametrize("condition", [1, 10, 100, 1000, 10000])
def test_spectrum_and_analytic_reference(condition):
    problem = generate_quadratic(12, condition_number=condition, strong_convexity=0.5)
    hessian = np.column_stack([problem.matvec(x) for x in np.eye(problem.dimension)])
    np.testing.assert_allclose(hessian, hessian.T, atol=1e-12)
    spectrum = np.linalg.eigvalsh(hessian)
    assert spectrum[0] == pytest.approx(0.5)
    assert spectrum[-1] == pytest.approx(condition * 0.5)
    reference = problem.solution()
    np.testing.assert_allclose(
        reference, solve(hessian, problem.linear, assume_a="pos"), atol=1e-11
    )
    np.testing.assert_allclose(problem.gradient(reference), 0, atol=1e-10)
    assert problem.objective_gap(reference) == 0


def test_gradient_against_centered_differences():
    problem = generate_quadratic(10, condition_number=100)
    point = np.linspace(-1, 1, problem.dimension)
    delta = 1e-5 * np.eye(problem.dimension)
    approximation = np.array(
        [
            (problem.value(point + direction) - problem.value(point - direction)) / 2e-5
            for direction in delta
        ]
    )
    np.testing.assert_allclose(
        problem.gradient(point), approximation, rtol=1e-7, atol=1e-8
    )


def test_stable_gap_near_optimum():
    problem = generate_quadratic(6, condition_number=10)
    analytical = problem.solution()
    approximate = analytical + 1e-10
    assert problem.objective_gap(approximate) > 0
    assert problem.objective_gap(approximate) < 1e-16


def test_seed_and_matrix_free_large_instance():
    dimension = 100_000
    problem = generate_quadratic(dimension, condition_number=10_000, seed=5)
    repeat = generate_quadratic(dimension, condition_number=10_000, seed=5)
    np.testing.assert_array_equal(problem.linear, repeat.linear)
    np.testing.assert_array_equal(problem.reflector, repeat.reflector)
    assert problem.eigenvalues.nbytes + problem.reflector.nbytes == 16 * dimension
    relative_residual = np.linalg.norm(
        problem.gradient(problem.solution())
    ) / np.linalg.norm(problem.linear)
    assert relative_residual < 1e-11


@pytest.mark.parametrize(
    "dimension,condition,mu",
    [(0, 10, 1), (1, 2, 1), (2, 0.5, 1), (2, np.inf, 1), (2, 10, 0)],
)
def test_invalid_parameters(dimension, condition, mu):
    with pytest.raises(ValueError):
        generate_quadratic(dimension, condition_number=condition, strong_convexity=mu)


def test_scalar_and_nonfinite_point():
    problem = generate_quadratic(1, condition_number=1)
    assert problem.dimension == 1
    assert problem.gradient(problem.solution())[0] == pytest.approx(0)
    with pytest.raises(ValueError, match="point"):
        problem.gradient(np.array([np.nan]))


def test_invalid_hessian_factors():
    with pytest.raises(ValueError, match="strictly positive"):
        Quadratic(np.array([0.0]), np.array([1.0]), np.array([2.0]))
    with pytest.raises(ValueError, match="unit vector"):
        Quadratic(np.array([1.0]), np.array([2.0]), np.array([2.0]))
