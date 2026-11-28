"""Reproducible small-reference and matrix-free optimization studies."""

from dataclasses import asdict
from time import perf_counter
from tracemalloc import get_traced_memory, start, stop

import numpy as np
from scipy import sparse

from .algorithms.first_order import solve_first_order
from .algorithms.proximal import solve_proximal
from .algorithms.splitting import solve_splitting
from .algorithms.stochastic import solve_stochastic
from .operators.proximal import soft_threshold
from .problems.quadratic import generate_quadratic
from .problems.regression import Regression


def make_regression(
    *,
    dimension: int,
    samples: int,
    seed: int,
    problem: str,
    use_sparse: bool = False,
) -> Regression:
    """Generate data with a sparse coefficient vector and seeded observation noise."""
    rng = np.random.default_rng(seed)
    matrix = (
        sparse.random(
            samples,
            dimension,
            density=0.15,
            format="csr",
            rng=rng,
            data_rvs=rng.standard_normal,
        )
        if use_sparse
        else rng.normal(size=(samples, dimension))
    )
    truth = np.zeros(dimension)
    truth[: max(1, dimension // 8)] = rng.normal(size=max(1, dimension // 8))
    signal = matrix @ truth + rng.normal(scale=0.3, size=samples)
    target = (signal > 0).astype(float) if problem == "logistic" else signal
    return Regression(
        matrix,
        target,
        l1=0.05 if problem == "lasso" else 0,
        l2=0.05 if problem in ("ridge", "logistic") else 0,
        logistic=problem == "logistic",
    )


def lasso_kkt(problem: Regression, point: np.ndarray) -> float:
    """Infinity norm of the least-magnitude subgradient."""
    g = problem.gradient(point)
    return float(
        np.max(
            np.where(
                point != 0,
                np.abs(g + problem.l1 * np.sign(point)),
                np.maximum(np.abs(g) - problem.l1, 0),
            )
        )
    )


def conditioning() -> tuple[list[dict], list[dict]]:
    rows, histories = [], []
    for seed in (7, 42, 91):
        for condition in (10, 100, 1000, 10_000):
            problem = generate_quadratic(100, condition_number=condition, seed=seed)
            reference = problem.solution()
            f_star = problem.value(reference)
            for method in ("gd", "heavy_ball", "nesterov", "triple_momentum"):
                run = solve_first_order(
                    problem,
                    np.zeros(100),
                    method=method,
                    lipschitz=condition,
                    strong_convexity=1,
                    max_iterations=1200,
                    tolerance=0,
                )
                key = {"seed": seed, "condition": condition, "method": method}
                rows.append(
                    {
                        **key,
                        "status": run.status,
                        "gap": problem.objective_gap(run.solution),
                        "distance": float(np.linalg.norm(run.solution - reference)),
                        "gradient_norm": float(
                            np.linalg.norm(problem.gradient(run.solution))
                        ),
                        "seconds": run.elapsed_seconds,
                    }
                )
                histories.extend(
                    {**key, **asdict(record), "gap": max(0, record.objective - f_star)}
                    for record in run.history
                    if record.iteration % 10 == 0 or record is run.history[-1]
                )
    return rows, histories


def sparsity() -> tuple[list[dict], list[dict]]:
    import cvxpy as cp

    rows, histories = [], []
    for seed in (7, 42, 91):
        base = make_regression(dimension=40, samples=120, seed=seed, problem="lasso")
        for penalty in (0.01, 0.05, 0.2):
            problem = Regression(base.design, base.target, l1=penalty)
            variable = cp.Variable(problem.dimension)
            reference = cp.Problem(
                cp.Minimize(
                    cp.sum_squares(problem.design @ variable - problem.target)
                    / (2 * problem.samples)
                    + penalty * cp.norm1(variable)
                )
            )
            reference.solve(
                solver="CLARABEL", tol_gap_abs=1e-10, tol_feas=1e-10, tol_gap_rel=1e-10
            )
            if reference.status != cp.OPTIMAL:
                raise RuntimeError(
                    f"unexpected CVXPY reference status: {reference.status}"
                )
            lipschitz = float(
                np.linalg.norm(problem.design, ord=2) ** 2 / problem.samples
            )
            for method in ("ista", "fista", "admm", "douglas_rachford"):
                initial = np.zeros(problem.dimension)
                if method in ("ista", "fista"):
                    run = solve_proximal(
                        problem.value,
                        problem.gradient,
                        lambda x, step, weight=penalty: soft_threshold(
                            x, step * weight
                        ),
                        initial,
                        lipschitz=lipschitz,
                        accelerated=method == "fista",
                        max_iterations=200,
                        tolerance=1e-8,
                    )
                else:
                    run = solve_splitting(
                        problem,
                        initial,
                        method=method,
                        max_iterations=200,
                        tolerance=1e-8,
                    )
                key = {"seed": seed, "penalty": penalty, "method": method}
                rows.append(
                    {
                        **key,
                        "status": run.status,
                        "objective": problem.value(run.solution),
                        "reference": float(reference.value),
                        "kkt": lasso_kkt(problem, run.solution),
                        "nonzeros": int(np.count_nonzero(np.abs(run.solution) > 1e-6)),
                        "seconds": run.elapsed_seconds,
                    }
                )
                histories.extend(
                    {
                        **key,
                        **asdict(record),
                        "gap": max(0, record.objective - reference.value),
                    }
                    for record in run.history
                )
    return rows, histories


def stochastic() -> tuple[list[dict], list[dict]]:
    from scipy.optimize import minimize
    from sklearn.datasets import load_breast_cancer
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    matrix, target = load_breast_cancer(return_X_y=True)
    rows, histories = [], []
    for seed in (7, 42, 91):
        x_train, x_test, y_train, y_test = train_test_split(
            matrix, target, stratify=target, test_size=0.25, random_state=seed
        )
        scaler = StandardScaler().fit(x_train)
        problem = Regression(scaler.transform(x_train), y_train, logistic=True, l2=0.02)
        x_test = scaler.transform(x_test)
        zero = np.zeros(problem.dimension)
        reference = minimize(
            problem.value,
            zero,
            jac=problem.gradient,
            method="L-BFGS-B",
            options={"ftol": 1e-14, "gtol": 1e-9},
        )
        if not reference.success or np.linalg.norm(reference.jac) > 1e-6:
            raise RuntimeError("logistic numerical reference failed stationarity check")
        individual = problem.design * (0.5 - y_train[:, None])
        variance = float(np.var(individual, axis=0).sum())
        for method in ("sgd", "momentum", "svrg", "adam"):
            for batch in (1, 16, 64):
                for rate in (0.005, 0.02):
                    run = solve_stochastic(
                        problem,
                        zero,
                        method=method,
                        learning_rate=rate,
                        batch_size=batch,
                        sample_budget=4 * problem.samples,
                        seed=seed,
                    )
                    predicted = x_test @ run.solution >= 0
                    key = {"seed": seed, "batch": batch, "rate": rate, "method": method}
                    rows.append(
                        {
                            **key,
                            "status": run.status,
                            "objective": problem.value(run.solution),
                            "reference": float(reference.fun),
                            "initial_batch_variance": variance / batch,
                            "accuracy": accuracy_score(y_test, predicted),
                            "f1": f1_score(y_test, predicted),
                            "sample_gradients": run.history[
                                -1
                            ].sample_gradient_evaluations,
                            "seconds": run.elapsed_seconds,
                        }
                    )
                    histories.extend(
                        {
                            **key,
                            **asdict(record),
                            "passes": record.sample_gradient_evaluations
                            / problem.samples,
                        }
                        for record in run.history
                        if record.iteration % 10 == 0 or record is run.history[-1]
                    )
    return rows, histories


def scalability() -> list[dict]:
    rows = []
    for seed in (7, 42, 91):
        for dimension in (100, 1000, 10_000, 100_000):
            problem = generate_quadratic(dimension, condition_number=100, seed=seed)
            initial = np.zeros(dimension)
            for method in ("gd", "nesterov", "triple_momentum"):

                def run(problem=problem, initial=initial, method=method):
                    return solve_first_order(
                        problem,
                        initial,
                        method=method,
                        lipschitz=100,
                        strong_convexity=1,
                        max_iterations=50,
                        tolerance=0,
                    )

                begin = perf_counter()
                outcome = run()
                elapsed = perf_counter() - begin
                start()
                try:
                    run()
                    peak = get_traced_memory()[1]
                finally:
                    stop()
                rows.append(
                    {
                        "seed": seed,
                        "dimension": dimension,
                        "method": method,
                        "seconds": elapsed,
                        "traced_peak_bytes": peak,
                        "status": outcome.status,
                        "gap": problem.objective_gap(outcome.solution),
                        "gradient_evaluations": outcome.history[
                            -1
                        ].gradient_evaluations,
                    }
                )
    return rows
