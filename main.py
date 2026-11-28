"""Inspect or solve numerical optimization problems."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from optimization.algorithms.first_order import METHODS, solve_first_order
from optimization.algorithms.proximal import solve_proximal
from optimization.algorithms.quasi_newton import solve_quasi_newton
from optimization.algorithms.splitting import solve_splitting
from optimization.algorithms.stochastic import solve_stochastic
from optimization.benchmark import make_regression
from optimization.operators.proximal import soft_threshold
from optimization.problems.quadratic import generate_quadratic


def solve(args):
    """Dispatch only compatible problem and algorithm pairs."""
    x = np.zeros(args.dimension)
    options = {"max_iterations": args.iterations, "tolerance": args.tolerance}
    if args.problem == "quadratic":
        problem = generate_quadratic(
            args.dimension,
            condition_number=args.condition_number,
            strong_convexity=args.strong_convexity,
            seed=args.seed,
        )
        if args.algorithm == "inspect":
            reference = problem.solution()
            return {
                "dimension": problem.dimension,
                "strong_convexity": problem.strong_convexity,
                "lipschitz_constant": problem.lipschitz_constant,
                "condition_number": problem.lipschitz_constant
                / problem.strong_convexity,
                "reference_value": problem.value(reference),
                "reference_gradient_norm": float(
                    np.linalg.norm(problem.gradient(reference))
                ),
                "gap_at_zero": problem.objective_gap(x),
                "persistent_hessian_bytes": problem.eigenvalues.nbytes
                + problem.reflector.nbytes,
            }
        if args.algorithm in METHODS:
            run = solve_first_order(
                problem,
                x,
                method=args.algorithm,
                lipschitz=problem.lipschitz_constant,
                strong_convexity=problem.strong_convexity,
                **options,
            )
        elif args.algorithm in ("bfgs", "lbfgs"):
            run = solve_quasi_newton(problem, x, method=args.algorithm, **options)
        else:
            raise ValueError("unsupported algorithm for quadratic")
        return {"solver": run, "reference_gap": problem.objective_gap(run.solution)}

    problem = make_regression(
        dimension=args.dimension,
        samples=args.samples,
        seed=args.seed,
        problem=args.problem,
        use_sparse=args.sparse,
    )
    if args.l1 is not None:
        problem = replace(problem, l1=args.l1)
    if args.algorithm in ("ista", "fista"):
        run = solve_proximal(
            problem.value,
            problem.gradient,
            lambda x, step: soft_threshold(x, problem.l1 * step),
            x,
            lipschitz=problem.lipschitz_bound,
            accelerated=args.algorithm == "fista",
            **options,
        )
    elif args.algorithm in ("admm", "douglas_rachford") and args.problem == "lasso":
        run = solve_splitting(
            problem, x, method=args.algorithm, rho=args.rho, **options
        )
    elif (
        args.algorithm in ("sgd", "momentum", "svrg", "adam")
        and args.problem == "logistic"
    ):
        run = solve_stochastic(
            problem,
            x,
            method=args.algorithm,
            learning_rate=args.learning_rate,
            batch_size=args.batch_size,
            sample_budget=args.sample_budget,
            seed=args.seed,
        )
    elif args.algorithm in ("gd", "armijo", "bfgs", "lbfgs") and not problem.l1:
        if args.algorithm in METHODS:
            run = solve_first_order(
                problem,
                x,
                method=args.algorithm,
                lipschitz=problem.lipschitz_bound,
                **options,
            )
        else:
            run = solve_quasi_newton(problem, x, method=args.algorithm, **options)
    else:
        raise ValueError("unsupported problem/algorithm pair")
    result = {"solver": run}
    if args.problem == "ridge" and problem.l1 == 0:
        result["reference_distance"] = float(
            np.linalg.norm(run.solution - problem.ridge_reference())
        )
    return result


def main() -> None:
    """Inspect a quadratic or solve a compatible optimization problem."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--problem",
        choices=["quadratic", "ridge", "lasso", "logistic"],
        default="quadratic",
    )
    parser.add_argument(
        "--algorithm",
        choices=[
            "inspect",
            *METHODS,
            "ista",
            "fista",
            "admm",
            "douglas_rachford",
            "bfgs",
            "lbfgs",
            "sgd",
            "momentum",
            "svrg",
            "adam",
        ],
        default="inspect",
    )
    parser.add_argument("--dimension", type=int, default=100)
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--condition-number", type=float, default=100)
    parser.add_argument("--strong-convexity", type=float, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--tolerance", type=float, default=1e-8)
    parser.add_argument("--sample-budget", type=int, default=10_000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=0.02)
    parser.add_argument("--rho", type=float, default=1)
    parser.add_argument("--l1", type=float)
    parser.add_argument("--sparse", action="store_true")
    parser.add_argument(
        "--output", type=Path, help="Optional JSON output with solution and history"
    )
    args = parser.parse_args()
    if min(args.dimension, args.samples) < 1:
        parser.error("dimension and samples must be positive")
    try:
        result = solve(args)
    except ValueError as error:
        parser.error(str(error))

    run = result.pop("solver", None)
    if run is not None:
        result.update(
            status=run.status,
            elapsed_seconds=run.elapsed_seconds,
            final=asdict(run.history[-1]) if run.history else None,
        )
    result.update(problem=args.problem, algorithm=args.algorithm, seed=args.seed)
    print(json.dumps(result, indent=2, allow_nan=False))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if run is not None:
            result["solution"] = run.solution.tolist()
            result["history"] = [asdict(row) for row in run.history]
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
