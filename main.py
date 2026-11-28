"""Inspect a controlled quadratic and check its analytical reference."""

import argparse
import json

import numpy as np

from optimization.problems.quadratic import generate_quadratic


def main() -> None:
    """Print spectral constants and reference diagnostics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--problem", choices=["quadratic"], default="quadratic")
    parser.add_argument("--dimension", type=int, default=1000)
    parser.add_argument("--condition-number", type=float, default=100)
    parser.add_argument("--strong-convexity", type=float, default=1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        problem = generate_quadratic(
            args.dimension,
            condition_number=args.condition_number,
            strong_convexity=args.strong_convexity,
            seed=args.seed,
        )
    except ValueError as error:
        parser.error(str(error))
    reference = problem.solution()
    result = {
        "problem": args.problem,
        "seed": args.seed,
        "dimension": problem.dimension,
        "strong_convexity": problem.strong_convexity,
        "lipschitz_constant": problem.lipschitz_constant,
        "condition_number": problem.lipschitz_constant / problem.strong_convexity,
        "reference_value": problem.value(reference),
        "reference_gradient_norm": float(np.linalg.norm(problem.gradient(reference))),
        "gap_at_zero": problem.objective_gap(np.zeros(problem.dimension)),
        "persistent_hessian_bytes": problem.eigenvalues.nbytes
        + problem.reflector.nbytes,
    }
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
