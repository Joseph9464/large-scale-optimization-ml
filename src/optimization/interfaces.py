"""Shared smooth-problem and solver result contracts."""

from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np
from numpy.typing import NDArray

Vector = NDArray[np.float64]
Status = Literal["converged", "budget_exhausted", "numerical_failure"]


class SmoothProblem(Protocol):
    """Differentiable objective on a finite-dimensional Euclidean space."""

    @property
    def dimension(self) -> int:
        """Number of optimization variables."""

    def value(self, point: Vector) -> float:
        """Evaluate the objective at a point."""

    def gradient(self, point: Vector) -> Vector:
        """Evaluate the gradient at a point."""


@dataclass(frozen=True)
class IterationMetrics:
    """Cumulative counters at an iterate, including optional diagnostics."""

    iteration: int
    objective: float
    gradient_evaluations: int
    elapsed_seconds: float
    residual: float | None = None
    sample_gradient_evaluations: int | None = None
    primal_residual: float | None = None
    dual_residual: float | None = None


@dataclass(frozen=True, eq=False)
class SolverResult:
    """Standard result for deterministic and stochastic algorithms."""

    solution: Vector
    status: Status
    history: tuple[IterationMetrics, ...]
    elapsed_seconds: float
