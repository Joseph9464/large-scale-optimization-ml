"""Matrix-free SPD quadratic with a prescribed spectrum."""

from dataclasses import dataclass

import numpy as np

from ..interfaces import Vector


@dataclass(frozen=True, eq=False)
class Quadratic:
    """Represent Q = H diag(eigenvalues) H using a unit Householder vector."""

    eigenvalues: Vector
    reflector: Vector
    linear: Vector  # Objective uses the sign -linear.T @ point.

    def __post_init__(self) -> None:
        for name in ("eigenvalues", "reflector", "linear"):
            vector = np.array(getattr(self, name), dtype=float, copy=True)
            if vector.ndim != 1 or not vector.size or not np.all(np.isfinite(vector)):
                raise ValueError(f"{name} must be a nonempty finite vector")
            vector.flags.writeable = False
            object.__setattr__(self, name, vector)
        if (
            self.reflector.shape != self.linear.shape
            or self.linear.shape != self.eigenvalues.shape
        ):
            raise ValueError("quadratic vectors must have matching dimensions")
        if np.any(self.eigenvalues <= 0):
            raise ValueError("eigenvalues must be strictly positive")
        if not np.isclose(np.linalg.norm(self.reflector), 1, atol=1e-12, rtol=0):
            raise ValueError("reflector must be a unit vector")

    @property
    def dimension(self) -> int:
        """Return the number of variables."""
        return self.linear.size

    @property
    def strong_convexity(self) -> float:
        """Return the smallest eigenvalue."""
        return float(self.eigenvalues.min())

    @property
    def lipschitz_constant(self) -> float:
        """Return the largest eigenvalue."""
        return float(self.eigenvalues.max())

    def _point(self, point: Vector) -> Vector:
        vector = np.asarray(point, dtype=float)
        if vector.shape != self.linear.shape or not np.all(np.isfinite(vector)):
            raise ValueError("point must be finite and match the problem dimension")
        return vector

    def _reflect(self, vector: Vector) -> Vector:
        return vector - 2 * self.reflector * (self.reflector @ vector)

    def matvec(self, point: Vector) -> Vector:
        """Apply the Hessian without materializing it."""
        return self._reflect(self.eigenvalues * self._reflect(self._point(point)))

    def value(self, point: Vector) -> float:
        """Evaluate one half of x.T Q x minus b.T x."""
        point = self._point(point)
        return float(0.5 * (point @ self.matvec(point)) - self.linear @ point)

    def gradient(self, point: Vector) -> Vector:
        """Evaluate Q x minus b."""
        return self.matvec(point) - self.linear

    def solution(self) -> Vector:
        """Apply the analytical inverse in the spectral basis."""
        return self._reflect(self._reflect(self.linear) / self.eigenvalues)

    def objective_gap(self, point: Vector) -> float:
        """Evaluate the gap without subtracting two nearby objectives."""
        error = self._point(point) - self.solution()
        rotated = self._reflect(error)
        return float(0.5 * (self.eigenvalues @ np.square(rotated)))


def generate_quadratic(
    dimension: int,
    *,
    condition_number: float,
    strong_convexity: float = 1.0,
    seed: int = 42,
) -> Quadratic:
    """Generate a seeded problem with a logarithmically spaced spectrum."""
    if type(dimension) is not int or dimension < 1:
        raise ValueError("dimension must be a positive integer")
    if not np.isfinite(condition_number) or condition_number < 1:
        raise ValueError("condition number must be finite and at least one")
    if dimension == 1 and condition_number != 1:
        raise ValueError("a one-dimensional SPD matrix has condition number one")
    upper = strong_convexity * condition_number
    if not np.isfinite(upper) or strong_convexity <= 0:
        raise ValueError("spectral endpoints must be finite and positive")
    eigenvalues = np.geomspace(strong_convexity, upper, num=dimension)
    rng = np.random.default_rng(seed)
    reflector = rng.standard_normal(dimension)
    reflector /= np.linalg.norm(reflector)
    return Quadratic(eigenvalues, reflector, rng.standard_normal(dimension))
