"""Dense or CSR regression objectives with explicit empirical averaging."""

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.linalg import solve
from scipy.sparse.linalg import lsqr
from scipy.special import expit

from ..interfaces import Vector


@dataclass(frozen=True, eq=False)
class Regression:
    """Squared or logistic loss plus separately specified L1/L2 penalties."""

    design: np.ndarray | sparse.csr_matrix
    target: Vector
    l1: float = 0.0
    l2: float = 0.0
    logistic: bool = False

    def __post_init__(self) -> None:
        design = (
            sparse.csr_matrix(self.design, dtype=float)
            if sparse.issparse(self.design)
            else np.asarray(self.design, dtype=float)
        )
        target = np.asarray(self.target, dtype=float)
        if (
            design.ndim != 2
            or min(design.shape) < 1
            or target.shape != (design.shape[0],)
        ):
            raise ValueError("design and target have incompatible shapes")
        entries = design.data if sparse.issparse(design) else design
        if not np.all(np.isfinite(entries)) or not np.all(np.isfinite(target)):
            raise ValueError("regression data must be finite")
        if not np.isfinite([self.l1, self.l2]).all() or min(self.l1, self.l2) < 0:
            raise ValueError("penalties must be finite and nonnegative")
        if self.logistic and not np.all((target == 0) | (target == 1)):
            raise ValueError("logistic targets must be zero or one")
        object.__setattr__(self, "design", design)
        object.__setattr__(self, "target", target)

    @property
    def dimension(self) -> int:
        return self.design.shape[1]

    @property
    def samples(self) -> int:
        return self.design.shape[0]

    @property
    def lipschitz_bound(self) -> float:
        entries = self.design.data if sparse.issparse(self.design) else self.design
        return float(
            np.square(entries).sum() / self.samples * (0.25 if self.logistic else 1)
            + self.l2
        )

    def smooth_value(self, point: Vector) -> float:
        prediction = self.design @ point
        if self.logistic:
            loss = np.logaddexp(0, (1 - 2 * self.target) * prediction).mean()
        else:
            loss = 0.5 * np.square(prediction - self.target).mean()
        return float(loss + 0.5 * self.l2 * (point @ point))

    def value(self, point: Vector) -> float:
        return self.smooth_value(point) + self.l1 * float(np.abs(point).sum())

    def gradient(self, point: Vector, indices: np.ndarray | None = None) -> Vector:
        """Smooth gradient or unbiased uniformly sampled mini-batch estimate."""
        design = self.design if indices is None else self.design[indices]
        target = self.target if indices is None else self.target[indices]
        prediction = design @ point
        error = (
            -((2 * target - 1) * expit(-(2 * target - 1) * prediction))
            if self.logistic
            else prediction - target
        )
        return np.asarray(design.T @ error) / target.size + self.l2 * point

    def ridge_reference(self) -> Vector:
        """Use an SPD solve for dense ridge or LSQR on the sparse design."""
        if self.logistic or self.l1 or self.l2 <= 0:
            raise ValueError(
                "reference requires positive L2 and squared loss without L1"
            )
        if sparse.issparse(self.design):
            return lsqr(
                self.design,
                self.target,
                damp=np.sqrt(self.samples * self.l2),
                atol=1e-13,
                btol=1e-13,
            )[0]
        gram = self.design.T @ self.design
        gram.flat[:: self.dimension + 1] += self.samples * self.l2
        return solve(gram, self.design.T @ self.target, assume_a="pos")
