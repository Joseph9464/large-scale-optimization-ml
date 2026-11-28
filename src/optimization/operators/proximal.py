"""Elementary proximal maps and Euclidean projections."""

import numpy as np

from ..interfaces import Vector


def soft_threshold(point: Vector, threshold: float) -> Vector:
    """Proximal operator of the scaled L1 norm."""
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError("threshold must be finite and nonnegative")
    return np.sign(point) * np.maximum(np.abs(point) - threshold, 0)


def project_box(point: Vector, lower: float, upper: float) -> Vector:
    """Project coordinate-wise onto a closed box."""
    if np.isnan(lower) or np.isnan(upper) or lower > upper:
        raise ValueError("invalid projection bounds")
    return np.clip(point, lower, upper)
