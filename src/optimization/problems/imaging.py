"""Masked image reconstruction with an orthonormal DCT and an L1 prior."""

from dataclasses import dataclass

import numpy as np
from scipy.fft import dctn, idctn

from ..interfaces import Vector


@dataclass(frozen=True, eq=False)
class Imaging:
    """Represent the masked least-squares objective in DCT coordinates."""

    observed: np.ndarray
    mask: np.ndarray
    l1: float

    def __post_init__(self) -> None:
        if (
            self.observed.ndim != 2
            or min(self.observed.shape) < 1
            or self.mask.shape != self.observed.shape
        ):
            raise ValueError("observations and mask must be matching nonempty images")
        if (
            self.mask.dtype.kind != "b"
            or not np.isfinite(self.observed).all()
            or not np.isfinite(self.l1)
            or self.l1 < 0
        ):
            raise ValueError("invalid image observations, mask or penalty")

    @property
    def dimension(self) -> int:
        return self.observed.size

    def image(self, point: Vector) -> np.ndarray:
        return idctn(point.reshape(self.observed.shape), norm="ortho")

    def value(self, point: Vector) -> float:
        residual = self.mask * (self.image(point) - self.observed)
        return float(0.5 * np.square(residual).sum() + self.l1 * np.abs(point).sum())

    def gradient(self, point: Vector) -> Vector:
        residual = self.mask * (self.image(point) - self.observed)
        return dctn(residual, norm="ortho").ravel()
