"""Point Dipole Model for a spherical s-SNOM tip above a half-space."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


ArrayLikeFloat = float | np.ndarray


@dataclass(frozen=True)
class PointDipoleModel:
    """Quasi-static point dipole model with a spherical tip.

    The implementation uses relative units. For a tip sphere with radius ``a``
    and dielectric function ``epsilon_tip`` in environment ``epsilon_env``:

        alpha0 = 4*pi*a^3*(eps_tip - eps_env)/(eps_tip + 2*eps_env)

    The sample-modified polarizability follows the common PDM form:

        alpha_eff = alpha0 * (1 + beta) / (1 - alpha0*beta/(16*pi*(a + z)^3))

    where ``z`` is the sample-tip gap and ``beta`` is the half-space coupling
    factor. The absolute scale is model-dependent; harmonic ratios and
    reference-normalized spectra are usually more meaningful than raw values.
    """

    tip_radius: float
    epsilon_tip: complex = complex(-5000.0, 1000.0)
    epsilon_env: complex = 1.0
    geometric_factor: float = 1.0

    def __post_init__(self) -> None:
        if self.tip_radius <= 0:
            raise ValueError("tip_radius must be positive")
        if np.any(np.asarray(self.epsilon_tip) + 2 * self.epsilon_env == 0):
            raise ValueError("epsilon_tip + 2*epsilon_env must be non-zero")

    @property
    def alpha0(self) -> complex | np.ndarray:
        """Bare spherical-tip polarizability in relative units."""

        radius3 = self.tip_radius**3
        contrast = (self.epsilon_tip - self.epsilon_env) / (
            self.epsilon_tip + 2 * self.epsilon_env
        )
        return self.geometric_factor * 4 * math.pi * radius3 * contrast

    def effective_polarizability(
        self,
        z: ArrayLikeFloat,
        beta: complex | np.ndarray,
    ) -> complex | np.ndarray:
        """Return sample-modified polarizability at gap ``z``.

        ``z`` may be a scalar or NumPy array. Units must match ``tip_radius``.
        """

        gap = np.asarray(z, dtype=float)
        if np.any(gap < 0):
            raise ValueError("z must be non-negative")

        alpha0 = np.asarray(self.alpha0)
        beta_array = np.asarray(beta)
        while alpha0.shape != () and alpha0.ndim < beta_array.ndim:
            alpha0 = alpha0[..., np.newaxis]

        image_distance = self.tip_radius + gap
        denominator = 1 - (alpha0 * beta) / (16 * math.pi * image_distance**3)
        alpha_eff = alpha0 * (1 + beta) / denominator

        alpha_eff_array = np.asarray(alpha_eff)
        if alpha_eff_array.shape == ():
            return complex(alpha_eff_array.item())
        return alpha_eff
