"""Finite Dipole Model kernels for quasi-static s-SNOM calculations."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ssnom.sample import SampleStack


ArrayLikeFloat = float | np.ndarray


@dataclass(frozen=True)
class FiniteDipoleModel:
    """Charge-averaged finite dipole model for a conducting spheroidal tip.

    The model uses the common quasi-static FDM response

        alpha_eff ~= 1 + f0 beta / (2 * (1 - f1 beta))

    with ``beta`` replaced by a q-averaged multilayer reflection coefficient.
    The absolute scale is conventional; normalized demodulated signals are the
    intended comparison quantity.
    """

    tip_radius: float
    tip_length: float = 200.0
    g_factor: float = 0.7
    charge_average_factor: float = 1.4
    quadrature_points: int = 32
    azimuth_count: int = 8
    time_chunk_size: int = 64
    signal_scale: float | None = None

    def __post_init__(self) -> None:
        if self.tip_radius <= 0:
            raise ValueError("tip_radius must be positive")
        if self.tip_length <= self.tip_radius:
            raise ValueError("tip_length must be larger than tip_radius")
        if self.g_factor <= 0:
            raise ValueError("g_factor must be positive")
        if self.charge_average_factor <= 0:
            raise ValueError("charge_average_factor must be positive")
        if self.quadrature_points < 4:
            raise ValueError("quadrature_points must be at least 4")
        if self.azimuth_count < 1:
            raise ValueError("azimuth_count must be at least 1")
        if self.time_chunk_size < 1:
            raise ValueError("time_chunk_size must be at least 1")

    @property
    def charge_0_depth(self) -> float:
        """Primary FDM charge depth measured from the apex into the tip."""

        radius = self.tip_radius
        length = self.tip_length
        return 1.31 * length * radius / (length + 2 * radius)

    @property
    def charge_1_depth(self) -> float:
        """Induced representative charge depth measured from the apex."""

        return 0.5 * self.tip_radius

    @property
    def charge_average_depth(self) -> float:
        """Representative charge height used by the q-averaged beta kernel."""

        return self.charge_average_factor * self.tip_radius

    @property
    def output_scale(self) -> float:
        """Conventional scale for raw FDM signals."""

        return self.tip_radius**3 if self.signal_scale is None else self.signal_scale

    @staticmethod
    def sample_response_shape(sample: SampleStack) -> tuple[int, ...]:
        """Return the broadcast spectral/material leading shape of a sample."""

        return sample.tensor_stack.shape[1:-2]

    def geometry_function(self, z: ArrayLikeFloat, charge_depth: float) -> np.ndarray:
        """Return the finite-dipole geometry factor f_j(z)."""

        gap = np.asarray(z, dtype=float)
        if np.any(gap < 0):
            raise ValueError("z must be non-negative")

        radius = self.tip_radius
        length = self.tip_length
        log_denominator = np.log(4 * length / radius)
        log_argument = 4 * length / (radius + 4 * gap + 2 * charge_depth)
        if np.any(log_argument <= 0) or log_denominator == 0:
            raise ValueError("invalid FDM geometry; check tip length and radius")

        geometric_decay = self.g_factor - (radius + 2 * gap + charge_depth) / (2 * length)
        return geometric_decay * np.log(log_argument) / log_denominator

    def effective_reflection(
        self,
        sample: SampleStack,
        z: ArrayLikeFloat,
    ) -> complex | np.ndarray:
        """Return q-averaged multilayer reflection at representative charge height.

        beta_bar(z) = integral beta(q) q exp(-2 q z_a) dq
                      / integral q exp(-2 q z_a) dq

        The Gauss-Laguerre substitution u = 2 q z_a makes the denominator
        exactly one in quadrature form: beta_bar ~= sum_i w_i u_i beta(q_i).
        """

        gap = np.asarray(z, dtype=float)
        if np.any(gap < 0):
            raise ValueError("z must be non-negative")

        charge_height = gap + self.charge_average_depth
        response_shape = self.sample_response_shape(sample)
        nodes, weights = np.polynomial.laguerre.laggauss(self.quadrature_points)
        kernel_weights = weights * nodes

        flat_heights = charge_height.reshape(-1)
        chunks: list[np.ndarray] = []
        for start in range(0, flat_heights.size, self.time_chunk_size):
            heights = flat_heights[start : start + self.time_chunk_size]
            q_values = nodes[np.newaxis, :] / (2 * heights[:, np.newaxis])
            if response_shape:
                q_values = np.broadcast_to(
                    q_values.reshape((heights.size, self.quadrature_points) + (1,) * len(response_shape)),
                    (heights.size, self.quadrature_points, *response_shape),
                )
            beta_q = np.asarray(
                sample.refl_coef_qs(q_values, azimuth_count=self.azimuth_count),
                dtype=complex,
            )
            weight_shape = (1, self.quadrature_points) + (1,) * len(response_shape)
            chunks.append(np.sum(beta_q * kernel_weights.reshape(weight_shape), axis=1))

        beta_flat = np.concatenate(chunks, axis=0)
        beta = beta_flat.reshape(charge_height.shape + response_shape)
        if response_shape:
            beta = np.moveaxis(
                beta,
                tuple(range(charge_height.ndim, charge_height.ndim + len(response_shape))),
                tuple(range(len(response_shape))),
            )

        beta_array = np.asarray(beta)
        if beta_array.shape == ():
            return complex(beta_array.item())
        return beta

    def effective_polarizability(
        self,
        z: ArrayLikeFloat,
        sample: SampleStack,
    ) -> complex | np.ndarray:
        """Return the FDM effective polarizability kernel at gap ``z``."""

        gap = np.asarray(z, dtype=float)
        if np.any(gap < 0):
            raise ValueError("z must be non-negative")

        response_shape = self.sample_response_shape(sample)
        beta = np.asarray(self.effective_reflection(sample, gap), dtype=complex)
        f0 = self.geometry_function(gap, self.charge_0_depth)
        f1 = self.geometry_function(gap, self.charge_1_depth)
        if response_shape:
            geometry_shape = (1,) * len(response_shape) + gap.shape
            f0 = np.reshape(f0, geometry_shape)
            f1 = np.reshape(f1, geometry_shape)

        denominator = 1 - f1 * beta
        if np.any(denominator == 0):
            raise ZeroDivisionError("FDM denominator is zero")
        alpha_eff = self.output_scale * (1 + 0.5 * f0 * beta / denominator)

        alpha_array = np.asarray(alpha_eff)
        if alpha_array.shape == ():
            return complex(alpha_array.item())
        return alpha_eff
