"""Layer-stack sample models for quasi-static near-field calculations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

EpsilonLike = complex | np.ndarray


def epsilon_as_tensor(epsilon: EpsilonLike) -> np.ndarray:
    """Return epsilon as a lab-frame ``(..., 3, 3)`` complex tensor.

    Scalar dielectric functions are treated as isotropic tensors. Spectral
    scalar arrays with shape ``(N,)`` become ``(N, 3, 3)``; tensor arrays such
    as ``(3, 3)`` or ``(N, 3, 3)`` pass through unchanged.
    """

    eps = np.asarray(epsilon, dtype=complex)
    if eps.ndim >= 2 and eps.shape[-2:] == (3, 3):
        return eps
    tensor = np.zeros(eps.shape + (3, 3), dtype=complex)
    diag = np.arange(3)
    tensor[..., diag, diag] = eps[..., np.newaxis]
    return tensor


def epsilon_component(epsilon: EpsilonLike, row: int, col: int) -> complex | np.ndarray:
    """Return one lab-frame tensor component, tensorizing scalars if needed."""

    component = epsilon_as_tensor(epsilon)[..., row, col]
    if component.shape == ():
        return complex(component.item())
    return component


@dataclass(frozen=True)
class Layer:
    """One material layer.

    ``thickness`` is ``None`` for semi-infinite environment/substrate layers.
    Length units are intentionally not fixed, but must match the units used for
    ``q`` in ``SampleStack.refl_coef_qs``.
    """

    name: str
    epsilon: EpsilonLike
    thickness: float | None = None


@dataclass(frozen=True)
class SampleStack:
    """Planar stack with semi-infinite top and bottom media."""

    layers: tuple[Layer, ...]

    def __post_init__(self) -> None:
        if len(self.layers) < 2:
            raise ValueError("SampleStack needs at least environment and substrate")
        if self.layers[0].thickness is not None:
            raise ValueError("top environment layer must be semi-infinite")
        if self.layers[-1].thickness is not None:
            raise ValueError("bottom substrate layer must be semi-infinite")
        for layer in self.layers[1:-1]:
            if layer.thickness is None or layer.thickness < 0:
                raise ValueError("finite internal layers need non-negative thickness")

    @classmethod
    def from_layers(cls, layers: Iterable[Layer]) -> "SampleStack":
        return cls(tuple(layers))

    @property
    def eps_stack(self) -> np.ndarray:
        eps_layers = [np.asarray(layer.epsilon, dtype=complex) for layer in self.layers]
        broadcast = np.broadcast_arrays(*eps_layers)
        return np.stack(broadcast, axis=0)

    @property
    def tensor_stack(self) -> np.ndarray:
        eps_layers = [epsilon_as_tensor(layer.epsilon) for layer in self.layers]
        broadcast = np.broadcast_arrays(*eps_layers)
        return np.stack(broadcast, axis=0)

    @property
    def t_stack(self) -> np.ndarray:
        return np.array([layer.thickness for layer in self.layers[1:-1]], dtype=float)

    @property
    def beta_stack(self) -> np.ndarray:
        eps = self.eps_stack
        denominator = eps[1:] + eps[:-1]
        if np.any(denominator == 0):
            raise ZeroDivisionError("adjacent layer permittivities sum to zero")
        return (eps[1:] - eps[:-1]) / denominator

    @property
    def multilayer(self) -> bool:
        return len(self.layers) > 2

    @property
    def needs_azimuth_average(self) -> bool:
        """Return whether the stack response depends on in-plane q direction."""

        eps = self.tensor_stack
        off_diagonal_pairs = ((0, 1), (1, 0), (0, 2), (2, 0), (1, 2), (2, 1))
        has_off_diagonal = any(
            not np.allclose(eps[..., row, col], 0.0) for row, col in off_diagonal_pairs
        )
        has_in_plane_anisotropy = not np.allclose(eps[..., 0, 0], eps[..., 1, 1])
        return has_off_diagonal or has_in_plane_anisotropy

    @staticmethod
    def _layer_modes(
        epsilon: np.ndarray,
        qx: np.ndarray,
        qy: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return down/up electrostatic roots and normal admittances.

        The potential in each homogeneous layer is represented as
        ``phi = A exp(lambda_down z) + B exp(lambda_up z)`` with ``z`` positive
        downward. ``lambda_down`` is the root whose real part decays into the
        stack for passive isotropic media, i.e. ``lambda_down = -q``.
        """

        exx = epsilon[..., 0, 0]
        exy = epsilon[..., 0, 1]
        exz = epsilon[..., 0, 2]
        eyx = epsilon[..., 1, 0]
        eyy = epsilon[..., 1, 1]
        eyz = epsilon[..., 1, 2]
        ezx = epsilon[..., 2, 0]
        ezy = epsilon[..., 2, 1]
        ezz = epsilon[..., 2, 2]

        if np.any(ezz == 0):
            raise ZeroDivisionError("epsilon_zz must be non-zero for tensor reflection")

        in_plane = exx * qx**2 + (exy + eyx) * qx * qy + eyy * qy**2
        cross = (exz + ezx) * qx + (eyz + ezy) * qy
        b_term = 1j * cross
        discriminant = b_term**2 + 4 * ezz * in_plane
        sqrt_disc = np.sqrt(discriminant + 0j)
        root_1 = (-b_term + sqrt_disc) / (2 * ezz)
        root_2 = (-b_term - sqrt_disc) / (2 * ezz)

        use_root_1_down = np.real(root_1) <= np.real(root_2)
        lambda_down = np.where(use_root_1_down, root_1, root_2)
        lambda_up = np.where(use_root_1_down, root_2, root_1)

        y_down = -1j * (ezx * qx + ezy * qy) - ezz * lambda_down
        y_up = -1j * (ezx * qx + ezy * qy) - ezz * lambda_up
        return lambda_down, lambda_up, y_down, y_up

    def _refl_coef_qs_direction(self, q_values: np.ndarray, phi: float) -> np.ndarray:
        eps = self.tensor_stack
        response_shape = np.broadcast_shapes(eps.shape[1:-2], q_values.shape)
        eps_shape = eps.shape[1:-2]
        if len(eps_shape) < len(response_shape):
            eps = eps.reshape(
                (len(self.layers), *([1] * (len(response_shape) - len(eps_shape))), *eps_shape, 3, 3)
            )
        eps = np.broadcast_to(eps, (len(self.layers), *response_shape, 3, 3))
        q_values = np.broadcast_to(q_values, response_shape).astype(float)
        q_work = np.where(q_values == 0, 1e-30, q_values)
        qx = q_work * np.cos(phi)
        qy = q_work * np.sin(phi)

        lambda_down, lambda_up, y_down, y_up = self._layer_modes(eps, qx, qy)
        y_eff = np.asarray(y_down[-1], dtype=complex)

        for layer_index in range(len(self.layers) - 2, 0, -1):
            thickness = float(self.layers[layer_index].thickness or 0.0)
            y_1 = y_down[layer_index]
            y_2 = y_up[layer_index]
            denominator = y_2 - y_eff
            if np.any(denominator == 0):
                raise ZeroDivisionError("finite-layer admittance denominator is zero")
            mode_ratio = -((y_1 - y_eff) / denominator) * np.exp(
                (lambda_down[layer_index] - lambda_up[layer_index]) * thickness
            )
            input_denominator = 1 + mode_ratio
            if np.any(input_denominator == 0):
                raise ZeroDivisionError("finite-layer input admittance denominator is zero")
            y_eff = (y_1 + y_2 * mode_ratio) / input_denominator

        denominator = y_eff + y_down[0]
        if np.any(denominator == 0):
            raise ZeroDivisionError("top-interface admittance denominator is zero")
        return (y_eff - y_down[0]) / denominator

    def refl_coef_qs(
        self,
        q: float | np.ndarray | None = None,
        *,
        azimuth_count: int = 24,
    ) -> complex | np.ndarray:
        """Return effective quasi-static reflection coefficient.

        For a bulk sample this is the ordinary interface coefficient. For a
        multilayer sample, a standard electrostatic recursion is used:

            r_i = (beta_i + r_{i+1} exp(-2 q t_i))
                  / (1 + beta_i r_{i+1} exp(-2 q t_i))

        where ``t_i`` is the finite layer thickness below interface ``i``.
        For tensor epsilon, this method solves the quasi-static anisotropic
        layer roots from ``div(epsilon grad(phi)) = 0`` and averages
        ``r(q, phi)`` over in-plane azimuth for an axisymmetric tip.
        """

        q_values = np.asarray(0.0 if q is None else q, dtype=float)
        if np.any(q_values < 0):
            raise ValueError("q must be non-negative")
        if azimuth_count < 1:
            raise ValueError("azimuth_count must be at least 1")

        if self.needs_azimuth_average:
            angles = np.linspace(0, 2 * np.pi, azimuth_count, endpoint=False)
        else:
            angles = np.array([0.0])
        values = [self._refl_coef_qs_direction(q_values, float(phi)) for phi in angles]
        r_eff = np.mean(values, axis=0)

        if (np.isscalar(q) or q is None) and np.asarray(r_eff).shape == ():
            return complex(np.asarray(r_eff).item())
        return r_eff


def preset_sio2_si() -> SampleStack:
    """Common SiO2/Si substrate stack with editable starter constants."""

    return SampleStack.from_layers(
        (
            Layer("Air", 1.0),
            Layer("SiO2", complex(2.1, 0.0), thickness=285.0),
            Layer("Si", complex(11.7, 0.0)),
        )
    )


def preset_wse2_sio2_si() -> SampleStack:
    """WSe2/SiO2/Si starter stack.

    The WSe2 permittivity is an illustrative placeholder. Replace it with a
    literature value, oscillator model, or measured optical constants for real
    analysis.
    """

    return SampleStack.from_layers(
        (
            Layer("Air", 1.0),
            Layer("WSe2", complex(15.0, 1.0), thickness=0.7),
            Layer("SiO2", complex(2.1, 0.0), thickness=285.0),
            Layer("Si", complex(11.7, 0.0)),
        )
    )
