from __future__ import annotations

import numpy as np
import pytest

from ssnom.materials import beta_halfspace
from ssnom.sample import Layer, SampleStack, preset_sio2_si, preset_wse2_sio2_si


def test_bulk_stack_matches_halfspace_beta() -> None:
    stack = SampleStack.from_layers((Layer("Air", 1), Layer("Si", 11.7)))

    assert stack.refl_coef_qs() == pytest.approx(beta_halfspace(11.7, 1))


def test_multilayer_beta_has_q_shape() -> None:
    stack = preset_sio2_si()
    q = np.linspace(0, 0.1, 32)
    beta = stack.refl_coef_qs(q)

    assert beta.shape == q.shape
    assert np.iscomplexobj(beta)


def test_wse2_preset_is_multilayer() -> None:
    stack = preset_wse2_sio2_si()

    assert stack.multilayer
    assert [layer.name for layer in stack.layers] == ["Air", "WSe2", "SiO2", "Si"]


def test_stack_accepts_spectral_epsilon() -> None:
    energy_eps = np.linspace(10, 12, 16) + 0.1j
    stack = SampleStack.from_layers((Layer("Air", 1), Layer("Film", energy_eps, 1), Layer("Si", 11.7)))

    beta = stack.refl_coef_qs(0.03)

    assert beta.shape == energy_eps.shape


def test_isotropic_tensor_matches_scalar_halfspace() -> None:
    scalar_stack = SampleStack.from_layers((Layer("Air", 1), Layer("Si", 11.7)))
    tensor_stack = SampleStack.from_layers((Layer("Air", np.eye(3)), Layer("Si", 11.7 * np.eye(3))))

    assert tensor_stack.refl_coef_qs(0.05) == pytest.approx(scalar_stack.refl_coef_qs(0.05))


def test_uniaxial_halfspace_uses_parallel_perpendicular_response() -> None:
    epsilon = np.diag([4.0, 4.0, 9.0]).astype(complex)
    stack = SampleStack.from_layers((Layer("Air", 1), Layer("uniaxial", epsilon)))
    expected = (np.sqrt(4.0 * 9.0) - 1.0) / (np.sqrt(4.0 * 9.0) + 1.0)

    assert stack.refl_coef_qs(0.05, azimuth_count=1) == pytest.approx(expected)


def test_full_tensor_halfspace_returns_azimuth_averaged_response() -> None:
    epsilon = np.array(
        [
            [4.0, 0.5, 0.2],
            [0.5, 5.0, -0.1],
            [0.2, -0.1, 9.0],
        ],
        dtype=complex,
    )
    stack = SampleStack.from_layers((Layer("Air", 1), Layer("low symmetry", epsilon)))

    beta = stack.refl_coef_qs(0.05, azimuth_count=16)

    assert np.asarray(beta).shape == ()
    assert np.iscomplexobj(beta)
