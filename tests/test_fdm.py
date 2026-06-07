from __future__ import annotations

import numpy as np
import pytest

from ssnom.fdm import FiniteDipoleModel
from ssnom.sample import Layer, SampleStack, preset_sio2_si


def test_q_averaged_reflection_matches_bulk_beta() -> None:
    stack = SampleStack.from_layers((Layer("Air", 1), Layer("Si", 11.7)))
    model = FiniteDipoleModel(tip_radius=25, tip_length=200, quadrature_points=24)
    z = np.array([1.0, 5.0, 15.0])

    beta_eff = model.effective_reflection(stack, z)

    assert beta_eff.shape == z.shape
    assert beta_eff == pytest.approx(np.full_like(z, stack.refl_coef_qs(), dtype=complex))


def test_effective_polarizability_accepts_spectral_stack() -> None:
    epsilon = np.linspace(3.0, 6.0, 5) + 0.2j
    stack = SampleStack.from_layers((Layer("Air", 1), Layer("Film", epsilon)))
    model = FiniteDipoleModel(tip_radius=25, tip_length=200, quadrature_points=16)
    z = np.array([1.0, 2.0, 3.0])

    values = model.effective_polarizability(z, stack)

    assert values.shape == (epsilon.size, z.size)
    assert np.iscomplexobj(values)


def test_effective_polarizability_accepts_multilayer_stack() -> None:
    model = FiniteDipoleModel(tip_radius=25, tip_length=200, quadrature_points=12)
    z = np.array([1.0, 3.0])

    values = model.effective_polarizability(z, preset_sio2_si())

    assert values.shape == z.shape
    assert np.iscomplexobj(values)


def test_fdm_rejects_invalid_geometry() -> None:
    with pytest.raises(ValueError):
        FiniteDipoleModel(tip_radius=25, tip_length=20)


def test_effective_reflection_rejects_negative_gap() -> None:
    model = FiniteDipoleModel(tip_radius=25, tip_length=200)

    with pytest.raises(ValueError):
        model.effective_reflection(preset_sio2_si(), -1.0)
