from __future__ import annotations

import numpy as np
import pytest

from ssnom.pdm import PointDipoleModel


def test_alpha0_scales_with_radius_cubed() -> None:
    small = PointDipoleModel(tip_radius=10, epsilon_tip=100)
    large = PointDipoleModel(tip_radius=20, epsilon_tip=100)

    assert large.alpha0 / small.alpha0 == pytest.approx(8)


def test_effective_polarizability_accepts_arrays() -> None:
    model = PointDipoleModel(tip_radius=25)
    values = model.effective_polarizability(np.array([1.0, 2.0, 3.0]), beta=0.5)

    assert values.shape == (3,)
    assert np.iscomplexobj(values)


def test_effective_polarizability_broadcasts_spectral_beta() -> None:
    model = PointDipoleModel(tip_radius=25)
    z = np.array([1.0, 2.0, 3.0])
    beta = np.array([0.2, 0.4])
    values = model.effective_polarizability(z[np.newaxis, :], beta[:, np.newaxis])

    assert values.shape == (2, 3)
    assert np.iscomplexobj(values)


def test_effective_polarizability_broadcasts_spectral_tip_and_beta() -> None:
    model = PointDipoleModel(
        tip_radius=25,
        epsilon_tip=np.array([-20 + 1j, -30 + 2j]),
    )
    z = np.array([1.0, 2.0, 3.0])
    beta = np.array([0.2, 0.4])
    values = model.effective_polarizability(z[np.newaxis, :], beta[:, np.newaxis])

    assert values.shape == (2, 3)
    assert np.iscomplexobj(values)


def test_effective_polarizability_rejects_negative_gap() -> None:
    model = PointDipoleModel(tip_radius=25)

    with pytest.raises(ValueError):
        model.effective_polarizability(-1.0, beta=0.5)
