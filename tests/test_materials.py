from __future__ import annotations

import pytest

from ssnom.material_library import MATERIAL_LIBRARY, material_preset
from ssnom.materials import beta_halfspace
from ssnom.materials import constant_permittivity, lorentz_permittivity_energy
from ssnom.materials import (
    drude_permittivity_energy,
    energy_ev_from_frequency_thz,
    energy_ev_from_wavelength_nm,
    energy_ev_from_wavenumber_cm,
    frequency_thz_from_energy_ev,
    tabulated_permittivity_energy,
    wavelength_nm_from_energy_ev,
    wavenumber_cm_from_energy_ev,
)


def test_beta_halfspace_matches_definition() -> None:
    assert beta_halfspace(3 + 1j, 1) == pytest.approx((2 + 1j) / (4 + 1j))


def test_beta_halfspace_rejects_zero_denominator() -> None:
    with pytest.raises(ZeroDivisionError):
        beta_halfspace(-1, 1)


def test_constant_permittivity_matches_energy_shape() -> None:
    energy = pytest.importorskip("numpy").linspace(1.0, 2.0, 5)

    eps = constant_permittivity(energy, 3 + 0.1j)

    assert eps.shape == energy.shape
    assert eps[0] == 3 + 0.1j


def test_lorentz_permittivity_energy_is_complex_spectrum() -> None:
    np = pytest.importorskip("numpy")
    energy = np.linspace(1.5, 2.0, 8)

    eps = lorentz_permittivity_energy(
        energy,
        eps_inf=10,
        resonance_ev=1.72,
        strength_ev2=0.3,
        gamma_ev=0.05,
    )

    assert eps.shape == energy.shape
    assert np.iscomplexobj(eps)


def test_drude_permittivity_energy_is_complex_spectrum() -> None:
    np = pytest.importorskip("numpy")
    energy = np.linspace(1.5, 2.0, 8)

    eps = drude_permittivity_energy(
        energy,
        eps_inf=9.84,
        plasma_ev=9.03,
        gamma_ev=0.072,
    )

    assert eps.shape == energy.shape
    assert np.iscomplexobj(eps)
    assert eps.real.mean() < 0


def test_tabulated_permittivity_energy_interpolates_complex_values() -> None:
    np = pytest.importorskip("numpy")
    table_energy = np.array([1.0, 2.0, 3.0])
    table_epsilon = np.array([2 + 0.1j, 4 + 0.3j, 6 + 0.5j])

    eps = tabulated_permittivity_energy(np.array([1.5, 2.5]), table_energy, table_epsilon)

    assert eps[0] == pytest.approx(3 + 0.2j)
    assert eps[1] == pytest.approx(5 + 0.4j)


def test_material_library_contains_common_presets() -> None:
    assert {
        "au",
        "ag",
        "pt",
        "si",
        "sio2",
        "air",
        "mos2",
        "mose2",
        "ws2",
        "wse2",
        "hbn",
        "alpha_moo3",
    }.issubset(MATERIAL_LIBRARY)

    au = material_preset("au")
    assert au.model == "Drude"
    assert au.epsilon_at(1.65).real < 0


def test_material_library_uses_compact_material_families() -> None:
    metal_keys = {
        key
        for key, preset in MATERIAL_LIBRARY.items()
        if preset.category == "Metal"
    }
    tmd_keys = {
        key
        for key, preset in MATERIAL_LIBRARY.items()
        if preset.category == "TMD"
    }
    hyperbolic_keys = {
        key
        for key, preset in MATERIAL_LIBRARY.items()
        if preset.category == "Hyperbolic material"
    }
    si_family_keys = {
        key
        for key, preset in MATERIAL_LIBRARY.items()
        if preset.category == "Si family"
    }

    assert metal_keys == {"au", "ag", "pt"}
    assert tmd_keys == {"mos2", "mose2", "ws2", "wse2"}
    assert hyperbolic_keys == {"hbn", "alpha_moo3"}
    assert si_family_keys == {"si", "sio2"}


def test_material_library_includes_tensor_polar_materials() -> None:
    hbn = material_preset("hbn")
    moo3 = material_preset("alpha_moo3")

    assert hbn.epsilon_type == "Uniaxial"
    assert set(hbn.component_specs) == {"xx", "yy", "zz"}
    assert hbn.component_specs["xx"]["phonon_to_cm"] == pytest.approx(1370.0)
    assert moo3.epsilon_type == "Full 3x3"
    assert set(moo3.component_specs) == {"xx", "yy", "zz"}
    assert moo3.category == "Hyperbolic material"


def test_energy_axis_conversions() -> None:
    assert wavelength_nm_from_energy_ev(1.0) == pytest.approx(1239.841984)
    assert frequency_thz_from_energy_ev(1.0) == pytest.approx(241.798924)
    assert wavenumber_cm_from_energy_ev(1.0) == pytest.approx(8065.543937)
    assert energy_ev_from_wavelength_nm(1239.841984) == pytest.approx(1.0)
    assert energy_ev_from_frequency_thz(241.798924) == pytest.approx(1.0)
    assert energy_ev_from_wavenumber_cm(8065.543937) == pytest.approx(1.0)
