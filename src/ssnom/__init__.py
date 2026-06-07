"""Small s-SNOM modeling toolkit."""

from ssnom.demodulation import (
    DemodulationResult,
    demodulate_tapping,
    demodulate_tapping_batched,
    normalize_to_reference,
)
from ssnom.materials import (
    beta_halfspace,
    drude_permittivity_energy,
    energy_ev_from_frequency_thz,
    energy_ev_from_wavelength_nm,
    energy_ev_from_wavenumber_cm,
    frequency_thz_from_energy_ev,
    tabulated_permittivity_energy,
    wavelength_nm_from_energy_ev,
    wavenumber_cm_from_energy_ev,
)
from ssnom.material_library import (
    MATERIAL_LIBRARY,
    MaterialPreset,
    material_preset,
)
from ssnom.fdm import FiniteDipoleModel
from ssnom.pdm import PointDipoleModel
from ssnom.sample import Layer, SampleStack

__all__ = [
    "DemodulationResult",
    "FiniteDipoleModel",
    "Layer",
    "PointDipoleModel",
    "SampleStack",
    "MATERIAL_LIBRARY",
    "MaterialPreset",
    "beta_halfspace",
    "demodulate_tapping",
    "demodulate_tapping_batched",
    "drude_permittivity_energy",
    "energy_ev_from_frequency_thz",
    "energy_ev_from_wavelength_nm",
    "energy_ev_from_wavenumber_cm",
    "frequency_thz_from_energy_ev",
    "material_preset",
    "normalize_to_reference",
    "tabulated_permittivity_energy",
    "wavelength_nm_from_energy_ev",
    "wavenumber_cm_from_energy_ev",
]
