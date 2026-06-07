"""Material response helpers for near-field models."""

from __future__ import annotations

import numpy as np


HC_EV_NM = 1239.8419843320026
EV_TO_FREQUENCY_THZ = 241.7989242084918
EV_TO_WAVENUMBER_CM = 8065.543937349211


def wavelength_nm_from_energy_ev(energy_ev: float | np.ndarray) -> float | np.ndarray:
    """Convert photon energy in eV to vacuum wavelength in nm."""

    energy = np.asarray(energy_ev, dtype=float)
    if np.any(energy <= 0):
        raise ValueError("energy_ev must be positive")
    wavelength = HC_EV_NM / energy
    if np.isscalar(energy_ev):
        return float(wavelength)
    return wavelength


def energy_ev_from_wavelength_nm(wavelength_nm: float | np.ndarray) -> float | np.ndarray:
    """Convert vacuum wavelength in nm to photon energy in eV."""

    wavelength = np.asarray(wavelength_nm, dtype=float)
    if np.any(wavelength <= 0):
        raise ValueError("wavelength_nm must be positive")
    energy = HC_EV_NM / wavelength
    if np.isscalar(wavelength_nm):
        return float(energy)
    return energy


def frequency_thz_from_energy_ev(energy_ev: float | np.ndarray) -> float | np.ndarray:
    """Convert photon energy in eV to optical frequency in THz."""

    frequency = np.asarray(energy_ev, dtype=float) * EV_TO_FREQUENCY_THZ
    if np.isscalar(energy_ev):
        return float(frequency)
    return frequency


def energy_ev_from_frequency_thz(frequency_thz: float | np.ndarray) -> float | np.ndarray:
    """Convert optical frequency in THz to photon energy in eV."""

    frequency = np.asarray(frequency_thz, dtype=float)
    if np.any(frequency <= 0):
        raise ValueError("frequency_thz must be positive")
    energy = frequency / EV_TO_FREQUENCY_THZ
    if np.isscalar(frequency_thz):
        return float(energy)
    return energy


def wavenumber_cm_from_energy_ev(energy_ev: float | np.ndarray) -> float | np.ndarray:
    """Convert photon energy in eV to wavenumber in cm^-1."""

    wavenumber = np.asarray(energy_ev, dtype=float) * EV_TO_WAVENUMBER_CM
    if np.isscalar(energy_ev):
        return float(wavenumber)
    return wavenumber


def energy_ev_from_wavenumber_cm(wavenumber_cm: float | np.ndarray) -> float | np.ndarray:
    """Convert wavenumber in cm^-1 to photon energy in eV."""

    wavenumber = np.asarray(wavenumber_cm, dtype=float)
    if np.any(wavenumber <= 0):
        raise ValueError("wavenumber_cm must be positive")
    energy = wavenumber / EV_TO_WAVENUMBER_CM
    if np.isscalar(wavenumber_cm):
        return float(energy)
    return energy


def beta_halfspace(
    epsilon_sample: complex | np.ndarray,
    epsilon_env: complex | np.ndarray = 1.0,
) -> complex | np.ndarray:
    """Return the quasi-static half-space coupling factor.

    beta = (eps_sample - eps_env) / (eps_sample + eps_env)
    """

    denominator = np.asarray(epsilon_sample) + np.asarray(epsilon_env)
    if np.any(denominator == 0):
        raise ZeroDivisionError("epsilon_sample + epsilon_env must be non-zero")
    beta = (np.asarray(epsilon_sample) - np.asarray(epsilon_env)) / denominator
    if np.isscalar(epsilon_sample) and np.isscalar(epsilon_env):
        return complex(beta)
    return beta


def constant_permittivity(
    energy_ev: np.ndarray,
    epsilon: complex,
) -> np.ndarray:
    """Return an energy-independent dielectric function."""

    return np.full_like(energy_ev, fill_value=epsilon, dtype=complex)


def tabulated_permittivity_energy(
    energy_ev: float | np.ndarray,
    table_energy_ev: np.ndarray,
    table_epsilon: np.ndarray,
) -> complex | np.ndarray:
    """Interpolate a tabulated dielectric function on an energy axis."""

    target_energy = np.asarray(energy_ev, dtype=float)
    source_energy = np.asarray(table_energy_ev, dtype=float)
    source_epsilon = np.asarray(table_epsilon, dtype=complex)
    if source_energy.ndim != 1 or source_epsilon.ndim != 1:
        raise ValueError("tabulated energy and epsilon must be one-dimensional")
    if source_energy.size != source_epsilon.size:
        raise ValueError("tabulated energy and epsilon must have the same length")
    if source_energy.size == 0:
        raise ValueError("tabulated epsilon must contain at least one row")
    if np.any(target_energy <= 0) or np.any(source_energy <= 0):
        raise ValueError("energy_ev must be positive")
    if source_energy.size == 1:
        epsilon = np.full_like(target_energy, source_epsilon[0], dtype=complex)
    else:
        sort_index = np.argsort(source_energy)
        energy_sorted = source_energy[sort_index]
        epsilon_sorted = source_epsilon[sort_index]
        if np.any(np.diff(energy_sorted) == 0):
            raise ValueError("tabulated energy values must be unique")
        epsilon = np.interp(target_energy, energy_sorted, epsilon_sorted.real) + 1j * np.interp(
            target_energy,
            energy_sorted,
            epsilon_sorted.imag,
        )
    if np.isscalar(energy_ev):
        return complex(epsilon)
    return epsilon


def lorentz_permittivity_energy(
    energy_ev: np.ndarray,
    *,
    eps_inf: float,
    resonance_ev: float,
    strength_ev2: float,
    gamma_ev: float,
) -> np.ndarray:
    """Simple Lorentz oscillator dielectric function on an energy axis.

    eps(E) = eps_inf + S / (E0^2 - E^2 - i gamma E)
    """

    energy = np.asarray(energy_ev, dtype=float)
    denominator = resonance_ev**2 - energy**2 - 1j * gamma_ev * energy
    if np.any(denominator == 0):
        raise ZeroDivisionError("Lorentz oscillator denominator is zero")
    return eps_inf + strength_ev2 / denominator


def drude_permittivity_energy(
    energy_ev: float | np.ndarray,
    *,
    eps_inf: float,
    plasma_ev: float,
    gamma_ev: float,
) -> complex | np.ndarray:
    """Simple Drude dielectric function on an energy axis.

    eps(E) = eps_inf - wp^2 / (E^2 + i gamma E)
    """

    energy = np.asarray(energy_ev, dtype=float)
    if np.any(energy <= 0):
        raise ValueError("energy_ev must be positive")
    denominator = energy**2 + 1j * gamma_ev * energy
    epsilon = eps_inf - plasma_ev**2 / denominator
    if np.isscalar(energy_ev):
        return complex(epsilon)
    return epsilon
