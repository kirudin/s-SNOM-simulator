"""Reusable material presets for s-SNOM starter calculations."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ssnom.materials import (
    drude_permittivity_energy,
    energy_ev_from_wavenumber_cm,
    lorentz_permittivity_energy,
)


DEFAULT_REFERENCE_ENERGY_EV = 1.65
COMPONENT_KEYS = ("xx", "yy", "zz")


@dataclass(frozen=True)
class MaterialPreset:
    """Named dielectric-function preset.

    These presets are intended as editable starter values, not a substitute for
    sample-specific measured optical constants.
    """

    key: str
    label: str
    model: str
    category: str
    tags: tuple[str, ...] = ()
    epsilon: complex = 1.0 + 0.0j
    eps_inf: float = 1.0
    plasma_ev: float = 0.0
    gamma_ev: float = 0.0
    resonance_ev: float = 1.8
    strength_ev2: float = 0.0
    default_thickness_nm: float | None = None
    note: str = ""
    source: str = ""
    epsilon_type: str = "Isotropic"
    component_specs: dict[str, dict[str, object]] = field(default_factory=dict)

    def epsilon_at(self, energy_ev: float | np.ndarray | None = None) -> complex | np.ndarray:
        energy = DEFAULT_REFERENCE_ENERGY_EV if energy_ev is None else energy_ev
        if self.model == "Constant":
            if energy_ev is None or np.isscalar(energy_ev):
                return complex(self.epsilon)
            return np.full_like(np.asarray(energy_ev, dtype=float), self.epsilon, dtype=complex)
        if self.model == "Drude":
            return drude_permittivity_energy(
                energy,
                eps_inf=self.eps_inf,
                plasma_ev=self.plasma_ev,
                gamma_ev=self.gamma_ev,
            )
        if self.model == "Lorentz oscillator":
            return lorentz_permittivity_energy(
                np.asarray(energy, dtype=float),
                eps_inf=self.eps_inf,
                resonance_ev=self.resonance_ev,
                strength_ev2=self.strength_ev2,
                gamma_ev=self.gamma_ev,
            )
        raise ValueError(f"unsupported material model: {self.model}")

    def to_layer_spec(self, layer_id: str, *, thickness: float | None = None) -> dict[str, object]:
        epsilon = self.epsilon_at(None)
        layer_spec: dict[str, object] = {
            "id": layer_id,
            "material_key": self.key,
            "name": self.label,
            "epsilon": complex(epsilon),
            "eps_model": self.model,
            "eps_inf": self.eps_inf,
            "plasma_ev": self.plasma_ev,
            "gamma_ev": self.gamma_ev,
            "resonance_ev": self.resonance_ev,
            "strength_ev2": self.strength_ev2,
            "thickness": self.default_thickness_nm if thickness is None else thickness,
        }
        if self.component_specs:
            component_specs = {
                component: dict(self.component_specs[component])
                for component in COMPONENT_KEYS
                if component in self.component_specs
            }
            layer_spec["epsilon_type"] = self.epsilon_type
            layer_spec["epsilon_components"] = component_specs
            layer_spec["epsilon_perp"] = complex(component_specs.get("zz", {}).get("epsilon", epsilon))
            layer_spec["epsilon_tensor"] = tuple(
                tuple(
                    complex(component_specs.get(COMPONENT_KEYS[row], {}).get("epsilon", epsilon))
                    if row == col
                    else 0.0 + 0.0j
                    for col in range(3)
                )
                for row in range(3)
            )
        return layer_spec


def _constant_component(epsilon: complex) -> dict[str, object]:
    value = complex(epsilon)
    return {
        "epsilon": value,
        "eps_model": "Constant",
        "eps_inf": max(value.real, 1.0),
        "plasma_ev": 0.0,
        "gamma_ev": 0.08,
        "resonance_ev": 1.8,
        "strength_ev2": 0.2,
        "user_axis_unit": "energy (eV)",
        "user_epsilon_table": "",
    }


def _lorentz_component(
    *,
    eps_inf: float,
    resonance_ev: float,
    strength_ev2: float,
    gamma_ev: float,
) -> dict[str, object]:
    epsilon = complex(
        lorentz_permittivity_energy(
            np.asarray(DEFAULT_REFERENCE_ENERGY_EV),
            eps_inf=eps_inf,
            resonance_ev=resonance_ev,
            strength_ev2=strength_ev2,
            gamma_ev=gamma_ev,
        )
    )
    return {
        "epsilon": epsilon,
        "eps_model": "Lorentz oscillator",
        "eps_inf": eps_inf,
        "plasma_ev": 0.0,
        "gamma_ev": gamma_ev,
        "resonance_ev": resonance_ev,
        "strength_ev2": strength_ev2,
        "user_axis_unit": "energy (eV)",
        "user_epsilon_table": "",
    }


def _phonon_lorentz_component(
    *,
    eps_inf: float,
    to_cm: float,
    lo_cm: float,
    gamma_cm: float,
) -> dict[str, object]:
    to_ev = float(energy_ev_from_wavenumber_cm(to_cm))
    lo_ev = float(energy_ev_from_wavenumber_cm(lo_cm))
    gamma_ev = float(energy_ev_from_wavenumber_cm(gamma_cm))
    strength_ev2 = eps_inf * (lo_ev**2 - to_ev**2)
    spec = _lorentz_component(
        eps_inf=eps_inf,
        resonance_ev=to_ev,
        strength_ev2=strength_ev2,
        gamma_ev=gamma_ev,
    )
    spec.update(
        {
            "phonon_to_cm": to_cm,
            "phonon_lo_cm": lo_cm,
            "phonon_gamma_cm": gamma_cm,
        }
    )
    return spec


def _uniaxial_tmd_components(
    *,
    eps_inf: float,
    resonance_ev: float,
    strength_ev2: float,
    gamma_ev: float,
) -> dict[str, dict[str, object]]:
    in_plane = _lorentz_component(
        eps_inf=eps_inf,
        resonance_ev=resonance_ev,
        strength_ev2=strength_ev2,
        gamma_ev=gamma_ev,
    )
    out_of_plane = _constant_component(complex(eps_inf, 0.0))
    return {"xx": dict(in_plane), "yy": dict(in_plane), "zz": out_of_plane}


MATERIAL_LIBRARY: dict[str, MaterialPreset] = {
    "air": MaterialPreset(
        key="air",
        label="Air",
        model="Constant",
        category="Environment",
        epsilon=1.0 + 0.0j,
        default_thickness_nm=None,
        note="Semi-infinite top environment used by the stack model.",
    ),
    "sio2": MaterialPreset(
        key="sio2",
        label="SiO2",
        model="Constant",
        category="Si family",
        epsilon=2.1 + 0.0j,
        default_thickness_nm=285.0,
        note="Common thermal oxide substrate starter value.",
    ),
    "si": MaterialPreset(
        key="si",
        label="Si",
        model="Constant",
        category="Si family",
        epsilon=11.7 + 0.0j,
        default_thickness_nm=None,
        note="Semi-infinite silicon substrate or tip starter value.",
    ),
    "mos2": MaterialPreset(
        key="mos2",
        label="MoS2",
        model="Lorentz oscillator",
        category="TMD",
        eps_inf=7.6,
        resonance_ev=1.88,
        strength_ev2=0.55,
        gamma_ev=0.06,
        default_thickness_nm=0.65,
        note="Single A-exciton Lorentz starter for monolayer MoS2; replace with measured data for quantitative work.",
        source="Li et al., Phys. Rev. B 90, 205422 (2014), monolayer TMD dielectric function 1.5-3 eV.",
        epsilon_type="Uniaxial",
        component_specs=_uniaxial_tmd_components(
            eps_inf=7.6,
            resonance_ev=1.88,
            strength_ev2=0.55,
            gamma_ev=0.06,
        ),
    ),
    "mose2": MaterialPreset(
        key="mose2",
        label="MoSe2",
        model="Lorentz oscillator",
        category="TMD",
        eps_inf=8.5,
        resonance_ev=1.55,
        strength_ev2=0.65,
        gamma_ev=0.05,
        default_thickness_nm=0.70,
        note="Single A-exciton Lorentz starter for monolayer MoSe2; replace with measured data for quantitative work.",
        source="Li et al., Phys. Rev. B 90, 205422 (2014), monolayer TMD dielectric function 1.5-3 eV.",
        epsilon_type="Uniaxial",
        component_specs=_uniaxial_tmd_components(
            eps_inf=8.5,
            resonance_ev=1.55,
            strength_ev2=0.65,
            gamma_ev=0.05,
        ),
    ),
    "ws2": MaterialPreset(
        key="ws2",
        label="WS2",
        model="Lorentz oscillator",
        category="TMD",
        eps_inf=7.0,
        resonance_ev=2.02,
        strength_ev2=0.65,
        gamma_ev=0.06,
        default_thickness_nm=0.62,
        note="Single A-exciton Lorentz starter for monolayer WS2; replace with measured data for quantitative work.",
        source="Li et al., Phys. Rev. B 90, 205422 (2014), monolayer TMD dielectric function 1.5-3 eV.",
        epsilon_type="Uniaxial",
        component_specs=_uniaxial_tmd_components(
            eps_inf=7.0,
            resonance_ev=2.02,
            strength_ev2=0.65,
            gamma_ev=0.06,
        ),
    ),
    "wse2": MaterialPreset(
        key="wse2",
        label="WSe2",
        model="Lorentz oscillator",
        category="TMD",
        eps_inf=8.0,
        resonance_ev=1.65,
        strength_ev2=0.8,
        gamma_ev=0.05,
        default_thickness_nm=0.7,
        note="Single A-exciton Lorentz starter for monolayer WSe2; replace with measured data for quantitative work.",
        source="Li et al., Phys. Rev. B 90, 205422 (2014), monolayer TMD dielectric function 1.5-3 eV.",
        epsilon_type="Uniaxial",
        component_specs=_uniaxial_tmd_components(
            eps_inf=8.0,
            resonance_ev=1.65,
            strength_ev2=0.8,
            gamma_ev=0.05,
        ),
    ),
    "hbn": MaterialPreset(
        key="hbn",
        label="h-BN",
        model="Lorentz oscillator",
        category="Hyperbolic material",
        eps_inf=4.87,
        resonance_ev=float(energy_ev_from_wavenumber_cm(1370.0)),
        strength_ev2=4.87
        * (
            float(energy_ev_from_wavenumber_cm(1610.0)) ** 2
            - float(energy_ev_from_wavenumber_cm(1370.0)) ** 2
        ),
        gamma_ev=float(energy_ev_from_wavenumber_cm(5.0)),
        default_thickness_nm=20.0,
        note="Uniaxial h-BN phonon Lorentz starter: xx/yy basal plane, zz out-of-plane.",
        source="Caldwell/Giles h-BN phonon-polariton parameters; commonly used TO/LO Reststrahlen model.",
        epsilon_type="Uniaxial",
        component_specs={
            "xx": _phonon_lorentz_component(eps_inf=4.87, to_cm=1370.0, lo_cm=1610.0, gamma_cm=5.0),
            "yy": _phonon_lorentz_component(eps_inf=4.87, to_cm=1370.0, lo_cm=1610.0, gamma_cm=5.0),
            "zz": _phonon_lorentz_component(eps_inf=2.95, to_cm=780.0, lo_cm=830.0, gamma_cm=4.0),
        },
    ),
    "alpha_moo3": MaterialPreset(
        key="alpha_moo3",
        label="alpha-MoO3",
        model="Lorentz oscillator",
        category="Hyperbolic material",
        eps_inf=6.03,
        resonance_ev=float(energy_ev_from_wavenumber_cm(821.4)),
        strength_ev2=6.03
        * (
            float(energy_ev_from_wavenumber_cm(963.0)) ** 2
            - float(energy_ev_from_wavenumber_cm(821.4)) ** 2
        ),
        gamma_ev=float(energy_ev_from_wavenumber_cm(6.0)),
        default_thickness_nm=100.0,
        note="Biaxial alpha-MoO3 phonon Lorentz starter using principal xx, yy, zz Reststrahlen axes.",
        source="Alvarez-Perez et al., Adv. Mater. 32, 1908176 (2020); Vanderbilt dielectric-function dataset.",
        epsilon_type="Full 3x3",
        component_specs={
            "xx": _phonon_lorentz_component(eps_inf=6.03, to_cm=821.4, lo_cm=963.0, gamma_cm=6.0),
            "yy": _phonon_lorentz_component(eps_inf=6.31, to_cm=544.6, lo_cm=850.1, gamma_cm=9.5),
            "zz": _phonon_lorentz_component(eps_inf=4.42, to_cm=956.7, lo_cm=1006.9, gamma_cm=1.5),
        },
    ),
    "au": MaterialPreset(
        key="au",
        label="Au",
        model="Drude",
        category="Metal",
        eps_inf=9.84,
        plasma_ev=9.03,
        gamma_ev=0.072,
        default_thickness_nm=40.0,
        note="Editable Drude starter values.",
    ),
    "ag": MaterialPreset(
        key="ag",
        label="Ag",
        model="Drude",
        category="Metal",
        eps_inf=5.45,
        plasma_ev=9.01,
        gamma_ev=0.021,
        default_thickness_nm=40.0,
        note="Editable Drude starter values.",
    ),
    "pt": MaterialPreset(
        key="pt",
        label="Pt",
        model="Drude",
        category="Metal",
        eps_inf=9.0,
        plasma_ev=9.59,
        gamma_ev=0.10,
        default_thickness_nm=30.0,
        note="Editable lossy-metal Drude starter values.",
    ),
}


MATERIAL_PRESET_ORDER = (
    "air",
    "sio2",
    "si",
    "hbn",
    "alpha_moo3",
    "mos2",
    "mose2",
    "ws2",
    "wse2",
    "au",
    "ag",
    "pt",
)
TIP_PRESET_ORDER = ("au", "ag", "pt", "si")


def material_preset(key: str) -> MaterialPreset:
    try:
        return MATERIAL_LIBRARY[key]
    except KeyError as exc:
        raise KeyError(f"unknown material preset: {key}") from exc


def material_labels(keys: tuple[str, ...] = MATERIAL_PRESET_ORDER) -> dict[str, str]:
    return {key: MATERIAL_LIBRARY[key].label for key in keys}


def material_key_from_label(label: str) -> str | None:
    normalized = label.strip().lower()
    for key, preset in MATERIAL_LIBRARY.items():
        if preset.label.lower() == normalized or key == normalized:
            return key
    return None
