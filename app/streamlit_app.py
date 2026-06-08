from __future__ import annotations

import csv
from datetime import datetime
import hashlib
from html import escape
import importlib
import io
import json
import re
import sys
from time import perf_counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ssnom import PointDipoleModel, demodulate_tapping, demodulate_tapping_batched
from ssnom.fdm import FiniteDipoleModel
from ssnom.materials import (
    beta_halfspace,
    drude_permittivity_energy,
    energy_ev_from_frequency_thz,
    energy_ev_from_wavelength_nm,
    energy_ev_from_wavenumber_cm,
    frequency_thz_from_energy_ev,
    lorentz_permittivity_energy,
    tabulated_permittivity_energy,
    wavelength_nm_from_energy_ev,
    wavenumber_cm_from_energy_ev,
)
import ssnom.material_library as material_library_module

material_library_module = importlib.reload(material_library_module)

from ssnom.material_library import (
    DEFAULT_REFERENCE_ENERGY_EV,
    MATERIAL_LIBRARY,
    MATERIAL_PRESET_ORDER,
    TIP_PRESET_ORDER,
    MaterialPreset,
    material_key_from_label,
    material_labels,
    material_preset,
)
from ssnom.sample import (
    Layer,
    SampleStack,
    epsilon_as_tensor,
    epsilon_component,
    preset_sio2_si,
    preset_wse2_sio2_si,
)


st.set_page_config(page_title="s-SNOM PDM/FDM", layout="wide")


APP_CREATOR = "Hwi Je Woo"
APP_VERSION = "0.1 V"
APP_RELEASE_DATE = "2026-06-06"
APP_CONTACT_EMAIL = "hjwoo.aron@gmail.com"
USER_MATERIAL_LIBRARY_PATH = Path(__file__).resolve().parents[1] / "user_materials.json"
DEFAULT_STACK_PRESET_NAME = "WSe2 / SiO2 / Si"

LAYER_PALETTE = (
    "#dbeafe",
    "#f8c471",
    "#9fd3c7",
    "#c7b9ff",
    "#f2a7b8",
    "#b8d957",
    "#f4d35e",
)

NATURE_COLORS = (
    "#0072B2",
    "#D55E00",
    "#009E73",
    "#CC79A7",
    "#E69F00",
    "#56B4E9",
    "#000000",
)
NATURE_AXIS = "#202124"
NATURE_GRID = "#d6d6d6"
DEFAULT_PLOT_LINE_WIDTH = 1.6
MATERIAL_CATEGORY_ORDER = ("TMD", "Metal", "Hyperbolic material", "Si family", "Environment")

AXIS_OPTIONS = ("energy (eV)", "wavelength (nm)", "frequency (THz)", "wavenumber (cm^-1)")
AXIS_BUTTON_LABELS = {
    "energy (eV)": "Energy",
    "wavelength (nm)": "Wavelength",
    "frequency (THz)": "Frequency",
    "wavenumber (cm^-1)": "Wavenumber",
}
MAIN_VIEW_OPTIONS = ("Simulator", "Material library")
MAIN_VIEW_QUERY_VALUES = {
    "Simulator": "simulator",
    "Material library": "material_library",
}
MAIN_VIEW_FROM_QUERY = {value: label for label, value in MAIN_VIEW_QUERY_VALUES.items()}
DEFAULT_SWEEP_ENERGY_EV = (1.45, 1.90)
EPSILON_MODEL_OPTIONS = ("Constant", "Lorentz oscillator", "Drude", "User defined")
EPSILON_TYPE_OPTIONS = ("Isotropic", "Uniaxial", "Full 3x3")
EPSILON_DAMPING_MIN_EV = 0.0
EPSILON_DAMPING_STEP_EV = 0.0001
EPSILON_DAMPING_FORMAT = "%.6g"
PRINCIPAL_COMPONENTS = ("xx", "yy", "zz")
TENSOR_COMPONENT_LABELS = (
    ("xx", 0, 0),
    ("xy", 0, 1),
    ("xz", 0, 2),
    ("yx", 1, 0),
    ("yy", 1, 1),
    ("yz", 1, 2),
    ("zx", 2, 0),
    ("zy", 2, 1),
    ("zz", 2, 2),
)

PARAM_HINTS = {
    "model": "Choose the near-field interaction model used when Apply calculation is clicked.",
    "tip_radius": "Apex radius R of the probe tip. Smaller R increases near-field confinement and changes demodulated contrast.",
    "tip_material": "Optical material assigned to the tip. FDM v1 assumes a conducting spheroid, so this mainly affects PDM for now.",
    "tip_epsilon_model": "Model used to define the complex dielectric function of a custom tip.",
    "tip_eps_inf": "High-frequency background permittivity used by Drude/Lorentz dielectric models.",
    "tip_plasma_ev": "Drude plasma energy. Larger values make the metal response more strongly negative.",
    "tip_gamma_ev": "Damping/broadening energy. Larger gamma broadens and weakens resonant features.",
    "tip_table_axis": "Axis used by the custom tabulated tip dielectric function.",
    "tip_epsilon_table": "Rows of axis value, Re epsilon, Im epsilon for interpolation across the calculation range.",
    "fdm_tip_length": "Prolate spheroid half-length L used by the finite-dipole geometry function.",
    "fdm_g_factor": "Empirical FDM geometry factor controlling how much induced charge contributes to the near-field interaction.",
    "fdm_charge_factor": "Representative charge height a_eff/R used in the q-averaged multilayer beta kernel.",
    "fdm_q_points": "Number of near-field momentum samples used in the q integral. Higher values resolve the finite-tip interaction more accurately.",
    "fdm_azimuth": "Number of in-plane momentum directions. Values above 1 matter mainly for rotated or in-plane-anisotropic tensor layers.",
    "z_min": "Minimum tip-sample gap at the bottom of the tapping cycle.",
    "amplitude": "Tapping amplitude A in z(t)=zmin+A(1+cos t).",
    "samples_per_period": "Time samples per tapping period used for Fourier demodulation.",
    "orders": "Comma-separated harmonic orders to demodulate, for example 2, 3, 4.",
    "x_axis": "Display axis for spectra. Internally the calculation is converted to energy.",
    "axis_min": "Lower bound of the selected sweep axis.",
    "axis_max": "Upper bound of the selected sweep axis.",
    "energy_points": "Number of calculation points in the spectral sweep. More points resolve sharper features but take longer.",
    "unwrap_phase": "Unwrap phase curves across the sweep to remove 360-degree jumps.",
    "normalize": "Divide sample harmonics by the SiO2/Si reference harmonics.",
    "material_preset": "Load a library material model into this layer.",
    "layer_name": "Display name used in the stack schematic, legends, and tables.",
    "epsilon_type": "Isotropic uses one epsilon(E); uniaxial uses in-plane xx=yy plus out-of-plane zz; full 3x3 uses principal xx, yy, zz components.",
    "epsilon_model": "Functional form used to generate epsilon(E) for this tensor component.",
    "epsilon_real": "Real part of constant complex permittivity.",
    "epsilon_imag": "Imaginary part of constant complex permittivity, representing optical loss.",
    "resonance_ev": "Lorentz oscillator resonance energy E0.",
    "strength_ev2": "Lorentz oscillator strength S in eV^2.",
    "gamma_ev": "Oscillator damping/broadening energy.",
    "plasma_ev": "Drude plasma energy.",
    "table_axis": "Physical axis used by this component table. The x column is converted to energy internally.",
    "epsilon_table": "Use three columns: x, eps_real, eps_imag. CSV/TSV/XLSX uploads use the first three numeric columns.",
    "in_plane_rotation": "Rotation of principal in-plane axes around the surface normal.",
    "out_of_plane_tilt": "Tilt that mixes in-plane and out-of-plane tensor components.",
    "thickness": "Physical layer thickness. Environment and substrate are semi-infinite.",
    "library_detail": "Material whose dielectric model and parameters are shown in the library tab.",
    "library_axis": "Axis used for plotting material-library dielectric functions.",
    "library_points": "Number of points used in the library dielectric preview plot.",
    "plot_line_width": "Line thickness used by spectrum and dielectric-function plots. This changes display only and does not require Apply calculation.",
}


def hint(name: str) -> str:
    return PARAM_HINTS[name]


def preset_selectbox(label: str, options, *args, container=st, **kwargs):
    """Select from fixed presets without a free-text/search input surface."""
    kwargs.setdefault("accept_new_options", False)
    kwargs.setdefault("filter_mode", None)
    return container.selectbox(label, options, *args, **kwargs)


def render_axis_unit_buttons(label: str, key: str, default: str) -> str:
    current = str(st.session_state.get(key, default))
    if current not in AXIS_OPTIONS:
        current = default if default in AXIS_OPTIONS else AXIS_OPTIONS[0]
        st.session_state[key] = current

    st.markdown(
        f'<div class="axis-option-label" title="{escape(hint("x_axis"))}">{escape(label)}</div>',
        unsafe_allow_html=True,
    )
    columns = st.columns(2)
    for option_index, option in enumerate(AXIS_OPTIONS):
        column = columns[option_index % 2]
        if column.button(
            AXIS_BUTTON_LABELS[option],
            key=f"{key}_{axis_key_fragment(option)}",
            type="primary" if option == current else "secondary",
            width="stretch",
            help=hint("x_axis"),
        ):
            st.session_state[key] = option
            rerun_app()
    return current


def query_param_value(name: str) -> str | None:
    value = st.query_params.get(name)
    if isinstance(value, (list, tuple)):
        return str(value[0]) if value else None
    return None if value is None else str(value)


def main_view_from_query() -> str | None:
    view_param = query_param_value("view")
    if view_param in MAIN_VIEW_FROM_QUERY:
        return MAIN_VIEW_FROM_QUERY[view_param]
    legacy_material_library = query_param_value("material_library")
    if legacy_material_library in {"1", "true", "True", "yes", "on"}:
        return "Material library"
    return None


def current_main_view() -> str:
    query_view = main_view_from_query()
    if query_view is not None:
        st.session_state.main_view = query_view
        return query_view

    current = str(st.session_state.get("main_view", MAIN_VIEW_OPTIONS[0]))
    if current not in MAIN_VIEW_OPTIONS:
        current = MAIN_VIEW_OPTIONS[0]
    st.session_state.main_view = current
    return current


def set_main_view_query(view: str) -> None:
    st.query_params["view"] = MAIN_VIEW_QUERY_VALUES[view]
    if view == "Material library":
        st.query_params["material_library"] = "1"


def render_main_view_tabs() -> str:
    current = current_main_view()
    tab_columns = st.columns([0.12, 0.18, 0.70], gap="small")
    for column, view in zip(tab_columns[:2], MAIN_VIEW_OPTIONS):
        if column.button(
            view,
            key=f"main_view_{material_key_slug(view)}",
            type="primary" if view == current else "secondary",
            width="stretch",
        ):
            st.session_state.main_view = view
            set_main_view_query(view)
            rerun_app()
    st.markdown('<div class="main-view-divider"></div>', unsafe_allow_html=True)
    return current


def current_plot_line_width() -> float:
    return float(globals().get("plot_line_width", DEFAULT_PLOT_LINE_WIDTH))

plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": NATURE_AXIS,
        "axes.linewidth": 0.8,
        "axes.labelcolor": NATURE_AXIS,
        "axes.labelsize": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "regular",
        "xtick.color": NATURE_AXIS,
        "ytick.color": NATURE_AXIS,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "legend.fontsize": 8,
        "savefig.dpi": 300,
    }
)


def nature_color(index: int) -> str:
    return NATURE_COLORS[index % len(NATURE_COLORS)]


def style_nature_axis(ax: plt.Axes, *, grid_axis: str = "both") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(NATURE_AXIS)
    ax.spines["bottom"].set_color(NATURE_AXIS)
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.tick_params(direction="out", length=3.0, width=0.8, pad=2)
    ax.grid(True, axis=grid_axis, color=NATURE_GRID, linewidth=0.5, alpha=0.55)
    ax.set_axisbelow(True)


def style_nature_legend(ax: plt.Axes, **kwargs: object) -> None:
    ax.legend(
        frameon=False,
        handlelength=1.8,
        borderaxespad=0.2,
        labelspacing=0.35,
        **kwargs,
    )


def complex_input(label: str, value: complex, key: str, help_text: str | None = None) -> complex:
    cols = st.columns(2)
    real = cols[0].number_input(
        f"{label} real",
        value=float(value.real),
        key=f"{key}_real",
        help=help_text or hint("epsilon_real"),
    )
    imag = cols[1].number_input(
        f"{label} imag",
        value=float(value.imag),
        key=f"{key}_imag",
        help=help_text or hint("epsilon_imag"),
    )
    return complex(real, imag)


def scalar_epsilon(epsilon: complex | np.ndarray) -> complex:
    eps = np.asarray(epsilon, dtype=complex)
    if eps.ndim >= 2 and eps.shape[-2:] == (3, 3):
        tensor = epsilon_as_tensor(epsilon)
        diagonal = np.stack(
            [tensor[..., 0, 0], tensor[..., 1, 1], tensor[..., 2, 2]],
            axis=-1,
        )
        return complex(np.asarray(np.mean(diagonal, axis=-1)).flat[0])
    return complex(eps.item() if eps.shape == () else eps.flat[0])


def default_tensor_components(epsilon: complex) -> tuple[tuple[complex, complex, complex], ...]:
    value = complex(epsilon)
    return tuple(
        tuple(value if row == col else 0.0 + 0.0j for col in range(3))
        for row in range(3)
    )


def default_epsilon_component_spec(
    epsilon: complex,
    base_spec: dict[str, object] | None = None,
    *,
    model: str | None = None,
) -> dict[str, object]:
    base = {} if base_spec is None else dict(base_spec)
    component_model = model or str(base.get("eps_model", "Constant"))
    if component_model not in EPSILON_MODEL_OPTIONS:
        component_model = "Constant"
    value = complex(epsilon)
    return {
        "epsilon": value,
        "eps_model": component_model,
        "eps_inf": float(base.get("eps_inf", max(value.real, 1.0))),
        "plasma_ev": float(base.get("plasma_ev", 0.0)),
        "resonance_ev": float(base.get("resonance_ev", 1.8)),
        "strength_ev2": float(base.get("strength_ev2", 0.2)),
        "gamma_ev": float(base.get("gamma_ev", 0.08)),
        "user_axis_unit": str(base.get("user_axis_unit", "energy (eV)")),
        "user_epsilon_table": str(base.get("user_epsilon_table", default_user_epsilon_table(value))),
    }


def ensure_component_spec(
    component_spec: object,
    fallback_epsilon: complex,
    base_spec: dict[str, object] | None = None,
) -> dict[str, object]:
    if isinstance(component_spec, dict):
        spec = default_epsilon_component_spec(fallback_epsilon, base_spec)
        spec.update(component_spec)
        spec["epsilon"] = complex(spec.get("epsilon", fallback_epsilon))
        model = str(spec.get("eps_model", "Constant"))
        spec["eps_model"] = model if model in EPSILON_MODEL_OPTIONS else "Constant"
        if str(spec.get("user_axis_unit", "energy (eV)")) not in AXIS_OPTIONS:
            spec["user_axis_unit"] = "energy (eV)"
        return spec
    return default_epsilon_component_spec(fallback_epsilon, base_spec)


def ensure_epsilon_tensor_fields(spec: dict[str, object]) -> dict[str, object]:
    next_spec = dict(spec)
    epsilon = complex(next_spec.get("epsilon", 1.0 + 0.0j))
    next_spec.setdefault("epsilon_type", "Isotropic")
    next_spec.setdefault("epsilon_perp", epsilon)
    next_spec.setdefault("epsilon_tensor", default_tensor_components(epsilon))
    next_spec.setdefault("rotation_deg", {"x": 0.0, "y": 0.0, "z": 0.0})
    next_spec.setdefault("orientation_deg", {"in_plane": 0.0, "out_of_plane": 0.0})
    tensor_fallback = np.asarray(next_spec.get("epsilon_tensor"), dtype=complex)
    if tensor_fallback.shape == (3, 3):
        diagonal_fallback = {
            "xx": complex(tensor_fallback[0, 0]),
            "yy": complex(tensor_fallback[1, 1]),
            "zz": complex(tensor_fallback[2, 2]),
        }
    else:
        diagonal_fallback = {
            "xx": epsilon,
            "yy": epsilon,
            "zz": complex(next_spec.get("epsilon_perp", epsilon)),
        }
    components = dict(next_spec.get("epsilon_components", {})) if isinstance(
        next_spec.get("epsilon_components"), dict
    ) else {}
    next_spec["epsilon_components"] = {
        component: ensure_component_spec(components.get(component), diagonal_fallback[component], next_spec)
        for component in PRINCIPAL_COMPONENTS
    }
    return next_spec


def diagonal_epsilon_tensor(
    epsilon_xx: complex | np.ndarray,
    epsilon_yy: complex | np.ndarray,
    epsilon_zz: complex | np.ndarray,
) -> np.ndarray:
    xx, yy, zz = np.broadcast_arrays(
        np.asarray(epsilon_xx, dtype=complex),
        np.asarray(epsilon_yy, dtype=complex),
        np.asarray(epsilon_zz, dtype=complex),
    )
    tensor = np.zeros(xx.shape + (3, 3), dtype=complex)
    tensor[..., 0, 0] = xx
    tensor[..., 1, 1] = yy
    tensor[..., 2, 2] = zz
    return tensor


def rotation_matrix_xyz(x_deg: float, y_deg: float, z_deg: float) -> np.ndarray:
    """Return lab-from-principal rotation matrix, applied as Rz @ Ry @ Rx."""

    x_rad, y_rad, z_rad = np.radians([x_deg, y_deg, z_deg])
    cx, sx = np.cos(x_rad), np.sin(x_rad)
    cy, sy = np.cos(y_rad), np.sin(y_rad)
    cz, sz = np.cos(z_rad), np.sin(z_rad)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    return rz @ ry @ rx


def orientation_rotation_matrix(in_plane_deg: float, out_of_plane_deg: float) -> np.ndarray:
    """Return lab-from-principal matrix for in-plane rotation and normal tilt."""

    in_plane_rad = np.radians(in_plane_deg)
    tilt_rad = np.radians(out_of_plane_deg)
    cz, sz = np.cos(in_plane_rad), np.sin(in_plane_rad)
    cy, sy = np.cos(tilt_rad), np.sin(tilt_rad)
    rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    return rz @ ry


def rotation_values_from_spec(spec: dict[str, object]) -> dict[str, float]:
    rotation = spec.get("rotation_deg", {"x": 0.0, "y": 0.0, "z": 0.0})
    if not isinstance(rotation, dict):
        rotation = {}
    return {
        axis: float(rotation.get(axis, 0.0))
        for axis in ("x", "y", "z")
    }


def orientation_values_from_spec(spec: dict[str, object]) -> dict[str, float]:
    orientation = spec.get("orientation_deg")
    if isinstance(orientation, dict):
        return {
            "in_plane": float(orientation.get("in_plane", 0.0)),
            "out_of_plane": float(orientation.get("out_of_plane", 0.0)),
        }

    legacy = rotation_values_from_spec(spec)
    rotation = rotation_matrix_xyz(legacy["x"], legacy["y"], legacy["z"])
    normal = rotation[:, 2]
    normal_z = float(np.clip(normal[2], -1.0, 1.0))
    out_of_plane = float(np.degrees(np.arccos(normal_z)))
    in_plane = legacy["z"]
    if out_of_plane > 1e-9:
        in_plane = float(np.degrees(np.arctan2(normal[1], normal[0])))
    return {"in_plane": in_plane, "out_of_plane": out_of_plane}


def rotate_epsilon_tensor(tensor: np.ndarray, orientation_deg: dict[str, float]) -> np.ndarray:
    rotation = orientation_rotation_matrix(
        orientation_deg["in_plane"],
        orientation_deg["out_of_plane"],
    )
    return np.einsum("ia,...ab,jb->...ij", rotation, tensor, rotation)


def broadcast_epsilon_component(
    epsilon: complex | np.ndarray,
    target_shape: tuple[int, ...],
) -> np.ndarray:
    return np.broadcast_to(np.asarray(epsilon, dtype=complex), target_shape)


def plot_epsilon_component(
    epsilon: complex | np.ndarray,
    target_shape: tuple[int, ...],
    row: int = 0,
    col: int = 0,
) -> np.ndarray:
    component = epsilon_component(epsilon, row, col)
    return broadcast_epsilon_component(component, target_shape)


def default_user_epsilon_table(epsilon: complex, energy_bounds: tuple[float, float] = DEFAULT_SWEEP_ENERGY_EV) -> str:
    value = complex(epsilon)
    return (
        "x, eps_real, eps_imag\n"
        f"{energy_bounds[0]:.6g}, {value.real:.6g}, {value.imag:.6g}\n"
        f"{energy_bounds[1]:.6g}, {value.real:.6g}, {value.imag:.6g}"
    )


def material_key_slug(value: str) -> str:
    slug = []
    previous_underscore = False
    for char in value.strip().lower():
        if char.isalnum():
            slug.append(char)
            previous_underscore = False
        elif not previous_underscore:
            slug.append("_")
            previous_underscore = True
    cleaned = "".join(slug).strip("_")
    return cleaned or "material"


def load_user_material_data() -> tuple[dict[str, dict[str, object]], tuple[str, ...]]:
    if not USER_MATERIAL_LIBRARY_PATH.exists():
        return {}, ()
    try:
        payload = json.loads(USER_MATERIAL_LIBRARY_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}, ()
    materials = payload.get("materials", {})
    order = payload.get("order", [])
    if not isinstance(materials, dict):
        materials = {}
    if not isinstance(order, list):
        order = []
    return materials, tuple(str(key) for key in order)


class SessionMaterialPreset:
    """Session-scoped material preset created by the user inside Streamlit."""

    def __init__(
        self,
        *,
        key: str,
        label: str,
        model: str,
        category: str,
        tags: tuple[str, ...],
        epsilon: complex = 1.0 + 0.0j,
        eps_inf: float = 1.0,
        plasma_ev: float = 0.0,
        gamma_ev: float = 0.0,
        resonance_ev: float = 1.8,
        strength_ev2: float = 0.0,
        default_thickness_nm: float | None = 10.0,
        note: str = "",
        source: str = "",
        user_axis_unit: str = "energy (eV)",
        user_epsilon_table: str | None = None,
        epsilon_type: str = "Isotropic",
        component_specs: dict[str, dict[str, object]] | None = None,
    ) -> None:
        self.key = key
        self.label = label
        self.model = model
        self.category = category
        self.tags = tags
        self.epsilon = complex(epsilon)
        self.eps_inf = float(eps_inf)
        self.plasma_ev = float(plasma_ev)
        self.gamma_ev = float(gamma_ev)
        self.resonance_ev = float(resonance_ev)
        self.strength_ev2 = float(strength_ev2)
        self.default_thickness_nm = default_thickness_nm
        self.note = note
        self.source = source
        self.user_axis_unit = user_axis_unit
        self.user_epsilon_table = user_epsilon_table or default_user_epsilon_table(self.epsilon)
        self.epsilon_type = epsilon_type if epsilon_type in EPSILON_TYPE_OPTIONS else "Isotropic"
        self.component_specs = {
            component: ensure_component_spec(spec, self.epsilon)
            for component, spec in (component_specs or {}).items()
            if component in PRINCIPAL_COMPONENTS
        }

    def epsilon_at(self, energy_ev: float | np.ndarray | None = None) -> complex | np.ndarray:
        energy = DEFAULT_REFERENCE_ENERGY_EV if energy_ev is None else energy_ev
        if self.component_specs:
            xx_spec = self.component_specs.get("xx")
            return scalar_mode_epsilon_from_spec(
                ensure_component_spec(xx_spec, self.epsilon),
                energy,
            )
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
        if self.model == "User defined":
            return epsilon_from_user_table(self.user_epsilon_table, self.user_axis_unit, energy)
        raise ValueError(f"unsupported material model: {self.model}")

    def to_layer_spec(self, layer_id: str, *, thickness: float | None = None) -> dict[str, object]:
        epsilon = complex(self.epsilon_at(None))
        layer_spec: dict[str, object] = {
            "id": layer_id,
            "material_key": self.key,
            "name": self.label,
            "epsilon": epsilon,
            "eps_model": self.model,
            "eps_inf": self.eps_inf,
            "plasma_ev": self.plasma_ev,
            "gamma_ev": self.gamma_ev,
            "resonance_ev": self.resonance_ev,
            "strength_ev2": self.strength_ev2,
            "user_axis_unit": self.user_axis_unit,
            "user_epsilon_table": self.user_epsilon_table,
            "thickness": self.default_thickness_nm if thickness is None else thickness,
        }
        if self.component_specs:
            layer_spec["epsilon_type"] = self.epsilon_type
            layer_spec["epsilon_components"] = {
                component: dict(self.component_specs[component])
                for component in PRINCIPAL_COMPONENTS
                if component in self.component_specs
            }
            layer_spec["epsilon_perp"] = complex(
                layer_spec["epsilon_components"].get("zz", {}).get("epsilon", epsilon)
            )
        return layer_spec

    @staticmethod
    def component_spec_to_json(spec: dict[str, object]) -> dict[str, object]:
        epsilon = complex(spec.get("epsilon", 1.0 + 0.0j))
        payload = {
            "epsilon_real": epsilon.real,
            "epsilon_imag": epsilon.imag,
            "eps_model": str(spec.get("eps_model", "Constant")),
            "eps_inf": float(spec.get("eps_inf", 1.0)),
            "plasma_ev": float(spec.get("plasma_ev", 0.0)),
            "gamma_ev": float(spec.get("gamma_ev", 0.0)),
            "resonance_ev": float(spec.get("resonance_ev", 1.8)),
            "strength_ev2": float(spec.get("strength_ev2", 0.0)),
            "user_axis_unit": str(spec.get("user_axis_unit", "energy (eV)")),
            "user_epsilon_table": str(spec.get("user_epsilon_table", "")),
        }
        for optional_key in ("phonon_to_cm", "phonon_lo_cm", "phonon_gamma_cm"):
            if optional_key in spec:
                payload[optional_key] = float(spec[optional_key])
        return payload

    @staticmethod
    def component_spec_from_json(data: dict[str, object]) -> dict[str, object]:
        spec = {
            "epsilon": complex(
                float(data.get("epsilon_real", 1.0)),
                float(data.get("epsilon_imag", 0.0)),
            ),
            "eps_model": str(data.get("eps_model", "Constant")),
            "eps_inf": float(data.get("eps_inf", 1.0)),
            "plasma_ev": float(data.get("plasma_ev", 0.0)),
            "gamma_ev": float(data.get("gamma_ev", 0.0)),
            "resonance_ev": float(data.get("resonance_ev", 1.8)),
            "strength_ev2": float(data.get("strength_ev2", 0.0)),
            "user_axis_unit": str(data.get("user_axis_unit", "energy (eV)")),
            "user_epsilon_table": str(data.get("user_epsilon_table", "")),
        }
        for optional_key in ("phonon_to_cm", "phonon_lo_cm", "phonon_gamma_cm"):
            if optional_key in data:
                spec[optional_key] = float(data[optional_key])
        return spec

    def to_json(self) -> dict[str, object]:
        return {
            "key": self.key,
            "label": self.label,
            "model": self.model,
            "category": self.category,
            "tags": list(self.tags),
            "epsilon_real": self.epsilon.real,
            "epsilon_imag": self.epsilon.imag,
            "eps_inf": self.eps_inf,
            "plasma_ev": self.plasma_ev,
            "gamma_ev": self.gamma_ev,
            "resonance_ev": self.resonance_ev,
            "strength_ev2": self.strength_ev2,
            "default_thickness_nm": self.default_thickness_nm,
            "note": self.note,
            "source": self.source,
            "user_axis_unit": self.user_axis_unit,
            "user_epsilon_table": self.user_epsilon_table,
            "epsilon_type": self.epsilon_type,
            "component_specs": {
                component: self.component_spec_to_json(spec)
                for component, spec in self.component_specs.items()
            },
        }

    @classmethod
    def from_json(cls, data: dict[str, object]) -> "SessionMaterialPreset":
        category = str(data.get("category", "Custom"))
        tags = data.get("tags")
        if isinstance(tags, (list, tuple)):
            tag_values = tuple(str(tag) for tag in tags)
        else:
            tag_values = (category,)
        raw_component_specs = data.get("component_specs", {})
        component_specs = {}
        if isinstance(raw_component_specs, dict):
            component_specs = {
                str(component): cls.component_spec_from_json(spec)
                for component, spec in raw_component_specs.items()
                if str(component) in PRINCIPAL_COMPONENTS and isinstance(spec, dict)
            }
        return cls(
            key=str(data["key"]),
            label=str(data.get("label", data["key"])),
            model=str(data.get("model", "Constant")),
            category=category,
            tags=tag_values or (category,),
            epsilon=complex(
                float(data.get("epsilon_real", 1.0)),
                float(data.get("epsilon_imag", 0.0)),
            ),
            eps_inf=float(data.get("eps_inf", 1.0)),
            plasma_ev=float(data.get("plasma_ev", 0.0)),
            gamma_ev=float(data.get("gamma_ev", 0.0)),
            resonance_ev=float(data.get("resonance_ev", 1.8)),
            strength_ev2=float(data.get("strength_ev2", 0.0)),
            default_thickness_nm=(
                None
                if data.get("default_thickness_nm") is None
                else float(data.get("default_thickness_nm", 10.0))
            ),
            note=str(data.get("note", "")),
            source=str(data.get("source", "")),
            user_axis_unit=str(data.get("user_axis_unit", "energy (eV)")),
            user_epsilon_table=str(data.get("user_epsilon_table", default_user_epsilon_table(1.0 + 0.0j))),
            epsilon_type=str(data.get("epsilon_type", "Isotropic")),
            component_specs=component_specs,
        )


def save_user_material_presets() -> None:
    presets = user_material_presets()
    order = user_material_order()
    payload = {
        "version": 1,
        "order": list(order),
        "materials": {key: presets[key].to_json() for key in order if key in presets},
    }
    USER_MATERIAL_LIBRARY_PATH.write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def user_material_presets() -> dict[str, SessionMaterialPreset]:
    if "user_material_presets" not in st.session_state:
        material_data, order = load_user_material_data()
        presets: dict[str, SessionMaterialPreset] = {}
        for key, data in material_data.items():
            if not isinstance(data, dict):
                continue
            try:
                preset = SessionMaterialPreset.from_json(data)
            except (KeyError, TypeError, ValueError):
                continue
            presets[str(key)] = preset
        st.session_state.user_material_presets = presets
        st.session_state.user_material_order = tuple(
            key for key in order if key in presets
        ) + tuple(key for key in presets if key not in order)
    presets = st.session_state.setdefault("user_material_presets", {})
    if not isinstance(presets, dict):
        presets = {}
        st.session_state.user_material_presets = presets
    return presets


def user_material_order() -> tuple[str, ...]:
    order = st.session_state.setdefault("user_material_order", ())
    if not isinstance(order, tuple):
        order = tuple(order) if isinstance(order, list) else ()
        st.session_state.user_material_order = order
    presets = user_material_presets()
    return tuple(key for key in order if key in presets)


def active_material_library() -> dict[str, MaterialPreset | SessionMaterialPreset]:
    library: dict[str, MaterialPreset | SessionMaterialPreset] = dict(MATERIAL_LIBRARY)
    library.update(user_material_presets())
    return library


def active_material_order() -> tuple[str, ...]:
    return MATERIAL_PRESET_ORDER + user_material_order()


def material_option_labels(
    keys: tuple[str, ...],
    library: dict[str, MaterialPreset | SessionMaterialPreset] | None = None,
) -> dict[str, str]:
    active_library = active_material_library() if library is None else library
    label_counts: dict[str, int] = {}
    for key in keys:
        label = active_library[key].label
        label_counts[label] = label_counts.get(label, 0) + 1
    labels: dict[str, str] = {}
    for key in keys:
        preset = active_library[key]
        needs_key = key.startswith("user_") or label_counts[preset.label] > 1
        labels[key] = f"{preset.label} [{key}]" if needs_key else preset.label
    return labels


def get_material_preset(key: str) -> MaterialPreset | SessionMaterialPreset:
    library = active_material_library()
    if key not in library:
        raise KeyError(f"unknown material preset: {key}")
    return library[key]


def layer_key(layer_id: str, field: str) -> str:
    return f"layer_{layer_id}_{field}"


def preset_key_for_name(name: str) -> str | None:
    key = material_key_from_label(name)
    if key is not None:
        return key
    normalized_label = name.strip().lower()
    for preset_key, preset in active_material_library().items():
        if preset.label.lower() == normalized_label or preset_key == normalized_label:
            return preset_key
    normalized = name.strip().lower().replace(" ", "")
    aliases = {
        "sio₂": "sio2",
        "silica": "sio2",
        "silicon": "si",
        "gold": "au",
        "silver": "ag",
        "platinum": "pt",
    }
    return aliases.get(normalized)


def lorentz_defaults_for_name(name: str, epsilon: complex) -> dict[str, float]:
    key = preset_key_for_name(name)
    library = active_material_library()
    if key is not None and key in library and library[key].model == "Lorentz oscillator":
        preset = library[key]
        return {
            "eps_inf": preset.eps_inf,
            "resonance_ev": preset.resonance_ev,
            "strength_ev2": preset.strength_ev2,
            "gamma_ev": preset.gamma_ev,
        }
    return {
        "eps_inf": max(float(epsilon.real), 1.0),
        "resonance_ev": 1.8,
        "strength_ev2": 0.2,
        "gamma_ev": 0.08,
    }


def make_layer_spec(layer: Layer, layer_id: str) -> dict[str, object]:
    preset_key = preset_key_for_name(layer.name)
    if preset_key is not None:
        preset = get_material_preset(preset_key)
        spec = preset.to_layer_spec(layer_id, thickness=layer.thickness)
        if layer.thickness is None:
            spec["thickness"] = None
        spec["user_axis_unit"] = "energy (eV)"
        spec["user_epsilon_table"] = default_user_epsilon_table(complex(spec["epsilon"]))
        spec = ensure_epsilon_tensor_fields(spec)
        if preset_key == "wse2":
            spec["epsilon_type"] = "Uniaxial"
            spec["epsilon_perp"] = complex(preset.eps_inf, 0.0)
            spec["epsilon_components"]["zz"] = default_epsilon_component_spec(
                complex(preset.eps_inf, 0.0),
                model="Constant",
            )
        return spec

    defaults = lorentz_defaults_for_name(layer.name, scalar_epsilon(layer.epsilon))
    epsilon = scalar_epsilon(layer.epsilon)
    return ensure_epsilon_tensor_fields({
        "id": layer_id,
        "material_key": "custom",
        "name": layer.name,
        "epsilon": epsilon,
        "eps_model": "Constant",
        "eps_inf": defaults["eps_inf"],
        "plasma_ev": 0.0,
        "resonance_ev": defaults["resonance_ev"],
        "strength_ev2": defaults["strength_ev2"],
        "gamma_ev": defaults["gamma_ev"],
        "user_axis_unit": "energy (eV)",
        "user_epsilon_table": default_user_epsilon_table(epsilon),
        "thickness": layer.thickness,
    })


def internal_layer_ids_from_specs(specs: list[dict[str, object]]) -> list[str]:
    return [str(spec["id"]) for spec in specs[1:-1]]


def reset_layer_order_draft(specs: list[dict[str, object]]) -> None:
    st.session_state.layer_order_draft = internal_layer_ids_from_specs(specs)


def sync_layer_order_draft(specs: list[dict[str, object]]) -> list[str]:
    current_ids = internal_layer_ids_from_specs(specs)
    draft_ids = [
        str(layer_id)
        for layer_id in st.session_state.get("layer_order_draft", current_ids)
        if str(layer_id) in current_ids
    ]
    draft_ids.extend(layer_id for layer_id in current_ids if layer_id not in draft_ids)
    st.session_state.layer_order_draft = draft_ids
    return draft_ids


def move_layer_order_draft(layer_id: str, offset: int) -> None:
    specs = list(st.session_state.layer_specs)
    draft_ids = sync_layer_order_draft(specs)
    if layer_id not in draft_ids:
        return
    index = draft_ids.index(layer_id)
    next_index = index + offset
    if next_index < 0 or next_index >= len(draft_ids):
        return
    draft_ids[index], draft_ids[next_index] = draft_ids[next_index], draft_ids[index]
    st.session_state.layer_order_draft = draft_ids


def reset_layer_editor(base_stack: SampleStack, preset_name: str) -> None:
    revision = int(st.session_state.get("layer_editor_revision", 0)) + 1
    st.session_state.layer_editor_revision = revision
    st.session_state.layer_editor_preset = preset_name
    st.session_state.layer_editor_next_id = len(base_stack.layers)
    specs = [
        make_layer_spec(layer, f"r{revision}_l{index}")
        for index, layer in enumerate(base_stack.layers)
    ]
    st.session_state.layer_specs = specs
    reset_layer_order_draft(specs)


def add_internal_layer() -> None:
    specs = list(st.session_state.layer_specs)
    next_id = int(st.session_state.get("layer_editor_next_id", len(specs)))
    revision = int(st.session_state.get("layer_editor_revision", 0))
    insert_at = max(len(specs) - 1, 1)
    defaults = lorentz_defaults_for_name(f"Layer {insert_at}", complex(4.0, 0.05))
    specs.insert(
        insert_at,
        ensure_epsilon_tensor_fields({
            "id": f"r{revision}_l{next_id}",
            "material_key": "custom",
            "name": f"Layer {insert_at}",
            "epsilon": complex(4.0, 0.05),
            "eps_model": "Constant",
            "eps_inf": defaults["eps_inf"],
            "plasma_ev": 0.0,
            "resonance_ev": defaults["resonance_ev"],
            "strength_ev2": defaults["strength_ev2"],
            "gamma_ev": defaults["gamma_ev"],
            "user_axis_unit": "energy (eV)",
            "user_epsilon_table": default_user_epsilon_table(complex(4.0, 0.05)),
            "thickness": 10.0,
        }),
    )
    st.session_state.layer_editor_next_id = next_id + 1
    st.session_state.layer_specs = specs
    reset_layer_order_draft(specs)


def remove_internal_layer(layer_id: str) -> None:
    specs = list(st.session_state.layer_specs)
    if len(specs) <= 2:
        return
    next_specs = [
        spec for spec in specs if str(spec["id"]) != layer_id
    ]
    st.session_state.layer_specs = next_specs
    reset_layer_order_draft(next_specs)


def rerun_app() -> None:
    if hasattr(st, "rerun"):
        st.rerun()
    st.experimental_rerun()


def layer_slot_label(index: int, total_layers: int) -> str:
    if index == 0:
        return "Environment"
    label = f"Layer {index}"
    if index == total_layers - 1:
        label += " (substrate)"
    return label


def scalar_mode_epsilon_from_spec(
    spec: dict[str, object],
    energy_ev: np.ndarray | None,
) -> complex | np.ndarray:
    model = str(spec.get("eps_model", "Constant"))
    if model == "User defined":
        try:
            return epsilon_from_user_table(
                str(spec.get("user_epsilon_table", default_user_epsilon_table(complex(spec["epsilon"])))),
                str(spec.get("user_axis_unit", "energy (eV)")),
                energy_ev,
            )
        except ValueError as exc:
            show_epsilon_table_error(exc)
    if energy_ev is not None and model == "Drude":
        return drude_permittivity_energy(
            energy_ev,
            eps_inf=float(spec["eps_inf"]),
            plasma_ev=float(spec["plasma_ev"]),
            gamma_ev=float(spec["gamma_ev"]),
        )
    if energy_ev is not None and model == "Lorentz oscillator":
        return lorentz_permittivity_energy(
            energy_ev,
            eps_inf=float(spec["eps_inf"]),
            resonance_ev=float(spec["resonance_ev"]),
            strength_ev2=float(spec["strength_ev2"]),
            gamma_ev=float(spec["gamma_ev"]),
        )
    return complex(spec["epsilon"])


def epsilon_from_spec(spec: dict[str, object], energy_ev: np.ndarray | None) -> complex | np.ndarray:
    spec = ensure_epsilon_tensor_fields(spec)
    epsilon_type = str(spec.get("epsilon_type", "Isotropic"))
    if epsilon_type not in EPSILON_TYPE_OPTIONS:
        epsilon_type = "Isotropic"

    epsilon_parallel = scalar_mode_epsilon_from_spec(spec, energy_ev)
    if epsilon_type == "Isotropic":
        return epsilon_parallel

    components = spec["epsilon_components"]
    if epsilon_type == "Uniaxial":
        epsilon_xx = scalar_mode_epsilon_from_spec(components["xx"], energy_ev)
        epsilon_yy = epsilon_xx
        epsilon_zz = scalar_mode_epsilon_from_spec(components["zz"], energy_ev)
    else:
        epsilon_xx = scalar_mode_epsilon_from_spec(components["xx"], energy_ev)
        epsilon_yy = scalar_mode_epsilon_from_spec(components["yy"], energy_ev)
        epsilon_zz = scalar_mode_epsilon_from_spec(components["zz"], energy_ev)

    tensor = diagonal_epsilon_tensor(epsilon_xx, epsilon_yy, epsilon_zz)
    orientation_deg = orientation_values_from_spec(spec)
    if any(abs(value) > 1e-12 for value in orientation_deg.values()):
        return rotate_epsilon_tensor(tensor, orientation_deg)
    return tensor


def epsilon_from_material_key(
    material_key: str,
    energy_ev: np.ndarray | None,
    custom_epsilon: complex,
) -> complex | np.ndarray:
    if material_key == "custom":
        return custom_epsilon
    preset = get_material_preset(material_key)
    return preset.epsilon_at(energy_ev)


def epsilon_from_tip_settings(
    material_key: str,
    model: str,
    energy_ev: np.ndarray | None,
    constant_epsilon: complex,
    eps_inf: float,
    plasma_ev: float,
    gamma_ev: float,
    user_axis_unit: str,
    user_epsilon_table: str,
) -> complex | np.ndarray:
    if material_key != "custom":
        return material_preset(material_key).epsilon_at(energy_ev)
    if model == "Drude":
        energy = DEFAULT_REFERENCE_ENERGY_EV if energy_ev is None else energy_ev
        return drude_permittivity_energy(
            energy,
            eps_inf=eps_inf,
            plasma_ev=plasma_ev,
            gamma_ev=gamma_ev,
        )
    if model == "User defined":
        try:
            return epsilon_from_user_table(user_epsilon_table, user_axis_unit, energy_ev)
        except ValueError as exc:
            show_epsilon_table_error(exc)
    return constant_epsilon


def layer_from_spec(
    spec: dict[str, object],
    index: int,
    total_layers: int,
    energy_ev: np.ndarray | None,
) -> Layer:
    thickness = None
    if index != 0 and index != total_layers - 1:
        thickness = float(spec["thickness"])
    return Layer(
        name=str(spec["name"]),
        epsilon=epsilon_from_spec(spec, energy_ev),
        thickness=thickness,
    )


def build_sample_stack(energy_ev: np.ndarray | None) -> SampleStack:
    specs = list(st.session_state.layer_specs)
    layers = [
        layer_from_spec(spec, index, len(specs), energy_ev)
        for index, spec in enumerate(specs)
    ]
    return SampleStack.from_layers(layers)


def update_layer_spec(layer_id: str, values: dict[str, object]) -> None:
    specs = list(st.session_state.layer_specs)
    for spec in specs:
        if str(spec["id"]) == layer_id:
            spec.update(values)
            break
    st.session_state.layer_specs = specs


def spec_from_material_choice(
    material_key: str,
    current_spec: dict[str, object],
) -> dict[str, object]:
    if material_key == "custom":
        return ensure_epsilon_tensor_fields(current_spec)
    preset = get_material_preset(material_key)
    spec = preset.to_layer_spec(str(current_spec["id"]), thickness=current_spec["thickness"])
    spec["user_axis_unit"] = "energy (eV)"
    spec["user_epsilon_table"] = default_user_epsilon_table(complex(spec["epsilon"]))
    spec = ensure_epsilon_tensor_fields(spec)
    if material_key == "wse2":
        spec["epsilon_type"] = "Uniaxial"
        spec["epsilon_perp"] = complex(preset.eps_inf, 0.0)
        spec["epsilon_components"]["zz"] = default_epsilon_component_spec(
            complex(preset.eps_inf, 0.0),
            model="Constant",
        )
    return spec


def render_epsilon_component_editor(
    title: str,
    component_spec: dict[str, object],
    key_prefix: str,
    *,
    expanded: bool,
    allow_file_upload: bool = False,
) -> dict[str, object]:
    spec = ensure_component_spec(component_spec, complex(component_spec.get("epsilon", 1.0 + 0.0j)))
    with st.expander(title, expanded=expanded):
        current_model = str(spec.get("eps_model", "Constant"))
        if current_model not in EPSILON_MODEL_OPTIONS:
            current_model = "Constant"
        model = preset_selectbox(
            "model",
            EPSILON_MODEL_OPTIONS,
            index=EPSILON_MODEL_OPTIONS.index(current_model),
            key=f"{key_prefix}_model",
            help=hint("epsilon_model"),
        )
        epsilon = complex(spec.get("epsilon", 1.0 + 0.0j))
        eps_real = epsilon.real
        eps_imag = epsilon.imag
        eps_inf = float(spec.get("eps_inf", max(eps_real, 1.0)))
        plasma_ev = float(spec.get("plasma_ev", 0.0))
        resonance_ev = float(spec.get("resonance_ev", 1.8))
        strength_ev2 = float(spec.get("strength_ev2", 0.2))
        gamma_ev = float(spec.get("gamma_ev", 0.08))
        user_axis_unit = str(spec.get("user_axis_unit", "energy (eV)"))
        if user_axis_unit not in AXIS_OPTIONS:
            user_axis_unit = "energy (eV)"
        user_epsilon_table = str(
            spec.get("user_epsilon_table", default_user_epsilon_table(epsilon))
        )

        if model == "Constant":
            eps_cols = st.columns(2)
            eps_real = eps_cols[0].number_input(
                "epsilon real",
                value=float(eps_real),
                key=f"{key_prefix}_eps_real",
                help=hint("epsilon_real"),
            )
            eps_imag = eps_cols[1].number_input(
                "epsilon imag",
                value=float(eps_imag),
                key=f"{key_prefix}_eps_imag",
                help=hint("epsilon_imag"),
            )
        elif model == "Lorentz oscillator":
            osc_cols = st.columns(2)
            eps_inf = osc_cols[0].number_input(
                "eps_inf",
                min_value=0.0,
                value=eps_inf,
                key=f"{key_prefix}_eps_inf",
                help=hint("tip_eps_inf"),
            )
            resonance_ev = osc_cols[1].number_input(
                "resonance (eV)",
                min_value=0.001,
                value=resonance_ev,
                key=f"{key_prefix}_resonance_ev",
                help=hint("resonance_ev"),
            )
            osc_cols = st.columns(2)
            strength_ev2 = osc_cols[0].number_input(
                "strength (eV^2)",
                min_value=0.0,
                value=strength_ev2,
                key=f"{key_prefix}_strength_ev2",
                help=hint("strength_ev2"),
            )
            gamma_ev = osc_cols[1].number_input(
                "gamma (eV)",
                min_value=EPSILON_DAMPING_MIN_EV,
                value=gamma_ev,
                step=EPSILON_DAMPING_STEP_EV,
                format=EPSILON_DAMPING_FORMAT,
                key=f"{key_prefix}_gamma_ev",
                help=hint("gamma_ev"),
            )
        elif model == "Drude":
            plasma_ev = max(plasma_ev, 0.001)
            drude_cols = st.columns(2)
            eps_inf = drude_cols[0].number_input(
                "eps_inf",
                min_value=0.0,
                value=eps_inf,
                key=f"{key_prefix}_eps_inf",
                help=hint("tip_eps_inf"),
            )
            plasma_ev = drude_cols[1].number_input(
                "plasma energy (eV)",
                min_value=0.001,
                value=plasma_ev,
                key=f"{key_prefix}_plasma_ev",
                help=hint("plasma_ev"),
            )
            gamma_ev = st.number_input(
                "gamma (eV)",
                min_value=EPSILON_DAMPING_MIN_EV,
                value=gamma_ev,
                step=EPSILON_DAMPING_STEP_EV,
                format=EPSILON_DAMPING_FORMAT,
                key=f"{key_prefix}_gamma_ev",
                help=hint("gamma_ev"),
            )
        else:
            user_axis_unit = preset_selectbox(
                "table axis",
                AXIS_OPTIONS,
                index=AXIS_OPTIONS.index(user_axis_unit),
                key=f"{key_prefix}_axis_unit",
                help=hint("table_axis"),
            )
            st.caption("Table format: x, eps_real, eps_imag. Lines starting after # comments are ignored.")
            if allow_file_upload:
                uploaded_epsilon_file = st.file_uploader(
                    "load epsilon table",
                    type=("csv", "tsv", "txt", "dat", "xlsx"),
                    key=f"{key_prefix}_epsilon_file",
                    help="Load a CSV/TSV/TXT/DAT/XLSX file. The first three numeric columns are interpreted as x, eps_real, eps_imag.",
                )
                if uploaded_epsilon_file is not None:
                    uploaded_bytes = uploaded_epsilon_file.getvalue()
                    uploaded_signature = hashlib.sha1(
                        key_prefix.encode("utf-8")
                        + uploaded_epsilon_file.name.encode("utf-8")
                        + uploaded_bytes
                    ).hexdigest()
                    signature_key = f"{key_prefix}_epsilon_file_signature"
                    if st.session_state.get(signature_key) != uploaded_signature:
                        try:
                            imported_table = uploaded_epsilon_file_to_table_text(
                                uploaded_epsilon_file.name,
                                uploaded_bytes,
                            )
                            imported_axis_values, _ = parse_user_epsilon_table(imported_table)
                        except ValueError as exc:
                            st.error(f"Could not import epsilon table: {exc}")
                        else:
                            st.session_state[f"{key_prefix}_epsilon_table"] = imported_table
                            st.session_state[signature_key] = uploaded_signature
                            st.success(
                                f"Loaded {uploaded_epsilon_file.name} with {imported_axis_values.size} epsilon points."
                            )
            user_epsilon_table = st.text_area(
                "epsilon table",
                value=user_epsilon_table,
                height=120,
                key=f"{key_prefix}_epsilon_table",
                help=hint("epsilon_table"),
            )
            try:
                epsilon = complex(epsilon_from_user_table(user_epsilon_table, user_axis_unit, None))
                eps_real = epsilon.real
                eps_imag = epsilon.imag
            except ValueError:
                pass

    return {
        "epsilon": complex(eps_real, eps_imag),
        "eps_model": model,
        "eps_inf": eps_inf,
        "plasma_ev": plasma_ev,
        "resonance_ev": resonance_ev,
        "strength_ev2": strength_ev2,
        "gamma_ev": gamma_ev,
        "user_axis_unit": user_axis_unit,
        "user_epsilon_table": user_epsilon_table,
    }


def render_orientation_editor(
    orientation_deg: dict[str, float],
    key_prefix: str,
) -> dict[str, float]:
    st.caption("Orientation maps principal axes to lab axes: R = Rz(in-plane) Ry(out-of-plane).")
    rot_cols = st.columns(2)
    return {
        "in_plane": rot_cols[0].number_input(
            "in-plane rotation (deg)",
            value=float(orientation_deg["in_plane"]),
            key=f"{key_prefix}_in_plane_rotation",
            help=hint("in_plane_rotation"),
        ),
        "out_of_plane": rot_cols[1].number_input(
            "out-of-plane tilt (deg)",
            value=float(orientation_deg["out_of_plane"]),
            key=f"{key_prefix}_out_of_plane_tilt",
            help=hint("out_of_plane_tilt"),
        ),
    }


def render_layer_edit_form(
    layer_id: str,
    index: int,
    total_layers: int,
    *,
    embedded: bool,
    edit_token: int,
) -> None:
    specs = list(st.session_state.layer_specs)
    spec = next(spec for spec in specs if str(spec["id"]) == layer_id)
    slot = layer_slot_label(index, total_layers)
    prefix = f"edit_{layer_id}_{edit_token}"

    st.markdown(f"**{slot}**")
    material_library = active_material_library()
    material_order = active_material_order()
    material_categories = tuple(
        category
        for category in MATERIAL_CATEGORY_ORDER
        if any(material_library[key].category == category for key in material_order)
    )
    category_options = ("All",) + material_categories
    preset_label_by_key = {"custom": "User defined"}
    current_material_key = str(spec.get("material_key", "custom"))
    current_material_category = (
        str(material_library[current_material_key].category)
        if current_material_key in material_library
        else "All"
    )
    category_default = str(
        st.session_state.get(f"{prefix}_material_tag", current_material_category)
    )
    if category_default not in category_options:
        category_default = "All"
    selected_material_tag = st.pills(
        "material tag",
        category_options,
        default=category_default,
        key=f"{prefix}_material_tag",
        selection_mode="single",
        help="Filter material presets before selecting a layer material.",
        width="stretch",
    ) or category_default
    filtered_material_order = tuple(
        key
        for key in material_order
        if selected_material_tag == "All"
        or material_library[key].category == selected_material_tag
    )
    preset_options = ("custom",) + filtered_material_order
    preset_label_by_key.update(material_option_labels(filtered_material_order, material_library))
    if current_material_key not in preset_options:
        current_material_key = (
            filtered_material_order[0]
            if selected_material_tag != "All" and filtered_material_order
            else "custom"
        )
    selected_material_label = preset_selectbox(
        "material preset",
        [preset_label_by_key[key] for key in preset_options],
        index=preset_options.index(current_material_key),
        key=f"{prefix}_material_preset",
        help=hint("material_preset"),
    )
    selected_material_key = next(
        key for key, label in preset_label_by_key.items() if label == selected_material_label
    )
    working_spec = spec_from_material_choice(selected_material_key, spec)

    name = st.text_input(
        "Name",
        value=str(working_spec["name"]),
        key=f"{prefix}_{selected_material_key}_name",
        help=hint("layer_name"),
    )
    epsilon = complex(working_spec["epsilon"])
    current_epsilon_type = str(working_spec.get("epsilon_type", "Isotropic"))
    if current_epsilon_type not in EPSILON_TYPE_OPTIONS:
        current_epsilon_type = "Isotropic"
    epsilon_type = preset_selectbox(
        "epsilon type",
        EPSILON_TYPE_OPTIONS,
        index=EPSILON_TYPE_OPTIONS.index(current_epsilon_type),
        key=f"{prefix}_{selected_material_key}_epsilon_type",
        help=hint("epsilon_type"),
    )

    component_specs = dict(working_spec["epsilon_components"])
    field_prefix = f"{prefix}_{selected_material_key}_{epsilon_type.replace(' ', '_')}"
    if epsilon_type == "Isotropic":
        primary_component = render_epsilon_component_editor(
            "epsilon(E)",
            component_specs["xx"],
            f"{field_prefix}_iso",
            expanded=True,
        )
        component_specs_to_save = {
            "xx": primary_component,
            "yy": primary_component,
            "zz": primary_component,
        }
        orientation_to_save = {"in_plane": 0.0, "out_of_plane": 0.0}
    elif epsilon_type == "Uniaxial":
        st.caption("Principal tensor: eps_xx = eps_yy = epsilon_parallel, eps_zz = epsilon_perp.")
        primary_component = render_epsilon_component_editor(
            "epsilon_parallel(E) [principal xx = yy]",
            component_specs["xx"],
            f"{field_prefix}_parallel",
            expanded=True,
        )
        zz_component = render_epsilon_component_editor(
            "epsilon_perp(E) [principal zz]",
            component_specs["zz"],
            f"{field_prefix}_zz",
            expanded=True,
        )
        orientation_to_save = render_orientation_editor(
            orientation_values_from_spec(working_spec),
            field_prefix,
        )
        component_specs_to_save = {
            "xx": primary_component,
            "yy": primary_component,
            "zz": zz_component,
        }
    else:
        st.caption("Principal diagonal tensor is built from eps_xx(E), eps_yy(E), eps_zz(E), then rotated into the lab frame.")
        primary_component = render_epsilon_component_editor(
            "eps_xx(E) [principal x]",
            component_specs["xx"],
            f"{field_prefix}_xx",
            expanded=True,
        )
        yy_component = render_epsilon_component_editor(
            "eps_yy(E) [principal y]",
            component_specs["yy"],
            f"{field_prefix}_yy",
            expanded=False,
        )
        zz_component = render_epsilon_component_editor(
            "eps_zz(E) [principal z]",
            component_specs["zz"],
            f"{field_prefix}_zz",
            expanded=False,
        )
        orientation_to_save = render_orientation_editor(
            orientation_values_from_spec(working_spec),
            field_prefix,
        )
        component_specs_to_save = {
            "xx": primary_component,
            "yy": yy_component,
            "zz": zz_component,
        }

    thickness = working_spec["thickness"]
    if index == 0 or index == total_layers - 1:
        st.text("semi-infinite")
        thickness_value = None
    else:
        thickness_value = st.number_input(
            "thickness (nm)",
            min_value=0.0,
            value=float(thickness or 0.0),
            key=f"{field_prefix}_thickness",
            help=hint("thickness"),
        )

    if st.button("Save layer", key=f"{prefix}_save", width="stretch"):
        primary_component = component_specs_to_save["xx"]
        epsilon_to_save = complex(primary_component["epsilon"])
        if str(primary_component["eps_model"]) == "User defined":
            try:
                epsilon_to_save = complex(
                    epsilon_from_user_table(
                        str(primary_component["user_epsilon_table"]),
                        str(primary_component["user_axis_unit"]),
                        None,
                    )
                )
            except ValueError as exc:
                st.error(f"Invalid epsilon table: {exc}")
                st.stop()
        zz_component = component_specs_to_save["zz"]
        epsilon_perp_to_save = complex(zz_component["epsilon"])
        tensor_to_save = default_tensor_components(epsilon_to_save)
        update_layer_spec(
            layer_id,
            {
                "name": name,
                "material_key": selected_material_key,
                "epsilon_type": epsilon_type,
                "epsilon": epsilon_to_save,
                "epsilon_perp": epsilon_perp_to_save,
                "epsilon_tensor": tensor_to_save,
                "epsilon_components": component_specs_to_save,
                "rotation_deg": {
                    "x": 0.0,
                    "y": float(orientation_to_save["out_of_plane"]),
                    "z": float(orientation_to_save["in_plane"]),
                },
                "orientation_deg": orientation_to_save,
                "eps_model": str(primary_component["eps_model"]),
                "eps_inf": float(primary_component["eps_inf"]),
                "plasma_ev": float(primary_component["plasma_ev"]),
                "resonance_ev": float(primary_component["resonance_ev"]),
                "strength_ev2": float(primary_component["strength_ev2"]),
                "gamma_ev": float(primary_component["gamma_ev"]),
                "user_axis_unit": str(primary_component["user_axis_unit"]),
                "user_epsilon_table": str(primary_component["user_epsilon_table"]),
                "thickness": thickness_value,
            },
        )
        st.session_state.edit_layer_id = None
        rerun_app()

    if embedded and st.button("Close editor", key=f"{prefix}_close", width="stretch"):
        st.session_state.edit_layer_id = None
        rerun_app()


DIALOG_API = getattr(st, "dialog", None) or getattr(st, "experimental_dialog", None)
MODEL_INFO_DIALOG_KWARGS = {"width": "large"} if getattr(st, "dialog", None) is not None else {}


if DIALOG_API is not None:

    @DIALOG_API("Edit layer")
    def layer_edit_dialog(layer_id: str, index: int, total_layers: int, edit_token: int) -> None:
        render_layer_edit_form(
            layer_id,
            index,
            total_layers,
            embedded=False,
            edit_token=edit_token,
        )

else:

    def layer_edit_dialog(layer_id: str, index: int, total_layers: int, edit_token: int) -> None:
        st.session_state.edit_layer_id = layer_id
        st.session_state.edit_layer_token = edit_token


def render_layer_manager(energy_ev: np.ndarray | None) -> SampleStack:
    st.caption("Layer stack")
    specs = list(st.session_state.layer_specs)
    draft_order = sync_layer_order_draft(specs)
    sample = build_sample_stack(energy_ev)

    def render_layer_actions(layer_id: str, index: int, removable: bool) -> None:
        action_cols = st.columns(2)
        if action_cols[0].button("Edit", key=layer_key(layer_id, "edit"), width="stretch"):
            edit_token = int(st.session_state.get("edit_layer_token", 0)) + 1
            st.session_state.edit_layer_token = edit_token
            layer_edit_dialog(layer_id, index, len(st.session_state.layer_specs), edit_token)
        if removable:
            if action_cols[1].button(
                "Remove",
                key=layer_key(layer_id, "remove"),
                width="stretch",
            ):
                remove_internal_layer(layer_id)
                rerun_app()
        else:
            action_cols[1].button(
                "Locked",
                key=layer_key(layer_id, "locked"),
                disabled=True,
                width="stretch",
            )

    def render_locked_layer_row(index: int) -> None:
        spec = specs[index]
        layer = sample.layers[index]
        layer_id = str(spec["id"])
        slot = layer_slot_label(index, len(specs))
        color = layer_color(layer, index)
        row_cols = st.columns([0.06, 0.54, 0.4])
        row_cols[0].markdown(
            f'<span class="material-swatch" style="background: {color}"></span>',
            unsafe_allow_html=True,
        )
        row_cols[1].markdown(
            (
                '<span class="layer-row-copy">'
                f'<span class="layer-row-title">{escape(slot)}</span>'
                f'<span class="layer-row-detail">{escape(layer.name)} · '
                f'{escape(epsilon_summary(layer.epsilon))} · '
                f'{escape(thickness_label(layer))}</span>'
                "</span>"
            ),
            unsafe_allow_html=True,
        )
        with row_cols[2]:
            render_layer_actions(layer_id, index, removable=False)

    control_cols = st.columns(2)
    if control_cols[0].button(
        "+ Add layer",
        key=f"add_layer_{st.session_state.layer_editor_revision}",
        width="stretch",
    ):
        add_internal_layer()
        rerun_app()
    if control_cols[1].button("Reset stack", key="reset_stack", width="stretch"):
        reset_layer_editor(preset_wse2_sio2_si(), DEFAULT_STACK_PRESET_NAME)
        rerun_app()

    render_locked_layer_row(0)

    internal_lookup = {
        str(spec["id"]): (index, spec, sample.layers[index])
        for index, spec in enumerate(specs[1:-1], start=1)
    }
    internal_rows = [
        (draft_index, *internal_lookup[layer_id])
        for draft_index, layer_id in enumerate(draft_order, start=1)
        if layer_id in internal_lookup
    ]
    if internal_rows:
        render_layer_order_editor(
            internal_rows,
            len(specs),
            draft_order != internal_layer_ids_from_specs(specs),
            render_layer_actions,
        )

    if len(specs) > 1:
        render_locked_layer_row(len(specs) - 1)

    if DIALOG_API is None and st.session_state.get("edit_layer_id"):
        selected_id = str(st.session_state.edit_layer_id)
        selected_index = next(
            index for index, spec in enumerate(specs) if str(spec["id"]) == selected_id
        )
        st.divider()
        render_layer_edit_form(
            selected_id,
            selected_index,
            len(specs),
            embedded=True,
            edit_token=int(st.session_state.get("edit_layer_token", 0)),
        )

    return build_sample_stack(energy_ev)


def epsilon_summary(epsilon: complex | np.ndarray) -> str:
    eps = np.asarray(epsilon, dtype=complex)
    if eps.ndim >= 2 and eps.shape[-2:] == (3, 3):
        tensor = epsilon_as_tensor(epsilon)
        diag = [tensor[..., i, i] for i in range(3)]
        offdiag = tensor.copy()
        for i in range(3):
            offdiag[..., i, i] = 0
        offdiag_max = float(np.max(np.abs(offdiag))) if offdiag.size else 0.0
        if tensor.shape[:-2] == ():
            values = [complex(component.item()) for component in diag]
            return (
                "tensor eps: "
                f"xx={values[0].real:.4g}{values[0].imag:+.4g}j, "
                f"yy={values[1].real:.4g}{values[1].imag:+.4g}j, "
                f"zz={values[2].real:.4g}{values[2].imag:+.4g}j, "
                f"max|off|={offdiag_max:.3g}"
            )
        return (
            "tensor eps(E): "
            f"xx {diag[0].real.min():.4g}..{diag[0].real.max():.4g}, "
            f"zz {diag[2].real.min():.4g}..{diag[2].real.max():.4g}, "
            f"max|off|={offdiag_max:.3g}"
        )
    if eps.shape == ():
        value = complex(eps.item())
        return f"eps={value.real:g}{value.imag:+g}j"
    return (
        f"eps(E): Re {eps.real.min():.4g}..{eps.real.max():.4g}, "
        f"Im {eps.imag.min():.4g}..{eps.imag.max():.4g}"
    )


def layer_color(layer: Layer, index: int) -> str:
    name = layer.name.lower()
    if "air" in name:
        return "#e8f7ff"
    if "wse" in name:
        return "#f2a65a"
    if name == "au" or "gold" in name:
        return "#d6a22a"
    if name == "ag" or "silver" in name:
        return "#c9d1dc"
    if name == "pt" or "platinum" in name:
        return "#8f99a6"
    if "sio2" in name or "oxide" in name:
        return "#a7d8f0"
    if name == "si" or "silicon" in name:
        return "#b8bdc9"
    return LAYER_PALETTE[index % len(LAYER_PALETTE)]


def thickness_label(layer: Layer) -> str:
    if layer.thickness is None:
        return "semi-infinite"
    return f"{layer.thickness:g} nm"


def apply_internal_layer_order(sorted_ids: list[str]) -> bool:
    specs = list(st.session_state.layer_specs)
    if len(specs) <= 3:
        return False
    current_ids = internal_layer_ids_from_specs(specs)
    if sorted_ids == current_ids:
        reset_layer_order_draft(specs)
        return False
    if sorted(sorted_ids) != sorted(current_ids):
        return False
    internal_by_id = {str(spec["id"]): spec for spec in specs[1:-1]}
    next_specs = [
        specs[0],
        *(internal_by_id[layer_id] for layer_id in sorted_ids),
        specs[-1],
    ]
    st.session_state.layer_specs = next_specs
    reset_layer_order_draft(next_specs)
    return True


def render_layer_order_editor(
    internal_rows: list[tuple[int, int, dict[str, object], Layer]],
    total_layers: int,
    pending_order: bool,
    render_layer_actions,
) -> None:
    total_internal = len(internal_rows)
    for draft_index, actual_index, spec, layer in internal_rows:
        layer_id = str(spec["id"])
        slot = layer_slot_label(draft_index, total_layers)
        row_cols = st.columns([0.05, 0.45, 0.2, 0.3])
        row_cols[0].markdown(
            f'<span class="material-swatch" style="background: {layer_color(layer, actual_index)}"></span>',
            unsafe_allow_html=True,
        )
        row_cols[1].markdown(
            (
                '<span class="layer-row-copy">'
                f'<span class="layer-row-title">{escape(slot)}</span>'
                f'<span class="layer-row-detail">{escape(layer.name)} · '
                f'{escape(epsilon_summary(layer.epsilon))} · '
                f'{escape(thickness_label(layer))}</span>'
                "</span>"
            ),
            unsafe_allow_html=True,
        )
        move_cols = row_cols[2].columns(2)
        if move_cols[0].button(
            "↑",
            key=layer_key(layer_id, "move_up"),
            help="Move layer up",
            disabled=draft_index == 1,
            width="stretch",
        ):
            move_layer_order_draft(layer_id, -1)
            rerun_app()
        if move_cols[1].button(
            "↓",
            key=layer_key(layer_id, "move_down"),
            help="Move layer down",
            disabled=draft_index == total_internal,
            width="stretch",
        ):
            move_layer_order_draft(layer_id, 1)
            rerun_app()
        with row_cols[3]:
            render_layer_actions(layer_id, actual_index, removable=True)

    apply_cols = st.columns(2)
    if apply_cols[0].button(
        "Apply stack order",
        key="apply_layer_order",
        type="primary",
        disabled=not pending_order,
        width="stretch",
    ):
        if apply_internal_layer_order(list(st.session_state.layer_order_draft)):
            rerun_app()
    if apply_cols[1].button(
        "Revert order",
        key="revert_layer_order",
        disabled=not pending_order,
        width="stretch",
    ):
        reset_layer_order_draft(list(st.session_state.layer_specs))
        rerun_app()


def layer_weight(layer: Layer, is_substrate: bool) -> float:
    if is_substrate:
        return 1.4
    if layer.thickness is None:
        return 0.8
    return float(np.clip(0.65 + np.log10(layer.thickness + 1.0), 0.7, 2.4))


def svg_polyline_points(
    x_values: np.ndarray,
    y_values: np.ndarray,
    *,
    width: int,
    height: int,
    padding: int,
    y_min: float,
    y_max: float,
) -> str:
    x_min = float(np.min(x_values))
    x_max = float(np.max(x_values))
    if x_max == x_min:
        x_max = x_min + 1.0
    if y_max == y_min:
        y_max = y_min + 1.0
    x_norm = padding + (x_values - x_min) / (x_max - x_min) * (width - 2 * padding)
    y_norm = height - padding - (y_values - y_min) / (y_max - y_min) * (height - 2 * padding)
    return " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(x_norm, y_norm, strict=True))


def svg_point(
    x_value: float,
    y_value: float,
    *,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    width: int,
    height: int,
    padding: int,
) -> tuple[float, float]:
    x_coord = padding + (x_value - x_min) / (x_max - x_min) * (width - 2 * padding)
    y_coord = height - padding - (y_value - y_min) / (y_max - y_min) * (height - 2 * padding)
    return float(x_coord), float(y_coord)


def format_svg_tick(value: float) -> str:
    if not np.isfinite(value):
        return ""
    if abs(value) < 1e-12:
        value = 0.0
    abs_value = abs(value)
    if abs_value >= 1000:
        label = f"{value:.0f}"
    elif abs_value >= 100:
        label = f"{value:.1f}"
    elif abs_value >= 1:
        label = f"{value:.2f}"
    else:
        label = f"{value:.3g}"
    return label.rstrip("0").rstrip(".") if "." in label else label


def layer_dielectric_svg(
    layer: Layer,
    energy_ev: np.ndarray | None,
    x_axis_unit: str,
    component_label: str,
    row: int,
    col: int,
) -> str:
    plot_energy = (
        np.asarray(energy_ev, dtype=float)
        if energy_ev is not None
        else np.linspace(DEFAULT_SWEEP_ENERGY_EV[0], DEFAULT_SWEEP_ENERGY_EV[1], 240)
    )
    epsilon = plot_epsilon_component(layer.epsilon, plot_energy.shape, row, col)
    x_values, x_label = axis_values(plot_energy, x_axis_unit)
    sort_index = np.argsort(x_values)
    x_plot = x_values[sort_index]
    real_plot = epsilon.real[sort_index]
    imag_plot = epsilon.imag[sort_index]
    y_min = float(np.min([np.min(real_plot), np.min(imag_plot)]))
    y_max = float(np.max([np.max(real_plot), np.max(imag_plot)]))
    y_pad = max((y_max - y_min) * 0.08, 0.5)
    y_min -= y_pad
    y_max += y_pad
    width = 420
    height = 268
    padding = 42
    real_points = svg_polyline_points(
        x_plot,
        real_plot,
        width=width,
        height=height,
        padding=padding,
        y_min=y_min,
        y_max=y_max,
    )
    imag_points = svg_polyline_points(
        x_plot,
        imag_plot,
        width=width,
        height=height,
        padding=padding,
        y_min=y_min,
        y_max=y_max,
    )
    x_min = float(np.min(x_plot))
    x_max = float(np.max(x_plot))
    if x_max == x_min:
        x_max = x_min + 1.0
    x_ticks = np.linspace(x_min, x_max, 5)
    y_ticks = np.linspace(y_min, y_max, 5)
    x_tick_elements: list[str] = []
    for tick in x_ticks:
        x_coord, _ = svg_point(
            float(tick),
            y_min,
            x_min=x_min,
            x_max=x_max,
            y_min=y_min,
            y_max=y_max,
            width=width,
            height=height,
            padding=padding,
        )
        x_tick_elements.append(
            (
                f'<line class="plot-grid" x1="{x_coord:.1f}" y1="{padding}" '
                f'x2="{x_coord:.1f}" y2="{height - padding}"></line>'
                f'<line class="tick-mark" x1="{x_coord:.1f}" y1="{height - padding}" '
                f'x2="{x_coord:.1f}" y2="{height - padding + 4}"></line>'
                f'<text class="x-tick" x="{x_coord:.1f}" y="{height - padding + 18}" '
                f'text-anchor="middle">{escape(format_svg_tick(float(tick)))}</text>'
            )
        )
    y_tick_elements: list[str] = []
    for tick in y_ticks:
        _, y_coord = svg_point(
            x_min,
            float(tick),
            x_min=x_min,
            x_max=x_max,
            y_min=y_min,
            y_max=y_max,
            width=width,
            height=height,
            padding=padding,
        )
        y_tick_elements.append(
            (
                f'<line class="plot-grid" x1="{padding}" y1="{y_coord:.1f}" '
                f'x2="{width - padding}" y2="{y_coord:.1f}"></line>'
                f'<line class="tick-mark" x1="{padding - 4}" y1="{y_coord:.1f}" '
                f'x2="{padding}" y2="{y_coord:.1f}"></line>'
                f'<text class="y-tick" x="{padding - 8}" y="{y_coord + 3:.1f}" '
                f'text-anchor="end">{escape(format_svg_tick(float(tick)))}</text>'
            )
        )

    hover_groups: list[str] = []
    hover_count = min(80, len(x_plot))
    hover_indices = np.unique(np.linspace(0, len(x_plot) - 1, hover_count, dtype=int))
    hit_width = max((width - 2 * padding) / max(len(hover_indices), 1), 5.0)
    tooltip_width = 144
    tooltip_height = 58
    for index in hover_indices:
        x_value = float(x_plot[index])
        real_value = float(real_plot[index])
        imag_value = float(imag_plot[index])
        x_coord, real_y = svg_point(
            x_value,
            real_value,
            x_min=x_min,
            x_max=x_max,
            y_min=y_min,
            y_max=y_max,
            width=width,
            height=height,
            padding=padding,
        )
        _, imag_y = svg_point(
            x_value,
            imag_value,
            x_min=x_min,
            x_max=x_max,
            y_min=y_min,
            y_max=y_max,
            width=width,
            height=height,
            padding=padding,
        )
        tooltip_x = x_coord + 10
        if tooltip_x + tooltip_width > width - 4:
            tooltip_x = x_coord - tooltip_width - 10
        tooltip_x = float(np.clip(tooltip_x, 4, width - tooltip_width - 4))
        tooltip_y = float(np.clip(min(real_y, imag_y) - tooltip_height - 8, 8, height - tooltip_height - 8))
        hover_groups.append(
            (
                '<g class="hover-sample">'
                f'<rect class="hover-hit" fill="transparent" stroke="none" '
                f'x="{x_coord - hit_width / 2:.1f}" y="{padding}" '
                f'width="{hit_width:.1f}" height="{height - 2 * padding}"></rect>'
                f'<line class="hover-guide" x1="{x_coord:.1f}" y1="{padding}" '
                f'x2="{x_coord:.1f}" y2="{height - padding}"></line>'
                f'<circle class="hover-real-dot" cx="{x_coord:.1f}" cy="{real_y:.1f}" r="3.4"></circle>'
                f'<circle class="hover-imag-dot" cx="{x_coord:.1f}" cy="{imag_y:.1f}" r="3.4"></circle>'
                f'<g class="hover-tooltip" transform="translate({tooltip_x:.1f} {tooltip_y:.1f})">'
                f'<rect width="{tooltip_width}" height="{tooltip_height}" rx="7"></rect>'
                f'<text x="9" y="17">x = {escape(f"{x_value:.5g}")}</text>'
                f'<text x="9" y="34">Re = {escape(f"{real_value:.5g}")}</text>'
                f'<text x="9" y="51">Im = {escape(f"{imag_value:.5g}")}</text>'
                "</g>"
                "</g>"
            )
        )

    return (
        f'<svg class="layer-popover-plot" viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="{escape(component_label)} dielectric function plot">'
        f'<rect class="plot-frame" x="0" y="0" width="{width}" height="{height}" rx="7"></rect>'
        f'<text class="component-title" x="{padding}" y="21">{escape(component_label)}</text>'
        f'{"".join(y_tick_elements)}'
        f'{"".join(x_tick_elements)}'
        f'<line class="plot-axis" x1="{padding}" y1="{height - padding}" '
        f'x2="{width - padding}" y2="{height - padding}"></line>'
        f'<line class="plot-axis" x1="{padding}" y1="{padding}" '
        f'x2="{padding}" y2="{height - padding}"></line>'
        f'<polyline class="eps-real-line" points="{real_points}"></polyline>'
        f'<polyline class="eps-imag-line" points="{imag_points}"></polyline>'
        f'<text class="x-axis-title" x="{width / 2:.1f}" y="{height - 4}" '
        f'text-anchor="middle">{escape(x_label)}</text>'
        f'<text class="y-axis-title" x="{-height / 2:.1f}" y="13" '
        'transform="rotate(-90)" text-anchor="middle">epsilon</text>'
        f'{"".join(hover_groups)}'
        "</svg>"
    )


def layer_dielectric_svg_grid(
    layer: Layer,
    energy_ev: np.ndarray | None,
    x_axis_unit: str,
) -> str:
    components = (("eps_xx", 0, 0), ("eps_yy", 1, 1), ("eps_zz", 2, 2))
    plots = [
        layer_dielectric_svg(layer, energy_ev, x_axis_unit, label, row, col)
        for label, row, col in components
    ]
    return f'<div class="layer-popover-plots">{"".join(plots)}</div>'


def render_stack_schematic(
    sample: SampleStack,
    energy_ev: np.ndarray | None,
    x_axis_unit: str,
) -> None:
    stack_layers = sample.layers[1:]
    rows: list[str] = []
    popovers: list[str] = []
    for visual_index, layer in enumerate(stack_layers):
        sample_index = visual_index + 1
        is_substrate = visual_index == len(stack_layers) - 1
        slot = layer_slot_label(sample_index, len(sample.layers))
        popover_id = f"layer-info-popover-{sample_index}"
        plot_svg = layer_dielectric_svg_grid(layer, energy_ev, x_axis_unit)
        rows.append(
            (
                f'<button type="button" class="sample-layer {"substrate-layer" if is_substrate else ""}" '
                f'popovertarget="{popover_id}" '
                f'style="--layer-fill: {layer_color(layer, sample_index)}; '
                f'--layer-weight: {layer_weight(layer, is_substrate):.3f};">'
                '<span class="layer-copy">'
                f'<span class="layer-index">{escape(slot)}</span>'
                f'<span class="layer-name">{escape(layer.name)}</span>'
                "</span>"
                f'<span class="layer-meta">{escape(thickness_label(layer))}</span>'
                "</button>"
            )
        )
        popovers.append(
            (
                f'<div id="{popover_id}" class="layer-info-popover" popover>'
                '<div class="layer-popover-heading">'
                f'<span>{escape(slot)}: {escape(layer.name)}</span>'
                f'<button type="button" popovertarget="{popover_id}" '
                'popovertargetaction="hide" aria-label="Close">×</button>'
                "</div>"
                f'<div class="layer-popover-meta">{escape(epsilon_summary(layer.epsilon))} · '
                f'{escape(thickness_label(layer))}</div>'
                f"{plot_svg}"
                '<div class="layer-popover-legend">'
                '<span><i class="eps-real-swatch"></i>Re epsilon</span>'
                '<span><i class="eps-imag-swatch"></i>Im epsilon</span>'
                "</div>"
                "</div>"
            )
        )

    st.markdown(
        f"""
        <div class="stack-schematic-panel" style="--plot-line-width: {current_plot_line_width():.2f}px;">
          <div class="stack-schematic-caption">
            Click a layer in the schematic to inspect dielectric function
          </div>
          <div class="tip-scene">
            <div class="sample-stack">
              {''.join(rows)}
            </div>
          </div>
          {''.join(popovers)}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_tip_modeling_panel(
    model_name: str,
    tip_radius: float,
    z_min: float,
    amplitude: float,
    fdm_tip_length: float,
    fdm_g_factor: float,
    fdm_charge_factor: float,
    fdm_quadrature_points: int,
    fdm_azimuth_count: int,
    tip_preview_value: complex,
) -> None:
    common_diagram = (
        '<path class="tip-axis-line" d="M160 22 L160 136" />'
        '<path class="tip-cone-body" d="M124 18 L196 18 L166 104 Q160 112 154 104 Z" />'
        '<rect class="tip-sample-body" x="28" y="128" width="264" height="30" rx="3" />'
        '<path class="tip-sample-surface" d="M28 128 L292 128" />'
        '<path class="tip-apex-radius" d="M173 106 A13 13 0 1 1 147 106 A13 13 0 1 1 173 106" />'
        '<path class="tip-apex-dot" d="M163.5 106 A3.5 3.5 0 1 1 156.5 106 A3.5 3.5 0 1 1 163.5 106" />'
        '<path class="tip-dim-arrow blue" d="M160 106 L173 106" />'
        '<path class="tip-dim-arrow orange" d="M182 106 L182 128" />'
        '<path class="tip-dim-arrow blue muted" d="M48 66 L48 128" />'
    )
    common_labels = (
        f'<span class="tip-callout radius-callout" title="{escape(hint("tip_radius"))}">R = {tip_radius:g} nm</span>'
        f'<span class="tip-callout gap-callout" title="{escape(hint("z_min"))}">zmin = {z_min:g} nm</span>'
        f'<span class="tip-callout amplitude-callout" title="{escape(hint("amplitude"))}">A = {amplitude:g} nm</span>'
        '<span class="tip-callout surface-callout">sample surface</span>'
    )
    if model_name == "FDM":
        model_rows = (
            f"<li><span>L</span><strong>{fdm_tip_length:g} nm</strong></li>"
            f"<li><span>g</span><strong>{fdm_g_factor:g}</strong></li>"
            f"<li><span>z_a / R</span><strong>{fdm_charge_factor:g}</strong></li>"
            f"<li><span>q / phi samples</span><strong>{int(fdm_quadrature_points)} / {int(fdm_azimuth_count)}</strong></li>"
        )
        model_badge = "Finite dipole"
        model_marker = (
            '<path class="tip-dim-arrow dark" d="M226 22 L226 106" />'
            '<path class="tip-charge-dot" d="M205 82 A7 7 0 1 1 191 82 A7 7 0 1 1 205 82" />'
            '<path class="tip-dim-arrow orange" d="M160 106 L198 82" />'
        )
        model_labels = (
            f'<span class="tip-callout length-callout" title="{escape(hint("fdm_tip_length"))}">L = {fdm_tip_length:g} nm</span>'
            f'<span class="tip-callout charge-callout" title="{escape(hint("fdm_charge_factor"))}">z_a = {fdm_charge_factor:g}R</span>'
        )
    else:
        model_rows = (
            f"<li><span>alpha0</span><strong>spherical</strong></li>"
            f"<li><span>q_c</span><strong>1/(R+zmin)</strong></li>"
            "<li><span>kernel</span><strong>single beta</strong></li>"
        )
        model_badge = "Point dipole"
        model_marker = (
            '<path class="pdm-sphere-dot" d="M209 98 A11 11 0 1 1 187 98 A11 11 0 1 1 209 98" />'
            '<path class="tip-dim-arrow dark" d="M173 106 L198 98" />'
        )
        model_labels = (
            '<span class="tip-callout pdm-callout" title="Point-dipole sphere used by PDM.">PDM sphere</span>'
            '<span class="tip-callout qc-callout" title="Characteristic momentum used by PDM to sample beta(q).">q_c = 1/(R+zmin)</span>'
        )

    st.markdown(
        f"""
        <div class="tip-model-panel">
          <div class="tip-model-head">
            <span>Tip modeling</span>
            <strong>{escape(model_badge)}</strong>
          </div>
          <div class="tip-photo-stage" aria-label="Tip apex model visualization">
            <svg class="tip-diagram-svg" viewBox="0 0 320 170" role="img">
              <title>Tip geometry: R is apex radius, zmin is the closest tip-sample gap, A is tapping amplitude.</title>
              <defs>
                <marker id="tip-arrow" markerWidth="7" markerHeight="7" refX="3.5" refY="3.5" orient="auto">
                  <path d="M0,0 L7,3.5 L0,7 Z" />
                </marker>
                <marker id="tip-arrow-start" markerWidth="7" markerHeight="7" refX="3.5" refY="3.5" orient="auto">
                  <path d="M7,0 L0,3.5 L7,7 Z" />
                </marker>
                <linearGradient id="tip-metal-gradient" x1="0" x2="1" y1="0" y2="0">
                  <stop offset="0%" stop-color="#344054" />
                  <stop offset="36%" stop-color="#d8b17b" />
                  <stop offset="62%" stop-color="#9b6a45" />
                  <stop offset="100%" stop-color="#263241" />
                </linearGradient>
                <linearGradient id="sample-gradient" x1="0" x2="1" y1="0" y2="0">
                  <stop offset="0%" stop-color="#d6eef8" />
                  <stop offset="100%" stop-color="#a6d7ee" />
                </linearGradient>
              </defs>
              <rect class="tip-diagram-bg" x="1" y="1" width="318" height="168" rx="7" />
              {common_diagram}
              {model_marker}
            </svg>
            {common_labels}
            {model_labels}
          </div>
          <ul class="tip-model-list">
            <li title="{escape(hint("tip_radius"))}"><span>R</span><strong>{tip_radius:g} nm</strong></li>
            <li title="{escape(hint("z_min"))}"><span>zmin</span><strong>{z_min:g} nm</strong></li>
            <li title="{escape(hint("amplitude"))}"><span>A</span><strong>{amplitude:g} nm</strong></li>
            <li title="{escape(hint("tip_material"))}"><span>eps tip</span><strong>{tip_preview_value.real:.3g}{tip_preview_value.imag:+.3g}j</strong></li>
            {model_rows}
          </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_epsilon_spectrum(
    sample: SampleStack,
    energy_ev: np.ndarray | None,
    x_axis_unit: str,
) -> None:
    if energy_ev is None:
        return

    st.subheader("Dielectric response")
    x_values, x_label = axis_values(energy_ev, x_axis_unit)
    sort_index = np.argsort(x_values)
    x_plot = x_values[sort_index]

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 3.2), constrained_layout=True)
    for index, layer in enumerate(sample.layers[1:], start=1):
        epsilon = plot_epsilon_component(layer.epsilon, energy_ev.shape, 0, 0)
        label = f"{layer_slot_label(index, len(sample.layers))}: {layer.name}"
        color = nature_color(index - 1)
        line_width = current_plot_line_width()
        axes[0].plot(x_plot, epsilon.real[sort_index], label=label, color=color, linewidth=line_width)
        axes[1].plot(x_plot, epsilon.imag[sort_index], label=label, color=color, linewidth=line_width)

    axes[0].set_title("Re epsilon")
    axes[1].set_title("Im epsilon")
    for ax in axes:
        ax.set_xlabel(x_label)
        style_nature_axis(ax)
    axes[0].set_ylabel("epsilon")
    style_nature_legend(axes[1])
    st.pyplot(fig, clear_figure=True)


def axis_values(energy_ev: np.ndarray, unit: str) -> tuple[np.ndarray, str]:
    if unit == "energy (eV)":
        return energy_ev, "energy (eV)"
    if unit == "wavelength (nm)":
        return np.asarray(wavelength_nm_from_energy_ev(energy_ev)), "wavelength (nm)"
    if unit == "frequency (THz)":
        return np.asarray(frequency_thz_from_energy_ev(energy_ev)), "frequency (THz)"
    return np.asarray(wavenumber_cm_from_energy_ev(energy_ev)), "wavenumber (cm^-1)"


def energy_ev_from_axis_values(axis_values_array: np.ndarray, unit: str) -> np.ndarray:
    values = np.asarray(axis_values_array, dtype=float)
    if unit == "energy (eV)":
        if np.any(values <= 0):
            raise ValueError("energy must be positive")
        return values
    if unit == "wavelength (nm)":
        return np.asarray(energy_ev_from_wavelength_nm(values), dtype=float)
    if unit == "frequency (THz)":
        return np.asarray(energy_ev_from_frequency_thz(values), dtype=float)
    return np.asarray(energy_ev_from_wavenumber_cm(values), dtype=float)


def default_axis_bounds(unit: str) -> tuple[float, float]:
    default_energy = np.asarray(DEFAULT_SWEEP_ENERGY_EV, dtype=float)
    values, _ = axis_values(default_energy, unit)
    return float(np.min(values)), float(np.max(values))


def axis_input_name(unit: str) -> str:
    if unit == "energy (eV)":
        return "energy (eV)"
    if unit == "wavelength (nm)":
        return "wavelength (nm)"
    if unit == "frequency (THz)":
        return "frequency (THz)"
    return "wavenumber (cm^-1)"


def axis_input_step(unit: str) -> float:
    if unit == "energy (eV)":
        return 0.05
    if unit == "wavelength (nm)":
        return 10.0
    if unit == "frequency (THz)":
        return 10.0
    return 100.0


def axis_input_format(unit: str) -> str:
    if unit == "energy (eV)":
        return "%.4f"
    if unit == "wavelength (nm)":
        return "%.2f"
    if unit == "frequency (THz)":
        return "%.3f"
    return "%.1f"


def axis_key_fragment(unit: str) -> str:
    return (
        unit.replace(" ", "_")
        .replace("(", "")
        .replace(")", "")
        .replace("/", "_")
        .replace("^", "")
        .replace("-", "m")
        .lower()
    )


def complex_summary(value: complex | np.ndarray) -> str:
    scalar = complex(np.asarray(value, dtype=complex).flat[0])
    return f"{scalar.real:.5g}{scalar.imag:+.5g}j"


def preset_component_specs(preset: MaterialPreset | SessionMaterialPreset) -> dict[str, dict[str, object]]:
    specs = getattr(preset, "component_specs", {})
    if not isinstance(specs, dict):
        return {}
    return {
        str(component): dict(spec)
        for component, spec in specs.items()
        if str(component) in PRINCIPAL_COMPONENTS and isinstance(spec, dict)
    }


def preset_epsilon_type(preset: MaterialPreset | SessionMaterialPreset) -> str:
    epsilon_type = str(getattr(preset, "epsilon_type", "Isotropic"))
    return epsilon_type if epsilon_type in EPSILON_TYPE_OPTIONS else "Isotropic"


def preset_representative_epsilon(
    preset: MaterialPreset | SessionMaterialPreset,
    energy_ev: float | np.ndarray,
) -> complex | np.ndarray:
    specs = preset_component_specs(preset)
    if specs:
        fallback = complex(getattr(preset, "epsilon", 1.0 + 0.0j))
        xx_spec = ensure_component_spec(specs.get("xx"), fallback)
        return scalar_mode_epsilon_from_spec(xx_spec, energy_ev)
    return preset.epsilon_at(energy_ev)


def spectral_epsilon_array(
    epsilon: complex | np.ndarray,
    energy_ev: np.ndarray,
) -> np.ndarray:
    energy = np.asarray(energy_ev, dtype=float)
    values = np.asarray(epsilon, dtype=complex)
    if values.shape == ():
        return np.full(energy.shape, complex(values), dtype=complex)
    return np.broadcast_to(values, energy.shape).astype(complex, copy=False)


def preset_epsilon_series(
    preset: MaterialPreset | SessionMaterialPreset,
    energy_ev: np.ndarray,
) -> list[tuple[str, np.ndarray]]:
    specs = preset_component_specs(preset)
    if not specs:
        return [("epsilon", spectral_epsilon_array(preset.epsilon_at(energy_ev), energy_ev))]

    series: list[tuple[str, np.ndarray]] = []
    fallback = complex(getattr(preset, "epsilon", 1.0 + 0.0j))
    for component in PRINCIPAL_COMPONENTS:
        if component not in specs:
            continue
        component_spec = ensure_component_spec(specs[component], fallback)
        epsilon = spectral_epsilon_array(
            scalar_mode_epsilon_from_spec(component_spec, energy_ev),
            energy_ev,
        )
        series.append((component, epsilon))
    return series


def component_parameter_summary(component: str, spec: dict[str, object]) -> str:
    model = str(spec.get("eps_model", "Constant"))
    if model == "Lorentz oscillator" and "phonon_to_cm" in spec:
        return (
            f"{component}: TO={float(spec['phonon_to_cm']):g} cm^-1, "
            f"LO={float(spec['phonon_lo_cm']):g} cm^-1"
        )
    if model == "Lorentz oscillator":
        return f"{component}: E0={float(spec['resonance_ev']):g} eV"
    if model == "Drude":
        return f"{component}: wp={float(spec['plasma_ev']):g} eV"
    if model == "User defined":
        try:
            axis_values_array, _ = parse_user_epsilon_table(str(spec["user_epsilon_table"]))
        except ValueError:
            return f"{component}: tabulated, invalid"
        return f"{component}: tabulated {axis_values_array.size} points"
    return f"{component}: {model}"


def material_parameter_summary(preset: MaterialPreset) -> str:
    component_specs = preset_component_specs(preset)
    if component_specs:
        pieces = [
            component_parameter_summary(component, component_specs[component])
            for component in PRINCIPAL_COMPONENTS
            if component in component_specs
        ]
        return f"{preset_epsilon_type(preset)}; " + "; ".join(pieces)
    if preset.model == "Constant":
        return f"epsilon={complex_summary(preset.epsilon)}"
    if preset.model == "Drude":
        return (
            f"eps_inf={preset.eps_inf:g}, "
            f"plasma={preset.plasma_ev:g} eV, gamma={preset.gamma_ev:g} eV"
        )
    if preset.model == "Lorentz oscillator":
        return (
            f"eps_inf={preset.eps_inf:g}, E0={preset.resonance_ev:g} eV, "
            f"S={preset.strength_ev2:g} eV^2, gamma={preset.gamma_ev:g} eV"
        )
    if preset.model == "User defined":
        try:
            axis_values_array, _ = parse_user_epsilon_table(str(preset.user_epsilon_table))
            return (
                f"table axis={preset.user_axis_unit}, "
                f"rows={axis_values_array.size}, x={np.min(axis_values_array):.4g}..{np.max(axis_values_array):.4g}"
            )
        except ValueError:
            return f"table axis={getattr(preset, 'user_axis_unit', 'energy (eV)')}, invalid table"
    return "custom"


def material_parameter_rows(preset: MaterialPreset) -> list[dict[str, object]]:
    component_specs = preset_component_specs(preset)
    if component_specs:
        rows: list[dict[str, object]] = []
        for component in PRINCIPAL_COMPONENTS:
            if component not in component_specs:
                continue
            spec = ensure_component_spec(component_specs[component], complex(getattr(preset, "epsilon", 1.0 + 0.0j)))
            row: dict[str, object] = {
                "component": component,
                "model": spec["eps_model"],
                "eps_inf": spec["eps_inf"],
            }
            if spec["eps_model"] == "Lorentz oscillator":
                row.update(
                    {
                        "resonance (eV)": f"{float(spec['resonance_ev']):.5g}",
                        "strength (eV^2)": f"{float(spec['strength_ev2']):.5g}",
                        "gamma (eV)": f"{float(spec['gamma_ev']):.5g}",
                    }
                )
                if "phonon_to_cm" in spec:
                    row.update(
                        {
                            "TO (cm^-1)": f"{float(spec['phonon_to_cm']):.5g}",
                            "LO (cm^-1)": f"{float(spec['phonon_lo_cm']):.5g}",
                            "gamma (cm^-1)": f"{float(spec['phonon_gamma_cm']):.5g}",
                        }
                    )
            elif spec["eps_model"] == "Drude":
                row.update(
                    {
                        "plasma energy (eV)": f"{float(spec['plasma_ev']):.5g}",
                        "gamma (eV)": f"{float(spec['gamma_ev']):.5g}",
                    }
                )
            elif spec["eps_model"] == "Constant":
                epsilon = complex(spec["epsilon"])
                row.update({"epsilon": complex_summary(epsilon)})
            elif spec["eps_model"] == "User defined":
                try:
                    axis_values_array, _ = parse_user_epsilon_table(str(spec["user_epsilon_table"]))
                    row.update(
                        {
                            "table axis": spec["user_axis_unit"],
                            "rows": axis_values_array.size,
                        }
                    )
                except ValueError:
                    row.update({"table axis": spec["user_axis_unit"], "rows": "invalid"})
            rows.append(row)
        return rows
    if preset.model == "Constant":
        epsilon = complex(preset.epsilon)
        return [
            {"parameter": "epsilon real", "value": epsilon.real, "unit": ""},
            {"parameter": "epsilon imag", "value": epsilon.imag, "unit": ""},
        ]
    if preset.model == "Drude":
        return [
            {"parameter": "eps_inf", "value": preset.eps_inf, "unit": ""},
            {"parameter": "plasma energy", "value": preset.plasma_ev, "unit": "eV"},
            {"parameter": "gamma", "value": preset.gamma_ev, "unit": "eV"},
        ]
    if preset.model == "Lorentz oscillator":
        return [
            {"parameter": "eps_inf", "value": preset.eps_inf, "unit": ""},
            {"parameter": "resonance", "value": preset.resonance_ev, "unit": "eV"},
            {"parameter": "strength", "value": preset.strength_ev2, "unit": "eV^2"},
            {"parameter": "gamma", "value": preset.gamma_ev, "unit": "eV"},
        ]
    if preset.model == "User defined":
        try:
            axis_values_array, _ = parse_user_epsilon_table(str(preset.user_epsilon_table))
            return [
                {"parameter": "table axis", "value": preset.user_axis_unit, "unit": ""},
                {"parameter": "rows", "value": axis_values_array.size, "unit": ""},
                {"parameter": "x min", "value": float(np.min(axis_values_array)), "unit": axis_input_name(preset.user_axis_unit)},
                {"parameter": "x max", "value": float(np.max(axis_values_array)), "unit": axis_input_name(preset.user_axis_unit)},
            ]
        except ValueError:
            return [{"parameter": "table axis", "value": getattr(preset, "user_axis_unit", ""), "unit": ""}]
    return []


def material_detail_rows(
    preset: MaterialPreset | SessionMaterialPreset,
) -> list[dict[str, str]]:
    thickness = (
        "semi-infinite"
        if preset.default_thickness_nm is None
        else f"{preset.default_thickness_nm:g} nm"
    )
    source = str(getattr(preset, "source", "")).strip()
    note = str(getattr(preset, "note", "")).strip()
    return [
        {"property": "material ID", "value": preset.key},
        {"property": "material", "value": preset.label},
        {"property": "category", "value": preset.category},
        {"property": "model", "value": preset.model},
        {"property": "epsilon type", "value": preset_epsilon_type(preset)},
        {"property": "default thickness", "value": thickness},
        {"property": "source / variant", "value": source or "not specified"},
        {"property": "description", "value": note or "not specified"},
    ]


def material_model_equation(preset: MaterialPreset) -> str:
    component_specs = preset_component_specs(preset)
    if component_specs:
        component_models = {
            str(component_specs[component].get("eps_model", "Constant"))
            for component in component_specs
        }
        if len(component_models) == 1:
            model = next(iter(component_models))
            if model == "Constant":
                return r"\varepsilon_i(E)=\varepsilon_{0,i},\quad i\in\{xx,yy,zz\}"
            if model == "Drude":
                return r"\varepsilon_i(E)=\varepsilon_{\infty,i}-\frac{\omega_{p,i}^2}{E^2+i\gamma_i E},\quad i\in\{xx,yy,zz\}"
            if model == "Lorentz oscillator":
                return r"\varepsilon_i(E)=\varepsilon_{\infty,i}+\frac{S_i}{E_{0,i}^2-E^2-i\gamma_i E},\quad i\in\{xx,yy,zz\}"
            if model == "User defined":
                return r"\varepsilon_i(E)=\operatorname{interp}\{x_i,\operatorname{Re}\varepsilon_i,\operatorname{Im}\varepsilon_i\},\quad i\in\{xx,yy,zz\}"
        return r"\varepsilon_i(E)=\text{component-specific model},\quad i\in\{xx,yy,zz\}"
    if preset.model == "Constant":
        return r"\varepsilon(E)=\varepsilon_0"
    if preset.model == "Drude":
        return r"\varepsilon(E)=\varepsilon_\infty-\frac{\omega_p^2}{E^2+i\gamma E}"
    if preset.model == "Lorentz oscillator":
        return r"\varepsilon(E)=\varepsilon_\infty+\frac{S}{E_0^2-E^2-i\gamma E}"
    if preset.model == "User defined":
        return r"\varepsilon(E)=\operatorname{interp}\{x,\operatorname{Re}\varepsilon,\operatorname{Im}\varepsilon\}"
    return r"\varepsilon(E)"


def selected_material_key(
    label: str,
    library: dict[str, MaterialPreset | SessionMaterialPreset] | None = None,
) -> str:
    active_library = active_material_library() if library is None else library
    display_labels = material_option_labels(tuple(active_library), active_library)
    return next(key for key, display_label in display_labels.items() if display_label == label)


def source_variant_slug(source: str, fallback: str) -> str:
    text = source.strip()
    if not text:
        return material_key_slug(fallback)
    year_match = re.search(r"(19|20)\d{2}", text)
    first_author = re.split(r"[,;(]", text, maxsplit=1)[0].strip()
    first_author = re.sub(r"\bet\s+al\.?\b", "", first_author, flags=re.IGNORECASE).strip()
    author_slug = material_key_slug(first_author)
    if year_match and author_slug:
        return f"{author_slug}_{year_match.group(0)}"
    return material_key_slug(text[:42]) or material_key_slug(fallback)


def default_user_key_for_material_edit(
    key: str,
    preset: MaterialPreset | SessionMaterialPreset,
) -> str:
    if key.startswith("user_"):
        return key
    source = str(getattr(preset, "source", ""))
    variant = source_variant_slug(source, f"{key}_edited")
    return f"user_{material_key_slug(preset.label)}_{variant}"


def session_material_from_preset_edit(
    source_preset: MaterialPreset | SessionMaterialPreset,
    *,
    key: str,
    label: str,
    category: str,
    default_thickness_nm: float | None,
    note: str,
    source: str,
) -> SessionMaterialPreset:
    return SessionMaterialPreset(
        key=key,
        label=label,
        model=str(getattr(source_preset, "model", "Constant")),
        category=category,
        tags=(category,),
        epsilon=complex(getattr(source_preset, "epsilon", 1.0 + 0.0j)),
        eps_inf=float(getattr(source_preset, "eps_inf", 1.0)),
        plasma_ev=float(getattr(source_preset, "plasma_ev", 0.0)),
        gamma_ev=float(getattr(source_preset, "gamma_ev", 0.0)),
        resonance_ev=float(getattr(source_preset, "resonance_ev", 1.8)),
        strength_ev2=float(getattr(source_preset, "strength_ev2", 0.0)),
        default_thickness_nm=default_thickness_nm,
        note=note,
        source=source,
        user_axis_unit=str(getattr(source_preset, "user_axis_unit", "energy (eV)")),
        user_epsilon_table=str(getattr(source_preset, "user_epsilon_table", "")),
        epsilon_type=preset_epsilon_type(source_preset),
        component_specs=preset_component_specs(source_preset),
    )


def epsilon_table_csv(table: dict[str, np.ndarray]) -> str:
    headers = list(table)
    row_count = len(next(iter(table.values()))) if table else 0
    lines = [",".join(headers)]
    for row_index in range(row_count):
        lines.append(",".join(f"{np.asarray(table[header])[row_index]:.8g}" for header in headers))
    return "\n".join(lines) + "\n"


def normalized_user_epsilon_table(axis_values: np.ndarray, epsilon_values: np.ndarray) -> str:
    lines = ["x, eps_real, eps_imag"]
    for axis_value, epsilon in zip(axis_values, epsilon_values):
        value = complex(epsilon)
        lines.append(f"{float(axis_value):.8g}, {value.real:.8g}, {value.imag:.8g}")
    return "\n".join(lines)


def decode_uploaded_text(data: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "cp949", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError("uploaded text file could not be decoded")


def xlsx_to_epsilon_table_text(data: bytes) -> str:
    try:
        from openpyxl import load_workbook
    except ImportError as exc:
        raise ValueError("xlsx import requires openpyxl; install the UI dependencies to use Excel upload") from exc

    try:
        workbook = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    except Exception as exc:  # openpyxl raises several workbook-specific exceptions.
        raise ValueError("xlsx file could not be opened") from exc

    worksheet = workbook[workbook.sheetnames[0]]
    axis_values: list[float] = []
    epsilon_values: list[complex] = []
    for row_number, row in enumerate(worksheet.iter_rows(values_only=True), start=1):
        cells = [
            cell
            for cell in row
            if cell is not None and str(cell).strip() != ""
        ]
        if len(cells) < 3:
            continue
        try:
            axis_value = float(cells[0])
            eps_real = float(cells[1])
            eps_imag = float(cells[2])
        except (TypeError, ValueError) as exc:
            if not axis_values:
                continue
            raise ValueError(f"xlsx row {row_number} has non-numeric epsilon data") from exc
        axis_values.append(axis_value)
        epsilon_values.append(complex(eps_real, eps_imag))

    if not axis_values:
        raise ValueError("xlsx file must contain at least one numeric row: x, eps_real, eps_imag")
    return normalized_user_epsilon_table(
        np.asarray(axis_values, dtype=float),
        np.asarray(epsilon_values, dtype=complex),
    )


def uploaded_epsilon_file_to_table_text(file_name: str, data: bytes) -> str:
    suffix = Path(file_name).suffix.lower()
    if suffix in {".csv", ".txt", ".tsv", ".dat"}:
        table_text = decode_uploaded_text(data)
        axis_values, epsilon_values = parse_user_epsilon_table(table_text)
        return normalized_user_epsilon_table(axis_values, epsilon_values)
    if suffix == ".xlsx":
        return xlsx_to_epsilon_table_text(data)
    raise ValueError("supported formats: csv, tsv, txt, dat, xlsx")


def render_user_material_editor() -> None:
    with st.expander("Add / update user-defined material", expanded=False):
        st.caption("Add a material in the same structure used by the library table.")
        metadata_cols = st.columns([0.56, 0.44], vertical_alignment="top")
        with metadata_cols[0]:
            material_name = st.text_input(
                "material name",
                value="My material",
                key="user_material_name",
            )
            category_options = MATERIAL_CATEGORY_ORDER
            category_choice = preset_selectbox(
                "category",
                category_options,
                index=category_options.index("TMD"),
                key="user_material_category_choice",
                help="Library category used by the material filter buttons.",
            )
            category_value = category_choice
            thickness_cols = st.columns([0.42, 0.58], vertical_alignment="center")
            semi_infinite = thickness_cols[0].checkbox(
                "semi-infinite",
                value=False,
                key="user_material_semi_infinite",
            )
            thickness_value = None
            if not semi_infinite:
                thickness_value = thickness_cols[1].number_input(
                    "default thickness (nm)",
                    min_value=0.0,
                    value=10.0,
                    key="user_material_thickness",
                )
        with metadata_cols[1]:
            note = st.text_area(
                "description",
                value="User-defined dielectric function.",
                height=86,
                key="user_material_note",
            )
            source = st.text_input(
                "source / variant",
                value="User supplied",
                key="user_material_source",
                help="Reference, data source, or sample variant. Materials with different sources should use different material IDs.",
            )
            default_key = f"user_{material_key_slug(material_name)}"
            with st.expander("Advanced ID", expanded=False):
                material_key = st.text_input(
                    "material ID",
                    value=default_key,
                    key="user_material_key",
                    help="Internal storage ID. It is generated from the material name and must be unique.",
                )

        st.markdown("**dielectric function**")
        epsilon_type = preset_selectbox(
            "epsilon type",
            EPSILON_TYPE_OPTIONS,
            index=EPSILON_TYPE_OPTIONS.index("Isotropic"),
            key="user_material_epsilon_type",
            help=hint("epsilon_type"),
        )
        st.caption("For a tabulated component, use x / eps_real / eps_imag. x follows that component's table axis.")

        default_component = default_epsilon_component_spec(
            complex(4.0, 0.05),
            {
                "eps_model": "User defined",
                "eps_inf": 4.0,
                "resonance_ev": 1.65,
                "strength_ev2": 0.8,
                "gamma_ev": 0.05,
                "user_axis_unit": "energy (eV)",
                "user_epsilon_table": (
                    "x, eps_real, eps_imag\n"
                    "1.45, 9.2, 0.10\n"
                    "1.65, 12.9, 9.7\n"
                    "1.90, 7.1, 0.12"
                ),
            },
        )
        field_prefix = f"user_material_{epsilon_type.replace(' ', '_')}"
        if epsilon_type == "Isotropic":
            primary_component = render_epsilon_component_editor(
                "epsilon(E)",
                default_component,
                f"{field_prefix}_epsilon",
                expanded=True,
                allow_file_upload=True,
            )
            component_specs_to_save: dict[str, dict[str, object]] = {}
        elif epsilon_type == "Uniaxial":
            primary_component = render_epsilon_component_editor(
                "in-plane epsilon_xx = epsilon_yy",
                default_component,
                f"{field_prefix}_inplane",
                expanded=True,
                allow_file_upload=True,
            )
            zz_component = render_epsilon_component_editor(
                "out-of-plane epsilon_zz",
                default_component,
                f"{field_prefix}_zz",
                expanded=False,
                allow_file_upload=True,
            )
            component_specs_to_save = {
                "xx": primary_component,
                "yy": dict(primary_component),
                "zz": zz_component,
            }
        else:
            primary_component = render_epsilon_component_editor(
                "epsilon_xx",
                default_component,
                f"{field_prefix}_xx",
                expanded=True,
                allow_file_upload=True,
            )
            yy_component = render_epsilon_component_editor(
                "epsilon_yy",
                default_component,
                f"{field_prefix}_yy",
                expanded=False,
                allow_file_upload=True,
            )
            zz_component = render_epsilon_component_editor(
                "epsilon_zz",
                default_component,
                f"{field_prefix}_zz",
                expanded=False,
                allow_file_upload=True,
            )
            component_specs_to_save = {
                "xx": primary_component,
                "yy": yy_component,
                "zz": zz_component,
            }

        action_cols = st.columns(2)
        if action_cols[0].button("Add / update material", type="primary", width="stretch"):
            slug = material_key_slug(material_key)
            if not slug.startswith("user_"):
                slug = f"user_{slug}"
            if slug in MATERIAL_LIBRARY:
                st.error("Built-in material keys cannot be overwritten.")
            else:
                try:
                    components_to_validate = component_specs_to_save or {"xx": primary_component}
                    for component in components_to_validate.values():
                        if component["eps_model"] == "User defined":
                            component["epsilon"] = complex(
                                epsilon_from_user_table(
                                    str(component["user_epsilon_table"]),
                                    str(component["user_axis_unit"]),
                                    None,
                                )
                            )
                    primary_component = components_to_validate["xx"]
                    preset = SessionMaterialPreset(
                        key=slug,
                        label=material_name.strip() or slug,
                        model=str(primary_component["eps_model"]),
                        category=category_value,
                        tags=(category_value,),
                        epsilon=complex(primary_component["epsilon"]),
                        eps_inf=float(primary_component["eps_inf"]),
                        plasma_ev=float(primary_component["plasma_ev"]),
                        gamma_ev=float(primary_component["gamma_ev"]),
                        resonance_ev=float(primary_component["resonance_ev"]),
                        strength_ev2=float(primary_component["strength_ev2"]),
                        default_thickness_nm=None if semi_infinite else float(thickness_value or 0.0),
                        note=note.strip() or "User-defined dielectric function.",
                        source=source.strip(),
                        user_axis_unit=str(primary_component["user_axis_unit"]),
                        user_epsilon_table=str(primary_component["user_epsilon_table"]),
                        epsilon_type=epsilon_type,
                        component_specs=component_specs_to_save,
                    )
                except ValueError as exc:
                    st.error(f"Invalid user-defined epsilon table: {exc}")
                else:
                    presets = user_material_presets()
                    presets[slug] = preset
                    order = tuple(key for key in user_material_order() if key != slug) + (slug,)
                    st.session_state.user_material_order = order
                    save_user_material_presets()
                    st.success(f"Saved {preset.label} as {slug}.")
                    rerun_app()

        presets = user_material_presets()
        if presets:
            remove_labels = {key: f"{preset.label} [{key}]" for key, preset in presets.items()}
            remove_cols = st.columns([0.7, 0.3], vertical_alignment="bottom")
            remove_label = preset_selectbox(
                "remove user material",
                [""] + list(remove_labels.values()),
                container=remove_cols[0],
                key="remove_user_material",
            )
            if remove_cols[1].button("Remove selected", width="stretch", disabled=not remove_label):
                remove_key = next(key for key, label in remove_labels.items() if label == remove_label)
                presets.pop(remove_key, None)
                st.session_state.user_material_order = tuple(
                    key for key in user_material_order() if key != remove_key
                )
                save_user_material_presets()
                st.success(f"Removed {remove_key}.")
                rerun_app()


def ordered_material_categories(categories: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(category for category in MATERIAL_CATEGORY_ORDER if category in categories)


def render_category_filter_buttons(categories: tuple[str, ...]) -> str | None:
    ordered_categories = ordered_material_categories(categories)
    options = ("All", *ordered_categories)
    state_key = "library_category_filter"
    current = str(st.session_state.get(state_key, "All"))
    if current not in options:
        current = "All"
        st.session_state[state_key] = current

    st.markdown("**category**")
    max_buttons_per_row = 6
    for row_start in range(0, len(options), max_buttons_per_row):
        row_options = options[row_start : row_start + max_buttons_per_row]
        columns = st.columns(len(row_options))
        for column, option in zip(columns, row_options):
            if column.button(
                option,
                key=f"library_category_button_{material_key_slug(option)}",
                type="primary" if option == current else "secondary",
                width="stretch",
            ):
                st.session_state[state_key] = option
                rerun_app()
    return None if current == "All" else current


def render_material_library_tab(default_x_axis_unit: str | None = None) -> None:
    st.subheader("Material library")
    st.caption("Preset values are editable starter models for simulation setup, not literature-grade constants.")

    render_user_material_editor()

    material_library = active_material_library()
    material_order = active_material_order()
    library_labels = material_option_labels(material_order, material_library)
    all_categories = tuple(
        sorted({str(material_library[key].category) for key in material_order})
    )
    selected_category = render_category_filter_buttons(all_categories)
    visible_keys = [
        key
        for key in material_order
        if selected_category is None or material_library[key].category == selected_category
    ]
    if not visible_keys:
        st.warning("No material matches the selected category filter.")
        return
    visible_key_signature = "_".join(visible_keys)

    summary_rows = []
    for key in visible_keys:
        preset = material_library[key]
        summary_rows.append(
            {
                "material": preset.label,
                "material ID": key,
                "category": preset.category,
                "model": preset.model,
                "epsilon type": preset_epsilon_type(preset),
                "default thickness (nm)": (
                    "semi-infinite"
                    if preset.default_thickness_nm is None
                    else f"{preset.default_thickness_nm:g}"
                ),
                "source / variant": str(getattr(preset, "source", "")) or "not specified",
                "description": preset.note,
            }
        )

    library_top_cols = st.columns([0.56, 0.44], vertical_alignment="top")
    with library_top_cols[1]:
        visible_labels = [library_labels[key] for key in visible_keys]
        detail_label = preset_selectbox(
            "material detail",
            visible_labels,
            key=f"library_detail_material_{visible_key_signature}",
            help=hint("library_detail"),
        )
        detail_key = selected_material_key(detail_label, material_library)
        detail_preset = material_library[detail_key]
        st.markdown(f"**{detail_preset.label}**")
        st.caption(detail_preset.note or "No description available.")

        with st.expander("Edit selected preset", expanded=False):
            edit_cols = st.columns(2, vertical_alignment="top")
            edit_name = edit_cols[0].text_input(
                "material name",
                value=detail_preset.label,
                key=f"library_edit_name_{detail_key}",
            )
            default_edit_category = str(getattr(detail_preset, "category", "TMD"))
            if default_edit_category not in MATERIAL_CATEGORY_ORDER:
                default_edit_category = "TMD"
            edit_category = edit_cols[1].pills(
                "category",
                MATERIAL_CATEGORY_ORDER,
                default=default_edit_category,
                key=f"library_edit_category_{detail_key}",
                selection_mode="single",
                help="Category used by the material filter buttons.",
                width="stretch",
            ) or default_edit_category
            edit_thickness_cols = st.columns([0.42, 0.58], vertical_alignment="center")
            edit_semi_infinite = edit_thickness_cols[0].checkbox(
                "semi-infinite",
                value=detail_preset.default_thickness_nm is None,
                key=f"library_edit_semi_infinite_{detail_key}",
            )
            edit_thickness = None
            if not edit_semi_infinite:
                edit_thickness = edit_thickness_cols[1].number_input(
                    "default thickness (nm)",
                    min_value=0.0,
                    value=float(detail_preset.default_thickness_nm or 10.0),
                    key=f"library_edit_thickness_{detail_key}",
                )
            edit_source = st.text_input(
                "source / variant",
                value=str(getattr(detail_preset, "source", "")),
                key=f"library_edit_source_{detail_key}",
                help="Reference, dataset, or sample variant. Use a different material ID for a different source.",
            )
            edit_note = st.text_area(
                "description",
                value=str(getattr(detail_preset, "note", "")),
                height=82,
                key=f"library_edit_note_{detail_key}",
            )
            edit_key = st.text_input(
                "material ID",
                value=default_user_key_for_material_edit(detail_key, detail_preset),
                key=f"library_edit_key_{detail_key}",
                help="Apply saves to this user material ID. Built-in IDs are read-only, so user_ IDs keep source-specific variants separate.",
            )
            apply_label = "Apply preset edit"
            if st.button(apply_label, type="primary", width="stretch", key=f"apply_material_edit_{detail_key}"):
                slug = material_key_slug(edit_key)
                if not slug.startswith("user_"):
                    slug = f"user_{slug}"
                if slug in MATERIAL_LIBRARY:
                    st.error("Built-in material IDs are read-only. Use a user_ material ID.")
                else:
                    edited_preset = session_material_from_preset_edit(
                        detail_preset,
                        key=slug,
                        label=edit_name.strip() or detail_preset.label,
                        category=str(edit_category),
                        default_thickness_nm=None if edit_semi_infinite else float(edit_thickness or 0.0),
                        note=edit_note.strip(),
                        source=edit_source.strip(),
                    )
                    presets = user_material_presets()
                    presets[slug] = edited_preset
                    st.session_state.user_material_order = tuple(
                        key for key in user_material_order() if key != slug
                    ) + (slug,)
                    save_user_material_presets()
                    st.success(f"Saved {edited_preset.label} as {slug}.")
                    rerun_app()

        library_axis_default = str(st.session_state.get("library_x_axis_unit", AXIS_OPTIONS[0]))
        if library_axis_default not in AXIS_OPTIONS:
            library_axis_default = (
                default_x_axis_unit
                if default_x_axis_unit in AXIS_OPTIONS
                else AXIS_OPTIONS[0]
            )
            st.session_state.library_x_axis_unit = library_axis_default
        axis_unit = preset_selectbox(
            "library x axis",
            AXIS_OPTIONS,
            index=AXIS_OPTIONS.index(library_axis_default),
            key="library_x_axis_unit",
            help=hint("library_axis"),
        )
        axis_label = axis_input_name(axis_unit)
        default_min, default_max = default_axis_bounds(axis_unit)
        unit_key = axis_key_fragment(axis_unit)
        axis_cols = st.columns(3)
        library_min = axis_cols[0].number_input(
            f"min {axis_label}",
            min_value=0.001,
            value=default_min,
            step=axis_input_step(axis_unit),
            format=axis_input_format(axis_unit),
            key=f"library_min_{unit_key}",
            help=hint("axis_min"),
        )
        library_max = axis_cols[1].number_input(
            f"max {axis_label}",
            min_value=0.001,
            value=default_max,
            step=axis_input_step(axis_unit),
            format=axis_input_format(axis_unit),
            key=f"library_max_{unit_key}",
            help=hint("axis_max"),
        )
        library_points = axis_cols[2].number_input(
            "points",
            min_value=16,
            max_value=2048,
            value=240,
            step=1,
            key="library_points",
            help=hint("library_points"),
        )
        st.caption(f"Plotting selected material detail: {detail_preset.label}")
        st.table(material_detail_rows(detail_preset))
        st.latex(material_model_equation(detail_preset))
        st.table(material_parameter_rows(detail_preset))

    if library_max <= library_min:
        st.error(f"max {axis_label} must be larger than min {axis_label}")
        return

    axis_array = np.linspace(library_min, library_max, int(library_points))
    library_energy_ev = energy_ev_from_axis_values(axis_array, axis_unit)
    x_values, x_label = axis_values(library_energy_ev, axis_unit)
    sort_index = np.argsort(x_values)
    x_plot = x_values[sort_index]

    fig, axes = plt.subplots(2, 1, figsize=(6.8, 5.1), sharex=True, constrained_layout=True)
    epsilon_table: dict[str, np.ndarray] = {
        "energy_ev": library_energy_ev,
        "wavelength_nm": np.asarray(wavelength_nm_from_energy_ev(library_energy_ev)),
        "frequency_thz": np.asarray(frequency_thz_from_energy_ev(library_energy_ev)),
        "wavenumber_cm-1": np.asarray(wavenumber_cm_from_energy_ev(library_energy_ev)),
    }
    line_width = current_plot_line_width()
    epsilon_series = preset_epsilon_series(detail_preset, library_energy_ev)
    for series_index, (component, epsilon) in enumerate(epsilon_series):
        color = nature_color(series_index)
        label = detail_preset.label if component == "epsilon" else f"epsilon_{component}"
        axes[0].plot(
            x_plot,
            epsilon.real[sort_index],
            label=label,
            color=color,
            linewidth=line_width,
        )
        axes[1].plot(
            x_plot,
            epsilon.imag[sort_index],
            label=label,
            color=color,
            linewidth=line_width,
        )
        column_prefix = "eps" if component == "epsilon" else f"eps_{component}"
        epsilon_table[f"{column_prefix}_real"] = epsilon.real
        epsilon_table[f"{column_prefix}_imag"] = epsilon.imag
        epsilon_table[f"{column_prefix}_abs"] = np.abs(epsilon)
        epsilon_table[f"{column_prefix}_arg_deg"] = np.angle(epsilon, deg=True)
        if series_index == 0:
            beta = np.asarray(beta_halfspace(epsilon), dtype=complex)
            epsilon_table["beta_xx_real"] = beta.real
            epsilon_table["beta_xx_imag"] = beta.imag

    axes[0].set_title("Re epsilon")
    axes[1].set_title("Im epsilon")
    for axis in axes:
        style_nature_axis(axis)
    axes[0].set_xlabel("")
    axes[1].set_xlabel(x_label)
    axes[0].set_ylabel("Re epsilon")
    axes[1].set_ylabel("Im epsilon")
    style_nature_legend(axes[0])
    style_nature_legend(axes[1])

    with library_top_cols[0]:
        st.dataframe(summary_rows, width="stretch", hide_index=True)
        st.pyplot(fig, clear_figure=True)

    with library_top_cols[1]:
        st.markdown("**Selected preset**")
        st.dataframe(
            [
                {
                    "material": detail_preset.label,
                    "model": detail_preset.model,
                    "parameters": material_parameter_summary(detail_preset),
                }
            ],
            width="stretch",
            hide_index=True,
        )
        st.download_button(
            "Download epsilon CSV",
            data=epsilon_table_csv(epsilon_table),
            file_name=f"{detail_key}_epsilon.csv",
            mime="text/csv",
            width="stretch",
        )

    st.dataframe(epsilon_table, width="stretch")


def parse_user_epsilon_table(table_text: str) -> tuple[np.ndarray, np.ndarray]:
    axis_values_list: list[float] = []
    epsilon_values: list[complex] = []
    for line_number, raw_line in enumerate(table_text.splitlines(), start=1):
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.replace(",", " ").replace(";", " ").split()
        if len(parts) < 3:
            raise ValueError(f"row {line_number} must contain x, eps_real, eps_imag")
        try:
            axis_value = float(parts[0])
            eps_real = float(parts[1])
            eps_imag = float(parts[2])
        except ValueError as exc:
            if not axis_values_list:
                continue
            raise ValueError(f"row {line_number} has non-numeric epsilon data") from exc
        axis_values_list.append(axis_value)
        epsilon_values.append(complex(eps_real, eps_imag))
    if not axis_values_list:
        raise ValueError("epsilon table must contain at least one numeric row")
    return np.asarray(axis_values_list, dtype=float), np.asarray(epsilon_values, dtype=complex)


def parse_harmonic_orders(order_text: str) -> tuple[int, ...]:
    tokens = order_text.replace(",", " ").replace(";", " ").split()
    orders: list[int] = []
    for token in tokens:
        try:
            order = int(token)
        except ValueError as exc:
            raise ValueError("orders must be integers") from exc
        if order < 1:
            raise ValueError("orders must be positive")
        if order not in orders:
            orders.append(order)
    if not orders:
        raise ValueError("enter at least one harmonic order")
    return tuple(orders)


def epsilon_from_user_table(
    table_text: str,
    table_axis_unit: str,
    energy_ev: np.ndarray | None,
) -> complex | np.ndarray:
    axis_values_array, epsilon_values = parse_user_epsilon_table(table_text)
    table_energy_ev = energy_ev_from_axis_values(axis_values_array, table_axis_unit)
    if energy_ev is None:
        return tabulated_permittivity_energy(
            DEFAULT_REFERENCE_ENERGY_EV,
            table_energy_ev,
            epsilon_values,
        )
    return tabulated_permittivity_energy(energy_ev, table_energy_ev, epsilon_values)


def show_epsilon_table_error(exc: ValueError) -> None:
    st.error(f"Invalid epsilon table: {exc}")
    st.stop()


def phase_degrees(values: complex | np.ndarray, unwrap: bool) -> float | np.ndarray:
    phase = np.angle(values)
    if unwrap and np.asarray(phase).ndim > 0:
        phase = np.unwrap(phase)
    phase = np.degrees(phase)
    if np.asarray(phase).shape == ():
        return float(phase)
    return phase


def export_cell_value(value: object) -> object:
    if value is None:
        return ""
    if isinstance(value, np.generic):
        return export_cell_value(value.item())
    if isinstance(value, complex):
        return f"{value.real:.12g}{value.imag:+.12g}j"
    if isinstance(value, float):
        return f"{value:.12g}"
    if isinstance(value, (list, tuple)):
        return ", ".join(str(export_cell_value(item)) for item in value)
    return value


def export_rows_csv(rows: list[dict[str, object]]) -> str:
    if not rows:
        return ""
    output = io.StringIO()
    headers = list(rows[0])
    writer = csv.DictWriter(output, fieldnames=headers, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({header: export_cell_value(row.get(header, "")) for header in headers})
    return output.getvalue()


def add_complex_row_fields(
    row: dict[str, object],
    prefix: str,
    value: complex,
    phase_deg: float,
) -> None:
    row[f"{prefix}_real"] = float(value.real)
    row[f"{prefix}_imag"] = float(value.imag)
    row[f"{prefix}_amplitude"] = float(abs(value))
    row[f"{prefix}_phase_deg"] = float(phase_deg)


def export_sweep_array(values: object, sweep_shape: tuple[int, ...]) -> np.ndarray:
    array = np.asarray(values, dtype=complex)
    if array.shape == sweep_shape:
        return array
    try:
        return np.broadcast_to(array, sweep_shape).astype(complex, copy=False)
    except ValueError as exc:
        raise ValueError(
            f"export value shape {array.shape} cannot be aligned to sweep shape {sweep_shape}"
        ) from exc


def calculation_export_rows(result: dict[str, object]) -> list[dict[str, object]]:
    energy_ev_result = result.get("energy_ev")
    energy_ev_array = None if energy_ev_result is None else np.asarray(energy_ev_result, dtype=float)
    x_axis_unit_result = str(result.get("x_axis_unit", "energy (eV)"))
    orders_result = tuple(int(order) for order in result.get("orders", ()))
    unwrap_phase_result = bool(result.get("unwrap_phase"))
    display_values = result.get("display_values", {})
    harmonics = result.get("harmonics", {})
    reference = result.get("reference", {})
    if not isinstance(display_values, dict):
        return []

    complex_groups = [
        ("", display_values),
        ("sample", harmonics if isinstance(harmonics, dict) else {}),
        ("reference", reference if isinstance(reference, dict) else {}),
    ]

    if energy_ev_array is None:
        rows: list[dict[str, object]] = []
        for order in orders_result:
            row: dict[str, object] = {"harmonic": f"s{order}", "order": order}
            for group_name, values_by_order in complex_groups:
                if order not in values_by_order:
                    continue
                prefix = f"s{order}" if not group_name else f"s{order}_{group_name}"
                value = complex(np.asarray(values_by_order[order], dtype=complex).item())
                phase = float(phase_degrees(value, unwrap=False))
                add_complex_row_fields(row, prefix, value, phase)
            rows.append(row)
        return rows

    x_values, _ = axis_values(energy_ev_array, x_axis_unit_result)
    wavelength_nm = np.asarray(wavelength_nm_from_energy_ev(energy_ev_array), dtype=float)
    frequency_thz = np.asarray(frequency_thz_from_energy_ev(energy_ev_array), dtype=float)
    wavenumber_cm = np.asarray(wavenumber_cm_from_energy_ev(energy_ev_array), dtype=float)
    rows = []
    phase_cache: dict[tuple[str, int], np.ndarray] = {}
    value_cache: dict[tuple[str, int], np.ndarray] = {}
    for group_name, values_by_order in complex_groups:
        for order in orders_result:
            if order not in values_by_order:
                continue
            cache_key = (group_name, order)
            values = export_sweep_array(values_by_order[order], energy_ev_array.shape)
            value_cache[cache_key] = values
            phase_cache[cache_key] = np.asarray(
                phase_degrees(values, unwrap=unwrap_phase_result),
                dtype=float,
            )

    for row_index, energy_ev in enumerate(energy_ev_array):
        row = {
            "index": row_index,
            "x_axis_value": float(x_values[row_index]),
            "x_axis_unit": x_axis_unit_result,
            "energy_ev": float(energy_ev),
            "wavelength_nm": float(wavelength_nm[row_index]),
            "frequency_thz": float(frequency_thz[row_index]),
            "wavenumber_cm-1": float(wavenumber_cm[row_index]),
        }
        for group_name, _values_by_order in complex_groups:
            for order in orders_result:
                cache_key = (group_name, order)
                if cache_key not in value_cache:
                    continue
                prefix = f"s{order}" if not group_name else f"s{order}_{group_name}"
                add_complex_row_fields(
                    row,
                    prefix,
                    complex(value_cache[cache_key][row_index]),
                    float(phase_cache[cache_key][row_index]),
                )
        rows.append(row)
    return rows


def calculation_metadata_rows(result: dict[str, object]) -> list[dict[str, object]]:
    energy_ev_result = result.get("energy_ev")
    energy_ev_array = None if energy_ev_result is None else np.asarray(energy_ev_result, dtype=float)
    x_axis_unit_result = str(result.get("x_axis_unit", "energy (eV)"))
    rows: list[dict[str, object]] = [
        {"property": "application", "value": "s-SNOM PDM/FDM"},
        {"property": "creator", "value": APP_CREATOR},
        {"property": "version", "value": APP_VERSION},
        {"property": "exported_at", "value": datetime.now().isoformat(timespec="seconds")},
        {"property": "model", "value": result.get("model_name", "")},
        {"property": "orders", "value": ", ".join(f"s{order}" for order in result.get("orders", ()))},
        {"property": "x_axis", "value": x_axis_unit_result},
        {"property": "reference_normalized", "value": bool(result.get("normalize"))},
        {"property": "unwrap_phase", "value": bool(result.get("unwrap_phase"))},
        {"property": "signature", "value": result.get("signature", "")},
    ]
    if "estimated_seconds" in result:
        rows.append({"property": "estimated_seconds", "value": float(result["estimated_seconds"])})
    if "elapsed_seconds" in result:
        rows.append({"property": "elapsed_seconds", "value": float(result["elapsed_seconds"])})
    if "work_units" in result:
        rows.append({"property": "estimated_work_units", "value": float(result["work_units"])})
    if energy_ev_array is not None and energy_ev_array.size:
        x_values, _ = axis_values(energy_ev_array, x_axis_unit_result)
        rows.extend(
            [
                {"property": "calculation_points", "value": int(energy_ev_array.size)},
                {"property": "min_energy_ev", "value": float(np.min(energy_ev_array))},
                {"property": "max_energy_ev", "value": float(np.max(energy_ev_array))},
                {"property": "min_x_axis_value", "value": float(np.min(x_values))},
                {"property": "max_x_axis_value", "value": float(np.max(x_values))},
            ]
        )
    return rows


def calculation_settings_rows(payload: dict[str, object]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    simple_keys = (
        "model_name",
        "tip_radius",
        "tip_material_key",
        "tip_epsilon_model",
        "fdm_tip_length",
        "fdm_g_factor",
        "fdm_charge_factor",
        "fdm_quadrature_points",
        "fdm_azimuth_count",
        "z_min",
        "amplitude",
        "samples_per_period",
        "orders",
        "x_axis_unit",
        "normalize",
        "unwrap_phase",
    )
    for key in simple_keys:
        if key in payload:
            rows.append({"parameter": key, "value": export_cell_value(payload[key])})
    energy = payload.get("energy_ev")
    if energy is not None:
        energy_array = np.asarray(energy, dtype=float)
        if energy_array.size:
            rows.extend(
                [
                    {"parameter": "calculation_points", "value": int(energy_array.size)},
                    {"parameter": "energy_min_ev", "value": float(np.min(energy_array))},
                    {"parameter": "energy_max_ev", "value": float(np.max(energy_array))},
                ]
            )
    return rows


def stack_export_rows(sample: SampleStack) -> list[dict[str, object]]:
    rows = []
    total_layers = len(sample.layers)
    for index, layer in enumerate(sample.layers):
        rows.append(
            {
                "slot": layer_slot_label(index, total_layers),
                "material": layer.name,
                "thickness_nm": "" if layer.thickness is None else float(layer.thickness),
                "epsilon_summary": epsilon_summary(layer.epsilon),
            }
        )
    return rows


def write_xlsx_sheet(worksheet, rows: list[dict[str, object]]) -> None:
    if not rows:
        worksheet.append(["No data"])
        return
    headers = list(rows[0])
    worksheet.append(headers)
    for row in rows:
        worksheet.append([export_cell_value(row.get(header, "")) for header in headers])
    worksheet.freeze_panes = "A2"
    try:
        from openpyxl.utils import get_column_letter
    except ImportError:
        return
    for column_index, header in enumerate(headers, start=1):
        max_length = len(str(header))
        for row in rows[:200]:
            max_length = max(max_length, len(str(export_cell_value(row.get(header, "")))))
        worksheet.column_dimensions[get_column_letter(column_index)].width = min(max(max_length + 2, 10), 42)


def calculation_xlsx_bytes(result: dict[str, object], rows: list[dict[str, object]]) -> bytes:
    try:
        from openpyxl import Workbook
    except ImportError as exc:
        raise RuntimeError("Excel export requires openpyxl. Install the UI dependencies.") from exc

    workbook = Workbook()
    calculation_sheet = workbook.active
    calculation_sheet.title = "calculation"
    write_xlsx_sheet(calculation_sheet, rows)

    metadata_sheet = workbook.create_sheet("metadata")
    write_xlsx_sheet(metadata_sheet, calculation_metadata_rows(result))

    settings_rows = result.get("export_settings", [])
    if isinstance(settings_rows, list):
        settings_sheet = workbook.create_sheet("settings")
        write_xlsx_sheet(settings_sheet, settings_rows)

    stack_rows = result.get("export_stack", [])
    if isinstance(stack_rows, list):
        stack_sheet = workbook.create_sheet("stack")
        write_xlsx_sheet(stack_sheet, stack_rows)

    output = io.BytesIO()
    workbook.save(output)
    return output.getvalue()


def calculation_export_basename(result: dict[str, object]) -> str:
    model = re.sub(r"[^A-Za-z0-9]+", "_", str(result.get("model_name", "ssnom")).lower()).strip("_")
    signature = str(result.get("signature", "latest"))[:8] or "latest"
    return f"ssnom_{model}_calculation_{signature}"


def render_calculation_export_controls(result: dict[str, object], rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    basename = calculation_export_basename(result)
    csv_text = export_rows_csv(rows)
    export_cols = st.columns([0.22, 0.24, 0.54], vertical_alignment="center")
    export_cols[0].download_button(
        "Export CSV",
        data=csv_text.encode("utf-8-sig"),
        file_name=f"{basename}.csv",
        mime="text/csv",
        width="stretch",
        help="Download the calculated spectrum table.",
    )
    try:
        xlsx_data = calculation_xlsx_bytes(result, rows)
    except RuntimeError as exc:
        export_cols[1].button("Export Excel", disabled=True, width="stretch", help=str(exc))
    else:
        export_cols[1].download_button(
            "Export Excel",
            data=xlsx_data,
            file_name=f"{basename}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            width="stretch",
            help="Download calculation, metadata, settings, and stack sheets.",
        )
    export_cols[2].caption(
        "CSV exports the calculation table. Excel also includes metadata, settings, and stack sheets."
    )


def freeze_for_signature(value: object) -> object:
    if isinstance(value, dict):
        return {str(key): freeze_for_signature(item) for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))}
    if isinstance(value, (list, tuple)):
        return [freeze_for_signature(item) for item in value]
    if isinstance(value, complex):
        return {"complex": [float(value.real), float(value.imag)]}
    if isinstance(value, np.generic):
        return freeze_for_signature(value.item())
    if isinstance(value, np.ndarray):
        array = np.asarray(value)
        payload: dict[str, object] = {"shape": list(array.shape), "dtype": str(array.dtype)}
        if np.iscomplexobj(array):
            payload["real"] = np.asarray(array.real).tolist()
            payload["imag"] = np.asarray(array.imag).tolist()
        else:
            payload["values"] = array.tolist()
        return payload
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


def calculation_signature(payload: dict[str, object]) -> str:
    encoded = json.dumps(freeze_for_signature(payload), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def format_duration(seconds: float | None) -> str:
    if seconds is None or not np.isfinite(seconds) or seconds < 0:
        return "unknown"
    if seconds < 1:
        return f"{seconds * 1000:.0f} ms"
    if seconds < 60:
        return f"{seconds:.1f} s"
    minutes = seconds / 60
    if minutes < 60:
        return f"{minutes:.1f} min"
    return f"{minutes / 60:.1f} h"


def calculation_work_units(payload: dict[str, object], sample: SampleStack) -> float:
    energy = payload.get("energy_ev")
    points = int(np.asarray(energy).size) if energy is not None else 1
    samples = int(payload.get("samples_per_period", 1024))
    model = str(payload.get("model_name", "PDM"))
    sample_layers = max(len(sample.layers), 1)
    reference_layers = 3

    if model == "FDM":
        q_points = int(payload.get("fdm_quadrature_points", 32))
        sample_azimuth = int(payload.get("fdm_azimuth_count", 1)) if sample.needs_azimuth_average else 1
        reference_azimuth = 1
        sample_layer_factor = max(sample_layers - 1, 1)
        reference_layer_factor = 2
        tensor_factor = 2.4 if sample.needs_azimuth_average else 1.0
        sample_cost = sample_azimuth * sample_layer_factor * tensor_factor
        reference_cost = reference_azimuth * reference_layer_factor
        return max(points * samples * q_points * (sample_cost + reference_cost) / 1_000_000, 0.001)

    layer_factor = max(sample_layers - 1, 1) + reference_layers - 1
    orders_factor = max(len(tuple(payload.get("orders", (2, 3)))), 1)
    return max(points * (layer_factor + 0.02 * samples * orders_factor) / 1000, 0.001)


def estimate_calculation_seconds(payload: dict[str, object], sample: SampleStack) -> tuple[float, float]:
    model = str(payload.get("model_name", "PDM"))
    work_units = calculation_work_units(payload, sample)
    calibration_key = f"calculation_seconds_per_unit_{model}"
    default_seconds_per_unit = 0.0035 if model == "FDM" else 0.012
    seconds_per_unit = float(st.session_state.get(calibration_key, default_seconds_per_unit))
    return max(work_units * seconds_per_unit, 0.05), work_units


def update_calculation_time_calibration(model_name: str, work_units: float, elapsed_seconds: float) -> None:
    if work_units <= 0 or elapsed_seconds <= 0:
        return
    calibration_key = f"calculation_seconds_per_unit_{model_name}"
    measured = elapsed_seconds / work_units
    previous = st.session_state.get(calibration_key)
    if previous is None:
        st.session_state[calibration_key] = measured
    else:
        st.session_state[calibration_key] = 0.65 * float(previous) + 0.35 * measured


def compute_harmonics(
    sample: SampleStack,
    tip: PointDipoleModel | FiniteDipoleModel,
    z_min: float,
    amplitude: float,
    orders: tuple[int, ...],
    samples_per_period: int,
    sweep_shape: tuple[int, ...] | None = None,
) -> dict[int, complex | np.ndarray]:
    if isinstance(tip, FiniteDipoleModel):
        if sweep_shape is not None:
            result = demodulate_tapping_batched(
                lambda z: tip.effective_polarizability(z, sample),
                z_min=z_min,
                amplitude=amplitude,
                orders=orders,
                num_time_samples=samples_per_period,
            )
            return result.harmonics

        result = demodulate_tapping(
            lambda z: tip.effective_polarizability(z, sample),
            z_min=z_min,
            amplitude=amplitude,
            orders=orders,
            num_time_samples=samples_per_period,
        )
        return result.harmonics

    q_characteristic = 1.0 / max(tip.tip_radius + z_min, 1e-12)
    beta = np.asarray(sample.refl_coef_qs(q_characteristic), dtype=complex)
    if sweep_shape is not None:
        beta = np.broadcast_to(beta, sweep_shape)

    if beta.shape != ():
        result = demodulate_tapping_batched(
            lambda z: tip.effective_polarizability(z[np.newaxis, :], beta[..., np.newaxis]),
            z_min=z_min,
            amplitude=amplitude,
            orders=orders,
            num_time_samples=samples_per_period,
        )
        return result.harmonics

    result = demodulate_tapping(
        lambda z: tip.effective_polarizability(z, complex(beta.item())),
        z_min=z_min,
        amplitude=amplitude,
        orders=orders,
        num_time_samples=samples_per_period,
    )
    return result.harmonics


def render_calculation_result(result: dict[str, object]) -> None:
    energy_ev_result = result["energy_ev"]
    energy_ev_array = None if energy_ev_result is None else np.asarray(energy_ev_result, dtype=float)
    x_axis_unit_result = str(result["x_axis_unit"])
    orders_result = tuple(int(order) for order in result["orders"])
    normalize_result = bool(result["normalize"])
    unwrap_phase_result = bool(result["unwrap_phase"])
    display_values = result["display_values"]
    if not isinstance(display_values, dict):
        st.error("Stored calculation result is invalid. Apply calculation again.")
        return

    plot_cols = st.columns(2)
    order_labels = [f"s{order}" for order in orders_result]

    if energy_ev_array is None:
        amplitude_values = [abs(display_values[order]) for order in orders_result]
        phase_values = [
            phase_degrees(display_values[order], unwrap=False) for order in orders_result
        ]

        with plot_cols[0]:
            fig, ax = plt.subplots(figsize=(6, 3.2))
            ax.bar(
                order_labels,
                amplitude_values,
                color=nature_color(0),
                edgecolor=NATURE_AXIS,
                linewidth=0.35,
            )
            ax.set_ylabel("|eta_n|" if normalize_result else "|alpha_n|")
            ax.set_title("Amplitude")
            style_nature_axis(ax, grid_axis="y")
            st.pyplot(fig, clear_figure=True)

        with plot_cols[1]:
            fig, ax = plt.subplots(figsize=(6, 3.2))
            ax.bar(
                order_labels,
                phase_values,
                color=nature_color(2),
                edgecolor=NATURE_AXIS,
                linewidth=0.35,
            )
            ax.set_ylabel("phase (deg)")
            ax.set_title("Phase")
            style_nature_axis(ax, grid_axis="y")
            st.pyplot(fig, clear_figure=True)

        st.dataframe(
            {
                "harmonic": order_labels,
                "real": [complex(display_values[order]).real for order in orders_result],
                "imag": [complex(display_values[order]).imag for order in orders_result],
                "amplitude": amplitude_values,
                "phase_deg": phase_values,
            },
            width="stretch",
        )
        render_calculation_export_controls(result, calculation_export_rows(result))
        return

    x_values, x_label = axis_values(energy_ev_array, x_axis_unit_result)
    sort_index = np.argsort(x_values)
    x_plot = x_values[sort_index]

    with plot_cols[0]:
        fig, ax = plt.subplots(figsize=(6.6, 3.6))
        line_width = current_plot_line_width()
        for order_index, order in enumerate(orders_result):
            values = np.asarray(display_values[order])
            ax.plot(
                x_plot,
                np.abs(values)[sort_index],
                label=f"s{order}",
                color=nature_color(order_index),
                linewidth=line_width,
            )
        ax.set_xlabel(x_label)
        ax.set_ylabel("|eta_n|" if normalize_result else "|alpha_n|")
        ax.set_title("Amplitude spectrum")
        style_nature_axis(ax)
        if len(orders_result) > 1:
            style_nature_legend(ax)
        st.pyplot(fig, clear_figure=True)

    with plot_cols[1]:
        fig, ax = plt.subplots(figsize=(6.6, 3.6))
        line_width = current_plot_line_width()
        for order_index, order in enumerate(orders_result):
            values = np.asarray(display_values[order])
            phase_values = np.asarray(phase_degrees(values, unwrap=unwrap_phase_result))
            ax.plot(
                x_plot,
                phase_values[sort_index],
                label=f"s{order}",
                color=nature_color(order_index),
                linewidth=line_width,
            )
        ax.set_xlabel(x_label)
        ax.set_ylabel("phase (deg)")
        ax.set_title("Phase spectrum")
        style_nature_axis(ax)
        if len(orders_result) > 1:
            style_nature_legend(ax)
        st.pyplot(fig, clear_figure=True)

    table: dict[str, np.ndarray] = {
        "energy_ev": energy_ev_array,
        "wavelength_nm": np.asarray(wavelength_nm_from_energy_ev(energy_ev_array)),
        "frequency_thz": np.asarray(frequency_thz_from_energy_ev(energy_ev_array)),
        "wavenumber_cm-1": np.asarray(wavenumber_cm_from_energy_ev(energy_ev_array)),
    }
    for order in orders_result:
        values = np.asarray(display_values[order])
        table[f"s{order}_real"] = values.real
        table[f"s{order}_imag"] = values.imag
        table[f"s{order}_amplitude"] = np.abs(values)
        table[f"s{order}_phase_deg"] = np.asarray(
            phase_degrees(values, unwrap=unwrap_phase_result)
        )
    render_calculation_export_controls(result, calculation_export_rows(result))
    st.dataframe(table, width="stretch")


def render_pdm_model_info() -> None:
    st.markdown("**Current numerical engine: Point Dipole Model**")
    st.latex(
        r"\alpha_0(\omega)=4\pi a^3"
        r"\frac{\varepsilon_\mathrm{tip}(\omega)-\varepsilon_\mathrm{env}}"
        r"{\varepsilon_\mathrm{tip}(\omega)+2\varepsilon_\mathrm{env}}"
    )
    st.caption("Scalar/isotropic special case:")
    st.latex(
        r"\beta_i(\omega)=\frac{\varepsilon_{i+1}(\omega)-\varepsilon_i(\omega)}"
        r"{\varepsilon_{i+1}(\omega)+\varepsilon_i(\omega)}"
    )
    st.caption("For tensor layers, the app solves the quasi-static anisotropic layer problem.")
    st.latex(
        r"\boldsymbol{\varepsilon}_\mathrm{lab}(\omega)="
        r"R\,\mathrm{diag}(\varepsilon_x,\varepsilon_y,\varepsilon_z)\,R^T"
    )
    st.latex(r"\nabla\cdot\left(\boldsymbol{\varepsilon}_i(\omega)\nabla\phi_i\right)=0")
    st.latex(
        r"\phi_i\propto e^{i(q_xx+q_yy)+\lambda_i z},\qquad "
        r"\mathbf{g}^T\boldsymbol{\varepsilon}_i\mathbf{g}=0,\quad "
        r"\mathbf{g}=(-iq_x,-iq_y,-\lambda_i)"
    )
    st.latex(
        r"Y_i=-i(\varepsilon_{zx}q_x+\varepsilon_{zy}q_y)-\varepsilon_{zz}\lambda_i,\qquad "
        r"\beta(q,\omega)=\left\langle\frac{Y_\mathrm{stack}-Y_\mathrm{env}}"
        r"{Y_\mathrm{stack}+Y_\mathrm{env}}\right\rangle_\phi"
    )
    st.caption("For scalar multilayers this reduces to the familiar recursion:")
    st.latex(
        r"r_i(q,\omega)=\frac{\beta_i+r_{i+1}e^{-2qt_i}}"
        r"{1+\beta_i r_{i+1}e^{-2qt_i}}, "
        r"\qquad \beta(\omega)=r_0(q_c,\omega)"
    )
    st.latex(r"q_c=\frac{1}{a+z_\mathrm{min}}")
    st.latex(
        r"\alpha_\mathrm{eff}(z,\omega)=\alpha_0"
        r"\frac{1+\beta(\omega)}"
        r"{1-\alpha_0\beta(\omega)/(16\pi(a+z)^3)}"
    )
    st.latex(r"z(t)=z_\mathrm{min}+A(1+\cos t)")
    st.latex(
        r"s_n(\omega)=\left\langle"
        r"\alpha_\mathrm{eff}(z(t),\omega)e^{-int}"
        r"\right\rangle_t"
    )
    st.caption("Reference normalization uses sample s_n divided by the SiO2/Si reference s_n.")


def render_fdm_model_info() -> None:
    st.markdown("**Current numerical engine: q-averaged Finite Dipole Model**")
    st.caption("Tip geometry used by the current implementation")
    st.latex(
        r"R=\mathrm{tip\ radius},\qquad L=\mathrm{prolate\ spheroid\ half\ length},"
        r"\qquad g=\mathrm{geometry\ factor}"
    )
    st.latex(
        r"z_{Q_0}=1.31\,\frac{LR}{L+2R},\qquad "
        r"z_{Q_1}=\frac{R}{2},\qquad "
        r"a_\mathrm{eff}=c_qR"
    )
    st.caption(
        "The present FDM kernel treats the tip as a conducting spheroid. "
        "The selected tip material is kept in the UI for PDM and future finite-conductivity corrections."
    )

    st.markdown("**1. Multilayer near-field reflection**")
    st.caption("Each layer can be scalar, uniaxial, or a rotated 3x3 tensor in the lab frame.")
    st.latex(
        r"\boldsymbol{\varepsilon}_i(\omega)="
        r"R_i\,\mathrm{diag}(\varepsilon_{xx,i},\varepsilon_{yy,i},\varepsilon_{zz,i})\,R_i^T"
    )
    st.latex(
        r"\nabla\cdot\left(\boldsymbol{\varepsilon}_i(\omega)\nabla\phi_i\right)=0,\qquad "
        r"\phi_i=\left(A_i e^{\lambda_i^-z}+B_i e^{\lambda_i^+z}\right)"
        r"e^{i(q_xx+q_yy)}"
    )
    st.latex(
        r"\varepsilon_{zz}\lambda^2+i\left[(\varepsilon_{xz}+\varepsilon_{zx})q_x"
        r"+(\varepsilon_{yz}+\varepsilon_{zy})q_y\right]\lambda"
        r"-\left[\varepsilon_{xx}q_x^2+(\varepsilon_{xy}+\varepsilon_{yx})q_xq_y"
        r"+\varepsilon_{yy}q_y^2\right]=0"
    )
    st.latex(
        r"Y_i^\pm=-i(\varepsilon_{zx}q_x+\varepsilon_{zy}q_y)-\varepsilon_{zz}\lambda_i^\pm"
    )
    st.caption("Finite layers are collapsed into an input admittance from bottom to top.")
    st.latex(
        r"\rho_i=-\frac{Y_i^- - Y_{i+1}^{\mathrm{in}}}"
        r"{Y_i^+ - Y_{i+1}^{\mathrm{in}}}"
        r"\exp\left[(\lambda_i^- - \lambda_i^+)t_i\right]"
    )
    st.latex(
        r"Y_i^{\mathrm{in}}=\frac{Y_i^-+Y_i^+\rho_i}{1+\rho_i},\qquad "
        r"r(q,\phi,\omega)=\frac{Y_\mathrm{stack}^{\mathrm{in}}-Y_\mathrm{env}^-}"
        r"{Y_\mathrm{stack}^{\mathrm{in}}+Y_\mathrm{env}^-}"
    )
    st.latex(
        r"\beta(q,\omega)=\left\langle r(q,\phi,\omega)\right\rangle_\phi"
    )
    st.caption(
        "If the stack is isotropic or in-plane symmetric, the azimuth average is skipped. "
        "For rotated or in-plane-anisotropic tensors, the app averages over the chosen in-plane angle samples."
    )
    st.caption("Scalar multilayers reduce to the usual electrostatic recursion:")
    st.latex(
        r"r_i(q,\omega)=\frac{\beta_i+r_{i+1}e^{-2qt_i}}"
        r"{1+\beta_i r_{i+1}e^{-2qt_i}},\qquad "
        r"\beta_i=\frac{\varepsilon_{i+1}-\varepsilon_i}{\varepsilon_{i+1}+\varepsilon_i}"
    )

    st.markdown("**2. Near-field q averaging**")
    st.caption("The finite apex samples a distribution of momenta rather than one q value.")
    st.latex(
        r"z_a=z+a_\mathrm{eff},\qquad "
        r"\bar{\beta}(z,\omega)="
        r"\frac{\int_0^\infty \beta(q,\omega)\,q\,e^{-2qz_a}\,dq}"
        r"{\int_0^\infty q\,e^{-2qz_a}\,dq}"
    )
    st.latex(
        r"u=2qz_a\quad\Rightarrow\quad "
        r"\bar{\beta}(z,\omega)=\int_0^\infty "
        r"\beta\!\left(\frac{u}{2z_a},\omega\right)u e^{-u}\,du"
        r"\approx\sum_{m=1}^{N_q}w_m u_m\,"
        r"\beta\!\left(\frac{u_m}{2z_a},\omega\right)"
    )
    st.caption("The momentum samples control N_q in this Gauss-Laguerre quadrature.")

    st.markdown("**3. Finite-dipole polarizability kernel**")
    st.latex(
        r"f_j(z)=\left(g-\frac{R+2z+z_{Q_j}}{2L}\right)"
        r"\frac{\ln\left[4L/(R+4z+2z_{Q_j})\right]}{\ln(4L/R)},\qquad j=0,1"
    )
    st.latex(
        r"\alpha_\mathrm{eff}^{\mathrm{FDM}}(z,\omega)"
        r"=R^3\left[1+\frac{f_0(z)\bar{\beta}(z,\omega)}"
        r"{2\left(1-f_1(z)\bar{\beta}(z,\omega)\right)}\right]"
    )
    st.caption(
        "The R^3 prefactor fixes a conventional raw scale. "
        "Reference-normalized spectra are usually the meaningful output."
    )

    st.markdown("**4. Tapping demodulation**")
    st.latex(r"z(t)=z_\mathrm{min}+A(1+\cos t)")
    st.latex(
        r"s_n^\mathrm{FDM}(\omega)=\left\langle"
        r"\alpha_\mathrm{eff}^\mathrm{FDM}(z(t),\omega)e^{-int}"
        r"\right\rangle_t"
    )
    st.latex(
        r"\eta_n(\omega)=\frac{s_{n,\mathrm{sample}}^\mathrm{FDM}(\omega)}"
        r"{s_{n,\mathrm{SiO_2/Si}}^\mathrm{FDM}(\omega)}"
        r"\quad\mathrm{when\ reference\ normalization\ is\ enabled}"
    )
    st.caption(
        "Current scope: quasi-static near-field coupling only. "
        "Far-field illumination/detection Fresnel factors and finite-conductivity spheroid corrections are not included yet."
    )


if DIALOG_API is not None:

    @DIALOG_API("PDM model equations", **MODEL_INFO_DIALOG_KWARGS)
    def pdm_model_info_dialog() -> None:
        render_pdm_model_info()

    @DIALOG_API("FDM model equations", **MODEL_INFO_DIALOG_KWARGS)
    def fdm_model_info_dialog() -> None:
        render_fdm_model_info()

else:

    def pdm_model_info_dialog() -> None:
        st.session_state.model_info_panel = "PDM"

    def fdm_model_info_dialog() -> None:
        st.session_state.model_info_panel = "FDM"


def render_inline_model_info_panel() -> None:
    if DIALOG_API is not None:
        return
    model_info_panel = st.session_state.get("model_info_panel")
    if model_info_panel == "PDM":
        with st.expander("PDM model equations", expanded=True):
            render_pdm_model_info()
    elif model_info_panel == "FDM":
        with st.expander("FDM model equations", expanded=True):
            render_fdm_model_info()


def render_app_version_info() -> None:
    st.markdown(
        f"""
        <div class="app-version-card">
          <div class="app-version-title">s-SNOM simulator</div>
          <dl>
            <div><dt>Creator</dt><dd>{escape(APP_CREATOR)}</dd></div>
            <div><dt>Version</dt><dd>{escape(APP_VERSION)}</dd></div>
            <div><dt>Date</dt><dd>{escape(APP_RELEASE_DATE)}</dd></div>
            <div><dt>Mail</dt><dd><a href="mailto:{escape(APP_CONTACT_EMAIL)}">{escape(APP_CONTACT_EMAIL)}</a></dd></div>
          </dl>
        </div>
        """,
        unsafe_allow_html=True,
    )


with st.sidebar:
    st.header("Controls")
    render_app_version_info()

    model_name = st.radio(
        "Model",
        ("PDM", "FDM"),
        horizontal=True,
        help=hint("model"),
    )
    model_info_cols = st.columns(2)
    if model_info_cols[0].button(
        "PDM more info",
        key="pdm_more_info",
        help="Show the equations currently used by the PDM engine.",
        width="stretch",
    ):
        pdm_model_info_dialog()
    if model_info_cols[1].button(
        "FDM more info",
        key="fdm_more_info",
        help="Show the equations used by the q-averaged FDM engine.",
        width="stretch",
    ):
        fdm_model_info_dialog()
    render_inline_model_info_panel()

    st.subheader("Tip")
    tip_preset_options = TIP_PRESET_ORDER + ("custom",)
    tip_label_by_key = {"custom": "User defined"}
    tip_label_by_key.update(material_labels(TIP_PRESET_ORDER))
    tip_basic_cols = st.columns([0.48, 0.52])
    tip_radius = tip_basic_cols[0].number_input(
        "radius (nm)",
        min_value=1.0,
        value=25.0,
        help=hint("tip_radius"),
    )
    default_tip_material_key = str(st.session_state.get("tip_material_key", "au"))
    if default_tip_material_key not in tip_preset_options:
        default_tip_material_key = "au"
    tip_material_key = tip_basic_cols[1].pills(
        "material",
        tip_preset_options,
        default=default_tip_material_key,
        format_func=lambda key: tip_label_by_key[str(key)],
        key="tip_material_key",
        selection_mode="single",
        help=hint("tip_material"),
        width="stretch",
    )
    if tip_material_key is None:
        tip_material_key = "au"
    custom_tip_epsilon = complex(-5000.0, 1000.0)
    tip_epsilon_model = "Constant"
    tip_eps_inf = 9.84
    tip_plasma_ev = 9.03
    tip_gamma_ev = 0.072
    tip_user_axis_unit = "energy (eV)"
    tip_user_epsilon_table = default_user_epsilon_table(custom_tip_epsilon)
    if tip_material_key == "custom":
        tip_model_options = ("Constant", "Drude", "User defined")
        tip_epsilon_model = preset_selectbox(
            "tip epsilon model",
            tip_model_options,
            help=hint("tip_epsilon_model"),
        )
        if tip_epsilon_model == "Constant":
            custom_tip_epsilon = complex_input(
                "tip epsilon",
                custom_tip_epsilon,
                key="tip_eps",
                help_text="Complex custom tip permittivity used by the selected model.",
            )
        elif tip_epsilon_model == "Drude":
            tip_drude_cols = st.columns(2)
            tip_eps_inf = tip_drude_cols[0].number_input(
                "tip eps_inf",
                min_value=0.0,
                value=tip_eps_inf,
                help=hint("tip_eps_inf"),
            )
            tip_plasma_ev = tip_drude_cols[1].number_input(
                "tip plasma energy (eV)",
                min_value=0.001,
                value=tip_plasma_ev,
                help=hint("tip_plasma_ev"),
            )
            tip_gamma_ev = st.number_input(
                "tip gamma (eV)",
                min_value=EPSILON_DAMPING_MIN_EV,
                value=tip_gamma_ev,
                step=EPSILON_DAMPING_STEP_EV,
                format=EPSILON_DAMPING_FORMAT,
                help=hint("tip_gamma_ev"),
            )
        else:
            tip_user_axis_unit = preset_selectbox(
                "tip table axis",
                AXIS_OPTIONS,
                index=AXIS_OPTIONS.index(tip_user_axis_unit),
                help=hint("tip_table_axis"),
            )
            tip_user_epsilon_table = st.text_area(
                "tip epsilon table",
                value=tip_user_epsilon_table,
                height=120,
                help=hint("tip_epsilon_table"),
            )

    fdm_tip_length = max(200.0, 8.0 * float(tip_radius))
    fdm_g_factor = 0.7
    fdm_charge_factor = 1.4
    fdm_quadrature_points = 32
    fdm_azimuth_count = 8
    if model_name == "FDM":
        st.caption("FDM approximates the tip apex as a conducting prolate spheroid.")
        fdm_tip_length = st.number_input(
            "FDM half-length L (nm)",
            min_value=float(tip_radius * 1.05),
            value=float(fdm_tip_length),
            step=10.0,
            help=hint("fdm_tip_length"),
        )
        fdm_geometry_cols = st.columns(2)
        fdm_g_factor = fdm_geometry_cols[0].number_input(
            "FDM g factor",
            min_value=0.05,
            max_value=2.0,
            value=fdm_g_factor,
            step=0.05,
            help=hint("fdm_g_factor"),
        )
        fdm_charge_factor = fdm_geometry_cols[1].number_input(
            "charge height / R",
            min_value=0.05,
            max_value=5.0,
            value=fdm_charge_factor,
            step=0.05,
            help=hint("fdm_charge_factor"),
        )
        st.caption("Momentum samples integrate beta(q). In-plane angle samples average q directions for rotated or anisotropic tensor layers.")
        fdm_integration_cols = st.columns(2)
        fdm_quadrature_points = fdm_integration_cols[0].number_input(
            "momentum samples",
            min_value=8,
            max_value=96,
            value=fdm_quadrature_points,
            step=4,
            help=hint("fdm_q_points"),
        )
        fdm_azimuth_count = fdm_integration_cols[1].number_input(
            "in-plane angle samples",
            min_value=1,
            max_value=48,
            value=fdm_azimuth_count,
            step=1,
            help=hint("fdm_azimuth"),
        )

    st.subheader("Tapping")
    tapping_cols = st.columns(2)
    z_min = tapping_cols[0].number_input(
        "z min (nm)",
        min_value=0.0,
        value=2.0,
        help=hint("z_min"),
    )
    amplitude = tapping_cols[1].number_input(
        "amplitude (nm)",
        min_value=0.0,
        value=40.0,
        help=hint("amplitude"),
    )
    samples_per_period = st.slider(
        "samples / period",
        min_value=128,
        max_value=4096,
        value=1024,
        step=128,
        help=hint("samples_per_period"),
    )

    st.subheader("Harmonics")
    harmonic_order_text = st.text_input("orders", value="2, 3", help=hint("orders"))
    try:
        orders = parse_harmonic_orders(harmonic_order_text)
    except ValueError as exc:
        st.error(f"Invalid harmonic orders: {exc}")
        st.stop()

    st.subheader("Axis")
    x_axis_unit = render_axis_unit_buttons("x axis", "x_axis_unit", AXIS_OPTIONS[0])
    axis_label = axis_input_name(x_axis_unit)
    default_min, default_max = default_axis_bounds(x_axis_unit)
    unit_key = axis_key_fragment(x_axis_unit)
    axis_cols = st.columns(2)
    sweep_min = axis_cols[0].number_input(
        f"min {axis_label}",
        min_value=0.001,
        value=default_min,
        step=axis_input_step(x_axis_unit),
        format=axis_input_format(x_axis_unit),
        key=f"sweep_min_{unit_key}",
        help=hint("axis_min"),
    )
    sweep_max = axis_cols[1].number_input(
        f"max {axis_label}",
        min_value=0.001,
        value=default_max,
        step=axis_input_step(x_axis_unit),
        format=axis_input_format(x_axis_unit),
        key=f"sweep_max_{unit_key}",
        help=hint("axis_max"),
    )
    energy_points = st.number_input(
        "calculation points",
        min_value=16,
        max_value=1024,
        value=240,
        step=1,
        help=hint("energy_points"),
    )
    unwrap_phase = st.checkbox("unwrap phase", value=True, help=hint("unwrap_phase"))
    if sweep_max <= sweep_min:
        st.error(f"max {axis_label} must be larger than min {axis_label}")
        st.stop()
    sweep_axis = np.linspace(sweep_min, sweep_max, energy_points)
    energy_ev = energy_ev_from_axis_values(sweep_axis, x_axis_unit)
    preview_energy = float(np.mean(energy_ev))
    tip_preview = epsilon_from_tip_settings(
        tip_material_key,
        tip_epsilon_model,
        np.asarray([preview_energy]),
        custom_tip_epsilon,
        tip_eps_inf,
        tip_plasma_ev,
        tip_gamma_ev,
        tip_user_axis_unit,
        tip_user_epsilon_table,
    )
    tip_preview_value = complex(np.asarray(tip_preview, dtype=complex).flat[0])

    st.subheader("Reference")
    normalize = st.checkbox("normalize to SiO2/Si", value=True, help=hint("normalize"))

    st.subheader("Display")
    plot_line_width = st.slider(
        "plot line width",
        min_value=0.8,
        max_value=4.0,
        value=DEFAULT_PLOT_LINE_WIDTH,
        step=0.1,
        help=hint("plot_line_width"),
    )

st.title("s-SNOM PDM/FDM")

active_main_view = render_main_view_tabs()

if active_main_view == "Simulator":
    top_cols = st.columns([0.48, 0.52], vertical_alignment="top")

    with top_cols[0]:
        if "layer_specs" not in st.session_state:
            reset_layer_editor(preset_wse2_sio2_si(), DEFAULT_STACK_PRESET_NAME)
        sample = render_layer_manager(energy_ev)

    calculation_payload = {
        "model_name": model_name,
        "layer_specs": st.session_state.layer_specs,
        "tip_radius": tip_radius,
        "tip_material_key": tip_material_key,
        "tip_epsilon_model": tip_epsilon_model,
        "custom_tip_epsilon": custom_tip_epsilon,
        "tip_eps_inf": tip_eps_inf,
        "tip_plasma_ev": tip_plasma_ev,
        "tip_gamma_ev": tip_gamma_ev,
        "tip_user_axis_unit": tip_user_axis_unit,
        "tip_user_epsilon_table": tip_user_epsilon_table,
        "fdm_tip_length": fdm_tip_length,
        "fdm_g_factor": fdm_g_factor,
        "fdm_charge_factor": fdm_charge_factor,
        "fdm_quadrature_points": int(fdm_quadrature_points),
        "fdm_azimuth_count": int(fdm_azimuth_count),
        "z_min": z_min,
        "amplitude": amplitude,
        "samples_per_period": samples_per_period,
        "orders": orders,
        "x_axis_unit": x_axis_unit,
        "energy_ev": energy_ev,
        "normalize": normalize,
        "unwrap_phase": unwrap_phase,
    }
    current_signature = calculation_signature(calculation_payload)
    estimated_seconds, estimated_work_units = estimate_calculation_seconds(calculation_payload, sample)

    with top_cols[1]:
        visual_cols = st.columns([0.62, 0.38], vertical_alignment="top")
        with visual_cols[0]:
            render_stack_schematic(sample, energy_ev, x_axis_unit)
        with visual_cols[1]:
            render_tip_modeling_panel(
                model_name,
                tip_radius,
                z_min,
                amplitude,
                fdm_tip_length,
                fdm_g_factor,
                fdm_charge_factor,
                int(fdm_quadrature_points),
                int(fdm_azimuth_count),
                tip_preview_value,
            )

        st.markdown('<div class="apply-control-spacer"></div>', unsafe_allow_html=True)
        apply_cols = st.columns([0.34, 0.66], vertical_alignment="center")
        apply_requested = apply_cols[0].button(
            "Apply calculation",
            type="primary",
            width="stretch",
            help="Run the PDM/FDM spectrum using the current parameters.",
        )
        apply_cols[1].caption(
            f"Estimated time: ~{format_duration(estimated_seconds)}. "
            "Preview updates immediately; spectra use the last applied calculation."
        )

        if apply_requested:
            epsilon_tip = epsilon_from_tip_settings(
                tip_material_key,
                tip_epsilon_model,
                energy_ev,
                custom_tip_epsilon,
                tip_eps_inf,
                tip_plasma_ev,
                tip_gamma_ev,
                tip_user_axis_unit,
                tip_user_epsilon_table,
            )
            if model_name == "FDM":
                tip = FiniteDipoleModel(
                    tip_radius=tip_radius,
                    tip_length=fdm_tip_length,
                    g_factor=fdm_g_factor,
                    charge_average_factor=fdm_charge_factor,
                    quadrature_points=int(fdm_quadrature_points),
                    azimuth_count=int(fdm_azimuth_count),
                )
            else:
                tip = PointDipoleModel(tip_radius=tip_radius, epsilon_tip=epsilon_tip)

            sweep_shape = energy_ev.shape if energy_ev is not None else None
            calculation_started = perf_counter()
            with st.spinner(
                f"Calculating {model_name} response... estimated ~{format_duration(estimated_seconds)}"
            ):
                harmonics = compute_harmonics(
                    sample,
                    tip,
                    z_min,
                    amplitude,
                    orders,
                    samples_per_period,
                    sweep_shape=sweep_shape,
                )
                reference = compute_harmonics(
                    preset_sio2_si(),
                    tip,
                    z_min,
                    amplitude,
                    orders,
                    samples_per_period,
                    sweep_shape=sweep_shape,
                )
            elapsed_seconds = perf_counter() - calculation_started
            update_calculation_time_calibration(model_name, estimated_work_units, elapsed_seconds)
            display_values = {
                order: harmonics[order] / reference[order] if normalize else harmonics[order]
                for order in orders
            }
            st.session_state.calculation_result = {
                "signature": current_signature,
                "model_name": model_name,
                "energy_ev": None if energy_ev is None else np.asarray(energy_ev, dtype=float).copy(),
                "x_axis_unit": x_axis_unit,
                "orders": orders,
                "normalize": normalize,
                "unwrap_phase": unwrap_phase,
                "harmonics": harmonics,
                "reference": reference,
                "display_values": display_values,
                "export_settings": calculation_settings_rows(calculation_payload),
                "export_stack": stack_export_rows(sample),
                "estimated_seconds": estimated_seconds,
                "elapsed_seconds": elapsed_seconds,
                "work_units": estimated_work_units,
            }

        calculation_result = st.session_state.get("calculation_result")
        if calculation_result is None:
            st.markdown(
                '<div class="calculation-status calculation-status-info">'
                "Set parameters, then click Apply calculation to compute the spectrum."
                "</div>",
                unsafe_allow_html=True,
            )
        else:
            result_signature = str(calculation_result.get("signature", ""))
            if result_signature != current_signature:
                st.markdown(
                    '<div class="calculation-status calculation-status-warning">'
                    "Settings have changed. The plots below show the last applied calculation."
                    "</div>",
                    unsafe_allow_html=True,
                )
            st.caption(f"Last applied model: {calculation_result.get('model_name', 'unknown')}")
            if "elapsed_seconds" in calculation_result:
                st.caption(
                    f"Last calculation time: {format_duration(float(calculation_result['elapsed_seconds']))}"
                )

    calculation_result = st.session_state.get("calculation_result")
    if calculation_result is not None:
        st.divider()
        render_calculation_result(calculation_result)

else:
    render_material_library_tab(x_axis_unit)

st.markdown(
    """
    <style>
    :root {
      --apple-bg: #f5f5f7;
      --apple-surface: rgba(255, 255, 255, 0.82);
      --apple-surface-solid: #ffffff;
      --apple-elevated: rgba(255, 255, 255, 0.92);
      --apple-border: rgba(60, 60, 67, 0.16);
      --apple-border-strong: rgba(60, 60, 67, 0.24);
      --apple-text: #1d1d1f;
      --apple-secondary: #6e6e73;
      --apple-tertiary: #86868b;
      --apple-blue: #007aff;
      --apple-blue-soft: rgba(0, 122, 255, 0.10);
      --apple-red: #ff3b30;
      --apple-orange: #ff9f0a;
      --apple-green: #34c759;
      --glass-button-bg: linear-gradient(180deg, rgba(255, 255, 255, 0.78), rgba(255, 255, 255, 0.48));
      --glass-button-bg-hover: linear-gradient(180deg, rgba(255, 255, 255, 0.92), rgba(255, 255, 255, 0.58));
      --glass-button-border: rgba(255, 255, 255, 0.72);
      --glass-button-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.86), 0 6px 16px rgba(31, 35, 44, 0.055);
      --glass-button-primary-bg: linear-gradient(180deg, rgba(255, 255, 255, 0.90), rgba(233, 244, 255, 0.70));
      --glass-button-primary-border: rgba(0, 122, 255, 0.28);
      --glass-button-primary-text: #0067c8;
      --glass-button-primary-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.88), 0 7px 18px rgba(0, 122, 255, 0.10);
      --apple-radius: 8px;
      --apple-radius-small: 7px;
      --apple-shadow: 0 18px 45px rgba(0, 0, 0, 0.08);
      --apple-shadow-soft: 0 8px 24px rgba(0, 0, 0, 0.06);
    }
    html,
    body,
    .stApp {
      background: var(--apple-bg);
      color: var(--apple-text);
      font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "SF Pro Display", "Helvetica Neue", Arial, sans-serif;
      letter-spacing: 0;
    }
    .stApp :not(svg):not(svg *) {
      font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "SF Pro Display", "Helvetica Neue", Arial, sans-serif !important;
    }
    .stApp [data-testid="stAppViewContainer"] {
      background: var(--apple-bg);
    }
    .stApp [data-testid="stHeader"] {
      background: rgba(245, 245, 247, 0.72);
      border-bottom: 1px solid rgba(60, 60, 67, 0.08);
      backdrop-filter: saturate(180%) blur(18px);
    }
    .stApp .main .block-container {
      max-width: 1520px;
      padding-top: 5rem;
      padding-bottom: 4rem;
    }
    .stApp h1,
    .stApp h2,
    .stApp h3 {
      color: var(--apple-text);
      letter-spacing: 0;
      font-weight: 760;
    }
    .stApp h1 {
      font-size: 38px;
      line-height: 1.08;
      margin-bottom: 0.7rem;
    }
    .main-view-divider {
      height: 1px;
      margin: 0.35rem 0 1.45rem;
      background: rgba(60, 60, 67, 0.16);
    }
    .stApp h2,
    .stApp h3 {
      line-height: 1.15;
    }
    .stApp p,
    .stApp label,
    .stApp [data-testid="stMarkdownContainer"] {
      color: var(--apple-text);
      letter-spacing: 0;
    }
    .stApp small,
    .stApp [data-testid="stCaptionContainer"],
    .stApp [data-testid="stCaptionContainer"] p {
      color: var(--apple-secondary);
    }
    .stApp section[data-testid="stSidebar"] {
      background: rgba(242, 242, 247, 0.88);
      border-right: 1px solid var(--apple-border);
      backdrop-filter: saturate(180%) blur(22px);
    }
    .stApp section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
      padding-top: 1.4rem;
    }
    .stApp section[data-testid="stSidebar"] h2,
    .stApp section[data-testid="stSidebar"] h3 {
      color: var(--apple-text);
      font-size: 15px;
      font-weight: 760;
    }
    .stApp section[data-testid="stSidebar"] label,
    .stApp section[data-testid="stSidebar"] p {
      font-size: 12px;
    }
    .stApp [data-testid="stVerticalBlockBorderWrapper"],
    .stApp [data-testid="stExpander"],
    .stApp [data-testid="stForm"] {
      border-color: var(--apple-border);
      border-radius: var(--apple-radius);
      background: var(--apple-surface);
      box-shadow: none;
    }
    .stApp [data-testid="stExpander"] {
      overflow: hidden;
    }
    .stApp details {
      border-color: var(--apple-border);
      border-radius: var(--apple-radius);
      background: var(--apple-surface);
    }
    .stApp details > summary {
      min-height: 42px;
      color: var(--apple-text);
      font-weight: 650;
    }
    .stApp input,
    .stApp textarea,
    .stApp select,
    .stApp [role="combobox"] {
      border-radius: var(--apple-radius-small);
      border-color: var(--apple-border);
      background: rgba(255, 255, 255, 0.94);
      color: var(--apple-text);
      box-shadow: none;
    }
    .stApp input:focus,
    .stApp textarea:focus,
    .stApp [role="combobox"]:focus {
      border-color: rgba(0, 122, 255, 0.58);
      box-shadow: 0 0 0 3px rgba(0, 122, 255, 0.14);
      outline: none;
    }
    .stApp div[data-baseweb="select"] {
      cursor: pointer;
    }
    .stApp div[data-baseweb="select"] input[role="combobox"] {
      caret-color: transparent !important;
      cursor: pointer !important;
      pointer-events: none !important;
      user-select: none !important;
    }
    .stApp div[data-baseweb="select"] input[role="combobox"]::selection {
      background: transparent !important;
      color: transparent !important;
    }
    .stApp button,
    .stApp [role="button"] {
      border-radius: 10px;
      letter-spacing: 0;
      backdrop-filter: saturate(180%) blur(18px);
      -webkit-backdrop-filter: saturate(180%) blur(18px);
      transition: transform 120ms ease, box-shadow 120ms ease, background 120ms ease, border-color 120ms ease, opacity 120ms ease;
    }
    .stApp button:hover,
    .stApp [role="button"]:hover {
      transform: translateY(-1px);
    }
    .stApp [data-testid="stButton"] > button {
      border: 1px solid var(--glass-button-border);
      background: var(--glass-button-bg);
      color: var(--apple-text);
      box-shadow: var(--glass-button-shadow);
      font-weight: 650;
    }
    .stApp [data-testid="stButton"] > button:hover {
      background: var(--glass-button-bg-hover);
      border-color: rgba(255, 255, 255, 0.92);
      box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.95), 0 10px 26px rgba(31, 35, 44, 0.11);
    }
    .stApp [data-testid="stButton"] > button[kind="primary"] {
      border-color: var(--glass-button-primary-border);
      background: var(--glass-button-primary-bg);
      color: var(--glass-button-primary-text);
      box-shadow: var(--glass-button-primary-shadow);
    }
    .stApp [data-testid="stButton"] > button:disabled {
      opacity: 0.46;
      transform: none;
      box-shadow: none;
    }
    .stApp [role="tablist"] {
      gap: 18px;
      border-bottom: 1px solid var(--apple-border);
    }
    .stApp [role="tab"] {
      color: var(--apple-secondary);
      border-radius: 0;
      padding: 8px 2px 10px;
    }
    .stApp [role="tab"][aria-selected="true"] {
      color: var(--apple-blue);
      font-weight: 720;
    }
    .axis-option-label {
      margin: 0 0 6px;
      color: var(--apple-secondary);
      font-size: 12px;
      font-weight: 650;
      line-height: 1.25;
    }
    .stApp [data-testid="stDataFrame"],
    .stApp [data-testid="stTable"] {
      border-radius: var(--apple-radius);
      overflow: hidden;
      border: 1px solid var(--apple-border);
      background: var(--apple-surface-solid);
      box-shadow: none;
    }
    .stApp [data-testid="stAlert"] {
      border-radius: var(--apple-radius);
      border: 1px solid var(--apple-border);
    }
    .stApp hr {
      border-color: rgba(60, 60, 67, 0.12);
    }
    .app-version-card {
      margin: -4px 0 16px;
      padding: 10px 11px;
      border: 1px solid var(--apple-border);
      border-radius: var(--apple-radius);
      background: var(--apple-elevated);
      color: var(--apple-text);
      box-shadow: var(--apple-shadow-soft);
    }
    .app-version-title {
      margin-bottom: 7px;
      font-size: 12px;
      line-height: 1.2;
      font-weight: 800;
    }
    .app-version-card dl {
      margin: 0;
      display: grid;
      gap: 4px;
    }
    .app-version-card dl > div {
      display: grid;
      grid-template-columns: 52px minmax(0, 1fr);
      gap: 8px;
      align-items: baseline;
    }
    .app-version-card dt {
      color: var(--apple-secondary);
      font-size: 10.5px;
      line-height: 1.2;
      font-weight: 700;
    }
    .app-version-card dd {
      margin: 0;
      min-width: 0;
      color: var(--apple-text);
      font-size: 10.5px;
      line-height: 1.2;
      font-weight: 650;
      overflow-wrap: anywhere;
    }
    .app-version-card a {
      color: var(--apple-blue);
      text-decoration: none;
    }
    .app-version-card a:hover {
      text-decoration: underline;
    }
    .apply-control-spacer {
      height: 14px;
    }
    .calculation-status {
      margin-top: 8px;
      padding: 9px 11px;
      border-radius: 7px;
      font-size: 12px;
      line-height: 1.35;
      font-weight: 650;
    }
    .calculation-status-info {
      border: 1px solid rgba(0, 122, 255, 0.22);
      background: var(--apple-blue-soft);
      color: #0057b8;
    }
    .calculation-status-warning {
      border: 1px solid rgba(255, 159, 10, 0.32);
      background: rgba(255, 159, 10, 0.11);
      color: #7a4b00;
    }
    .stack-schematic-panel {
      margin-top: 0;
      height: 318px;
      display: flex;
      flex-direction: column;
    }
    .stack-schematic-caption {
      color: var(--apple-secondary);
      font-size: 12px;
      line-height: 1.3;
      margin-bottom: 10px;
    }
    .tip-scene {
      position: relative;
      flex: 1 1 auto;
      min-height: 0;
      padding: 14px;
      border: 1px solid var(--apple-border);
      border-radius: var(--apple-radius);
      background: var(--apple-elevated);
      overflow: hidden;
      box-shadow: var(--apple-shadow-soft);
    }
    .sample-stack {
      height: 100%;
      display: flex;
      flex-direction: column;
      border: 1px solid rgba(60, 60, 67, 0.24);
      border-radius: 8px;
      overflow: hidden;
      background: var(--apple-surface-solid);
      box-shadow: 0 14px 32px rgba(0, 0, 0, 0.10);
    }
    .sample-layer {
      flex: var(--layer-weight) 1 0;
      width: 100%;
      min-height: 18px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      padding: 0 14px;
      border-bottom: 1px solid rgba(60, 60, 67, 0.18);
      border-left: 0;
      border-right: 0;
      border-top: 0;
      background:
        linear-gradient(90deg, rgba(255, 255, 255, 0.28), rgba(255, 255, 255, 0)),
        var(--layer-fill);
      color: var(--apple-text);
      appearance: none;
      font-size: 13px;
      line-height: 1.15;
      letter-spacing: 0;
      text-decoration: none;
      cursor: pointer;
      transition: filter 120ms ease, transform 120ms ease;
    }
    .sample-layer:hover {
      filter: saturate(1.08) brightness(1.02);
      transform: translateX(2px);
    }
    @media (max-width: 900px) {
      .stack-schematic-panel {
        height: auto;
        margin-top: 16px;
      }
      .tip-scene {
        min-height: 220px;
      }
    }
    .tip-model-panel {
      margin-top: 0;
      min-height: 318px;
      height: auto;
      box-sizing: border-box;
      display: flex;
      flex-direction: column;
      padding: 12px;
      border: 1px solid var(--apple-border);
      border-radius: var(--apple-radius);
      background: var(--apple-elevated);
      box-shadow: var(--apple-shadow-soft);
      container-type: inline-size;
      overflow: hidden;
    }
    .tip-model-head {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
      margin-bottom: 9px;
      color: var(--apple-text);
      font-size: 12px;
      font-weight: 700;
      line-height: 1.2;
    }
    .tip-model-head strong {
      color: var(--apple-blue);
      font-size: 11px;
      font-weight: 700;
      white-space: nowrap;
    }
    .tip-photo-stage {
      position: relative;
      flex: 0 0 164px;
      border: 1px solid var(--apple-border);
      border-radius: 8px;
      overflow: hidden;
      background: var(--apple-surface-solid);
    }
    .tip-diagram-svg {
      display: block;
      width: 100%;
      height: 100%;
    }
    .tip-diagram-bg {
      fill: #fbfbfd;
      stroke: rgba(60, 60, 67, 0.12);
    }
    .tip-cone-body {
      fill: url(#tip-metal-gradient);
      stroke: rgba(60, 60, 67, 0.20);
      stroke-width: 1.2;
      filter: drop-shadow(0 5px 12px rgba(0, 0, 0, 0.16));
    }
    .tip-axis-line {
      stroke: rgba(60, 60, 67, 0.38);
      stroke-width: 1;
      stroke-dasharray: 4 4;
    }
    .tip-sample-body {
      fill: url(#sample-gradient);
      stroke: rgba(60, 60, 67, 0.24);
      stroke-width: 1;
    }
    .tip-sample-surface {
      stroke: var(--apple-blue);
      stroke-width: 1.5;
    }
    .tip-apex-radius {
      fill: var(--apple-blue-soft);
      stroke: var(--apple-blue);
      stroke-width: 1.7;
    }
    .tip-apex-dot {
      fill: var(--apple-text);
    }
    .tip-charge-dot {
      fill: var(--apple-orange);
      stroke: #ffffff;
      stroke-width: 2;
      filter: drop-shadow(0 3px 8px rgba(255, 159, 10, 0.28));
    }
    .pdm-sphere-dot {
      fill: var(--apple-blue-soft);
      stroke: var(--apple-blue);
      stroke-width: 2;
    }
    .tip-dim-arrow {
      fill: none;
      stroke: var(--apple-secondary);
      stroke-width: 1.35;
      marker-start: url(#tip-arrow-start);
      marker-end: url(#tip-arrow);
    }
    .tip-dim-arrow.blue {
      stroke: var(--apple-blue);
    }
    .tip-dim-arrow.orange {
      stroke: var(--apple-orange);
    }
    .tip-dim-arrow.dark {
      stroke: var(--apple-secondary);
    }
    .tip-dim-arrow.muted {
      stroke-dasharray: 3 3;
    }
    .tip-callout {
      position: absolute;
      z-index: 2;
      max-width: 126px;
      padding: 3px 6px;
      border: 1px solid var(--apple-border);
      border-radius: 999px;
      background: rgba(255, 255, 255, 0.90);
      color: var(--apple-text);
      font-size: 10px;
      line-height: 1.2;
      font-weight: 800;
      white-space: nowrap;
      box-shadow: 0 6px 16px rgba(0, 0, 0, 0.08);
    }
    .radius-callout {
      left: 59%;
      top: 56%;
      color: var(--apple-blue);
    }
    .gap-callout {
      left: 61%;
      top: 69%;
      color: var(--apple-orange);
    }
    .amplitude-callout {
      left: 17%;
      top: 47%;
      color: var(--apple-blue);
    }
    .surface-callout {
      right: 7%;
      bottom: 7%;
      color: var(--apple-secondary);
      background: rgba(255, 255, 255, 0.72);
    }
    .length-callout {
      right: 7%;
      top: 35%;
      color: var(--apple-secondary);
    }
    .charge-callout {
      right: 4%;
      top: 48%;
      color: var(--apple-orange);
    }
    .pdm-callout {
      right: 5%;
      top: 52%;
      color: var(--apple-blue);
    }
    .qc-callout {
      right: 5%;
      bottom: 7%;
      color: var(--apple-secondary);
    }
    .tip-model-list {
      list-style: none;
      padding: 0;
      margin: 10px 0 0;
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(92px, 1fr));
      gap: 6px;
    }
    .tip-model-list li {
      display: flex;
      flex-direction: column;
      align-items: flex-start;
      justify-content: center;
      gap: 2px;
      min-width: 0;
      min-height: 42px;
      padding: 6px 7px;
      border: 1px solid rgba(60, 60, 67, 0.08);
      border-radius: 8px;
      background: rgba(120, 120, 128, 0.07);
      color: var(--apple-secondary);
      font-size: 10px;
      line-height: 1.25;
    }
    .tip-model-list span {
      max-width: 100%;
      overflow-wrap: anywhere;
    }
    .tip-model-list strong {
      color: var(--apple-text);
      font-weight: 700;
      text-align: left;
      overflow-wrap: anywhere;
      line-height: 1.2;
    }
    @container (max-width: 240px) {
      .tip-model-head {
        align-items: flex-start;
        flex-direction: column;
        gap: 2px;
      }
      .tip-photo-stage {
        flex-basis: 142px;
      }
      .tip-callout {
        max-width: 86px;
        padding: 2px 4px;
        font-size: 8px;
        line-height: 1.12;
      }
      .surface-callout {
        display: none;
      }
      .length-callout,
      .charge-callout,
      .pdm-callout,
      .qc-callout {
        right: 3%;
      }
      .tip-model-list {
        grid-template-columns: repeat(2, minmax(0, 1fr));
      }
      .tip-model-list li {
        min-height: 40px;
        padding: 5px 6px;
      }
    }
    @container (max-width: 185px) {
      .tip-photo-stage {
        flex-basis: 132px;
      }
      .tip-model-list li {
        font-size: 9.5px;
        padding: 5px;
      }
    }
    @media (max-width: 900px) {
      .tip-model-panel {
        height: auto;
        margin-top: 16px;
      }
    }
    .sample-layer:last-child {
      border-bottom: 0;
    }
    .sample-layer:focus-visible {
      outline: 2px solid var(--apple-blue);
      outline-offset: -2px;
    }
    .layer-info-popover {
      width: min(1280px, calc(100vw - 32px));
      padding: 20px;
      border: 1px solid var(--apple-border);
      border-radius: 8px;
      background: rgba(255, 255, 255, 0.96);
      color: var(--apple-text);
      box-shadow: var(--apple-shadow);
      backdrop-filter: saturate(180%) blur(22px);
    }
    .layer-info-popover::backdrop {
      background: rgba(0, 0, 0, 0.12);
      backdrop-filter: blur(4px);
    }
    .layer-popover-heading {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      font-size: 15px;
      font-weight: 800;
      margin-bottom: 6px;
      color: var(--apple-text);
    }
    .layer-popover-heading button {
      width: 30px;
      height: 30px;
      border: 1px solid var(--apple-border);
      border-radius: 999px;
      background: rgba(118, 118, 128, 0.12);
      color: var(--apple-secondary);
      cursor: pointer;
      font-size: 16px;
      line-height: 1;
    }
    .layer-popover-meta {
      color: var(--apple-secondary);
      font-size: 12px;
      line-height: 1.35;
      margin-bottom: 10px;
    }
    .layer-popover-plots {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 14px;
      margin: 8px 0 12px;
    }
    .layer-popover-plot {
      display: block;
      width: 100%;
      height: auto;
      margin: 0;
    }
    .layer-popover-plot .plot-frame {
      fill: #ffffff;
      stroke: rgba(60, 60, 67, 0.14);
    }
    .layer-popover-plot .plot-grid {
      stroke: rgba(60, 60, 67, 0.10);
      stroke-width: 0.8;
    }
    .layer-popover-plot .plot-axis,
    .layer-popover-plot .tick-mark {
      stroke: var(--apple-text);
      stroke-width: 0.8;
    }
    .layer-popover-plot polyline {
      fill: none;
      stroke-width: var(--plot-line-width, 1.6px);
      stroke-linecap: round;
      stroke-linejoin: round;
    }
    .layer-popover-plot text {
      fill: var(--apple-text);
      font-size: 11px;
    }
    .layer-popover-plot .x-tick,
    .layer-popover-plot .y-tick {
      fill: var(--apple-text);
      font-size: 10px;
    }
    .layer-popover-plot .x-axis-title,
    .layer-popover-plot .y-axis-title {
      fill: var(--apple-text);
      font-size: 11px;
      font-weight: 600;
    }
    .layer-popover-plot .component-title {
      fill: var(--apple-text);
      font-size: 13px;
      font-weight: 700;
    }
    .hover-hit {
      fill: rgba(255, 255, 255, 0);
      stroke: none;
      pointer-events: all;
    }
    .hover-guide {
      stroke: rgba(60, 60, 67, 0.35);
      stroke-dasharray: 4 4;
      opacity: 0;
    }
    .hover-real-dot,
    .hover-imag-dot {
      opacity: 0;
      stroke: #ffffff;
      stroke-width: 1.4;
    }
    .hover-real-dot {
      fill: var(--apple-blue);
    }
    .hover-imag-dot {
      fill: var(--apple-orange);
    }
    .hover-tooltip {
      opacity: 0;
      pointer-events: none;
    }
    .hover-tooltip rect {
      fill: rgba(29, 29, 31, 0.92);
      stroke: rgba(255, 255, 255, 0.12);
    }
    .hover-tooltip text {
      fill: #ffffff;
      font-size: 12px;
      font-weight: 700;
    }
    .hover-sample:hover .hover-guide,
    .hover-sample:hover .hover-real-dot,
    .hover-sample:hover .hover-imag-dot,
    .hover-sample:hover .hover-tooltip,
    .hover-hit:hover ~ .hover-guide,
    .hover-hit:hover ~ .hover-real-dot,
    .hover-hit:hover ~ .hover-imag-dot,
    .hover-hit:hover ~ .hover-tooltip {
      opacity: 1;
    }
    .eps-real-line {
      stroke: var(--apple-blue);
    }
    .eps-imag-line {
      stroke: var(--apple-orange);
    }
    .layer-popover-legend {
      display: flex;
      gap: 14px;
      color: var(--apple-secondary);
      font-size: 11px;
    }
    .layer-popover-legend span {
      display: inline-flex;
      align-items: center;
      gap: 5px;
    }
    .layer-popover-legend i {
      width: 12px;
      height: 3px;
      border-radius: 999px;
      display: inline-block;
    }
    .eps-real-swatch {
      background: var(--apple-blue);
    }
    .eps-imag-swatch {
      background: var(--apple-orange);
    }
    @media (max-width: 900px) {
      .layer-popover-plots {
        grid-template-columns: 1fr;
      }
    }
    .substrate-layer {
      color: var(--apple-text);
      font-weight: 600;
    }
    .layer-name {
      min-width: 0;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
      font-weight: 700;
    }
    .layer-copy {
      min-width: 0;
      display: flex;
      align-items: baseline;
      gap: 8px;
    }
    .layer-index {
      flex: 0 0 auto;
      color: var(--apple-secondary);
      font-size: 11px;
      font-weight: 700;
      text-transform: uppercase;
      white-space: nowrap;
    }
    .layer-meta {
      flex: 0 0 auto;
      color: var(--apple-secondary);
      font-size: 12px;
      white-space: nowrap;
    }
    .layer-row {
      display: flex;
      align-items: flex-start;
      gap: 10px;
      padding: 8px 0 5px;
      border-top: 1px solid var(--apple-border);
    }
    .layer-row-copy {
      min-width: 0;
      display: flex;
      flex-direction: column;
      gap: 2px;
    }
    .layer-row-title {
      color: var(--apple-text);
      font-size: 13px;
      font-weight: 800;
      letter-spacing: 0;
    }
    .layer-row-detail {
      color: var(--apple-secondary);
      font-size: 12px;
      line-height: 1.35;
      overflow-wrap: anywhere;
    }
    .material-swatch {
      display: inline-block;
      flex: 0 0 auto;
      width: 12px;
      height: 12px;
      margin-top: 4px;
      border-radius: 3px;
      border: 1px solid rgba(60, 60, 67, 0.24);
    }
    body .stApp,
    body .stApp h1,
    body .stApp h1 *,
    body .stApp h2,
    body .stApp h3,
    body .stApp p,
    body .stApp label,
    body .stApp button,
    body .stApp input,
    body .stApp textarea,
    body .stApp [role="combobox"] {
      font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "SF Pro Display", "Helvetica Neue", Arial, sans-serif !important;
      letter-spacing: 0 !important;
    }
    body .stApp [data-testid="stIconMaterial"] {
      font-family: "Material Symbols Rounded", "Material Symbols Outlined", "Material Icons" !important;
      font-weight: normal !important;
      font-style: normal !important;
      font-size: 24px !important;
      line-height: 1 !important;
      letter-spacing: normal !important;
      text-transform: none !important;
      white-space: nowrap !important;
      word-wrap: normal !important;
      direction: ltr !important;
      font-feature-settings: "liga" !important;
      -webkit-font-feature-settings: "liga" !important;
      -webkit-font-smoothing: antialiased !important;
    }
    body .stApp details > summary {
      display: flex !important;
      align-items: center !important;
      gap: 9px !important;
      list-style: none !important;
    }
    body .stApp details > summary::-webkit-details-marker {
      display: none !important;
    }
    body .stApp details > summary::before {
      content: "" !important;
      display: inline-block !important;
      flex: 0 0 7px !important;
      width: 7px !important;
      height: 7px !important;
      border-top: 1.8px solid var(--apple-secondary) !important;
      border-right: 1.8px solid var(--apple-secondary) !important;
      border-radius: 1px !important;
      transform: rotate(45deg) !important;
      transition: transform 120ms ease !important;
      margin-left: 2px !important;
    }
    body .stApp details[open] > summary::before {
      transform: rotate(135deg) !important;
    }
    body .stApp details > summary [data-testid="stIconMaterial"] {
      display: none !important;
      width: 0 !important;
      height: 0 !important;
      min-width: 0 !important;
      overflow: hidden !important;
      color: transparent !important;
      font-size: 0 !important;
      line-height: 0 !important;
    }
    body .stApp,
    body .stApp [data-testid="stAppViewContainer"] {
      background: var(--apple-bg) !important;
      color: var(--apple-text) !important;
    }
    body .stApp h1,
    body .stApp h1 *,
    body .stApp h2,
    body .stApp h3 {
      color: var(--apple-text) !important;
    }
    body .stApp section[data-testid="stSidebar"] {
      background: rgba(242, 242, 247, 0.88) !important;
      border-right: 1px solid var(--apple-border) !important;
    }
    body .stApp [data-testid="stButton"] > button {
      border: 1px solid var(--glass-button-border) !important;
      border-radius: 10px !important;
      background: var(--glass-button-bg) !important;
      color: var(--apple-text) !important;
      box-shadow: var(--glass-button-shadow) !important;
      backdrop-filter: saturate(180%) blur(18px) !important;
      -webkit-backdrop-filter: saturate(180%) blur(18px) !important;
      font-weight: 650 !important;
    }
    body .stApp [data-testid="stButton"] > button:hover {
      border-color: rgba(255, 255, 255, 0.92) !important;
      background: var(--glass-button-bg-hover) !important;
      box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.95), 0 10px 26px rgba(31, 35, 44, 0.11) !important;
    }
    body .stApp button[kind="secondary"],
    body .stApp button[data-testid="stBaseButton-secondary"] {
      border: 1px solid var(--glass-button-border) !important;
      border-radius: 10px !important;
      background: var(--glass-button-bg) !important;
      color: var(--apple-text) !important;
      box-shadow: var(--glass-button-shadow) !important;
      backdrop-filter: saturate(180%) blur(18px) !important;
      -webkit-backdrop-filter: saturate(180%) blur(18px) !important;
      font-weight: 650 !important;
    }
    body .stApp button[kind="secondary"]:hover,
    body .stApp button[data-testid="stBaseButton-secondary"]:hover {
      border-color: rgba(255, 255, 255, 0.92) !important;
      background: var(--glass-button-bg-hover) !important;
      box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.95), 0 10px 26px rgba(31, 35, 44, 0.11) !important;
    }
    body .stApp button[kind="primary"],
    body .stApp button[data-testid="stBaseButton-primary"] {
      border-color: var(--glass-button-primary-border) !important;
      background: var(--glass-button-primary-bg) !important;
      color: var(--glass-button-primary-text) !important;
      box-shadow: var(--glass-button-primary-shadow) !important;
    }
    body .stApp button[kind="primary"]:hover,
    body .stApp button[data-testid="stBaseButton-primary"]:hover {
      border-color: rgba(0, 122, 255, 0.38) !important;
      background: linear-gradient(180deg, rgba(255, 255, 255, 0.96), rgba(222, 239, 255, 0.76)) !important;
      box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.92), 0 8px 20px rgba(0, 122, 255, 0.13) !important;
    }
    body .stApp button:disabled,
    body .stApp button[kind="primary"]:disabled,
    body .stApp button[data-testid="stBaseButton-primary"]:disabled {
      border-color: var(--apple-border) !important;
      background: rgba(118, 118, 128, 0.12) !important;
      color: var(--apple-tertiary) !important;
      box-shadow: none !important;
      transform: none !important;
    }
    body .stApp input[type="radio"],
    body .stApp input[type="checkbox"] {
      accent-color: var(--apple-blue) !important;
    }
    body .stApp div[data-testid="stNumberInputContainer"] > div:not([data-baseweb="input"]),
    body .stApp button[data-testid="stNumberInputStepDown"],
    body .stApp button[data-testid="stNumberInputStepUp"] {
      display: none !important;
    }
    body .stApp div[data-testid="stNumberInputContainer"] > div[data-baseweb="input"] {
      display: flex !important;
      width: 100% !important;
      flex: 1 1 auto !important;
    }
    body .stApp input[data-testid="stNumberInputField"] {
      padding-right: 10px !important;
    }
    body .stApp input[type="number"]::-webkit-outer-spin-button,
    body .stApp input[type="number"]::-webkit-inner-spin-button {
      -webkit-appearance: none !important;
      margin: 0 !important;
    }
    body .stApp input[type="number"] {
      appearance: textfield !important;
      -moz-appearance: textfield !important;
    }
    body .stApp label,
    body .stApp [data-testid="stWidgetLabel"],
    body .stApp [data-testid="stWidgetLabel"] *,
    body .stApp label p,
    body .stApp label span {
      color: #394150 !important;
      font-size: 12px !important;
      font-weight: 720 !important;
      line-height: 1.25 !important;
    }
    body .stApp [data-testid="stTextInput"] label,
    body .stApp [data-testid="stNumberInput"] label,
    body .stApp [data-testid="stSelectbox"] label,
    body .stApp [data-testid="stTextArea"] label,
    body .stApp [data-testid="stCheckbox"] label,
    body .stApp [data-testid="stRadio"] label {
      margin-bottom: 5px !important;
    }
    body .stApp section[data-testid="stSidebar"] label,
    body .stApp section[data-testid="stSidebar"] [data-testid="stWidgetLabel"],
    body .stApp section[data-testid="stSidebar"] label p {
      color: #4f5663 !important;
      font-size: 11.5px !important;
      font-weight: 700 !important;
    }
    body .stApp div[role="dialog"] label,
    body .stApp div[role="dialog"] [data-testid="stWidgetLabel"],
    body .stApp div[role="dialog"] label p,
    body .stApp div[role="dialog"] label span {
      color: #202733 !important;
      font-size: 12.5px !important;
      font-weight: 760 !important;
    }
    body .stApp div[role="dialog"] [data-testid="stCaptionContainer"],
    body .stApp div[role="dialog"] [data-testid="stCaptionContainer"] p {
      color: #687182 !important;
      font-weight: 520 !important;
    }
    body .stApp div[data-baseweb="input"],
    body .stApp div[data-baseweb="textarea"],
    body .stApp div[data-baseweb="select"] > div,
    body .stApp div[data-testid="stNumberInputContainer"] > div[data-baseweb="input"] {
      border: 1px solid rgba(60, 60, 67, 0.24) !important;
      border-radius: var(--apple-radius) !important;
      background: rgba(255, 255, 255, 0.98) !important;
      box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.80), 0 1px 2px rgba(0, 0, 0, 0.035) !important;
    }
    body .stApp div[role="dialog"] div[data-baseweb="input"],
    body .stApp div[role="dialog"] div[data-baseweb="textarea"],
    body .stApp div[role="dialog"] div[data-baseweb="select"] > div,
    body .stApp div[role="dialog"] div[data-testid="stNumberInputContainer"] > div[data-baseweb="input"] {
      border-color: rgba(60, 60, 67, 0.30) !important;
      background: #ffffff !important;
      box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.90), 0 2px 6px rgba(0, 0, 0, 0.045) !important;
    }
    body .stApp input,
    body .stApp textarea,
    body .stApp [role="combobox"] {
      color: #111827 !important;
      font-size: 13px !important;
      font-weight: 500 !important;
    }
    body .stApp input::placeholder,
    body .stApp textarea::placeholder {
      color: #8a93a3 !important;
    }
    body .stApp div[data-baseweb="input"]:focus-within,
    body .stApp div[data-baseweb="textarea"]:focus-within,
    body .stApp div[data-baseweb="select"]:focus-within > div,
    body .stApp div[data-testid="stNumberInputContainer"] > div[data-baseweb="input"]:focus-within {
      border-color: rgba(0, 122, 255, 0.74) !important;
      box-shadow: 0 0 0 3px rgba(0, 122, 255, 0.16), 0 2px 8px rgba(0, 0, 0, 0.05) !important;
    }
    body .stApp div[role="dialog"] {
      color: var(--apple-text) !important;
    }
    body div[role="dialog"] label,
    body div[role="dialog"] [data-testid="stWidgetLabel"],
    body div[role="dialog"] [data-testid="stWidgetLabel"] *,
    body div[role="dialog"] label p,
    body div[role="dialog"] label span {
      color: #202733 !important;
      font-size: 12.5px !important;
      font-weight: 760 !important;
      line-height: 1.25 !important;
      margin-bottom: 5px !important;
    }
    body div[role="dialog"] div[data-baseweb="input"],
    body div[role="dialog"] div[data-baseweb="textarea"],
    body div[role="dialog"] div[data-baseweb="select"] > div,
    body div[role="dialog"] div[data-testid="stNumberInputContainer"] > div[data-baseweb="input"] {
      border: 1px solid rgba(60, 60, 67, 0.32) !important;
      border-radius: 8px !important;
      background: #ffffff !important;
      box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.92), 0 2px 7px rgba(0, 0, 0, 0.055) !important;
    }
    body div[role="dialog"] div[data-baseweb="input"]:focus-within,
    body div[role="dialog"] div[data-baseweb="textarea"]:focus-within,
    body div[role="dialog"] div[data-baseweb="select"]:focus-within > div,
    body div[role="dialog"] div[data-testid="stNumberInputContainer"] > div[data-baseweb="input"]:focus-within {
      border-color: rgba(0, 122, 255, 0.78) !important;
      box-shadow: 0 0 0 3px rgba(0, 122, 255, 0.18), 0 2px 9px rgba(0, 0, 0, 0.06) !important;
    }
    body div[role="dialog"] input,
    body div[role="dialog"] textarea,
    body div[role="dialog"] [role="combobox"] {
      color: #111827 !important;
      font-size: 13px !important;
      font-weight: 500 !important;
    }
    body div[role="dialog"] [data-testid="stCaptionContainer"],
    body div[role="dialog"] [data-testid="stCaptionContainer"] p {
      color: #687182 !important;
      font-weight: 520 !important;
    }
    h1#s-snom-pdm-fdm,
    h1#s-snom-pdm-fdm * {
      color: var(--apple-text) !important;
      font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "SF Pro Display", "Helvetica Neue", Arial, sans-serif !important;
      letter-spacing: 0 !important;
    }
    div[data-testid="stAppViewContainer"] {
      background: var(--apple-bg) !important;
    }
    section[data-testid="stSidebar"] {
      background: rgba(242, 242, 247, 0.88) !important;
      border-right: 1px solid var(--apple-border) !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)
