# s-SNOM PDM/FDM

Python-based s-SNOM simulation toolkit for PDM/FDM near-field response calculations. The current MVP supports Point Dipole Model calculations, multilayer/tensor dielectric stacks, tapping-motion Fourier demodulation, and spectroscopic response sweeps in energy, wavelength, frequency, or wavenumber.

## Installation

```bash
python -m pip install -e ".[dev]"
```

## Run An Example

```bash
python examples/01_pdm_halfspace.py
```

## Run The Streamlit App

```bash
python -m pip install -e ".[ui]"
python -m streamlit run app/streamlit_app.py
```

## One-Click Install And Launch

For Windows, download and run:

```bat
s-SNOM Simulator Windows One-Click.bat
```

On first run, the launcher asks for an installation folder, downloads the latest GitHub ZIP, installs the app, remembers the chosen path in `%APPDATA%\s-SNOM Simulator\launcher_config.json`, and starts the local app. On later runs, it uses the saved installation folder, checks GitHub for updates, and asks `Update now? [y/N]` only when a newer version is available. Updates are applied only after user approval. The `.venv`, `user_materials.json`, `outputs`, `work`, and `backups` paths are preserved. If the computer is offline, the launcher skips the update check and starts the installed local app. Git is not required, but Python 3.10+ is required.

For macOS, download and run:

```bash
s-SNOM Simulator macOS One-Click.command
```

The `.bat` file is for Windows only. On macOS, double-click the `.command` file instead.

On first run, the launcher asks for an installation folder, downloads the latest GitHub ZIP, installs the app, remembers the chosen path in `~/Library/Application Support/s-SNOM Simulator/launcher_config.json`, and starts the local app. On later runs, it uses the saved installation folder, checks GitHub for updates, and asks `Update now? [y/N]` only when a newer version is available. Updates are applied only after user approval. The `.venv`, `user_materials.json`, `outputs`, `work`, and `backups` paths are preserved. If the computer is offline, the launcher skips the update check and starts the installed local app. Python 3.10+ is required.

If macOS says the `.command` file cannot be opened because it does not have access privileges, the file lost its executable permission during download. Open Terminal and run:

```bash
chmod +x "/path/to/s-SNOM Simulator macOS One-Click.command"
```

Then double-click the `.command` file again. If macOS still blocks the downloaded file, remove the download quarantine flag once:

```bash
xattr -d com.apple.quarantine "/path/to/s-SNOM Simulator macOS One-Click.command"
```

Both one-click launchers store installation metadata in `.ssnom_install.json`, create a local `.venv`, install the UI dependencies, and open `http://localhost:8501/?view=simulator`.

## Current Features

- half-space near-field coupling factor `beta`
- sphere-tip point-dipole polarizability
- effective polarizability at tip-sample height `z`
- harmonic demodulation `s1`, `s2`, `s3`, `s4` from the tapping trajectory
- amplitude and phase spectra from energy-domain sweeps
- axis conversion between eV, nm, THz, and cm^-1
- material preset library: Air, SiO2, Si, WSe2, Au, Ag, Pt
- constant, Lorentz oscillator, Drude, user-defined tabulated dielectric function
- reference normalization helper

## Planned Extensions

- FDM finite charge model
- multilayer Fresnel reflection coefficient `rp(q, omega)`
- measured optical constants CSV import
- literature optical-constant database integration
- spectrum fitting
