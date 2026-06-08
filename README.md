# s-SNOM PDM/FDM

Python 기반 s-SNOM 계산 엔진입니다. 현재 MVP는 PDM(Point Dipole Model) half-space/multilayer 계산, tapping motion Fourier demodulation, energy-domain spectroscopic response 계산을 제공합니다.

## 설치

```bash
python -m pip install -e ".[dev]"
```

## 예제 실행

```bash
python examples/01_pdm_halfspace.py
```

## Streamlit 앱 실행

```bash
python -m pip install -e ".[ui]"
python -m streamlit run app/streamlit_app.py
```

## 원클릭 설치/실행

Windows에서 파일 하나만 받아 설치:

```bat
s-SNOM Simulator Windows One-Click.bat
```

첫 실행 때 GitHub에서 최신 앱 ZIP을 자동으로 내려받아 `%USERPROFILE%\Documents\s-SNOM simulator`에 설치하고 실행합니다. 이후부터는 같은 파일을 더블클릭하면 GitHub 최신 버전을 확인하고, 업데이트가 있을 때만 사용자에게 `Update now? [y/N]`를 묻습니다. 사용자가 승인한 경우에만 앱 코드가 업데이트되고, `.venv`, `user_materials.json`, `outputs`, `work`, `backups`는 보존됩니다. 인터넷이 없으면 업데이트 확인을 건너뛰고 기존 설치를 실행합니다. Git 설치는 필요하지 않지만 Python 3.10+는 필요합니다.

macOS에서 파일 하나만 받아 설치:

```bash
s-SNOM Simulator macOS One-Click.command
```

`.bat`은 Windows 전용입니다. macOS에서는 같은 역할을 하는 `.command` 파일을 더블클릭합니다.

첫 실행 때 GitHub에서 최신 앱 ZIP을 자동으로 내려받아 `$HOME/Documents/s-SNOM simulator`에 설치하고 실행합니다. 이후부터는 같은 파일을 더블클릭하면 GitHub 최신 버전을 확인하고, 업데이트가 있을 때만 사용자에게 `Update now? [y/N]`를 묻습니다. 사용자가 승인한 경우에만 앱 코드가 업데이트되고, `.venv`, `user_materials.json`, `outputs`, `work`, `backups`는 보존됩니다. 인터넷이 없으면 업데이트 확인을 건너뛰고 기존 설치를 실행합니다. Python 3.10+는 필요합니다.

두 원클릭 파일은 설치 상태를 `.ssnom_install.json`에 저장하고, 내부에 `.venv`를 만든 뒤 UI 의존성을 설치하여 `http://localhost:8501/?view=simulator`를 엽니다.

## 현재 포함된 기능

- half-space near-field coupling factor `beta`
- sphere-tip point-dipole polarizability
- sample 위 높이 `z`에서의 effective polarizability
- tapping trajectory 기반 harmonic demodulation `s1`, `s2`, `s3`, `s4`
- energy sweep 기반 amplitude/phase spectrum
- eV, nm, THz, cm^-1 축 변환
- material preset library: Air, SiO2, Si, WSe2, Au, Ag, Pt
- constant, Lorentz oscillator, Drude, user-defined tabulated dielectric function
- reference normalization helper

## 다음 확장 후보

- FDM finite charge model
- multilayer Fresnel reflection coefficient `rp(q, omega)`
- measured optical constants CSV import
- literature optical-constant database integration
- spectrum fitting
