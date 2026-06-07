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

macOS:

```bash
./Install\ s-SNOM\ Simulator.command
```

Windows:

```bat
install_ssnom_simulator_windows.bat
```

두 설치 파일은 프로젝트 내부에 `.venv`를 만들고 UI 의존성을 설치한 뒤 `http://localhost:8501/?view=simulator`를 엽니다.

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
