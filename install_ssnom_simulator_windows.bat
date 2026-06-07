@echo off
setlocal

cd /d "%~dp0"

if "%SSNOM_PORT%"=="" (
  set "PORT=8501"
) else (
  set "PORT=%SSNOM_PORT%"
)

set "APP_URL=http://localhost:%PORT%/?view=simulator"
set "VENV_DIR=%CD%\\.venv"

echo Installing s-SNOM simulator for Windows...
echo Project: %CD%
echo.

where python >nul 2>nul
if errorlevel 1 (
  echo Python was not found. Install Python 3.10+ first.
  pause
  exit /b 1
)

if not exist "%VENV_DIR%" (
  python -m venv "%VENV_DIR%"
)

call "%VENV_DIR%\\Scripts\\activate.bat"
python -m pip install --upgrade pip
python -m pip install -e ".[ui]"

echo.
echo Launching %APP_URL%
start "" "%APP_URL%"
python -m streamlit run app\\streamlit_app.py --server.port %PORT% --server.headless true

pause

