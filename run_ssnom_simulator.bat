@echo off
setlocal

cd /d "%~dp0"

if "%SSNOM_PORT%"=="" (
  set "PORT=8501"
) else (
  set "PORT=%SSNOM_PORT%"
)

set "APP_URL=http://localhost:%PORT%/?view=simulator"

echo Starting s-SNOM simulator...
echo Project: %CD%
echo URL: %APP_URL%
echo.

start "" "%APP_URL%"
python -m streamlit run app\streamlit_app.py --server.port %PORT% --server.headless true

pause
