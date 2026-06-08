@echo off
setlocal EnableExtensions

set "REPO_ZIP=https://github.com/kirudin/s-SNOM-simulator/archive/refs/heads/main.zip"
set "INSTALL_DIR=%USERPROFILE%\Documents\s-SNOM simulator"
set "TEMP_DIR=%TEMP%\ssnom_installer_%RANDOM%%RANDOM%"
set "ZIP_FILE=%TEMP_DIR%\ssnom-simulator.zip"
set "EXTRACT_DIR=%TEMP_DIR%\extract"
set "SOURCE_DIR=%EXTRACT_DIR%\s-SNOM-simulator-main"
if "%SSNOM_PORT%"=="" (
  set "PORT=8501"
) else (
  set "PORT=%SSNOM_PORT%"
)
set "APP_URL=http://localhost:%PORT%/?view=simulator"
set "VENV_DIR=%INSTALL_DIR%\.venv"
set "APP_ENTRY=%INSTALL_DIR%\app\streamlit_app.py"

echo s-SNOM Simulator Windows One-Click
echo.
echo This one-click launcher installs the app on first run,
echo reuses the local installation afterward, and opens:
echo   %APP_URL%
echo.
echo Local app folder:
echo   %INSTALL_DIR%
echo.

where python >nul 2>nul
if errorlevel 1 (
  echo Python was not found.
  echo Install Python 3.10+ from https://www.python.org/downloads/
  echo During installation, check "Add python.exe to PATH".
  pause
  exit /b 1
)

if exist "%APP_ENTRY%" (
  echo Existing installation found. Skipping download.
) else (
  where powershell >nul 2>nul
  if errorlevel 1 (
    echo PowerShell was not found. This installer needs PowerShell to download the app.
    pause
    exit /b 1
  )

  if not exist "%TEMP_DIR%" mkdir "%TEMP_DIR%"

  echo Downloading s-SNOM simulator...
  powershell -NoProfile -ExecutionPolicy Bypass -Command ^
    "$ErrorActionPreference = 'Stop';" ^
    "Invoke-WebRequest -Uri '%REPO_ZIP%' -OutFile '%ZIP_FILE%';" ^
    "Expand-Archive -LiteralPath '%ZIP_FILE%' -DestinationPath '%EXTRACT_DIR%' -Force"
  if errorlevel 1 (
    echo Download or extraction failed.
    echo Check your internet connection and try again.
    pause
    exit /b 1
  )

  if not exist "%SOURCE_DIR%" (
    echo Could not find the extracted app folder:
    echo   %SOURCE_DIR%
    pause
    exit /b 1
  )

  if not exist "%INSTALL_DIR%" mkdir "%INSTALL_DIR%"

  echo Copying files to the local app folder...
  robocopy "%SOURCE_DIR%" "%INSTALL_DIR%" /E /XD .git .venv venv env outputs work backups /XF *.pyc >nul
  if errorlevel 8 (
    echo File copy failed.
    pause
    exit /b 1
  )
)

echo.
echo Preparing Python environment...
cd /d "%INSTALL_DIR%"
if not exist "%VENV_DIR%" (
  python -m venv "%VENV_DIR%"
)

call "%VENV_DIR%\Scripts\activate.bat"
python -m pip install --upgrade pip
if errorlevel 1 (
  echo pip upgrade failed.
  pause
  exit /b 1
)

python -m pip install -e ".[ui]"
if errorlevel 1 (
  echo Python package installation failed.
  pause
  exit /b 1
)

echo.
echo Cleaning temporary files...
rmdir /S /Q "%TEMP_DIR%" >nul 2>nul

echo.
echo Launching %APP_URL%
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "if (Get-NetTCPConnection -LocalPort %PORT% -State Listen -ErrorAction SilentlyContinue) { exit 0 } else { exit 1 }"
if not errorlevel 1 (
  echo s-SNOM simulator is already running on port %PORT%.
  start "" "%APP_URL%"
  endlocal
  exit /b 0
)

start "" "%APP_URL%"
python -m streamlit run app\streamlit_app.py --server.port %PORT% --server.headless true

endlocal
