@echo off
setlocal EnableExtensions

set "REPO_ZIP=https://github.com/kirudin/s-SNOM-simulator/archive/refs/heads/main.zip"
set "INSTALL_DIR=%USERPROFILE%\Documents\s-SNOM simulator"
set "TEMP_DIR=%TEMP%\ssnom_installer_%RANDOM%%RANDOM%"
set "ZIP_FILE=%TEMP_DIR%\ssnom-simulator.zip"
set "EXTRACT_DIR=%TEMP_DIR%\extract"
set "SOURCE_DIR=%EXTRACT_DIR%\s-SNOM-simulator-main"

echo s-SNOM Simulator one-file Windows installer
echo.
echo This installer downloads the latest public release from GitHub,
echo installs it to:
echo   %INSTALL_DIR%
echo and then launches the local Streamlit app.
echo.

where powershell >nul 2>nul
if errorlevel 1 (
  echo PowerShell was not found. This installer needs PowerShell to download the app.
  pause
  exit /b 1
)

where python >nul 2>nul
if errorlevel 1 (
  echo Python was not found.
  echo Install Python 3.10+ from https://www.python.org/downloads/
  echo During installation, check "Add python.exe to PATH".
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
if %ERRORLEVEL% GEQ 8 (
  echo File copy failed.
  pause
  exit /b 1
)

echo.
echo Starting the app installer...
call "%INSTALL_DIR%\install_ssnom_simulator_windows.bat"

echo.
echo Cleaning temporary files...
rmdir /S /Q "%TEMP_DIR%" >nul 2>nul

endlocal
