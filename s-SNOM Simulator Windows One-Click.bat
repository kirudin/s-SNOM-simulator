@echo off
setlocal EnableExtensions EnableDelayedExpansion

set "REPO_URL=https://github.com/kirudin/s-SNOM-simulator.git"
set "REPO_ZIP=https://github.com/kirudin/s-SNOM-simulator/archive/refs/heads/main.zip"
set "COMMIT_API=https://api.github.com/repos/kirudin/s-SNOM-simulator/commits/main"
set "APP_VERSION=0.1 V"
set "INSTALL_DIR=%USERPROFILE%\Documents\s-SNOM simulator"
set "TEMP_DIR=%TEMP%\ssnom_installer_%RANDOM%%RANDOM%"
set "ZIP_FILE=%TEMP_DIR%\ssnom-simulator.zip"
set "EXTRACT_DIR=%TEMP_DIR%\extract"
set "SOURCE_DIR=%EXTRACT_DIR%\s-SNOM-simulator-main"
set "BACKUP_DIR=%TEMP_DIR%\backup"
set "MANIFEST_FILE=%INSTALL_DIR%\.ssnom_install.json"
if "%SSNOM_PORT%"=="" (
  set "PORT=8501"
) else (
  set "PORT=%SSNOM_PORT%"
)
set "APP_URL=http://localhost:%PORT%/?view=simulator"
set "VENV_DIR=%INSTALL_DIR%\.venv"
set "APP_ENTRY=%INSTALL_DIR%\app\streamlit_app.py"
set "HAS_INSTALL=0"
set "SHOULD_DOWNLOAD=0"
set "LATEST_SHA="
set "INSTALLED_SHA="

echo s-SNOM Simulator Windows One-Click
echo.
echo This one-click launcher installs the app on first run,
echo checks for GitHub updates, and opens:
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

if exist "%APP_ENTRY%" set "HAS_INSTALL=1"

if "%HAS_INSTALL%"=="1" (
  echo Existing installation found.
  call :ReadInstalledSha
  call :FetchLatestSha
  if defined LATEST_SHA (
    if not defined INSTALLED_SHA (
      echo Installed version is unknown.
      set /p "UPDATE_CHOICE=A newer version may be available. Update now? [y/N] "
      if /I "!UPDATE_CHOICE!"=="Y" set "SHOULD_DOWNLOAD=1"
    ) else if /I not "!INSTALLED_SHA!"=="!LATEST_SHA!" (
      echo.
      echo Update available.
      echo Installed: !INSTALLED_SHA!
      echo Latest:    !LATEST_SHA!
      set /p "UPDATE_CHOICE=Update now? [y/N] "
      if /I "!UPDATE_CHOICE!"=="Y" set "SHOULD_DOWNLOAD=1"
    ) else (
      echo Already up to date.
    )
  ) else (
    echo Could not check GitHub updates. Offline or GitHub is unreachable.
    echo Launching the installed local app.
  )
) else (
  echo No local installation found. First install needs internet access.
  set "SHOULD_DOWNLOAD=1"
)

if "%SHOULD_DOWNLOAD%"=="1" (
  call :DownloadAndInstall
  if errorlevel 1 (
    if "%HAS_INSTALL%"=="1" (
      echo.
      echo Update failed. Launching the installed local app.
    ) else (
      echo.
      echo First install failed. Connect to the internet and run this file again.
      pause
      exit /b 1
    )
  )
)

if not exist "%APP_ENTRY%" (
  echo App files were not found:
  echo   %APP_ENTRY%
  pause
  exit /b 1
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
where powershell >nul 2>nul
if not errorlevel 1 (
  powershell -NoProfile -ExecutionPolicy Bypass -Command ^
    "if (Get-NetTCPConnection -LocalPort %PORT% -State Listen -ErrorAction SilentlyContinue) { exit 0 } else { exit 1 }"
  if not errorlevel 1 (
    echo s-SNOM simulator is already running on port %PORT%.
    start "" "%APP_URL%"
    endlocal
    exit /b 0
  )
)

start "" "%APP_URL%"
python -m streamlit run app\streamlit_app.py --server.port %PORT% --server.headless true

endlocal
exit /b 0

:ReadInstalledSha
set "INSTALLED_SHA="
if not exist "%MANIFEST_FILE%" exit /b 0
for /f "usebackq delims=" %%S in (`python -c "import json,pathlib; p=pathlib.Path(r'''%MANIFEST_FILE%'''); print(json.loads(p.read_text(encoding='utf-8')).get('commit_sha','') if p.exists() else '')" 2^>nul`) do set "INSTALLED_SHA=%%S"
exit /b 0

:FetchLatestSha
set "LATEST_SHA="
where powershell >nul 2>nul
if errorlevel 1 exit /b 1
for /f "usebackq delims=" %%S in (`powershell -NoProfile -ExecutionPolicy Bypass -Command "try { (Invoke-RestMethod -Uri '%COMMIT_API%' -TimeoutSec 8).sha } catch { exit 1 }" 2^>nul`) do set "LATEST_SHA=%%S"
if defined LATEST_SHA exit /b 0
exit /b 1

:DownloadAndInstall
where powershell >nul 2>nul
if errorlevel 1 (
  echo PowerShell was not found. Download and update need PowerShell.
  exit /b 1
)
if not exist "%TEMP_DIR%" mkdir "%TEMP_DIR%"
if not defined LATEST_SHA call :FetchLatestSha
if not defined LATEST_SHA set "LATEST_SHA=unknown"

echo.
echo Downloading s-SNOM simulator...
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$ErrorActionPreference = 'Stop';" ^
  "Invoke-WebRequest -Uri '%REPO_ZIP%' -OutFile '%ZIP_FILE%';" ^
  "Expand-Archive -LiteralPath '%ZIP_FILE%' -DestinationPath '%EXTRACT_DIR%' -Force"
if errorlevel 1 (
  echo Download or extraction failed.
  exit /b 1
)

if not exist "%SOURCE_DIR%" (
  echo Could not find the extracted app folder:
  echo   %SOURCE_DIR%
  exit /b 1
)

if not exist "%INSTALL_DIR%" mkdir "%INSTALL_DIR%"
if "%HAS_INSTALL%"=="1" (
  echo Backing up installed app code before update...
  robocopy "%INSTALL_DIR%" "%BACKUP_DIR%" /E /XD .git .venv venv env outputs work backups /XF *.pyc user_materials.json .ssnom_install.json >nul
)

echo Copying files to the local app folder...
robocopy "%SOURCE_DIR%" "%INSTALL_DIR%" /E /XD .git .venv venv env outputs work backups /XF *.pyc user_materials.json .ssnom_install.json >nul
if errorlevel 8 (
  echo File copy failed.
  if "%HAS_INSTALL%"=="1" if exist "%BACKUP_DIR%" (
    echo Restoring previous app files...
    robocopy "%BACKUP_DIR%" "%INSTALL_DIR%" /E /XD .git .venv venv env outputs work backups /XF *.pyc user_materials.json .ssnom_install.json >nul
  )
  exit /b 1
)

call :RemoveDeprecatedFiles
call :WriteManifest
set "HAS_INSTALL=1"
exit /b 0

:RemoveDeprecatedFiles
del "%INSTALL_DIR%\Download and Install s-SNOM Simulator.bat" >nul 2>nul
del "%INSTALL_DIR%\Download and Install s-SNOM Simulator.command" >nul 2>nul
del "%INSTALL_DIR%\Install s-SNOM Simulator.command" >nul 2>nul
del "%INSTALL_DIR%\Run s-SNOM Simulator.command" >nul 2>nul
del "%INSTALL_DIR%\install_ssnom_simulator_windows.bat" >nul 2>nul
del "%INSTALL_DIR%\run_ssnom_simulator.bat" >nul 2>nul
del "%INSTALL_DIR%\macOS One-Click Installer.command" >nul 2>nul
del "%INSTALL_DIR%\dist\ssnom-simulator-macos-installer.zip" >nul 2>nul
del "%INSTALL_DIR%\dist\ssnom-simulator-macos-one-file-installer.zip" >nul 2>nul
del "%INSTALL_DIR%\dist\ssnom-simulator-windows-installer.zip" >nul 2>nul
rd "%INSTALL_DIR%\dist" >nul 2>nul
exit /b 0

:WriteManifest
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$manifest = [ordered]@{ application = 's-SNOM simulator'; app_version = '%APP_VERSION%'; repo_url = '%REPO_URL%'; branch = 'main'; commit_sha = '%LATEST_SHA%'; installed_at = (Get-Date).ToString('s') };" ^
  "$manifest | ConvertTo-Json | Set-Content -Path '%MANIFEST_FILE%' -Encoding UTF8"
exit /b 0
