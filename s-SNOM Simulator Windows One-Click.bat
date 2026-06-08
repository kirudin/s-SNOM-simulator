@echo off
setlocal EnableExtensions EnableDelayedExpansion

set "REPO_URL=https://github.com/kirudin/s-SNOM-simulator.git"
set "REPO_ZIP=https://github.com/kirudin/s-SNOM-simulator/archive/refs/heads/main.zip"
set "COMMIT_API=https://api.github.com/repos/kirudin/s-SNOM-simulator/commits/main"
set "APP_VERSION=0.1 V"
set "DEFAULT_INSTALL_DIR=%USERPROFILE%\Documents\s-SNOM simulator"
set "CONFIG_DIR=%APPDATA%\s-SNOM Simulator"
set "CONFIG_FILE=%CONFIG_DIR%\launcher_config.json"
set "TEMP_DIR=%TEMP%\ssnom_installer_%RANDOM%%RANDOM%"
set "ZIP_FILE=%TEMP_DIR%\ssnom-simulator.zip"
set "EXTRACT_DIR=%TEMP_DIR%\extract"
set "SOURCE_DIR=%EXTRACT_DIR%\s-SNOM-simulator-main"
set "BACKUP_DIR=%TEMP_DIR%\backup"
set "INSTALL_DIR="
set "MANIFEST_FILE="
set "APP_ENTRY="
set "VENV_DIR="
set "HAS_INSTALL=0"
set "SHOULD_DOWNLOAD=0"
set "LATEST_SHA="
set "INSTALLED_SHA="
set "CONFIG_INSTALL_DIR="

if "%SSNOM_PORT%"=="" (
  set "PORT=8501"
) else (
  set "PORT=%SSNOM_PORT%"
)
set "APP_URL=http://localhost:%PORT%/?view=simulator"

echo s-SNOM Simulator Windows One-Click
echo.
echo First run installs the app. Later runs launch it and ask before updates.
echo.

where python >nul 2>nul
if errorlevel 1 (
  echo Python was not found.
  echo Install Python 3.10+ from https://www.python.org/downloads/
  echo During installation, check "Add python.exe to PATH".
  pause
  exit /b 1
)

if defined SSNOM_INSTALL_DIR (
  set "INSTALL_DIR=%SSNOM_INSTALL_DIR%"
  call :NormalizeInstallDir
  call :RefreshInstallPaths
  call :WriteLauncherConfig
) else (
  call :ReadLauncherConfig
  if defined CONFIG_INSTALL_DIR (
    set "INSTALL_DIR=!CONFIG_INSTALL_DIR!"
    call :NormalizeInstallDir
    call :RefreshInstallPaths
    echo Saved installation folder:
    echo   !INSTALL_DIR!
    if not exist "!APP_ENTRY!" (
      echo The saved installation folder does not contain the app files.
      set /p "REINSTALL_CHOICE=Install again in this folder? [Y/n] "
      if /I "!REINSTALL_CHOICE!"=="N" (
        call :ChooseInstallDir
      ) else (
        call :WriteLauncherConfig
      )
    )
  ) else (
    call :ChooseInstallDir
  )
)

echo.
echo Local app folder:
echo   %INSTALL_DIR%
echo.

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

:RefreshInstallPaths
set "MANIFEST_FILE=%INSTALL_DIR%\.ssnom_install.json"
set "APP_ENTRY=%INSTALL_DIR%\app\streamlit_app.py"
set "VENV_DIR=%INSTALL_DIR%\.venv"
exit /b 0

:NormalizeInstallDir
for /f "usebackq delims=" %%P in (`python -c "import os,pathlib,sys; p=os.path.expandvars(os.path.expanduser(sys.argv[1])); print(pathlib.Path(p).resolve(strict=False))" "%INSTALL_DIR%" 2^>nul`) do set "INSTALL_DIR=%%P"
exit /b 0

:ChooseInstallDir
echo Default installation folder:
echo   %DEFAULT_INSTALL_DIR%
set /p "USE_DEFAULT=Use this folder? [Y/n] "
if /I "%USE_DEFAULT%"=="N" goto CustomInstallDir
set "INSTALL_DIR=%DEFAULT_INSTALL_DIR%"
call :NormalizeInstallDir
call :RefreshInstallPaths
call :WriteLauncherConfig
exit /b 0

:CustomInstallDir
set "CUSTOM_DIR="
set /p "CUSTOM_DIR=Enter installation folder: "
if not defined CUSTOM_DIR (
  echo Please enter a folder path.
  goto CustomInstallDir
)
set "INSTALL_DIR=%CUSTOM_DIR%"
call :NormalizeInstallDir
call :RefreshInstallPaths
call :WriteLauncherConfig
exit /b 0

:ReadLauncherConfig
set "CONFIG_INSTALL_DIR="
if not exist "%CONFIG_FILE%" exit /b 0
for /f "usebackq delims=" %%P in (`python -c "import json,pathlib,sys; p=pathlib.Path(sys.argv[1]); print(json.loads(p.read_text(encoding='utf-8')).get('install_dir','') if p.exists() else '')" "%CONFIG_FILE%" 2^>nul`) do set "CONFIG_INSTALL_DIR=%%P"
exit /b 0

:WriteLauncherConfig
if not exist "%CONFIG_DIR%" mkdir "%CONFIG_DIR%" >nul 2>nul
python -c "import datetime,json,pathlib,sys; p=pathlib.Path(sys.argv[1]); payload={'application':'s-SNOM simulator','launcher_version':sys.argv[3],'repo_url':sys.argv[4],'install_dir':sys.argv[2],'updated_at':datetime.datetime.now().isoformat(timespec='seconds')}; p.write_text(json.dumps(payload,indent=2), encoding='utf-8')" "%CONFIG_FILE%" "%INSTALL_DIR%" "%APP_VERSION%" "%REPO_URL%" >nul 2>nul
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
call :WriteLauncherConfig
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
  "$manifest = [ordered]@{ application = 's-SNOM simulator'; app_version = '%APP_VERSION%'; repo_url = '%REPO_URL%'; branch = 'main'; commit_sha = '%LATEST_SHA%'; install_dir = '%INSTALL_DIR%'; installed_at = (Get-Date).ToString('s') };" ^
  "$manifest | ConvertTo-Json | Set-Content -Path '%MANIFEST_FILE%' -Encoding UTF8"
exit /b 0
