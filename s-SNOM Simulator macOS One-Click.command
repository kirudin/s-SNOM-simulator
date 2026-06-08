#!/bin/zsh

set -euo pipefail

REPO_URL="https://github.com/kirudin/s-SNOM-simulator.git"
REPO_ZIP="https://github.com/kirudin/s-SNOM-simulator/archive/refs/heads/main.zip"
COMMIT_API="https://api.github.com/repos/kirudin/s-SNOM-simulator/commits/main"
APP_VERSION="0.1 V"
DEFAULT_INSTALL_DIR="${HOME}/Documents/s-SNOM simulator"
CONFIG_DIR="${HOME}/Library/Application Support/s-SNOM Simulator"
CONFIG_FILE="${CONFIG_DIR}/launcher_config.json"
TEMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/ssnom_installer.XXXXXX")"
ZIP_FILE="${TEMP_DIR}/ssnom-simulator.zip"
EXTRACT_DIR="${TEMP_DIR}/extract"
SOURCE_DIR="${EXTRACT_DIR}/s-SNOM-simulator-main"
BACKUP_DIR="${TEMP_DIR}/backup"
INSTALL_DIR=""
MANIFEST_FILE=""
APP_ENTRY=""
VENV_DIR=""

cleanup() {
  rm -rf "${TEMP_DIR}"
}
trap cleanup EXIT

echo "s-SNOM Simulator macOS One-Click"
echo
echo "First run installs the app. Later runs launch it and ask before updates."
echo

PYTHON_BIN="${PYTHON:-}"
if [[ -z "${PYTHON_BIN}" ]]; then
  if command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python3)"
  elif command -v python >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python)"
  else
    echo "Python was not found."
    echo "Install Python 3.10+ from https://www.python.org/downloads/macos/"
    read "?Press Return to close..."
    exit 1
  fi
fi

normalize_path() {
  local raw_path="$1"
  raw_path="${raw_path/#\~/${HOME}}"
  "${PYTHON_BIN}" - "${raw_path}" <<'PY'
import pathlib
import sys

path = pathlib.Path(sys.argv[1]).expanduser()
if not path.is_absolute():
    path = pathlib.Path.cwd() / path
print(path.resolve(strict=False))
PY
}

refresh_install_paths() {
  MANIFEST_FILE="${INSTALL_DIR}/.ssnom_install.json"
  APP_ENTRY="${INSTALL_DIR}/app/streamlit_app.py"
  VENV_DIR="${INSTALL_DIR}/.venv"
}

read_launcher_config() {
  "${PYTHON_BIN}" - "${CONFIG_FILE}" <<'PY' 2>/dev/null || true
import json
import pathlib
import sys

path = pathlib.Path(sys.argv[1])
if path.exists():
    print(json.loads(path.read_text(encoding="utf-8")).get("install_dir", ""))
PY
}

write_launcher_config() {
  mkdir -p "${CONFIG_DIR}"
  "${PYTHON_BIN}" - "${CONFIG_FILE}" "${INSTALL_DIR}" "${APP_VERSION}" "${REPO_URL}" <<'PY'
import datetime
import json
import pathlib
import sys

path = pathlib.Path(sys.argv[1])
payload = {
    "application": "s-SNOM simulator",
    "launcher_version": sys.argv[3],
    "repo_url": sys.argv[4],
    "install_dir": sys.argv[2],
    "updated_at": datetime.datetime.now().isoformat(timespec="seconds"),
}
path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
PY
}

choose_install_dir() {
  echo "Default installation folder:"
  echo "  ${DEFAULT_INSTALL_DIR}"
  read "?Use this folder? [Y/n] " USE_DEFAULT
  if [[ "${USE_DEFAULT:l}" == "n" ]]; then
    while true; do
      read "?Enter installation folder: " CUSTOM_DIR
      if [[ -n "${CUSTOM_DIR// }" ]]; then
        INSTALL_DIR="$(normalize_path "${CUSTOM_DIR}")"
        break
      fi
      echo "Please enter a folder path."
    done
  else
    INSTALL_DIR="$(normalize_path "${DEFAULT_INSTALL_DIR}")"
  fi
  refresh_install_paths
  write_launcher_config
}

load_or_choose_install_dir() {
  if [[ -n "${SSNOM_INSTALL_DIR:-}" ]]; then
    INSTALL_DIR="$(normalize_path "${SSNOM_INSTALL_DIR}")"
    refresh_install_paths
    write_launcher_config
    return
  fi

  local configured_dir
  configured_dir="$(read_launcher_config)"
  if [[ -n "${configured_dir}" ]]; then
    INSTALL_DIR="$(normalize_path "${configured_dir}")"
    refresh_install_paths
    echo "Saved installation folder:"
    echo "  ${INSTALL_DIR}"
    if [[ ! -f "${APP_ENTRY}" ]]; then
      echo "The saved installation folder does not contain the app files."
      read "?Install again in this folder? [Y/n] " REINSTALL_CHOICE
      if [[ "${REINSTALL_CHOICE:l}" == "n" ]]; then
        choose_install_dir
      else
        write_launcher_config
      fi
    fi
  else
    choose_install_dir
  fi
}

read_installed_sha() {
  "${PYTHON_BIN}" - "${MANIFEST_FILE}" <<'PY' 2>/dev/null || true
import json
import pathlib
import sys

path = pathlib.Path(sys.argv[1])
if path.exists():
    print(json.loads(path.read_text(encoding="utf-8")).get("commit_sha", ""))
PY
}

fetch_latest_sha() {
  curl -fsSL --connect-timeout 5 "${COMMIT_API}" \
    | "${PYTHON_BIN}" -c 'import json, sys; print(json.load(sys.stdin).get("sha", ""))'
}

write_manifest() {
  "${PYTHON_BIN}" - "${MANIFEST_FILE}" "${LATEST_SHA:-unknown}" "${APP_VERSION}" "${REPO_URL}" "${INSTALL_DIR}" <<'PY'
import datetime
import json
import pathlib
import sys

path = pathlib.Path(sys.argv[1])
payload = {
    "application": "s-SNOM simulator",
    "app_version": sys.argv[3],
    "repo_url": sys.argv[4],
    "branch": "main",
    "commit_sha": sys.argv[2] or "unknown",
    "install_dir": sys.argv[5],
    "installed_at": datetime.datetime.now().isoformat(timespec="seconds"),
}
path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
PY
}

remove_deprecated_files() {
  rm -f \
    "${INSTALL_DIR}/Download and Install s-SNOM Simulator.bat" \
    "${INSTALL_DIR}/Download and Install s-SNOM Simulator.command" \
    "${INSTALL_DIR}/Install s-SNOM Simulator.command" \
    "${INSTALL_DIR}/Run s-SNOM Simulator.command" \
    "${INSTALL_DIR}/install_ssnom_simulator_windows.bat" \
    "${INSTALL_DIR}/run_ssnom_simulator.bat" \
    "${INSTALL_DIR}/macOS One-Click Installer.command" \
    "${INSTALL_DIR}/dist/ssnom-simulator-macos-installer.zip" \
    "${INSTALL_DIR}/dist/ssnom-simulator-macos-one-file-installer.zip" \
    "${INSTALL_DIR}/dist/ssnom-simulator-windows-installer.zip"
  rmdir "${INSTALL_DIR}/dist" 2>/dev/null || true
}

copy_app_files() {
  rsync -a \
    --exclude ".git" \
    --exclude ".venv" \
    --exclude "venv" \
    --exclude "env" \
    --exclude "outputs" \
    --exclude "work" \
    --exclude "backups" \
    --exclude "user_materials.json" \
    --exclude ".ssnom_install.json" \
    "${SOURCE_DIR}/" "${INSTALL_DIR}/"
}

load_or_choose_install_dir

echo
echo "Local app folder:"
echo "  ${INSTALL_DIR}"
echo

SHOULD_DOWNLOAD=0
HAS_INSTALL=0
LATEST_SHA=""

if [[ -f "${APP_ENTRY}" ]]; then
  HAS_INSTALL=1
  echo "Existing installation found."
  INSTALLED_SHA="$(read_installed_sha)"
  if LATEST_SHA="$(fetch_latest_sha 2>/dev/null)"; then
    if [[ -z "${INSTALLED_SHA}" ]]; then
      echo "Installed version is unknown."
      read "?A newer version may be available. Update now? [y/N] " UPDATE_CHOICE
      [[ "${UPDATE_CHOICE:l}" == "y" ]] && SHOULD_DOWNLOAD=1
    elif [[ "${INSTALLED_SHA}" != "${LATEST_SHA}" ]]; then
      echo
      echo "Update available."
      echo "Installed: ${INSTALLED_SHA}"
      echo "Latest:    ${LATEST_SHA}"
      read "?Update now? [y/N] " UPDATE_CHOICE
      [[ "${UPDATE_CHOICE:l}" == "y" ]] && SHOULD_DOWNLOAD=1
    else
      echo "Already up to date."
    fi
  else
    echo "Could not check GitHub updates. Offline or GitHub is unreachable."
    echo "Launching the installed local app."
  fi
else
  echo "No local installation found. First install needs internet access."
  SHOULD_DOWNLOAD=1
fi

if [[ "${SHOULD_DOWNLOAD}" == "1" ]]; then
  if ! command -v curl >/dev/null 2>&1; then
    echo "curl was not found. macOS should include curl by default."
    read "?Press Return to close..."
    exit 1
  fi

  if ! command -v unzip >/dev/null 2>&1; then
    echo "unzip was not found. macOS should include unzip by default."
    read "?Press Return to close..."
    exit 1
  fi

  if [[ -z "${LATEST_SHA}" ]]; then
    LATEST_SHA="$(fetch_latest_sha 2>/dev/null || true)"
  fi
  [[ -z "${LATEST_SHA}" ]] && LATEST_SHA="unknown"

  echo "Downloading s-SNOM simulator..."
  if ! curl -fL "${REPO_ZIP}" -o "${ZIP_FILE}"; then
    if [[ "${HAS_INSTALL}" == "1" ]]; then
      echo "Update download failed. Launching the installed local app."
    else
      echo "First install failed. Connect to the internet and run this file again."
      read "?Press Return to close..."
      exit 1
    fi
  else
    echo "Extracting app files..."
    mkdir -p "${EXTRACT_DIR}"
    if ! unzip -q "${ZIP_FILE}" -d "${EXTRACT_DIR}"; then
      if [[ "${HAS_INSTALL}" == "1" ]]; then
        echo "Update extraction failed. Launching the installed local app."
      else
        echo "First install failed. Connect to the internet and run this file again."
        read "?Press Return to close..."
        exit 1
      fi
    elif [[ ! -d "${SOURCE_DIR}" ]]; then
      echo "Could not find the extracted app folder:"
      echo "  ${SOURCE_DIR}"
      if [[ "${HAS_INSTALL}" != "1" ]]; then
        read "?Press Return to close..."
        exit 1
      fi
    else
      mkdir -p "${INSTALL_DIR}"

      if [[ "${HAS_INSTALL}" == "1" ]]; then
        echo "Backing up installed app code before update..."
        rsync -a \
          --exclude ".git" \
          --exclude ".venv" \
          --exclude "venv" \
          --exclude "env" \
          --exclude "outputs" \
          --exclude "work" \
          --exclude "backups" \
          --exclude "user_materials.json" \
          --exclude ".ssnom_install.json" \
          "${INSTALL_DIR}/" "${BACKUP_DIR}/"
      fi

      echo "Copying files to the local app folder..."
      if ! copy_app_files; then
        echo "File copy failed."
        if [[ "${HAS_INSTALL}" == "1" && -d "${BACKUP_DIR}" ]]; then
          echo "Restoring previous app files..."
          rsync -a "${BACKUP_DIR}/" "${INSTALL_DIR}/"
        else
          read "?Press Return to close..."
          exit 1
        fi
      else
        remove_deprecated_files
        write_manifest
        write_launcher_config
        HAS_INSTALL=1
      fi
    fi
  fi
fi

if [[ ! -f "${APP_ENTRY}" ]]; then
  echo "App files were not found:"
  echo "  ${APP_ENTRY}"
  read "?Press Return to close..."
  exit 1
fi

echo
echo "Preparing Python environment..."
cd "${INSTALL_DIR}"

if [[ ! -d "${VENV_DIR}" ]]; then
  "${PYTHON_BIN}" -m venv "${VENV_DIR}"
fi

source "${VENV_DIR}/bin/activate"
python -m pip install --upgrade pip
python -m pip install -e ".[ui]"

PORT="${SSNOM_PORT:-8501}"
APP_URL="http://localhost:${PORT}/?view=simulator"

if lsof -nP -iTCP:"${PORT}" -sTCP:LISTEN >/dev/null 2>&1; then
  echo "s-SNOM simulator is already running on port ${PORT}."
  open "${APP_URL}"
  exit 0
fi

echo
echo "Launching ${APP_URL}"
( sleep 2; open "${APP_URL}" ) &
python -m streamlit run app/streamlit_app.py --server.port "${PORT}" --server.headless true
