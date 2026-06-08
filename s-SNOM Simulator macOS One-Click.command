#!/bin/zsh

set -euo pipefail

REPO_ZIP="https://github.com/kirudin/s-SNOM-simulator/archive/refs/heads/main.zip"
INSTALL_DIR="${HOME}/Documents/s-SNOM simulator"
TEMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/ssnom_installer.XXXXXX")"
ZIP_FILE="${TEMP_DIR}/ssnom-simulator.zip"
EXTRACT_DIR="${TEMP_DIR}/extract"
SOURCE_DIR="${EXTRACT_DIR}/s-SNOM-simulator-main"
APP_ENTRY="${INSTALL_DIR}/app/streamlit_app.py"

cleanup() {
  rm -rf "${TEMP_DIR}"
}
trap cleanup EXIT

echo "s-SNOM Simulator macOS One-Click"
echo
echo "This one-click launcher installs the app on first run,"
echo "reuses the local installation afterward, and opens the local app."
echo
echo "Local app folder:"
echo "  ${INSTALL_DIR}"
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

if [[ -f "${APP_ENTRY}" ]]; then
  echo "Existing installation found. Skipping download."
else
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

  echo "Downloading s-SNOM simulator..."
  curl -L "${REPO_ZIP}" -o "${ZIP_FILE}"

  echo "Extracting app files..."
  mkdir -p "${EXTRACT_DIR}"
  unzip -q "${ZIP_FILE}" -d "${EXTRACT_DIR}"

  if [[ ! -d "${SOURCE_DIR}" ]]; then
    echo "Could not find the extracted app folder:"
    echo "  ${SOURCE_DIR}"
    read "?Press Return to close..."
    exit 1
  fi

  mkdir -p "${INSTALL_DIR}"

  echo "Copying files to the local app folder..."
  rsync -a \
    --exclude ".git" \
    --exclude ".venv" \
    --exclude "venv" \
    --exclude "env" \
    --exclude "outputs" \
    --exclude "work" \
    --exclude "backups" \
    "${SOURCE_DIR}/" "${INSTALL_DIR}/"
fi

echo
echo "Preparing Python environment..."
cd "${INSTALL_DIR}"
VENV_DIR="${INSTALL_DIR}/.venv"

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
