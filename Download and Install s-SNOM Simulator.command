#!/bin/zsh

set -euo pipefail

REPO_ZIP="https://github.com/kirudin/s-SNOM-simulator/archive/refs/heads/main.zip"
INSTALL_DIR="${HOME}/Documents/s-SNOM simulator"
TEMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/ssnom_installer.XXXXXX")"
ZIP_FILE="${TEMP_DIR}/ssnom-simulator.zip"
EXTRACT_DIR="${TEMP_DIR}/extract"
SOURCE_DIR="${EXTRACT_DIR}/s-SNOM-simulator-main"

cleanup() {
  rm -rf "${TEMP_DIR}"
}
trap cleanup EXIT

echo "s-SNOM Simulator one-file macOS installer"
echo
echo "This installer downloads the latest public app from GitHub,"
echo "installs it to:"
echo "  ${INSTALL_DIR}"
echo "and then launches the local Streamlit app."
echo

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

chmod +x "${INSTALL_DIR}/Install s-SNOM Simulator.command" \
  "${INSTALL_DIR}/Run s-SNOM Simulator.command" \
  "${INSTALL_DIR}/Download and Install s-SNOM Simulator.command" 2>/dev/null || true

echo
echo "Starting the app installer..."
cd "${INSTALL_DIR}"
PYTHON="${PYTHON_BIN}" exec "${INSTALL_DIR}/Install s-SNOM Simulator.command"
