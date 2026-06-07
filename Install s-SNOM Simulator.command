#!/bin/zsh

set -e

SCRIPT_DIR="${0:A:h}"
cd "$SCRIPT_DIR"

PORT="${SSNOM_PORT:-8501}"
APP_URL="http://localhost:${PORT}/?view=simulator"
VENV_DIR="${SCRIPT_DIR}/.venv"

PYTHON_BIN="${PYTHON:-}"
if [[ -z "${PYTHON_BIN}" ]]; then
  if command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python3)"
  elif command -v python >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python)"
  else
    echo "Python was not found. Install Python 3.10+ first."
    read "?Press Return to close..."
    exit 1
  fi
fi

echo "Installing s-SNOM simulator for macOS..."
echo "Project: ${SCRIPT_DIR}"
echo

if [[ ! -d "${VENV_DIR}" ]]; then
  "${PYTHON_BIN}" -m venv "${VENV_DIR}"
fi

source "${VENV_DIR}/bin/activate"
python -m pip install --upgrade pip
python -m pip install -e ".[ui]"

if lsof -nP -iTCP:"${PORT}" -sTCP:LISTEN >/dev/null 2>&1; then
  echo "s-SNOM simulator is already running on port ${PORT}."
  open "${APP_URL}"
  exit 0
fi

echo
echo "Launching ${APP_URL}"
( sleep 2; open "${APP_URL}" ) &
python -m streamlit run app/streamlit_app.py --server.port "${PORT}" --server.headless true

