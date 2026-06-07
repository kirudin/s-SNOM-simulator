#!/bin/zsh

set -e

SCRIPT_DIR="${0:A:h}"
cd "$SCRIPT_DIR"

PORT="${SSNOM_PORT:-8501}"
APP_URL="http://localhost:${PORT}/?view=simulator"

if lsof -nP -iTCP:"${PORT}" -sTCP:LISTEN >/dev/null 2>&1; then
  echo "s-SNOM simulator is already running on port ${PORT}."
  echo "Opening ${APP_URL}"
  open "${APP_URL}"
  exit 0
fi

PYTHON_BIN="${PYTHON:-}"
if [[ -z "${PYTHON_BIN}" ]]; then
  if command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python3)"
  elif command -v python >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python)"
  else
    echo "Python was not found. Install Python or set the PYTHON environment variable."
    read "?Press Return to close..."
    exit 1
  fi
fi

echo "Starting s-SNOM simulator..."
echo "Project: ${SCRIPT_DIR}"
echo "URL: ${APP_URL}"
echo

( sleep 2; open "${APP_URL}" ) &
exec "${PYTHON_BIN}" -m streamlit run app/streamlit_app.py --server.port "${PORT}" --server.headless true
