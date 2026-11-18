#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3.11}"
VENV_DIR="${VENV_DIR:-$ROOT/.venv}"
[[ "$VENV_DIR" = /* ]] || VENV_DIR="$ROOT/$VENV_DIR"
if [[ -e "$VENV_DIR" ]]; then
  echo "Refusing to modify existing environment: $VENV_DIR" >&2
  exit 1
fi
"$PYTHON_BIN" -c 'import sys; assert sys.version_info[:2] == (3,11), "Python 3.11 required"'
"$PYTHON_BIN" -m venv "$VENV_DIR"
"$VENV_DIR/bin/python" -m pip install -r "$ROOT/requirements-lock.txt"
"$VENV_DIR/bin/python" -m pip install --no-deps --no-build-isolation -e "$ROOT"
"$VENV_DIR/bin/python" -m pip check
printf 'Environment ready. Activate with: source "%s/bin/activate"
' "$VENV_DIR"
