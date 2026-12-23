#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
 : "${HAWK_ROOT:?Set HAWK_ROOT to an external HAWK checkout}"
HAWK_ROOT="$(cd "$HAWK_ROOT" && pwd)"
if [[ "${1:-}" != -* && -f "$1" ]]; then
  SCRIPT_PATH="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
  shift
  set -- "$SCRIPT_PATH" "$@"
fi
cd "$ROOT"

export PYTHONPATH="$ROOT/.runtime/hawk-deps:$HAWK_ROOT/.runtime/python:$HAWK_ROOT/src:$ROOT/src"

exec python "$@"
