#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "[B0] Validation started"
cluvi-predict \
  --split validation \
  --out outputs/preds/b0_val.jsonl

echo "[B0] Validation completed"

echo "[B0] Test started"
cluvi-predict \
  --split test \
  --out outputs/preds/b0_test.jsonl

echo "[B0] Test completed"
