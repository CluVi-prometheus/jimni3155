#!/usr/bin/env bash
set -euo pipefail
exec bash scripts/run_amazon_stage2.sh "${1:-}" "${2:-}" 3
