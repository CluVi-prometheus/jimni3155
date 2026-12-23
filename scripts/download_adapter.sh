#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
DEST="${1:-$ROOT/outputs/adapters/qlora-v11-retry/epoch-3}"
[[ "$DEST" = /* ]] || DEST="$ROOT/$DEST"
"$PYTHON_BIN" - "$DEST" <<'PYTHON'
from pathlib import Path
from huggingface_hub import snapshot_download
import hashlib,sys
p=Path(sys.argv[1]).resolve()
if p.exists():
    raise SystemExit("Refusing to overwrite existing destination")
snapshot_download(repo_id="CluVi-prometheus/cluvi-qwen2.5-vl-7b-qlora", revision="2791364287edea361a6ba932c1342e7c2f1c0db8", local_dir=str(p))
h=hashlib.sha256()
with (p/"adapter_model.safetensors").open("rb") as f:
    for chunk in iter(lambda:f.read(1024*1024),b""): h.update(chunk)
if h.hexdigest() != "74af8ca602c093a0eb6aafe4fee00c517781eaa836e35e36afee4aa8d6d3e5f0":
    raise SystemExit("Adapter SHA256 mismatch; do not use this download")
print("Verified pinned adapter weights")
PYTHON
