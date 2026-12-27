#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if (( $# > 1 )); then echo "Usage: $0 [destination]" >&2; exit 2; fi
dest="${1:-outputs/releases/amazon-stage3}"
[[ "$dest" = /* ]] || dest="$root/$dest"
"${PYTHON_BIN:-python}" - "$dest" <<'PY'
import ctypes
import hashlib
import os
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import hf_hub_download

repo = "CluVi-prometheus/cluvi-qwen2.5-vl-7b-amazon"
revision = "3c2bdb24185fe27cd006df8f8c1ae4b9d0f94a5e"
expected = {
    "adapter_config.json": "d4dd4d5dd42df2fe8a31eef4e872da933d7f5cd2d9ca61f4a97976c0a2f95d4e",
    "adapter_model.safetensors": "fc3f175e941c312043631c05be1e7d3e2d44866d7b757a8db538163706548a0e",
}
dest = Path(sys.argv[1])
if dest.exists() or dest.is_symlink():
    sys.exit(f"Refusing to overwrite {dest}")
dest.parent.mkdir(parents=True, exist_ok=True)
with TemporaryDirectory(dir=dest.parent) as tmp:
    staging = Path(tmp) / "release"
    staging.mkdir()
    for name, digest in expected.items():
        source = hf_hub_download(repo_id=repo, filename=name, revision=revision, token=True)
        target = staging / name
        shutil.copyfile(source, target)
        with target.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                sys.exit(f"SHA-256 mismatch for {name}")
    # Linux renameat2 checks destination absence in the same operation as publication.
    rename = ctypes.CDLL(None, use_errno=True).renameat2
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    AT_FDCWD, RENAME_NOREPLACE = -100, 1
    if rename(AT_FDCWD, os.fsencode(staging), AT_FDCWD, os.fsencode(dest), RENAME_NOREPLACE):
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), dest)
print(f"Verified Amazon Stage 3 adapter at {dest}")
PY
