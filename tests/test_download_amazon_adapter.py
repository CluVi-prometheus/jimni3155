import hashlib
import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize("case", ["success", "corrupt", "existing", "dangling", "auth",
                                  "download_failure", "race", "interrupt"])
def test_download(tmp_path, case):
    source = Path(__file__).resolve().parents[1] / "scripts/download_amazon_adapter.sh"
    script = tmp_path / "download.sh"
    code = source.read_text()
    for name, digest in {
        "adapter_model.safetensors": "fc3f175e941c312043631c05be1e7d3e2d44866d7b757a8db538163706548a0e",
        "adapter_config.json": "d4dd4d5dd42df2fe8a31eef4e872da933d7f5cd2d9ca61f4a97976c0a2f95d4e",
    }.items():
        assert digest in code
        code = code.replace(digest, hashlib.sha256(name.encode()).hexdigest())
    script.write_text(code)
    (tmp_path / "huggingface_hub.py").write_text("""
import os
from pathlib import Path
def hf_hub_download(*, repo_id, filename, revision, token):
    assert token is True
    assert repo_id == 'CluVi-prometheus/cluvi-qwen2.5-vl-7b-amazon'
    assert revision == '3c2bdb24185fe27cd006df8f8c1ae4b9d0f94a5e'
    if os.environ['CASE'] == 'auth':
        raise PermissionError()
    if filename.endswith('.safetensors'):
        if os.environ['CASE'] == 'download_failure':
            raise OSError('network interrupted')
        if os.environ['CASE'] == 'race':
            Path('adapter').mkdir()
        if os.environ['CASE'] == 'interrupt':
            import ctypes
            def interrupt(*args):
                assert {p.name for p in Path(os.fsdecode(args[1])).iterdir()} == {
                    'adapter_model.safetensors', 'adapter_config.json'}
                raise KeyboardInterrupt
            ctypes.CDLL = lambda *a, **kw: type('Lib', (), {'renameat2': staticmethod(interrupt)})()
    path = Path(filename)
    bad = os.environ['CASE'] == 'corrupt' and filename.endswith('.safetensors')
    path.write_text('bad' if bad else filename)
    return path
""")
    dest = tmp_path / "adapter"
    if case == "existing":
        dest.mkdir()
        (dest / "marker").write_text("original")
    if case == "dangling":
        dest.symlink_to(tmp_path / "missing")
    result = subprocess.run(
        ["bash", str(script), str(dest)], cwd=tmp_path, capture_output=True,
        env=dict(os.environ, CASE=case, PYTHON_BIN=sys.executable, PYTHONPATH=str(tmp_path)),
    )
    assert (result.returncode == 0) == (case == "success"), result.stderr
    if case == "interrupt":
        assert b"KeyboardInterrupt" in result.stderr
    if case == "success":
        assert {p.name for p in dest.iterdir()} == {"adapter_model.safetensors", "adapter_config.json"}
        assert all(p.read_text() == p.name for p in dest.iterdir())
    elif case == "existing":
        assert (dest / "marker").read_text() == "original"
    elif case == "race":
        assert dest.is_dir() and not list(dest.iterdir())
    elif case == "dangling":
        assert dest.is_symlink() and not dest.exists()
    else:
        assert not dest.exists()
