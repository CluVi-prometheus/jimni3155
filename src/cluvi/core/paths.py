"""Repository-relative resources; external Hub IDs remain identifiers."""
import os
from pathlib import Path

def repository_root():
    override = os.environ.get("CLUVI_ROOT")
    if override:
        root = Path(override).expanduser()
        if not root.is_absolute():
            raise ValueError("CLUVI_ROOT must be absolute")
        return root
    root = Path(__file__).resolve().parents[3]
    if not (root / "pyproject.toml").is_file():
        raise RuntimeError("Use a source checkout or set CLUVI_ROOT")
    return root

def repo_path(value):
    path = Path(value).expanduser()
    return path if path.is_absolute() else repository_root() / path

def resource(value):
    """Resolve explicit local paths without converting owner/repo Hub IDs."""
    value = str(value)
    if value.startswith(("/", "~", "./", "../", "outputs/", "data/")):
        return str(repo_path(value))
    return value

def cache_root():
    return repo_path(os.environ.get("CLUVI_EVAL_CACHE", "data/eval_cache"))
