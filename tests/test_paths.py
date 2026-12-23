from pathlib import Path
import pytest
import yaml
from cluvi.core.paths import repository_root, repo_path, resource, cache_root
from cluvi.core.common import load_config

@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for key in ("CLUVI_ROOT", "CLUVI_MODEL", "CLUVI_DATASET", "CLUVI_EVAL_CACHE"):
        monkeypatch.delenv(key, raising=False)

def test_other_cwd(monkeypatch, tmp_path):
    root = repository_root()
    monkeypatch.chdir(tmp_path)
    assert repo_path("configs/base.yaml") == root / "configs/base.yaml"
    assert resource("Qwen/Qwen2.5-VL-7B-Instruct") == "Qwen/Qwen2.5-VL-7B-Instruct"
    assert resource("./weights") == str(root / "weights")
    assert repo_path(tmp_path / "result") == tmp_path / "result"

def test_overrides(monkeypatch, tmp_path):
    monkeypatch.setenv("CLUVI_ROOT", str(tmp_path))
    assert repo_path("config.yaml") == tmp_path / "config.yaml"
    monkeypatch.setenv("CLUVI_EVAL_CACHE", "cache")
    assert cache_root() == tmp_path / "cache"
    monkeypatch.setenv("CLUVI_ROOT", "relative")
    with pytest.raises(ValueError): repository_root()

def test_configs_unchanged_without_override():
    for path in (repository_root() / "configs").rglob("*.yaml"):
        assert load_config(path) == yaml.safe_load(path.read_text())

def test_model_dataset_override(monkeypatch, tmp_path):
    config = repository_root() / "configs/base.yaml"
    original = load_config(config)
    monkeypatch.setenv("CLUVI_MODEL", "other/model")
    monkeypatch.setenv("CLUVI_DATASET", str(tmp_path / "dataset"))
    changed = load_config(config)
    assert changed["model"]["id"] == "other/model"
    assert changed["data"]["id"] == str(tmp_path / "dataset")
    changed["model"]["id"] = original["model"]["id"]
    changed["data"]["id"] = original["data"]["id"]
    assert changed == original
