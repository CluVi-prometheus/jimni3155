"""Single-epoch Amazon checkpoints. Publish only complete directories."""
import hashlib
import json
import os
import pickle
import random
import re
import shutil
import tempfile
import warnings
from pathlib import Path

import numpy as np
import torch

from .progressive import initialize_continued

LOGS = ("loss.jsonl", "attempts.jsonl", "oom_skipped.jsonl", "unrecovered.jsonl")
FILES = ("adapter_config.json", "adapter_model.safetensors", "training.pt", *LOGS)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def capture_rng():
    name, keys, pos, gauss, value = np.random.get_state()
    return dict(python=random.getstate(), numpy=(name, keys.tolist(), pos, gauss, value),
                torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all())


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if len(state["cuda"]) != torch.cuda.device_count():
        raise ValueError("CUDA device count differs from checkpoint")
    torch.cuda.set_rng_state_all(state["cuda"])


def validate_progress(progress, ids, step):
    order = progress["order"]
    cursor = progress["cursor"]
    done = progress["completed"]
    pending = [rid for rid, _, _ in progress["retry"]]
    accounted = done + pending + progress["failed"]
    if (progress["epoch"] != 1 or sorted(order) != sorted(ids)
            or not 0 <= cursor <= len(order) or len(done) != step
            or len(set(accounted)) != cursor or sorted(accounted) != sorted(order[:cursor])):
        raise ValueError("Checkpoint has missing, duplicated or out-of-order progress")


def checkpoint_entries(root):
    for path in root.glob("checkpoint-*"):
        match = re.fullmatch(r"checkpoint-([0-9]+)(?:-g([0-9]+))?", path.name)
        if match:
            yield int(match[1]), int(match[2] or 0), path


def save_checkpoint(root, model, optimizer, scheduler, identity, progress):
    step = len(progress["completed"])
    validate_progress(progress, identity["row_ids"], step)
    # Reserve names even for incomplete or corrupt generations.
    generation = 1 + max((g for n, g, _ in checkpoint_entries(root) if n == step), default=-1)
    suffix = f"-g{generation}" if generation else ""
    dest = root / f"checkpoint-{step}{suffix}"
    temp = Path(tempfile.mkdtemp(prefix=f".saving-{step}-", dir=root))
    rng = capture_rng()
    model.save_pretrained(temp)
    torch.save(dict(identity=identity, progress=progress, rng=rng,
                    parameters=[n for n, p in model.named_parameters() if p.requires_grad],
                    optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict()),
               temp / "training.pt")
    for name in LOGS:
        shutil.copyfile(root / name, temp / name)
    hashes = {name: digest(temp / name) for name in FILES}
    (temp / "manifest.json").write_text(json.dumps(hashes))
    os.rename(temp, dest)
    restore_rng(rng)
    print(f"Committed {dest}", flush=True)


def read_checkpoint(path, step):
    hashes = json.loads((path / "manifest.json").read_text())
    if not isinstance(hashes, dict) or any(
            not (path / n).is_file() or digest(path / n) != hashes.get(n) for n in FILES):
        raise ValueError("Incomplete or corrupt checkpoint")
    state = torch.load(path / "training.pt", map_location="cpu", weights_only=True)
    progress = state["progress"]
    validate_progress(progress, state["identity"]["row_ids"], step)
    if state["scheduler"]["last_epoch"] != step:
        raise ValueError("Scheduler and successful updates disagree")
    with (path / "loss.jsonl").open() as f:
        if [json.loads(line)["row_id"] for line in f] != progress["completed"]:
            raise ValueError("Checkpoint loss history differs from completed rows")
    return hashes, state


def latest_valid(root):
    for step, _, path in sorted(checkpoint_entries(root), reverse=True):
        if path.is_symlink() or not (path / "manifest.json").is_file():
            continue
        try:
            hashes, state = read_checkpoint(path, step)
        except (ValueError, KeyError, TypeError, EOFError, pickle.UnpicklingError,
                FileNotFoundError, RuntimeError) as exc:
            warnings.warn(f"Skipping corrupt checkpoint {path}: {exc}", RuntimeWarning)
            continue
        return path, hashes, state
    raise ValueError("No committed checkpoint found or all checkpoints corrupt")


def latest_checkpoint(root):
    return latest_valid(root)[0]


def restore_checkpoint(root, model, optimizer, scheduler, identity, language, merger):
    path, hashes, state = latest_valid(root)
    if state["identity"] != identity:
        raise ValueError("Checkpoint config, revisions, source SHA, prompt or dataset differ")
    if state["parameters"] != [n for n, p in model.named_parameters() if p.requires_grad]:
        raise ValueError("Optimizer parameter order changed")
    progress = state["progress"]
    initialize_continued(model, language, merger, path, hashes["adapter_model.safetensors"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    # Preserve the interrupted tail separately. Active logs follow the restored weights.
    archive = Path(tempfile.mkdtemp(prefix="interrupted-", dir=root))
    for name in LOGS:
        if (root / name).exists():
            (root / name).rename(archive / name)
        shutil.copyfile(path / name, root / name)
    restore_rng(state["rng"])
    print(f"Resumed {path}, previous logs in {archive}", flush=True)
    return progress
