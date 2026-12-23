# Resolve project resources independently of the caller's working directory.
import sys as _sys
from pathlib import Path as _BootstrapPath
_sys.path.insert(0, str(_BootstrapPath(__file__).resolve().parents[1] / "src"))
from cluvi.core.paths import repo_path, cache_root, resource

import argparse
import runpy
import sys

import cluvi.prompts.builder as builder

from cluvi.optimization.perturbation import perturb_images


parser = argparse.ArgumentParser(add_help=False)

parser.add_argument(
    "--perturbation",
    choices=["original", "blur", "noise"],
    required=True,
)

parser.add_argument("--strength", type=float, default=0)
parser.add_argument("--perturbation-seed", type=int, default=42)

args, remaining = parser.parse_known_args()

original_messages = builder.messages


def patched_messages(row, images, answer=None):
    images = perturb_images(
        images,
        row["row_id"],
        args.perturbation,
        args.strength,
        args.perturbation_seed,
    )

    return original_messages(row, images, answer)


builder.messages = patched_messages

print(
    f"Perturbation: {args.perturbation} | "
    f"Strength: {args.strength} | "
    f"Seed: {args.perturbation_seed}",
    flush=True,
)

sys.argv = ["cluvi-predict", *remaining]

runpy.run_module(
    "cluvi.inference.predict",
    run_name="__main__",
)
