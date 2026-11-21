import os
# Resolve project resources independently of the caller's working directory.
import sys as _sys
from pathlib import Path as _BootstrapPath
_sys.path.insert(0, str(_BootstrapPath(__file__).resolve().parents[1] / "src"))
from cluvi.core.paths import repo_path, cache_root, resource

import argparse
import json
import time
from pathlib import Path

import torch
from peft import PeftModel
from qwen_vl_utils import process_vision_info

from cluvi.core.common import load_config
from cluvi.data.dataset import (
    load_data,
    selected_rows,
    open_images,
)
from cluvi.models.qwen25_vl import (
    build_model,
    build_processor,
)
from cluvi.prompts.builder import messages
from cluvi.optimization.candidate_scoring import (
    build_candidates,
    score_candidates,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--out",
        default="outputs/preds/candidate_validation.jsonl",
    )
    parser.add_argument("--adapter", default=os.environ.get("CLUVI_ADAPTER", "outputs/adapters/qlora-v11-retry/epoch-3"))
    parser.add_argument("--baseline", default="outputs/preds/qlora_confidence_validation.jsonl")
    args = parser.parse_args()

    cfg = load_config("configs/qlora_v11.yaml")

    dataset = selected_rows(
        load_data(cfg),
        "validation",
        cfg,
    )

    if args.limit is not None:
        dataset = dataset.select(
            range(min(args.limit, len(dataset)))
        )

    baseline_path = repo_path(
        args.baseline
    )

    baseline = {
        str(r["row_id"]): r
        for r in map(
            json.loads,
            baseline_path.read_text().splitlines(),
        )
    }

    output = repo_path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)

    completed = set()

    if output.exists():
        completed = {
            str(r["row_id"])
            for r in map(
                json.loads,
                output.read_text().splitlines(),
            )
        }

    model = build_model(cfg)
    model = PeftModel.from_pretrained(
        model,
        resource(args.adapter),
    )
    model.eval()

    processor = build_processor(cfg)

    candidates, shared = build_candidates(
        processor.tokenizer
    )

    print("Candidates:", len(candidates))
    print("Shared prefix tokens:", shared)

    with output.open("a") as writer:
        for row in dataset:
            row_id = str(row["row_id"])

            if row_id in completed:
                continue

            start = time.perf_counter()

            images = open_images(
                row,
                cfg["model"]["max_images"],
            )

            msg = messages(row, images)

            text = processor.apply_chat_template(
                msg,
                tokenize=False,
                add_generation_prompt=True,
                add_vision_id=True,
            )

            image_inputs, video_inputs = process_vision_info(msg)

            inputs = processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            ).to(model.device)

            scores = score_candidates(
                model,
                inputs,
                candidates,
                shared,
            )

            best_sum = scores[0]

            best_mean = max(
                scores,
                key=lambda x: x["mean_logprob"],
            )

            original = baseline[row_id]["prediction"]

            torch.cuda.synchronize(model.device)

            record = {
                "row_id": row["row_id"],
                "baseline_prediction": original,
                "candidate_sum": best_sum,
                "candidate_mean": best_mean,
                "candidate_scores": scores,
                "candidate_margin": (
                    scores[0]["sum_logprob"]
                    - scores[1]["sum_logprob"]
                ),
                "scoring_ms": (
                    time.perf_counter() - start
                ) * 1000,
            }

            writer.write(
                json.dumps(record, ensure_ascii=False)
                + "\n"
            )
            writer.flush()

            print(
                f"{row_id} | "
                f"{original['defect']} -> "
                f"{best_sum['defect']} | "
                f"margin={record['candidate_margin']:.3f} | "
                f"{record['scoring_ms']:.0f}ms",
                flush=True,
            )

            del inputs

    print("Saved:", output)


if __name__ == "__main__":
    main()
