from ..core.paths import repo_path, resource, cache_root
import os
import argparse
import json
import time
from pathlib import Path

from PIL import Image

import torch
from peft import PeftModel
from transformers import StoppingCriteria, StoppingCriteriaList
from ..prompts.builder import PROMPT
from ..core.coordinates import image_sizes, normalized_boxes
from qwen_vl_utils import process_vision_info

from ..core.common import dump_json, fingerprint, json_object, load_config, normalize_prediction
from ..data.dataset import load_split, open_images
from ..models.qwen25_vl import build_model, build_processor
from ..prompts.builder import messages


class FirstTokenTimer(StoppingCriteria):
    def __init__(self, start, device):
        self.start = start
        self.device = device
        self.ms = None

    def __call__(self, input_ids, scores, **kwargs):
        if self.ms is None:
            torch.cuda.synchronize(self.device)
            self.ms = (time.perf_counter() - self.start) * 1000
        return torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--adapter", default=os.environ.get("CLUVI_ADAPTER"))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--method", choices=["full", "hawk", "random"], default="full")
    parser.add_argument("--keep-ratio", type=float, default=1.0)
    parser.add_argument("--cached-data", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--confidence", action="store_true")
    parser.add_argument("--vcd-alpha", type=float, default=None)
    parser.add_argument("--vcd-beta", type=float, default=0.1)
    parser.add_argument("--vcd-distortion", choices=["blur", "noise"], default="blur")
    parser.add_argument("--vcd-strength", type=float, default=0.05)
    args = parser.parse_args()

    if args.vcd_alpha is not None:
        if args.method != "full":
            parser.error("VCD requires full inference")
        if args.vcd_alpha < 0:
            parser.error("VCD alpha must be nonnegative")
        if not 0 < args.vcd_beta <= 1:
            parser.error("VCD beta must be in (0, 1]")

    if args.confidence and args.method != "full":
        parser.error("Confidence experiment requires full inference")

    if not 0 < args.keep_ratio <= 1:
        parser.error("--keep-ratio must be in (0, 1]")
    if args.method == "full" and args.keep_ratio != 1:
        parser.error("Full inference requires keep-ratio=1")

    cfg = load_config(args.config)
    cache_dir = cache_root() / args.split

    if args.cached_data and cfg["data"].get("explicit_splits"):
        parser.error("Explicit splits require the configured dataset, not the CESAMARD cache")
    if args.cached_data:
        with (cache_dir / "records.jsonl").open() as reader:
            dataset = [
                json.loads(line)
                for line in reader
                if line.strip()
            ]
        if args.limit is not None:
            dataset = dataset[:args.limit]
    else:
        dataset = load_split(cfg, args.split)
        if args.limit is not None:
            dataset = dataset.select(range(min(args.limit, len(dataset))))
    model = build_model(cfg)
    if args.adapter:
        model = PeftModel.from_pretrained(model, resource(args.adapter))
    model.eval()
    processor = build_processor(cfg)

    optimizer = None
    if args.method == "hawk":
        from ..optimization.hawk import HawkOptimizer
        optimizer = HawkOptimizer(model, args.keep_ratio)
    elif args.method == "random":
        from ..optimization.random import RandomOptimizer
        optimizer = RandomOptimizer(model, args.keep_ratio, args.seed)

    name = "adapter" if args.adapter else "base"
    name += f"_{args.method}_{args.keep_ratio:g}"
    if args.method == "random":
        name += f"_seed{args.seed}"
    if args.limit is not None:
        name += f"_limit{args.limit}"
    output = repo_path(args.out or f"outputs/preds/{name}_{args.split}.jsonl")
    output.parent.mkdir(parents=True, exist_ok=True)
    metadata = {"config": cfg, "config_hash": fingerprint(cfg), "adapter": args.adapter,
                "split": args.split, "samples": len(dataset)}
    if output.exists() or output.with_suffix(".config.json").exists():
        print(f"Resuming existing output: {output}", flush=True)
    metadata.update(prompt=PROMPT.name, prompt_hash=fingerprint(PROMPT.read_text()),
                    row_ids=[row["row_id"] for row in dataset],
                    warmup_samples=2,
                    method=args.method,
                    keep_ratio=args.keep_ratio,
                    cached_data=args.cached_data,
                    latency_definition="E2E: image preparation through parsed prediction; prefill: GPU input ready through first generated token",
                    peak_vram_definition="torch.cuda.max_memory_allocated, decimal GB",
                    token_definition="original image placeholders and retained decoder visual tokens")
    if model.device.type != "cuda":
        raise RuntimeError("GPU required for benchmark")
    if args.method == "random":
        metadata["seed"] = args.seed

    if args.confidence:
        metadata["confidence"] = True

    if args.vcd_alpha is not None:
        metadata["vcd"] = {
            "alpha": args.vcd_alpha,
            "beta": args.vcd_beta,
            "distortion": args.vcd_distortion,
            "strength": args.vcd_strength,
            "seed": args.seed,
        }

    config_path = output.with_suffix(".config.json")
    if output.exists():
        if not config_path.exists():
            raise RuntimeError("Existing predictions have no metadata")
        previous = json.loads(config_path.read_text())
        if json.dumps(previous, sort_keys=True) != json.dumps(metadata, sort_keys=True):
            raise RuntimeError("Configuration changed; use a new output path")

    dump_json(config_path, metadata)

    def infer(row):
        torch.cuda.synchronize(model.device)
        torch.cuda.reset_peak_memory_stats(model.device)
        e2e_start = time.perf_counter()
        if args.cached_data:
            row = dict(row)
            decoded = []

            for image_path in row["images"][:cfg["model"]["max_images"]]:
                with Image.open(cache_dir / image_path) as image:
                    decoded.append(image.copy())

            row["images"] = decoded

        images = open_images(row, cfg["model"]["max_images"])
        msg = messages(row, images)
        text = processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, add_vision_id=True)
        image_inputs, video_inputs = process_vision_info(msg)
        inputs = processor(text=[text], images=image_inputs, videos=video_inputs,
                           padding=True, return_tensors="pt").to(model.device)
        image_id = processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
        visual = int((inputs["input_ids"] == image_id).sum().item())
        if visual <= 0:
            raise ValueError("Expected nonzero visual token count")
        generation_inputs = inputs
        vcd = None
        generation_kwargs = {}

        if args.vcd_alpha is not None:
            from transformers import LogitsProcessorList
            from ..optimization.vcd import VCDProcessor, combine_inputs
            from ..optimization.perturbation import perturb_images

            distorted_images = perturb_images(
                images,
                row["row_id"],
                args.vcd_distortion,
                args.vcd_strength,
                args.seed,
            )

            distorted_msg = messages(row, distorted_images)

            distorted_text = processor.apply_chat_template(
                distorted_msg,
                tokenize=False,
                add_generation_prompt=True,
                add_vision_id=True,
            )

            if distorted_text != text:
                raise RuntimeError("VCD branch prompts differ")

            distorted_image_inputs, distorted_video_inputs = (
                process_vision_info(distorted_msg)
            )

            distorted_inputs = processor(
                text=[distorted_text],
                images=distorted_image_inputs,
                videos=distorted_video_inputs,
                padding=True,
                return_tensors="pt",
            ).to(model.device)

            generation_inputs = combine_inputs(
                inputs, distorted_inputs
            )

            vcd = VCDProcessor(
                alpha=args.vcd_alpha,
                beta=args.vcd_beta,
            )

            generation_kwargs["logits_processor"] = (
                LogitsProcessorList([vcd])
            )

        torch.cuda.synchronize(model.device)
        start = time.perf_counter()
        timer = FirstTokenTimer(start, model.device)

        if args.method == "random":
            optimizer.prepare(row["row_id"])
        elif optimizer is not None:
            optimizer.prepare()
        with torch.inference_mode():
            generated = model.generate(**generation_inputs, **generation_kwargs, max_new_tokens=cfg["model"]["max_new_tokens"],
                                       do_sample=False, use_cache=True,
                                       return_dict_in_generate=args.confidence,
                                       output_scores=args.confidence,
                                       stopping_criteria=StoppingCriteriaList([timer]))
        torch.cuda.synchronize(model.device)
        generation_scores = None

        if args.confidence:
            generation_scores = generated.scores
            generated = generated.sequences

        if vcd is not None:
            if not torch.equal(generated[0], generated[1]):
                raise RuntimeError("VCD branch outputs differ")
            generated = generated[:1]

        input_tokens = int(inputs["input_ids"].shape[1])
        kept_visual = visual
        prompt_tokens = input_tokens
        pruning = None

        if optimizer is not None:
            pruning = optimizer.stats(input_tokens, visual)
            kept_visual = pruning["kept_visual_tokens"]
            prompt_tokens = pruning["kept_total_tokens"]

        completion = generated[:, prompt_tokens:]

        if completion.shape[1] == 0:
            raise RuntimeError("Generation returned no completion tokens")

        if completion.shape[1] > cfg["model"]["max_new_tokens"]:
            raise RuntimeError("Invalid completion length after prompt slicing")
        raw = processor.batch_decode(completion, skip_special_tokens=True)[0]
        sizes = image_sizes(inputs, processor)
        obj = json_object(raw)
        pred = normalize_prediction(obj, row.get("domain"))
        boxes = normalized_boxes(pred["boxes"], sizes)
        box_issues = [f"invalid_box:{i}" for i, b in enumerate(boxes) if b is None]
        valid = [b for b in boxes if b is not None]
        if pred["visibility"] != "localized":
            if boxes:
                box_issues.append("boxes_for_nonlocalized")
            valid = []
        elif not boxes or boxes[0] is None:
            # Do not promote a secondary box when the representative box is invalid.
            box_issues.append("missing_or_invalid_representative")
            valid = []
        elif len(boxes) > 3 or len({b["image_index"] for b in valid}) > 1:
            box_issues.append("invalid_box_set")
            valid = []
        pred["boxes"] = valid

        confidence = None

        if args.confidence:
            from ..optimization.confidence import field_confidence

            confidence = field_confidence(
                processor.tokenizer,
                completion[0],
                generation_scores,
            )
        torch.cuda.synchronize(model.device)
        return {"row_id": row["row_id"], "defect_split": row.get("defect_split", args.split),
                "split": args.split, "prediction": pred, "raw": raw,
                "box_issues": box_issues,
                "image_count": len(images), "image_sizes": sizes, "json_valid": obj is not None, "visual_tokens_input": visual,
                "visual_tokens_kept": kept_visual,
                "hawk_pruning": pruning,
                "confidence": confidence,
                "vcd": vcd.stats() if vcd is not None else None,
                "output_tokens": int(completion.shape[1]),
                "prefill_ms": timer.ms,
                "e2e_ms": (time.perf_counter() - e2e_start) * 1000,
                "peak_vram_gb": torch.cuda.max_memory_allocated(model.device) / 1e9}

    for i in range(min(2, len(dataset))):
        infer(dataset[i])
    completed = set()

    if output.exists():
        with output.open("r", encoding="utf-8") as reader:
            for line in reader:
                if line.strip():
                    completed.add(str(json.loads(line)["row_id"]))

    print(f"Resuming: {len(completed)}/{len(dataset)} completed", flush=True)

    with output.open("a", encoding="utf-8") as writer:
        for row in dataset:
            row_id = str(row["row_id"])

            if row_id in completed:
                continue

            record = infer(row)
            writer.write(json.dumps(record, ensure_ascii=False) + "\n")
            writer.flush()
            completed.add(row_id)
            print(f"{row_id} {record['e2e_ms']:.0f}ms", flush=True)

    print(f"Saved {output}")


if __name__ == "__main__":
    main()
