"""CPU-only Amazon split and V1-Adaptive initialization checks. No forward pass."""
import argparse
import sys
from pathlib import Path

import torch
from transformers import AutoConfig, Qwen2_5_VLForConditionalGeneration

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cluvi.core.common import dump_json, load_config
from cluvi.core.paths import repo_path
from cluvi.data.dataset import class_counts, load_split, open_images
from cluvi.training.train import attach_adapters
from cluvi.training.progressive import initialize_continued


def check_initial(cfg):
    # Only allocate real storage for LoRA layers. Never load the backbone weights.
    m, tc = cfg["model"], cfg["training"]
    config = AutoConfig.from_pretrained(m["id"], revision=m["revision"])
    with torch.device("meta"):
        base = Qwen2_5_VLForConditionalGeneration(config)
        model, language, merger = attach_adapters(base, tc)
    for name, module in model.named_modules():
        if name.endswith((".lora_A.default", ".lora_B.default")):
            module.to_empty(device="cpu")
    return initialize_continued(model, language, merger, repo_path(tc["initial_adapter"]),
                                tc["initial_sha256"])


def screen_lengths(cfg, rows, images):
    """Screen all prompts cheaply, then run the real collator for borderline rows."""
    from cluvi.models.qwen25_vl import build_processor
    from cluvi.prompts.builder import messages, target
    from cluvi.training.train import ComplaintDataset, VisionCollator

    proc = build_processor(cfg)
    limit = cfg["training"]["max_length"]
    side = proc.image_processor.patch_size * proc.image_processor.merge_size
    budget = cfg["model"]["max_pixels"] // side**2
    data = ComplaintDataset(images, cfg["model"]["max_images"])
    collate = VisionCollator(proc, limit)
    largest = checked = 0
    for i, row in enumerate(rows):
        count = len(row["image_files"])
        prompt = proc.apply_chat_template(messages(row, [None] * count), tokenize=False,
                                          add_generation_prompt=True, add_vision_id=True)
        tokens = len(proc.tokenizer(prompt, truncation=False)["input_ids"])
        # Reserve the full visual budget and one token per answer byte plus
        # slack for the assistant terminator and changes in coordinate digits.
        answer = target(row, [(side, side)] * count)
        estimate = tokens + count * budget + len(answer.encode()) + 64 + 20 * len(row["boxes"] or [])
        largest = max(largest, estimate)
        if estimate >= limit:
            collate([data[i]])
            checked += 1
    return dict(screened=len(rows), largest_estimate=largest, checked_with_images=checked)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/amazon_v2_continued.yaml")
    parser.add_argument("--out", required=True)
    parser.add_argument("--text-only", action="store_true", help="Skip image split checks")
    args = parser.parse_args()
    cfg = load_config(args.config)
    out = repo_path(args.out)
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(1)
    report = {"config": cfg, "initial_adapter": check_initial(cfg), "text_only": args.text_only}
    print(report["initial_adapter"])
    for split in ("train", "validation"):
        rows = load_split(cfg, split, text_only=True)
        if not args.text_only:
            images = load_split(cfg, split)
            for field in ("row_id", "claude_unsure", "group6", "group5", "defect"):
                if list(images[field]) != list(rows[field]):
                    raise ValueError(f"{split}: image and text_only differ on {field}")
            open_images(images[0], cfg["model"]["max_images"])
            if split == "train":
                report["length_screen"] = screen_lengths(cfg, rows, images)
                print(report["length_screen"])
        sure = sum(flag is False for flag in rows["claude_unsure"])
        report[split] = {"n": len(rows), "sure": sure, "row_ids": list(rows["row_id"]),
                         "class_counts": class_counts(rows)}
        print(split, len(rows), "sure", sure)
    if set(report["train"]["row_ids"]) & set(report["validation"]["row_ids"]):
        raise ValueError("Training and validation IDs overlap")
    dump_json(out, report)


if __name__ == "__main__":
    main()
