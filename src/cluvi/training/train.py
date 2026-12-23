from ..core.paths import repo_path, resource, cache_root
import os
import argparse
import json
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from qwen_vl_utils import process_vision_info
from torch.utils.data import DataLoader, Dataset
from transformers import get_linear_schedule_with_warmup

from ..core.common import dump_json, fingerprint, load_config
from ..data.dataset import load_data, open_images, selected_rows
from ..models.qwen25_vl import build_model, build_processor
from ..prompts.builder import messages, target, PROMPT
from ..core.coordinates import image_sizes


class ComplaintDataset(Dataset):
    def __init__(self, dataset, max_images):
        self.dataset = dataset
        self.max_images = max_images

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        row = self.dataset[index]
        return row, open_images(row, self.max_images)


class VisionCollator:
    def __init__(self, processor, max_length):
        self.processor = processor
        self.max_length = max_length

    def __call__(self, examples):
        if len(examples) != 1:
            raise ValueError("Use batch_size=1 for multimodal SFT")
        row, images = examples[0]
        msg = messages(row, images)
        prompt = self.processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, add_vision_id=True)
        vision, _ = process_vision_info(msg)
        encoded = self.processor(text=[prompt], images=vision, return_tensors="pt")
        answer = target(row, image_sizes(encoded, self.processor))
        full = messages(row, images, answer)
        text = self.processor.apply_chat_template(full, tokenize=False, add_generation_prompt=False, add_vision_id=True)
        batch = self.processor(text=[text], images=vision, return_tensors="pt")
        length = encoded["input_ids"].shape[1]
        ids = batch["input_ids"]
        if ids.shape[1] > self.max_length:
            raise ValueError(f"row {row['row_id']} exceeds max_length; no truncation")
        if not torch.equal(ids[:, :length], encoded["input_ids"]):
            raise ValueError("Prompt is not an exact prefix of supervised sequence")
        labels = ids.clone()
        labels[:, :length] = -100
        if "attention_mask" in batch:
            labels[batch["attention_mask"] == 0] = -100
        if not (labels != -100).any():
            raise ValueError("No supervised tokens")
        batch["labels"] = labels
        batch["row_id"] = row["row_id"]
        return batch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    tc = cfg["training"]
    processor = build_processor(cfg)
    dataset = selected_rows(load_data(cfg), "train", cfg)
    if args.limit is not None:
        dataset = dataset.select(range(min(args.limit, len(dataset))))
    torch.manual_seed(cfg["data"]["seed"])

    model = build_model(cfg, training=True)
    if cfg["model"]["quantization"] == "4bit":
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    # Restrict the first experiment to language-model projections; keep vision encoder fixed.
    modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    names = [name for name, module in model.named_modules()
             if name.split(".")[-1] in modules and "visual" not in name.split(".")
             and "vision_tower" not in name.split(".")]
    if not names:
        raise RuntimeError("No language projections found")
    peft_cfg = LoraConfig(r=tc["lora_r"], lora_alpha=tc["lora_alpha"],
                          lora_dropout=tc["lora_dropout"], bias="none",
                          task_type="CAUSAL_LM", target_modules=names)
    model = get_peft_model(model, peft_cfg)
    model.print_trainable_parameters()
    model.train()
    collator = VisionCollator(processor, tc["max_length"])
    loader = DataLoader(ComplaintDataset(dataset, cfg["model"]["max_images"]),
                        batch_size=tc["batch_size"], shuffle=True, collate_fn=collator)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=tc["learning_rate"])
    accumulation = tc["grad_accum"]
    planned = ((len(loader) + accumulation - 1) // accumulation) * tc["epochs"]
    max_steps = args.max_steps if args.max_steps is not None else tc["max_steps"]
    total = min(planned, max_steps) if max_steps > 0 else planned
    scheduler = get_linear_schedule_with_warmup(optimizer, max(1, total // 20), total)
    output = repo_path(tc["output_dir"])
    output.mkdir(parents=True, exist_ok=False)
    dump_json(output / "run_config.json", {"config": cfg, "config_hash": fingerprint(cfg),
                                           "train_rows": len(dataset), "row_ids": list(dataset["row_id"]), "prompt_hash": fingerprint(PROMPT.read_text()), "planned_steps": total})
    import gc
    from collections import Counter

    if accumulation != 1 or tc["batch_size"] != 1:
        raise ValueError("OOM retry requires batch_size=1 and grad_accum=1")

    step = 0
    row_index = {
        row_id: i
        for i, row_id in enumerate(dataset["row_id"])
    }

    def train_one(batch):
        batch = {
            k: v.to(model.device)
            for k, v in batch.items()
            if k != "row_id"
        }

        labels = batch.pop("labels")
        positions = torch.where(labels[0, 1:] != -100)[0]
        targets = labels[0, positions + 1]

        with torch.autocast("cuda", dtype=torch.bfloat16):
            result = model(
                **batch,
                logits_to_keep=positions,
                use_cache=False,
            )

        loss = torch.nn.functional.cross_entropy(
            result.logits[0].float(),
            targets,
        )

        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss")

        loss.backward()
        return float(loss.detach())

    def attempt(batch):
        optimizer.zero_grad(set_to_none=True)

        try:
            return train_one(batch)
        except torch.cuda.OutOfMemoryError:
            pass

        optimizer.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()
        return None

    log_file = output / "loss.jsonl"
    oom_file = output / "oom_skipped.jsonl"

    with log_file.open("w") as log, oom_file.open("w") as oom_log:
        for epoch in range(tc["epochs"]):
            retry = []
            counts = Counter()

            def process(batch, stage):
                nonlocal step

                row_id = batch["row_id"]
                value = attempt(batch)

                if value is None:
                    counts[stage + "_oom"] += 1

                    record = {
                        "epoch": epoch + 1,
                        "row_id": row_id,
                        "stage": stage,
                        "event": "oom",
                    }

                    oom_log.write(json.dumps(record) + "\n")
                    oom_log.flush()

                    print(f"[OOM] {stage} row={row_id}", flush=True)
                    return False

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

                step += 1
                counts[stage + "_success"] += 1

                record = {
                    "step": step,
                    "epoch": epoch + 1,
                    "row_id": row_id,
                    "stage": stage,
                    "loss": value,
                }

                log.write(json.dumps(record) + "\n")
                log.flush()

                if step % tc["logging_steps"] == 0:
                    print(record, flush=True)

                if step % tc["save_steps"] == 0:
                    model.save_pretrained(
                        output / f"checkpoint-{step}"
                    )

                return True

            for batch in loader:
                if step >= total:
                    break

                row_id = batch["row_id"]

                if not process(batch, "main"):
                    retry.append(row_id)

            if retry and step < total:
                print(
                    f"[RETRY] Epoch {epoch + 1}: {len(retry)} samples",
                    flush=True,
                )

                for row_id in retry:
                    if step >= total:
                        break

                    item = loader.dataset[row_index[row_id]]
                    batch = collator([item])
                    process(batch, "retry")

            summary = {
                "epoch": epoch + 1,
                "successful_updates": (
                    counts["main_success"] + counts["retry_success"]
                ),
                "initial_oom": counts["main_oom"],
                "recovered": counts["retry_success"],
                "retry_failed": counts["retry_oom"],
                "retry_unattempted": (
                    len(retry)
                    - counts["retry_success"]
                    - counts["retry_oom"]
                ),
                "total_steps": step,
            }

            print(summary, flush=True)

            dump_json(
                output / f"epoch-{epoch + 1}-summary.json",
                summary,
            )

            if summary["successful_updates"] > 0:
                model.save_pretrained(
                    output / f"epoch-{epoch + 1}"
                )

            if step >= total:
                break

    if step == 0:
        raise RuntimeError("No successful optimizer updates")

    model.save_pretrained(output / "final")
    processor.save_pretrained(output / "final")
    print(f"Saved adapter to {output / 'final'}")


if __name__ == "__main__":
    main()
