import argparse
import json
import os
import time
from contextlib import nullcontext

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from qwen_vl_utils import process_vision_info
from torch.utils.data import DataLoader, Dataset
from transformers import get_linear_schedule_with_warmup

from .memory import (describe, chunked_loss, offload_hidden, retry_caps, guarded_update,
                     smaller_batches)
from .resume import restore_checkpoint, save_checkpoint
from .progressive import initialize_continued, initialize_progressive, check_language, V0_SHA
from ..core.paths import repo_path
from ..core.common import dump_json, fingerprint, load_config
from ..data.dataset import class_counts, load_split, open_images
from ..models.qwen25_vl import build_model, build_processor
from ..prompts.builder import messages, target, PROMPT
from ..core.coordinates import image_sizes
from .lora_targets import (select_targets, merger_parameters, verify_adapter_scope,
                           check_first_merger_gradients, check_first_merger_update)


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

    def __call__(self, examples, *, pixels=None):
        kwargs = {"images_kwargs": pixels} if pixels else {}
        if len(examples) != 1:
            raise ValueError("Use batch_size=1 for multimodal SFT")
        row, images = examples[0]
        msg = messages(row, images)
        prompt = self.processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, add_vision_id=True)
        vision, _ = process_vision_info(msg)
        encoded = self.processor(text=[prompt], images=vision, return_tensors="pt", truncation=False, **kwargs)
        answer = target(row, image_sizes(encoded, self.processor))
        full = messages(row, images, answer)
        text = self.processor.apply_chat_template(full, tokenize=False, add_generation_prompt=False, add_vision_id=True)
        batch = self.processor(text=[text], images=vision, return_tensors="pt", truncation=False, **kwargs)
        length = encoded["input_ids"].shape[1]
        ids = batch["input_ids"]
        if ids.shape[1] > self.max_length:
            raise ValueError(f"row {row['row_id']} length={ids.shape[1]} prompt={length} "
                             f"answer={ids.shape[1] - length} exceeds max_length={self.max_length}; no truncation")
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


def attach_adapters(model, tc):
    # Default behavior matches the existing language-only QLoRA run.
    language_targets, merger_targets = select_targets(model, tc.get("train_merger", False))
    names = language_targets + list(merger_targets)
    peft_cfg = LoraConfig(r=tc["lora_r"], lora_alpha=tc["lora_alpha"],
                          lora_dropout=tc["lora_dropout"], bias="none",
                          task_type="CAUSAL_LM", target_modules=names)
    model = get_peft_model(model, peft_cfg)
    return model, language_targets, merger_targets


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--output-dir")
    parser.add_argument("--resume", action="store_true", help="Restore latest committed Amazon checkpoint")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--row-ids", help="JSON array of train IDs for a paired smoke test")
    parser.add_argument("--offload-hidden", action=argparse.BooleanOptionalAction)
    parser.add_argument("--loss-chunk", type=int)
    parser.add_argument("--adaptive-retry", action="store_true")
    parser.add_argument("--v0-adapter")
    parser.add_argument("--retry-attempts", type=int)
    parser.add_argument("--retry-min-pixels", type=int)
    args = parser.parse_args()
    cfg = load_config(args.config)
    tc = cfg["training"]
    if args.output_dir is not None:
        tc["output_dir"] = args.output_dir
    if args.max_steps is not None:
        tc["max_steps"] = args.max_steps
    for key in ("epochs", "offload_hidden", "loss_chunk", "retry_attempts", "retry_min_pixels", "v0_adapter"):
        if getattr(args, key) is not None:
            tc[key] = getattr(args, key)
    if tc.get("loss_chunk", 0) < 0 or tc["epochs"] < 1:
        parser.error("loss_chunk must be nonnegative and epochs positive")
    if args.adaptive_retry:
        tc["adaptive_retry"] = True
    if tc.get("v0_adapter") and not tc.get("train_merger"):
        parser.error("V2 requires train_merger")
    if cfg["data"].get("explicit_splits") and not tc.get("initial_adapter"):
        parser.error("Amazon continued training requires the initial adapter")
    if tc.get("initial_adapter") and (tc.get("v0_adapter") or not tc.get("train_merger")):
        parser.error("Continued training requires train_merger and excludes frozen V0 initialization")
    adaptive = tc.get("adaptive_retry", False)
    minimum = tc.get("retry_min_pixels", cfg["model"]["min_pixels"])
    if adaptive:
        retry_caps(cfg["model"]["max_pixels"], minimum, tc.get("retry_attempts", 3),
                   tc.get("retry_factor", 0.7))
    output = repo_path(tc["output_dir"])
    resumable = bool(tc.get("initial_adapter") and tc["epochs"] == 1
                     and not args.row_ids and args.limit is None and tc["max_steps"] < 1)
    if args.resume:
        if not resumable or not output.is_dir():
            parser.error("--resume needs an existing full single-epoch Amazon run")
        status = output / "merger_run_status.json"
        if status.exists() and json.loads(status.read_text())["complete"]:
            parser.error("This run already completed")
    else:
        output.mkdir(parents=True, exist_ok=False)
    if resumable:
        import fcntl
        lock = (output / ".training.lock").open("a")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    processor = build_processor(cfg)
    dataset = load_split(cfg, "train")
    if args.row_ids:
        ids = json.loads(repo_path(args.row_ids).read_text())
        index = {rid: i for i, rid in enumerate(dataset["row_id"])}
        if not ids or len(set(ids)) != len(ids) or not set(ids) <= index.keys():
            raise ValueError("Expected unique training row IDs")
        dataset = dataset.select([index[rid] for rid in ids])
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
    model, language_targets, merger_targets = attach_adapters(model, tc)
    names = language_targets + list(merger_targets)
    model.train()
    source = None
    if tc.get("v0_adapter"):
        source = initialize_progressive(model, language_targets, merger_targets, repo_path(tc["v0_adapter"]))
    extra = {}
    if cfg["data"].get("explicit_splits"):
        extra["dataset_revision"] = cfg["data"]["revision"]
        extra["class_counts"] = class_counts(dataset)
    if tc.get("initial_adapter"):
        extra["initial_adapter"] = initialize_continued(
            model, language_targets, merger_targets, repo_path(tc["initial_adapter"]), tc["initial_sha256"])
        print("Verified initial adapter:", extra["initial_adapter"], flush=True)
    model.print_trainable_parameters()
    merger_params = {}
    if merger_targets:
        verify_adapter_scope(model, names, training=source is None)
        merger_params = merger_parameters(model, merger_targets, tc["lora_r"])
        print("Merger targets:", merger_targets, flush=True)
        print("Merger trainable parameters:", sum(p.numel() for p in merger_params.values()), flush=True)
    collator = VisionCollator(processor, tc["max_length"])
    loader = DataLoader(ComplaintDataset(dataset, cfg["model"]["max_images"]),
                        batch_size=tc["batch_size"], shuffle=True, collate_fn=collator)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=tc["learning_rate"])
    accumulation = tc["grad_accum"]
    planned = ((len(loader) + accumulation - 1) // accumulation) * tc["epochs"]
    max_steps = tc["max_steps"]
    total = min(planned, max_steps) if max_steps > 0 else planned
    scheduler = get_linear_schedule_with_warmup(optimizer, max(1, total // 20), total)
    revision = cfg["model"].get("revision") or getattr(model.config, "_commit_hash", None)
    identity = dict(**extra, base_revision=revision, dataset_fingerprint=getattr(dataset, "_fingerprint", None),
                    allocator=os.getenv("PYTORCH_CUDA_ALLOC_CONF"), v0_sha256=V0_SHA if source else None,
                    config=cfg, config_hash=fingerprint(cfg), train_rows=len(dataset),
                    row_ids=list(dataset["row_id"]), prompt_hash=fingerprint(PROMPT.read_text()),
                    planned_steps=total)
    if not args.resume:
        dump_json(output / "run_config.json", identity)
    if merger_targets and not args.resume:
        dump_json(output / "merger_targets.json", {
            "targets": merger_targets,
            "rank": tc["lora_r"],
            "trainable_parameters": sum(p.numel() for p in merger_params.values()),
            "language_target_count": len(language_targets),
        })
    from collections import Counter

    if accumulation != 1 or tc["batch_size"] != 1:
        raise ValueError("OOM retry requires batch_size=1 and grad_accum=1")

    step = 0
    merger_update_checked = False
    row_index = {
        row_id: i
        for i, row_id in enumerate(dataset["row_id"])
    }

    chunk = tc.get("loss_chunk", 0)
    base = model.get_base_model()
    started = time.monotonic()
    seen, succeeded = set(), set()
    progress = None
    stop_requested = False
    if resumable:
        import signal

        def request_stop(signum, frame):
            nonlocal stop_requested
            stop_requested = True

        if args.resume:
            progress = restore_checkpoint(output, model, optimizer, scheduler, identity,
                                           language_targets, merger_targets)
            step = len(progress["completed"])
            succeeded.update(progress["completed"])
            seen.update(progress["order"][:progress["cursor"]])
            merger_update_checked = progress["merger_checked"]
        else:
            order = [identity["row_ids"][i] for i in loader.sampler]
            progress = dict(epoch=1, order=order, cursor=0, completed=[], retry=[], failed=[],
                            counts={}, merger_checked=False)
        signal.signal(signal.SIGTERM, request_stop)
        signal.signal(signal.SIGINT, request_stop)
        (output / "training.pid").write_text(str(os.getpid()))
    start_step = step

    def train_one(batch, event):
        event["phase"] = "transfer"
        batch = {k: v.to(model.device) for k, v in batch.items() if k != "row_id"}
        labels = batch.pop("labels")
        positions = torch.where(labels[0, 1:] != -100)[0]
        targets = labels[0, positions + 1]
        event["phase"] = "forward"
        context = (offload_hidden(base.config.text_config.hidden_size)
                   if tc.get("offload_hidden") else nullcontext())
        with context, torch.autocast("cuda", dtype=torch.bfloat16):
            if chunk:
                hidden = base.model(**batch, use_cache=False, return_dict=True)[0][0, positions]
            else:
                logits = model(**batch, logits_to_keep=positions, use_cache=False).logits[0]
        event["phase"] = "loss"
        if chunk:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = chunked_loss(base.lm_head, hidden, targets, chunk)
            del hidden
        else:
            loss = torch.nn.functional.cross_entropy(logits.float(), targets)
            del logits
        del batch
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss")
        event["phase"] = "backward"
        loss.backward()
        return float(loss.detach())

    def record_attempt(event, outcome):
        event.update(outcome=outcome, peak_allocated=torch.cuda.max_memory_allocated(),
                     peak_reserved=torch.cuda.max_memory_reserved(),
                     inactive_split=torch.cuda.memory_stats().get("inactive_split_bytes.all.current", 0))
        attempts.write(json.dumps(event) + "\n")
        attempts.flush()

    log_file = output / "loss.jsonl"
    oom_file = output / "oom_skipped.jsonl"

    mode = "a" if args.resume else "x"
    with (log_file.open(mode) as log, oom_file.open(mode) as oom_log,
          (output / "attempts.jsonl").open(mode) as attempts,
          (output / "unrecovered.jsonl").open(mode) as failures):
        if resumable and not args.resume:
            save_checkpoint(output, model, optimizer, scheduler, identity, progress)
        for epoch in range(tc["epochs"]):
            retry = progress["retry"] if resumable else []
            counts = Counter(progress["counts"]) if resumable else Counter()

            def checkpoint_if_needed():
                if not resumable:
                    return
                if stop_requested or step == total or (step and step % tc["save_steps"] == 0):
                    if not (output / f"checkpoint-{step}").exists():
                        progress.update(counts=dict(counts), merger_checked=merger_update_checked)
                        save_checkpoint(output, model, optimizer, scheduler, identity, progress)
                if stop_requested:
                    raise SystemExit("Stopped at a safe boundary. Use --resume to continue.")

            def update(batch, event):
                nonlocal merger_update_checked
                value = train_one(batch, event)
                if merger_params and step == 0:
                    gradient_norms = check_first_merger_gradients(merger_params)
                    dump_json(output / "merger_first_step.json", {
                        "row_id": row_id,
                        "lora_B_gradient_norms": gradient_norms,
                    })
                event["phase"] = "clip"
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0
                )
                # HF linear warmup can start with lr=0. Check an actual update
                # only on the first successful optimizer step with positive lr.
                learning_rate = optimizer.param_groups[0]["lr"]
                check_update = bool(merger_params) and not merger_update_checked and learning_rate > 0
                if check_update:
                    before = {name: p.detach().clone() for (name, letter), p in merger_params.items()
                              if letter == "B"}
                event["phase"] = "optimizer"
                optimizer.step()
                if check_update:
                    update_norms, deltas = check_first_merger_update(merger_params, before)
                    del before
                    dump_json(output / "merger_first_update.json", {
                        "row_id": row_id,
                        "step": step + 1,
                        "learning_rate": learning_rate,
                        "lora_B_delta_norms": deltas,
                        "lora_B_post_update_norms": update_norms,
                    })
                    merger_update_checked = True
                scheduler.step()
                return value

            last_oom = {}

            def process(batch, stage, original=None, number=0, cap=None):
                nonlocal last_oom
                row_id = batch["row_id"]
                seen.add(row_id)
                details = describe(batch, processor)
                event = dict(epoch=epoch + 1, row_id=row_id, stage=stage, retry=number,
                             max_pixels=cap or cfg["model"]["max_pixels"],
                             original=original or details, **details)
                torch.cuda.reset_peak_memory_stats()
                event["start_allocated"] = torch.cuda.memory_allocated()
                event["start_reserved"] = torch.cuda.memory_reserved()
                value = guarded_update(update, batch, event, optimizer)
                if value is not None:
                    record_attempt(event, "success")
                    succeeded.add(row_id)
                    return log_success(value, stage, row_id)
                last_oom = {k: event[k] for k in ("phase", "error", "max_pixels")}
                record_attempt(event, "oom")
                oom_log.write(json.dumps({**event, "event": "oom"}) + "\n")
                oom_log.flush()
                print(f"[OOM] {stage} row={row_id} phase={event['phase']}", flush=True)
                if event["fatal"]:
                    raise RuntimeError(f"Possible partial optimizer update, aborting: {event['error']}")
                counts[stage + "_oom"] += 1
                return False

            def log_success(value, stage, row_id):
                nonlocal step
                step += 1
                counts[stage + "_success"] += 1

                record = {
                    "step": step,
                    "epoch": epoch + 1,
                    "row_id": row_id,
                    "stage": stage,
                    "loss": value,
                    "progress_pct": round(100 * step / total, 2),
                    "eta_seconds": int((time.monotonic() - started) * (total - step) / (step - start_step)),
                    "oom_attempts_epoch": counts["main_oom"] + counts["retry_oom"],
                }

                log.write(json.dumps(record) + "\n")
                log.flush()

                if step % tc["logging_steps"] == 0:
                    print(record, flush=True)

                if resumable:
                    progress["completed"].append(row_id)
                elif step % tc["save_steps"] == 0:
                    model.save_pretrained(
                        output / f"checkpoint-{step}"
                    )

                return True

            if resumable:
                remaining = progress["order"][progress["cursor"]:]
                batches = (collator([loader.dataset[row_index[rid]]]) for rid in remaining)
            else:
                batches = loader
            for batch in batches:
                row_id = batch["row_id"]
                if not process(batch, "main"):
                    retry.append((row_id, describe(batch, processor), last_oom))
                if resumable:
                    progress["cursor"] += 1
                checkpoint_if_needed()
                if step >= total:
                    break

            if retry and step < total:
                print(f"[RETRY] Epoch {epoch + 1}: {len(retry)} samples", flush=True)

            while retry and step < total:
                row_id, original, main_oom = retry[0]
                item = loader.dataset[row_index[row_id]]
                counts["retried"] += 1
                skipped = []
                last = original
                attempted = 0
                if not adaptive:
                    recovered = process(collator([item]), "retry", original, 1)
                else:
                    largest = max(w * h for w, h in original["processed_wh"])
                    caps = retry_caps(max(minimum, min(largest, cfg["model"]["max_pixels"])),
                                      minimum, tc.get("retry_attempts", 3), tc.get("retry_factor", 0.7))
                    if tc.get("initial_adapter") and (not caps or caps[-1] != minimum):
                        caps.append(minimum)
                    recovered = False
                    for cap, smaller, last in smaller_batches(
                            item, original, caps, minimum, collator, processor, skipped):
                        attempted += 1
                        if process(smaller, "retry", original, attempted, cap):
                            recovered = True
                            break
                if not recovered:
                    detail = dict(epoch=epoch + 1, row_id=row_id, original=original, last=last,
                                  reason="no smaller grid" if adaptive and not attempted else "CUDA OOM",
                                  retries=attempted if adaptive else 1, skipped=skipped,
                                  budgets=caps if adaptive else [], minimum=minimum,
                                  last_oom=last_oom if attempted or not adaptive else main_oom)
                    failures.write(json.dumps(detail) + "\n")
                    failures.flush()
                    print("[UNRECOVERED]", detail, flush=True)
                    if resumable:
                        progress["failed"].append(row_id)
                retry.pop(0)
                checkpoint_if_needed()

            summary = {
                "epoch": epoch + 1,
                "successful_updates": (
                    counts["main_success"] + counts["retry_success"]
                ),
                "initial_oom": counts["main_oom"],
                "recovered": counts["retry_success"],
                "retry_failed": counts["retried"] - counts["retry_success"],
                "retry_oom_attempts": counts["retry_oom"],
                "retry_unattempted": len(retry),
                "missing": counts["main_oom"] - counts["retry_success"],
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

    dump_json(output / "coverage.json", {
        "planned_steps": total, "completed_steps": step, "missing_updates": total - step,
        "unique_attempted": len(seen), "unique_success": len(succeeded),
        "unique_never_succeeded": len(seen - succeeded), "unattempted": len(dataset) - len(seen),
    })
    if source:
        check_language(model, language_targets, source)
        dump_json(output / "v0_verification.json", {"unchanged": True, "sha256": V0_SHA,
                                                    "language_tensors": 2 * len(language_targets)})
    if step == 0:
        raise RuntimeError("No successful optimizer updates")
    if merger_params and not merger_update_checked:
        raise RuntimeError("No positive-learning-rate merger update; run a longer smoke test")

    model.save_pretrained(output / "final")
    processor.save_pretrained(output / "final")
    if merger_targets:
        from .merger_checkpoint import verify_merger_checkpoint
        report = verify_merger_checkpoint(output / "final", merger_targets, tc["lora_r"])
        dump_json(output / "merger_checkpoint.json", report)
        dump_json(output / "merger_run_status.json", {
            "planned_steps": total, "completed_steps": step, "complete": step == total,
        })
        if step != total:
            if tc.get("initial_adapter"):
                raise RuntimeError(f"Incomplete Amazon training ({step}/{total}), see unrecovered.jsonl")
            print(f"WARNING: incomplete experiment ({step}/{total} updates)", flush=True)
    print(f"Saved adapter to {output / 'final'}")


if __name__ == "__main__":
    main()
