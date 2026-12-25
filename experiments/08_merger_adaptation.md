# Experiment VIII — Vision-Language Merger Adaptation

## Motivation and method

Test whether adapting the Qwen2.5-VL vision-language merger in addition to the
existing language-model LoRA improves structured complaint analysis. No extra
labels, taxonomy changes, prompt changes, bounding-box removal, or alternate
backbone. The pre-trained vision encoder stays frozen. The two linear modules
inside the vision merger receive LoRA at the same rank, alpha, and dropout as
the existing language adapters. The code checks exactly two eligible
merger modules and uses their actual dimensions instead of assuming a fixed
checkpoint layout.

## Setup

V0: historical qlora-v11-retry epoch 3 (40,370,176 trainable parameters).
V1: configs/qlora_v11_merger.yaml, initialized from the base model, not V0's adapter.
Both use the same 881 training IDs, seed 42, 3 epochs, NF4 QLoRA, ordinary SFT
loss, and existing OOM retry. V1 targets 196 language projections and the two
merger layers (5120→5120 and 5120→3584). At rank 16 the merger adds 303,104
trainable parameters, bringing the total to 40,673,280. Learning rate was
2e-5, alpha 32, dropout 0.05, batch size and accumulation 1. Additional
adapter initialization can change RNG consumption even at the same seed.
See [Experiment IX](09_merger_memory_progressive.md) for the full comparison.

Primary metrics: existing Group6, Fine, Part, Scope, Visibility, Mean IoU,
IoU@0.5, JSON validity and latency. Compare only complete validation
predictions using the existing evaluator. Test is reserved for final evaluation.
The aggregate files lack a separate JSON validity rate. With 100 validation samples, small changes are exploratory.

## Reproduction at the GPU server

Run from the repository root using the existing installed environment. Output
directories must be new. The revised GPU commands below have only been reviewed statically.

```bash
set -eu
# CPU tests with torch and PEFT
CUDA_VISIBLE_DEVICES="" PYTHONPATH=src python -m unittest tests.test_lora_targets tests.test_merger_checkpoint

# Three optimizer updates on a small subset; do not continue if checks fail.
mkdir -p outputs/adapters
run=$(mktemp -d outputs/adapters/qlora-v11-merger-smoke.XXXXXXXX) || exit 1
cluvi-train --config configs/qlora_v11_merger_smoke.yaml --limit 10 --max-steps 3 --output-dir "$run/adapter"
python scripts/check_merger_adapter.py --config configs/qlora_v11_merger_smoke.yaml --adapter "$run/adapter/final" --require-steps 3 --reload
cluvi-predict --config configs/qlora_v11_merger_smoke.yaml --split validation --adapter "$run/adapter/final" --limit 2 --out "$run/validation.jsonl"

# Historical V1 settings with fresh output paths
cluvi-train --config configs/qlora_v11_merger.yaml --output-dir "$run/v1"
python scripts/check_merger_adapter.py --config configs/qlora_v11_merger.yaml --adapter "$run/v1/final" --require-steps 2643 --reload
cluvi-predict --config configs/qlora_v11.yaml --split validation --adapter "$run/v1/final" --out "$run/v1.jsonl"
cluvi-evaluate "$run/v1.jsonl" --config configs/qlora_v11.yaml --split validation --out "$run/v1.json"
```

A successful smoke run needs completed_steps=3 in merger_run_status.json, a
finite nonzero lora_B gradient in merger_first_step.json and nonzero delta and post-update norms
for each target in merger_first_update.json (the first positive-LR update,
since warmup can start with LR=0), four saved merger LoRA tensors, successful reload
verification, and two valid predictions (check the raw/parsed output).
The smoke subset is for implementation checks, not accuracy selection.
A zero A gradient at initial B=0 is expected. Stop on missing, zero or
non-finite B gradients; inspect the vision forward path rather than
silently training the language adapters only. Full comparison requires all
2,643 expected updates. Training can exit successfully after skipped rows.
`--require-steps` checks the planned and completed counts and the completion
flag in `merger_run_status.json` before reload. For deliberate analysis of
an incomplete run such as historical V1, omit only `--require-steps 2643`,
retain `--reload` and report the actual update count alongside its metrics.
`--reload` checks the full PEFT target set and the four merger tensor values
before prediction. A file-only check cannot detect extra injected modules.

## Results

The historical smoke directory recorded three successful steps on a subset
of ten rows, zero initial OOMs and positive first-step B gradient norms for
both targets. CPU inspection of epoch-1 and final confirmed four finite,
nonzero merger tensors each. The original run logged post-update norms only.

The [full V1 run](../results/merger/v1.json) recorded nonzero B gradients
and positive-LR weight changes for both layers at the first gradient check
and step 2 respectively. The final checkpoint contained four merger tensors.
Only 716, 715 and 716 updates succeeded by epoch (2,147/2,643 total).
Same-resolution retry recovered none of the 496 initial OOMs. Of 881 rows,
715 succeeded every epoch, one missed one epoch and 165 never succeeded.

On validation, Group6 and Fine accuracy matched V0 (0.86 and 0.83).
Visibility accuracy fell from 0.86 to 0.79 and mean IoU fell from 0.3061
to 0.2430 on 48 annotated examples. V1 averaged 1,538 ms end to end.

## Analysis and discussion

Repeated failures concentrated on the same rows. The comparison therefore
mixes a change in trainable layers with a change in exposure to training
examples. Experiment IX addresses coverage through adaptive resolution.

PEFT saved mlp.0 and mlp.2 as suffixes. CPU tests reproduced an unintended
match on a synthetic extra layer. The reload check compares all injected
LoRA parameter names with the expected set and checks the four merger values.

## Limitations

V1 is an incomplete training run. Its checkpoint report covers saved
tensors only (`reloaded=false`). The V1-Adaptive reload check is separate.
Small validation differences may reflect class imbalance and run variance.
Base and dataset revisions were not fully pinned. This study is closed
on the existing dataset without further training or test evaluation.
