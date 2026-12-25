# Experiment IX — Merger memory and progressive adaptation

## Motivation

Can V1 cover all V0 training rows at the original resolution? Does adapting
only the merger on top of V0 improve validation performance?

## Method

Compare instrumented V1 with checkpointed 32-token chunks of the supervised
LM head and summed cross entropy divided by the total supervised token count.
The original causal shift, assistant mask, SDPA, non-reentrant decoder
checkpointing and disabled KV cache remain. The memory config also moves
saved non-leaf 3D hidden activations of decoder width to CPU. For ablations,
pass --no-offload-hidden or --loss-chunk 0 in separate runs.
No forced attention kernel, allocator or optimizer changes.

Optional adaptive retries lower the per-image pixel cap after a main OOM,
using 0.7 times the previous budget up to three times, stopping at the
processor budget of 200704. Grid rounding determines actual dimensions.
Rebuild both prompt and answer, including pixel coordinates. Only strictly
smaller total visual token counts are attempted. A row at the floor can
remain missing. The default retry repeats the original input once.
An optimizer OOM aborts the run because partial writes cannot be excluded.

V2 copies the pinned V0 language tensors into the same default PEFT adapter
as the zero-B merger. Frozen language dropout is disabled. The combined
checkpoint needs no weight merge or custom inference loader.

## Experimental setup

Qwen2.5-VL-7B-Instruct, NF4 QLoRA, CESAMARD Defect v4 with v3 split IDs
([dataset protocol](../docs/DATASET.md)), seed 42, 881 training rows × 3 epochs,
batch size 1, accumulation 1, max length 8,192, rank 16, alpha 32, dropout
0.05. Up to four images per row, 200,704–1,003,520 pixels per image on
the main attempt. The vision encoder stayed frozen.

| Run | Initialization and trainable LoRA | Parameters | LR | Loss chunks / CPU offload | Retry |
|---|---|---:|---:|---|---|
| V0 | Base → language | 40,370,176 | 2e-5 | No | Same size |
| V1 | Base → language + merger | 40,673,280 | 2e-5 | No | Same size |
| V1-Adaptive | Base → language + merger | 40,673,280 | 2e-5 | 32 / yes | Adaptive |
| V2 | V0 epoch 3 → merger only | 303,104 | 1e-5 | 32 / yes | Adaptive |

V1-Adaptive started fresh. V2 added three supervised epochs to V0.
All three merger runs used identical training and validation ID lists and
prompt hash `38abbceac852`. Evaluation used the final adapter, full visual
tokens and the original validation protocol. No test data informed this comparison.

## Results

| Run | Updates by epoch | Initial OOMs by epoch | Recovered | Completed / planned | Unique successes |
|---|---|---|---:|---:|---:|
| V1 | 716 / 715 / 716 | 165 / 166 / 165 | 0 | 2,147 / 2,643 | 716 / 881 |
| V1-Adaptive | 881 / 881 / 881 | 70 / 70 / 70 | 210 | 2,643 / 2,643 | 881 / 881 |
| V2 | 881 / 881 / 881 | 40 / 40 / 40 | 120 | 2,643 / 2,643 | 881 / 881 |

Each classification cell gives accuracy / Macro-F1. All fields have 100
validation labels and 100% prediction coverage. Fine denotes defect.

| Run | Group6 | Group5 | Fine | Part | Scope | Visibility |
|---|---|---|---|---|---|---|
| V0 | .86 / .8508 | .88 / .8649 | .83 / .6929 | .82 / .7325 | .91 / .6272 | .86 / .7923 |
| V1 | .86 / .8626 | .88 / .8831 | .83 / .6856 | .82 / .7499 | .93 / .6780 | .79 / .7245 |
| V1-Adaptive | .86 / .8602 | .88 / .8763 | .83 / .6988 | .82 / .7783 | .90 / .6536 | .85 / .7847 |
| V2 | .86 / .8508 | .88 / .8649 | .83 / .6940 | .82 / .7332 | .91 / .6283 | .85 / .7919 |

Grounding uses 48 annotated rows. Inference costs cover 100 rows.
Peak VRAM is PyTorch peak allocation in decimal GB.

| Run | Mean IoU | IoU@0.5 | Pointing accuracy | Prefill ms | E2E ms | Peak GB |
|---|---:|---:|---:|---:|---:|---:|
| V0 | .3061 | .3542 | .4792 | 383.6 | 1647.3 | 8.325 |
| V1 | .2430 | .2500 | .3750 | 608.3 | 1537.6 | 8.326 |
| V1-Adaptive | .3034 | .3542 | .5208 | 608.1 | 1544.1 | 8.326 |
| V2 | .3040 | .3542 | .4792 | 608.1 | 1558.4 | 8.326 |

## Analysis and discussion

Adaptive Resolution Retry recovered every remaining OOM in both full runs.
Full coverage required reducing resolution for some rows. V1-Adaptive
showed the best overall balance on this validation set. It had the highest
Part and Fine Macro-F1 and pointing accuracy while recovering most of
V1's grounding loss. Scope and Visibility accuracy were each one point below V0.

V2 closely tracked V0. Group6 accuracy and Macro-F1 were identical, and
mean IoU differed by only −0.0021. The training check and a separate CPU
comparison of saved weights confirmed all 392 V0 language adapter tensors
were unchanged. V2 added four merger tensors. The separate V1-Adaptive
reload check verified 198 targets.

## Limitations

Merger adaptation and training resolution effects cannot be fully separated.
There was no language-only control with matching adaptive retries. Coverage,
chunking and offload also changed from V1, and V2 changed initialization,
learning rate and trainable scope. Reduced resolution may hide small defects.
One seed, imbalanced classes and few boxes limit conclusions. The pointing
gain over V0 amounts to two boxes. Historical timing and allocator conditions
were not controlled across runs. Base and dataset revisions were not pinned.
The study on this dataset is closed. No further GPU runs are planned.

## Reproduction

The [V0 validation baseline](../results/evaluation/qlora_original_validation.json)
and the following summaries preserve historical results. Paths are relative
to `outputs/adapters/`.

| Record | Run directory | Training / validation subdirectories |
|---|---|---|
| [V1](../results/merger/v1.json) | qlora-v11-merger-full-20261223-141411-xhSkW1 | adapter / evaluation |
| [V1-Adaptive](../results/merger/v1_adaptive.json) | merger-study-20261223-180919-5py89y | full_adapter / evaluation |
| [V2](../results/merger/v2.json) | v2-progressive-20261223-225504-Fe2Xun | adapter / validation-QRRxrs |

Each summary combines final metrics, prediction settings, run config,
epoch summaries, coverage and merger checks. V1 coverage was reconstructed
from successful IDs in `loss.jsonl` and attempted IDs including `oom_skipped.jsonl`.
The other two runs recorded coverage directly. Parameter totals come from
training logs. V1-Adaptive includes the structured result from `final_reload.log`.
Row IDs were omitted and paths made repository-relative. Config hashes refer
to the original settings. The V0 weight SHA-256 in V2 matches the adapter
pinned by `scripts/download_adapter.sh`.

The following commands were reviewed statically only. They illustrate the
final settings with fresh directories. Both training YAMLs default to
`adaptive_retry: false` and require the CLI override. The validation config's
training section reflects prediction defaults. See [VIII](08_merger_adaptation.md)
for V1. A zero exit code alone does not guarantee coverage. Each check
requires a complete 2,643-update run in `merger_run_status.json` and verifies
the loaded LoRA scope before prediction. V2 also checks the frozen V0 tensors.
For an intentionally partial analysis, follow the exception in VIII.

```bash
set -eu
export PYTHONPATH="$PWD/src"
mkdir -p outputs/adapters
work=$(mktemp -d outputs/adapters/merger.XXXXXXXX)
cluvi-train --config configs/qlora_v11_merger_memory.yaml --adaptive-retry --output-dir "$work/adaptive"
python scripts/check_merger_adapter.py --config configs/qlora_v11_merger_memory.yaml --adapter "$work/adaptive/final" --require-steps 2643 --reload
bash scripts/download_adapter.sh "$work/v0"
cfg=configs/qlora_v11_merger_progressive.yaml
cluvi-train --config "$cfg" --adaptive-retry --v0-adapter "$work/v0" --output-dir "$work/v2"
python scripts/check_merger_adapter.py --config "$cfg" --adapter "$work/v2/final" --v0-adapter "$work/v0" --require-steps 2643 --reload
for run in adaptive v2; do
  eval_cfg=configs/qlora_v11.yaml
  if [ "$run" = v2 ]; then eval_cfg=$cfg; fi
  cluvi-predict --config "$eval_cfg" --adapter "$work/$run/final" --split validation --out "$work/$run.jsonl"
  cluvi-evaluate "$work/$run.jsonl" --config "$eval_cfg" --split validation --out "$work/$run.json"
done
```
