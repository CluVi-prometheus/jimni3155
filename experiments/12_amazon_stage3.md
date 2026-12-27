# Amazon Stage 3

## Motivation
Does a third Amazon epoch improve validation performance over Stage 2?

## Method
Initialize from `outputs/adapters/amazon-stage2.5SeGFr8i/train/final`. Start fresh AdamW and linear warmup/decay scheduling at a peak LR of 2.5e-6. Restore optimizer and scheduler only when resuming Stage 3. Keep adaptive OOM retries and 500-step checkpoints.

## Experimental setup
Use `configs/amazon_v2_stage3.yaml`, seed 42, Qwen revision `cc594898137f460bfe9f0759e9844b3ce807cfb5` and Amazon v2 revision `b416b65885c92a9f0eb9f3fd44628c0695e9a883`. Require 6,537 unique successful updates in one epoch before evaluation. The cumulative target of 19,611 excludes smoke and stress. Score validation once with all 373 rows and report its 213 sure rows separately.

## Results
Historical validation reports give the following values. Grounding has 209 annotated rows. Timing covers 373 rows.

| Adapter | Sure Group6 Macro-F1 | Sure defect Macro-F1 | Overall mean IoU | E2E ms |
|---|---:|---:|---:|---:|
| Baseline | 0.920934 | 0.743911 | 0.389461 | 1551.59 |
| Stage 1 | 0.938686 | 0.786891 | 0.430334 | 1533.58 |
| Stage 2 | 0.938686 | 0.793060 | 0.456009 | 1542.85 |
| Stage 3 | 0.938686 | 0.786796 | 0.460254 | 1534.62 |

CPU preflight verified 392 language and four merger tensors, screened 6,537 training rows and checked the reused 32 stress IDs. CPU toy runs covered 3/3 and 32/32 updates.

The completed run recorded 6,537 unique successful updates in `train/coverage.json`. The Stage 3 Amazon scores come from `continued/metrics.json` and the archived CESAMARD report is an unchanged copy of `cesamard_retention/metrics.json` under `outputs/adapters/amazon-stage3.RZqG4suC/`.

### CESAMARD Defect v4 retention

Compare [V1-Adaptive](../results/merger/v1_adaptive.json) (`metrics.overall`) with [Stage 3](../results/amazon/cesamard_retention.json) (`overall`). Both reports cover 100 validation rows with full classification coverage and 48 grounding annotations. Deltas are Stage 3 minus V1-Adaptive, calculated before rounding.

| Metric | V1-Adaptive | Stage 3 | Delta |
|---|---:|---:|---:|
| Part scope accuracy | 0.9000 | 0.9000 | +0.0000 |
| Part scope Macro-F1 | 0.6536 | 0.6052 | -0.0484 |
| Part accuracy | 0.8200 | 0.7500 | -0.0700 |
| Part Macro-F1 | 0.7783 | 0.6586 | -0.1197 |
| Group6 accuracy | 0.8600 | 0.8700 | +0.0100 |
| Group6 Macro-F1 | 0.8602 | 0.8406 | -0.0196 |
| Group5 accuracy | 0.8800 | 0.8900 | +0.0100 |
| Group5 Macro-F1 | 0.8763 | 0.8438 | -0.0325 |
| Defect accuracy | 0.8300 | 0.8700 | +0.0400 |
| Defect Macro-F1 | 0.6988 | 0.7241 | +0.0253 |
| Visibility accuracy | 0.8500 | 0.8300 | -0.0200 |
| Visibility Macro-F1 | 0.7847 | 0.7673 | -0.0174 |
| Mean IoU | 0.3034 | 0.3541 | +0.0507 |
| IoU ≥ 0.5 rate | 0.3542 | 0.4375 | +0.0833 |
| Pointing accuracy | 0.5208 | 0.5625 | +0.0417 |
| Prefill (ms) | 608.0544 | 607.5761 | -0.4784 |
| E2E (ms) | 1544.0734 | 1565.4154 | +21.3419 |
| Peak VRAM (GB) | 8.3259 | 8.3259 | +0.0000 |

## Analysis and discussion
Stage 3 is the final Amazon adapter. The original training output was `outputs/adapters/amazon-stage3.RZqG4suC/train/final`. On Amazon validation, Stage 3 had the highest mean IoU and matched Stage 2 on sure Group6 Macro-F1. Sure defect Macro-F1 fell from 0.793060 to 0.786796.

CESAMARD classification showed partial regression. Part accuracy fell seven percentage points and Part Macro-F1 had the largest decline. Group6 and Group5 accuracy each rose one point even as their Macro-F1 declined. Only defect improved on both measures. All three grounding metrics improved, with 21 of 48 cases reaching IoU ≥ 0.5 compared with 17 previously.

Amazon Human Test remains unused and reserved for final system evaluation.

## Limitations
Training duration and learning rate changed together. The small grounding sample limits generalization. These aggregate comparisons do not establish statistical significance.

## Reproduction
### Restore the final adapter

Use the private [CluVi-prometheus/cluvi-qwen2.5-vl-7b-amazon](https://huggingface.co/CluVi-prometheus/cluvi-qwen2.5-vl-7b-amazon) release.

- Revision `3c2bdb24185fe27cd006df8f8c1ae4b9d0f94a5e`
- Adapter SHA-256 `fc3f175e941c312043631c05be1e7d3e2d44866d7b757a8db538163706548a0e`

From the project root, follow the [setup instructions](../README.md#amazon-stage-3).
With the environment activated and read access via `hf auth login` or `HF_TOKEN`, run the download once.

```bash
bash scripts/download_amazon_adapter.sh
```

Only the adapter weights and config are required. No earlier training outputs are needed for validation.
Each stage recovered all 426 initial OOM cases and completed 6,537 unique updates.

### Validation on a GPU server

These optional commands require separate dataset access. They write private predictions under
`outputs/`. Keep these files local. Only validation splits are used.

```bash
set -e
unset CLUVI_ROOT CLUVI_MODEL CLUVI_DATASET CLUVI_SPLIT_DATASET
adapter=outputs/releases/amazon-stage3
work=$(mktemp -d outputs/amazon-validation.XXXXXXXX)
for domain in amazon cesamard; do
    cfg=configs/amazon_v2_stage3.yaml
    if [[ "$domain" == cesamard ]]; then cfg=configs/qlora_v11.yaml; fi
    cluvi-predict --config "$cfg" --adapter "$adapter" --split validation \
        --method full --keep-ratio 1 --out "$work/$domain.jsonl"
    cluvi-evaluate "$work/$domain.jsonl" --config "$cfg" --split validation \
        --out "$work/$domain.metrics.json"
done
```

Compare against `results.stage3` in the [Amazon report](../results/amazon/comparison.json)
and the [CESAMARD report](../results/amazon/cesamard_retention.json).
The historical CESAMARD config uses unpinned Hub revisions, so exact reproduction depends on the original snapshots.

### Historical training workflow

The training commands below require the original Stage 1 and Stage 2 run directories,
including private preflight, stress selection, training metadata and previous adapters.
These are excluded from Git. The final adapter alone cannot resume training.

```bash
source .venv/bin/activate
work=$(mktemp -d outputs/adapters/amazon-stage3.XXXXXXXX) || exit 1
echo "$work"
nohup bash scripts/run_amazon_stage3.sh overnight "$work" > "$work/overnight.log" 2>&1 < /dev/null &
echo $! > "$work/overnight.pid"
tail -F "$work/overnight.log"
```

For interrupted full training with a committed checkpoint, reuse the same work directory. Use `evaluate` instead of `resume` if training finished and the continued directory has yet to be created.

```bash
log=$(mktemp "$work/resume.XXXXXXXX") || exit 1
nohup bash scripts/run_amazon_stage3.sh resume "$work" > "$log" 2>&1 < /dev/null &
tail -F "$log"
```
