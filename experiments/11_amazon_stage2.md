# Amazon Defect v2 continued fine-tuning, Stage 2

## Motivation
Does another pass over the same sure training rows improve validation performance over Stage 1?

## Method
Initialize from the final Stage 1 language and merger LoRA weights. Start fresh AdamW and linear warmup/decay at a peak LR of 5e-6. Only a Stage 2 resume restores optimizer and scheduler state. Preserve adaptive OOM retries and checkpoints every 500 updates.

## Experimental setup
See `configs/amazon_v2_stage2.yaml` for pinned revisions, initial SHA-256 and LoRA settings. Seed 42, one epoch, batch size 1, 6,537 additional updates. Require complete coverage before validation. Use the same validation predictions for overall and Claude-sure classification metrics.

## Results
Historical validation metrics from `outputs/adapters/amazon-preflight.IuPAxtru/{baseline,continued}/metrics.json`. Validation has 373 rows, including 213 sure rows and 209 rows scored for grounding.

| Run | Sure Group6 Macro-F1 | Sure Defect Macro-F1 | Overall mean IoU |
|---|---:|---:|---:|
| Baseline | 0.920934 | 0.743911 | 0.389461 |
| Stage 1 | 0.938686 | 0.786891 | 0.430334 |
| Stage 2 | 0.938686 | 0.793060 | 0.456009 |

Stage 1 took 7.20 training hours and 7.47 total hours with 426 recovered initial OOMs according to the operator.

## Analysis and discussion
Stage 1 improved all three metrics over baseline. Stage 2 maintained Group6 Macro-F1 and improved defect Macro-F1 and mean IoU. See the [validation comparison](../results/amazon/comparison.json) and [final Stage 3 release](12_amazon_stage3.md#reproduction).

## Limitations
The additional epoch and learning rate change together. The results cannot isolate the effect of learning rate. CPU checks verified the adapter, preflight and stress selection. Stage 2 completed 6,537 unique updates.

## Reproduction
From the repository root, run the following reviewed commands.

```bash
source .venv/bin/activate
work=$(mktemp -d outputs/adapters/amazon-stage2.XXXXXXXX) || exit 1
echo "$work"
nohup bash scripts/run_amazon_stage2.sh overnight "$work" > "$work/overnight.log" 2>&1 < /dev/null &
echo $! > "$work/overnight.pid"
tail -F "$work/overnight.log"
```

The pipeline repeats CPU preflight, checks the Stage 1 prompt and row IDs, then runs smoke and stress with fresh adapters before full training. For interrupted full training with a valid checkpoint, reuse the same work directory and run the following command.

```bash
nohup bash scripts/run_amazon_stage2.sh resume "$work" > "$(mktemp "$work/resume.XXXXXXXX")" 2>&1 < /dev/null &
```

Use `evaluate` in place of `resume` for completed training with no existing `continued` directory. Review `train/coverage.json`, `continued/metrics.json` and `comparison.json`. The cumulative 13,074 updates count only the two full training runs.
