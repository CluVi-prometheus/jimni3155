# Experiment 10 — Amazon Defect v2 continued fine-tuning

## Motivation

Does one epoch on confident Amazon labels improve on the unchanged
CESAMARD V1-Adaptive adapter on the same Amazon validation rows?

## Method

Initialize both language and merger LoRA from V1-Adaptive. Check the pinned
weight SHA-256, LoRA settings, exact parameter set, shapes, finiteness and
equality after copying. Only LoRA is trainable. Keep the NF4 backbone and
vision encoder frozen. Start fresh AdamW and linear warmup/decay state.
Keep the assistant-token loss, prompt and pixel-box conversion unchanged.
No weighting, oversampling or partial supervision.

## Experimental setup

[Configuration](../configs/amazon_v2_continued.yaml) pins the Qwen2.5-VL-7B-Instruct
and Amazon revisions and initial adapter SHA-256. Train on 6,537 of 12,354
explicit train rows with boolean `claude_unsure=False`. Seed 42, BF16,
rank 16, alpha 32, dropout 0.05, LR 1e-5, batch and accumulation 1, length
8,192, up to four images at 200,704–1,003,520 pixels each. Use 32-token
loss chunks, CPU activation offload and adaptive resolution retries.
Only CUDA OOM rows enter the retry queue. Reduce the pixel cap by 0.7 up
to five times to reach 200,704, skipping unchanged grids and non-decreasing
visual token counts. Rebuild the prompt and answer at each resolution.
Save the adapter and training state every 500 successful updates. Compare the final adapter
after 6,537 updates with the original adapter using full visual tokens.
The 300 test examples are excluded from training, evaluation and selection.

## Results

CPU preflight verified 392 language and four merger tensors against the
pinned file. The cached text-only splits matched the expected counts.
The retained Group6 counts were 1,867 not_as_described, 1,640 damage,
1,225 contamination, 969 manufacturing, 669 function and 167 non_visual.
The CPU preflight matched image and text split IDs and classification labels.
A conservative prompt, answer and visual budget screen over 6,537 rows had
a largest estimate of 6,729 tokens. The actual CPU collator measured 135
candidates, selecting 32 with lengths 1,685–6,489, including 19 four-image
examples and 20 with grounding labels. The completed run covered all 6,537 training rows. Sure Group6 Macro-F1 rose
from 0.920934 to 0.938686 and sure defect Macro-F1 from 0.743911 to 0.786891.
Mean IoU rose from 0.389461 to 0.430334. See the [validation comparison](../results/amazon/comparison.json)
and [final Stage 3 release](12_amazon_stage3.md#reproduction).

## Analysis and discussion

Compare `claude_sure` accuracy and Macro-F1 for Group6, Group5 and Fine
(`defect`) on 213 rows. Inspect `overall` for the full 373 rows, including
per-field denominators, prediction coverage, grounding (209 eligible rows),
latency and peak allocation. Both reports use the same predictions within
each run. The sure flag concerns the coarse group. Fine labels may still be noisy.

## Limitations

Validation measures agreement with automated labels. The filtered training
distribution is imbalanced. Compare accuracy and Macro-F1 separately.
Coverage can fall short after retries. A zero process exit alone is insufficient.
The length screen is an estimate. The collator rejects actual inputs over
8,192 without truncation. The sampled stress pool cannot guarantee a VRAM
bound. CPU error
injection tested cleanup, interruption during retries and state restoration.
CUDA kernel determinism and GPU peak memory remain unverified.

## Reproduction

Run sequentially from the repository root in Bash with authorized Hub access.
Keep the printed work path for later shells. Use a fresh directory per experiment.
The check stage compares selected image and text split IDs and labels, decodes
the first sample of each split and verifies initial LoRA on CPU without a
forward pass. For a metadata-only environment use
`CUDA_VISIBLE_DEVICES="" python scripts/check_amazon.py --text-only --out "$work/text_check.json"`.
Run the full check before GPU work.

```bash
source .venv/bin/activate
unset CLUVI_MODEL CLUVI_DATASET
mkdir -p outputs/adapters
work=$(mktemp -d outputs/adapters/amazon-v2.XXXXXXXX) || exit 1
echo "$work"
bash scripts/run_amazon.sh check "$work"
bash scripts/run_amazon.sh baseline "$work"
bash scripts/run_amazon.sh smoke "$work"
```

The optional baseline above is independent of the stability checks.
Run the stress stage once. It samples ordinary, four-image, visually large,
long-review, long-sequence and grounded examples. No OOM is required.
Inspect per-row final dimensions, successful updates, peak allocated and
reserved bytes, OOM counts and recoveries in `stress/stress_report.json`.
Detailed attempts are in `attempts.jsonl` and terminal failures in
`unrecovered.jsonl`. Optimizer OOM aborts immediately.

```bash
bash scripts/run_amazon.sh stress "$work"
nohup bash scripts/run_amazon.sh overnight "$work" > "$work/overnight.log" 2>&1 < /dev/null &
pid=$!
tail -F "$work/overnight.log"
```

Overnight runs stress if absent. It requires matching stress configuration,
32 successful rows and reload verification. Full training starts from
V1-Adaptive. The final reload and validation require planned, completed and
unique successful counts of 6,537 and zero missing, never-successful and
unattempted rows. Failures stop the pipeline. Use `train` instead of
`overnight` to train without automatic validation.

Follow `tail -F "$work/train/loss.jsonl"` for per-update progress and
`nvidia-smi -l 2` for GPU usage. Stop tail with Ctrl-C. For an intentional
pause, verify the training PID before sending TERM to the Python process.

```bash
ps -fp "$(cat "$work/train/training.pid")"
kill -TERM "$(cat "$work/train/training.pid")"
```

Wait for the trainer to stop. It saves at a safe row boundary. In a new shell
restore the environment and set `work` to the same relative directory.
Resume only a trusted full single-epoch Amazon run. The smoke and stress
stages use fresh directories and are not resumable.

```bash
log=$(mktemp "$work/resume.XXXXXXXX")
nohup bash scripts/run_amazon.sh resume "$work" > "$log" 2>&1 < /dev/null &
pid=$!
tail -F "$log"
wait "$pid" && bash scripts/run_amazon.sh verify "$work" &&
    bash scripts/run_amazon.sh evaluate "$work"
```

## Checkpoint semantics

The initial, periodic, clean-stop and final checkpoints contain PEFT weights,
AdamW and scheduler state, Python/NumPy/Torch CPU and CUDA RNGs, shuffled
IDs, cursor, completed IDs, retry queue, terminal failures and log snapshots.
A temporary directory is renamed after writing the checksum manifest.
The latest published checkpoint must match checksums, source weight SHA,
config, revisions, prompt, dataset and parameter order. Hidden partial saves
are ignored. Same-step saves preserve `checkpoint-N` and add `checkpoint-N-g1`,
`checkpoint-N-g2` and so on. Resume checks steps and generations in descending
numeric order, warns on corrupt snapshots and uses the newest valid one.
A run identity or parameter order mismatch still stops restoration.

After a hard crash, work since the last committed checkpoint must be replayed.
Restoring both weights and logs avoids double application. Interrupted logs
are preserved in `interrupted-*`. Allow about 7 GB for the regular state
checkpoints alone, plus final and intermediate adapters and extra stops.
Inspect `train/run_config.json` for selected IDs and initialization verification.
Keep all raw artifacts local. Compare `baseline/metrics.json` with
`continued/metrics.json`. Never select checkpoints on test rows.
