
# CluVi

Multimodal Customer Complaint Analysis with Vision-Language Models

**Work in Progress**

## Overview

CluVi is a multimodal AI research project for structured analysis of e-commerce customer complaints using review text and product images.

The project investigates domain-specific adaptation, efficient visual inference, and reliable prediction in vision-language models.

## Research Directions

- Parameter-efficient domain adaptation
- Visual token optimization and resolution scaling
- Inference-time accuracy improvement
- Field-level confidence estimation
- Visual robustness and model behavior analysis

## Architecture

```mermaid
flowchart LR
    A[Review Text] --> C[Qwen2.5-VL-7B + QLoRA]
    B[Product Images] --> C
    C --> D[Structured Predictions]
    C --> E[Field-level Confidence]
    D --> F[Defect Classification]
    D --> G[Visual Grounding]
```

The model generates structured JSON predictions covering:

- Part scope
- Affected product part
- Coarse defect category (6 classes)
- Fine-grained defect category (27 classes)
- Defect visibility
- Supporting visual regions

## Dataset

CluVi uses a customized version of the CESAMARD dataset with structured multimodal defect annotations.

The current experimental pipeline uses v4 data with split identifiers defined in v3.

| Training | Validation | Test |
|---:|---:|---:|
| 881 | 100 | 185 |

Training and validation use silver annotations. Test evaluation is performed on available ground-truth fields, including a human-verified subset.

- [CESAMARD Defect v3](https://huggingface.co/datasets/CluVi-prometheus/cesamard-defect-v3)
- [CESAMARD Defect v4](https://huggingface.co/datasets/CluVi-prometheus/cesamard-defect-v4)
- [Dataset Documentation](docs/DATASET.md)

## Model

| Configuration | Details |
|---|---|
| Backbone | Qwen2.5-VL-7B-Instruct |
| Fine-tuning | QLoRA |
| Quantization | 4-bit NF4 |
| Training Precision | BF16 |
| LoRA Rank / Alpha | 16 / 32 |
| Training Samples | 881 |
| Epochs | 3 |
| Optimizer Updates | 2,643 |
| Currently observed GPU | NVIDIA RTX PRO 5000 Blackwell; historical hardware not independently pinned |

- [Base Model](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct)
- [CluVi QLoRA Adapter](https://huggingface.co/CluVi-prometheus/cluvi-qwen2.5-vl-7b-qlora)
- [Training Documentation](docs/TRAINING.md)

## Experimental Results

### Domain Adaptation

Results on the silver validation split (n=100).

| Metric | Base | QLoRA | Improvement |
|---|---:|---:|---:|
| Group6 Accuracy | 0.5700 | 0.8600 | +29.00 pp |
| Group6 Macro-F1 | 0.5602 | 0.8508 | +29.06 pp |
| Fine Defect Accuracy | 0.4400 | 0.8300 | +39.00 pp |
| Fine Defect Macro-F1 | 0.2913 | 0.6929 | +40.16 pp |

### Human-verified Evaluation

Results on the human-verified test_blind subset (n=54 per reported field).

| Metric | Base | QLoRA |
|---|---:|---:|
| Group6 Accuracy | 0.4074 | 0.5926 |
| Group6 Macro-F1 | 0.3847 | 0.6151 |
| Visibility Accuracy | 0.3519 | 0.7407 |
| Visibility Macro-F1 | 0.2876 | 0.7221 |

### Inference Efficiency and Reliability

Preliminary experiments on the silver validation split indicate that:

- Reduced visual computation can preserve much of the classification performance.
- Resolution25 reduced median E2E latency from 1809.604 ms (Full) to 1130.355 ms (37.5%); this is a recorded single-environment comparison.
- Field-level confidence signals achieved an error detection AUROC of up to 0.8206 for Group6 classification.
- Sensitivity to visual perturbations varied across output fields and complaint categories.

These findings are exploratory and require further validation.

## Research Experiments

| Experiment | Research Focus |
|---|---|
| 01 | [Domain Adaptation](experiments/01_domain_adaptation.md) |
| 02 | [Visual Token Optimization](experiments/02_visual_token_optimization.md) |
| 03 | [Inference-time Accuracy Improvement](experiments/03_inference_accuracy.md) |
| 04 | [Field-level Confidence Estimation](experiments/04_confidence_estimation.md) |
| 05 | [Hierarchical Candidate Scoring](experiments/05_hierarchical_candidate_scoring.md) |
| 06 | [Visual Counterfactual Analysis](experiments/06_visual_counterfactual.md) |
| 07 | [Visual Contrastive Decoding](experiments/07_visual_contrastive_decoding.md) |
| 08 | [Vision-Language Merger Adaptation](experiments/08_merger_adaptation.md) |
| 09 | [Adaptive Resolution Retry and Progressive Adaptation](experiments/09_merger_memory_progressive.md) |
| 10 | [Amazon continued fine-tuning](experiments/10_amazon_continued.md) |
| 11 | [Amazon Stage 2](experiments/11_amazon_stage2.md) |
| 12 | [Amazon Stage 3 and CESAMARD retention](experiments/12_amazon_stage3.md) |

Merger experiments on CESAMARD Defect v4 are closed. V1 completed 2,147/2,643 updates.
Adaptive Resolution Retry restored full coverage for V1-Adaptive and V2.
On 100 validation rows, V1-Adaptive showed the best overall balance across classification
and grounding. V2 stayed close to V0 with all 392 language adapter tensors unchanged.
Training resolution and merger effects remain confounded. See the [run summaries](results/merger/).

## Amazon Stage 3

The final [Amazon adapter](https://huggingface.co/CluVi-prometheus/cluvi-qwen2.5-vl-7b-amazon/tree/3c2bdb24185fe27cd006df8f8c1ae4b9d0f94a5e) is private.
Revision `3c2bdb24185fe27cd006df8f8c1ae4b9d0f94a5e` contains the unmerged language and visual merger LoRA.
From the repository root on a new server, run `bash scripts/setup.sh` once if no environment exists.

```bash
source .venv/bin/activate
hf auth login
bash scripts/download_amazon_adapter.sh
```

An authorized `HF_TOKEN` supplied by a secret manager also works in place of interactive login.
The script verifies both files and refuses existing destinations. The default is
`outputs/releases/amazon-stage3`. Pass a fresh directory as the first argument to change it.
See [validation reproduction](experiments/12_amazon_stage3.md#reproduction)
and [Amazon validation results](results/amazon/comparison.json).

[CESAMARD validation](results/amazon/cesamard_retention.json) showed lower Macro-F1
on five of six classification fields and improved grounding across all three metrics
relative to V1-Adaptive. Amazon Human Test remains unused for final system evaluation.

Aggregate evaluation and analysis outputs are available in [results/](results/).

## Getting Started

From your cloned repository root (Linux, Python 3.11):

```bash
bash scripts/setup.sh
source .venv/bin/activate
hf auth login
bash scripts/download_adapter.sh
```

These scripts have been statically checked; installation on a new server and GPU inference have not been executed in this restoration task. See [QUICKSTART](QUICKSTART.md) for inference commands and [ENVIRONMENT](docs/ENVIRONMENT.md) for observed versions, pinned adapter revision, verified weight SHA256, and the separate HAWK runtime. The lockfile captures the currently retained experiment environment, not a proven historical environment for every run.

## Repository Structure

```text
.
├── configs/       # Model and experiment configurations
├── src/cluvi/     # Core implementation
├── scripts/       # Experiment execution and analysis
├── experiments/   # Individual experiment reports
├── docs/          # Technical documentation
├── results/       # Aggregate experimental results
├── tests/         # Unit tests
├── AGENTS.md
└── pyproject.toml
```

## Limitations

- The training dataset contains automatically generated annotations.
- Class imbalance affects the interpretation of classification metrics.
- Fine-grained visual grounding remains challenging.
- Most inference optimization experiments use a limited silver validation set.
- Some historical experiments require additional external dependencies.

## Project Status

CluVi is under active development. The repository documents the current research implementation and experimental findings rather than a production-ready system.

## Team

CluVi — Prometheus

## Recorded Trainable Parameters

학습 로그에서 trainable parameters **40,370,176**, total parameters **8,332,536,832**, trainable ratio **0.4845%**를 확인했다. 출처: `outputs/logs/qlora_v11_retry_3epoch.log`. 이는 로그의 parameter accounting이며 GPU 메모리 비율을 뜻하지 않는다.

## Portable Paths

Python entry points resolve relative config/input/output paths against the source repository root, independently of CWD. Direct scripts may be invoked by their absolute checkout path. Shell examples that name `scripts/...` still assume a shell at the repository root; otherwise pass the script's absolute path. Use editable installation; wheel-only resource discovery is not supported without `CLUVI_ROOT` (absolute path).

External resources: `HAWK_ROOT` is required for the HAWK wrapper. `CLUVI_MODEL`, `CLUVI_DATASET`, `CLUVI_SPLIT_DATASET` accept Hub IDs or explicit local paths; use `./` for repository-relative local resource paths. `CLUVI_ADAPTER` or `--adapter` selects adapter weights. `CLUVI_EVAL_CACHE` overrides the cache root. Local datasets must expose the same configurations/splits as the original Hub loader; arbitrary `save_to_disk` directories are not supported. HF cache/auth can be configured through Hugging Face environment variables. No private checkout path is assumed.
