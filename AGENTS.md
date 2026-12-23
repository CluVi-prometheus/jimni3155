# CluVi — Agent Instructions

## Project Overview

CluVi is a multimodal research project for structured customer complaint analysis using vision-language models.

The current research focuses on domain adaptation, efficient visual inference, and model reliability.

## Repository Structure

- `src/cluvi/`: Core model, training, inference, and evaluation code
- `configs/`: Model and experiment configurations
- `scripts/`: Experiment execution and analysis scripts
- `experiments/`: Individual experiment reports
- `docs/`: Dataset, training, and environment documentation
- `results/`: Reviewed aggregate experiment results
- `tests/`: Unit tests
- `outputs/`: Local experiment artifacts
- `data/`: Local datasets and caches

## Development Guidelines

- Preserve the existing package structure unless a refactor is explicitly requested.
- Prefer reusable modules and configuration-driven experiments.
- Avoid unnecessary dependencies and duplicated implementations.
- Maintain compatibility with existing training and inference workflows.
- Avoid machine-specific absolute paths.
- Do not modify unrelated files.

## Model and Dataset

- Base model: Qwen/Qwen2.5-VL-7B-Instruct
- Reference adapter: CluVi-prometheus/cluvi-qwen2.5-vl-7b-qlora
- Dataset: CESAMARD Defect v4 with v3 split identifiers

Refer to `docs/DATASET.md` and `docs/TRAINING.md` for exact definitions and experimental settings.

Do not change dataset splits, taxonomy, prompt formats, or evaluation protocols without explicit approval.

## Experiment Guidelines

- Define a research question and baseline before introducing a new method.
- Change one experimental factor at a time whenever possible.
- Keep comparison settings consistent.
- Record configurations, seeds, model revisions, and evaluation metrics.
- Preserve negative results and failed experiments.
- Distinguish observed findings from unverified hypotheses.
- Do not fabricate results or report unexecuted experiments as completed.
- Keep validation and test evaluations separate.
- Do not use test results for hyperparameter selection.

## Evaluation Guidelines

- Distinguish accuracy from Macro-F1.
- Report evaluation sample counts and field-specific annotation availability.
- Consider class imbalance when interpreting results.
- Maintain consistent metric definitions across comparisons.
- Report both predictive performance and computational cost when relevant.

## Artifact Management

- Save new experiment outputs to separate directories.
- Never overwrite or delete previous experiment artifacts without approval.
- Keep raw predictions, datasets, checkpoints, and caches out of Git.
- Store model weights separately on Hugging Face.
- Include only reviewed aggregate results in the repository.
- Never expose credentials, access tokens, or private data.

## Documentation

Maintain experiment documentation under `experiments/`.

Each experiment report should include:

1. Motivation
2. Method
3. Experimental Setup
4. Results
5. Analysis and Discussion
6. Limitations
7. Reproduction

Clearly distinguish historical execution evidence from commands that have only been reviewed statically.

## Execution and Git

- Obtain approval before running new GPU training or large-scale inference.
- Perform lightweight tests and static checks when appropriate.
- Do not commit, push, rewrite Git history, or publish artifacts without explicit authorization.