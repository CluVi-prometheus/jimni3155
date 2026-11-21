# Inference Accuracy

본 문서는 저장된 결과의 사후 정리이며 이번 정리 작업에서 GPU 실행이나 평가 재계산은 하지 않았다. [Dataset & Metrics](../docs/DATASET.md)와 [Training & Reproduction](../docs/TRAINING.md)의 공통 제약을 적용한다. Accuracy와 Macro-F1은 0–1 scale로 표시한다.

## Motivation

Pruning 조건마다 일부 예측이 달라지면 단일 해상도·단일 실행이 놓친 정답을 다른 조건이 제공할 가능성이 있다. 반대로 해상도를 높이거나 여러 실행을 합치는 비용만 늘 수 있다. **입력 해상도 증가가 품질을 일관되게 높이는가**, **후보 간 보완성이 정답 없이 계산하는 consensus로 실현되는가**를 구분한다.

## Method

High150/200은 min_pixels를 유지하고 max_pixels만 높인다. Voting은 5개 field의 후보 간 일치 횟수를 합산하여 가장 합의가 높은 **후보 전체**를 고른다. Field를 개별 합성하지 않으며 동점은 첫 후보 Full 우선이다.

$$S(c)=\sum_{f\in F}\sum_j\mathbf1[\hat y_f^{(c)}=\hat y_f^{(j)}].$$

Oracle는 field마다 정답인 후보가 하나라도 있는지를 평가한다.

$$A_{oracle,f}=\frac1N\sum_i\mathbf1[\exists c:\hat y_{if}^{(c)}=y_{if}].$$

Oracle는 gold를 사용하므로 실행 가능한 선택 정책이 아니다. Consensus와 Oracle를 분리해 후보 다양성과 선택 능력을 평가한다.

## Setup

| Setting | Value |
|---|---|
| Base model | Qwen/Qwen2.5-VL-7B-Instruct |
| Adapter | QLoRA epoch-3 (학습 비교에서는 B0 / E1 / E2 / E3) |
| Inference | 4-bit NF4; greedy; prompt v1.1 |
| Input / Output | 최대 이미지 4장; max_new_tokens=512 |
| Population | Silver Validation 100; Human Test와 구분 |
| High150 max_pixels | 1505280 |
| High200 max_pixels | 2007040 |
| Voting fields | part_scope, part, group6, defect, visibility |
| Tie breaking | Full 우선 |


## Results

| Run | group6 Accuracy | group6 Macro-F1 | defect Accuracy | defect Macro-F1 |
|---|---:|---:|---:|---:|
| qlora_hawk100_validation | 0.8600 | 0.8508 | 0.8300 | 0.6929 |
| qlora_highres150_validation | 0.8600 | 0.8508 | 0.8400 | 0.7383 |
| qlora_highres200_validation | 0.8500 | 0.8323 | 0.8300 | 0.6918 |

Combined Oracle의 defect Accuracy는 0.83 → 0.84 (추가 정답 1개), part는 0.82 → 0.86이다. Voting별 수치는 [refinement.json](../results/analysis/refinement.json)에 보존했다.

### Field-level Metrics and Baseline Deltas

공식 evaluator 값이다. Δ Accuracy는 첫 run 대비 percentage points, Δ F1은 0–1 scale의 차이다. 반올림 전 저장값에서 차이를 계산했으며 평가를 재실행하지 않았다.

| Run | Field | n | Accuracy | Δ Accuracy (pp) | Macro-F1 | Δ F1 |
|---|---|---:|---:|---:|---:|---:|
| qlora_hawk100_validation | part_scope | 100 | 0.9100 | 0.0000 | 0.6272 | 0.0000 |
| qlora_hawk100_validation | part | 100 | 0.8200 | 0.0000 | 0.7435 | 0.0000 |
| qlora_hawk100_validation | group6 | 100 | 0.8600 | 0.0000 | 0.8508 | 0.0000 |
| qlora_hawk100_validation | group5 | 100 | 0.8800 | 0.0000 | 0.8649 | 0.0000 |
| qlora_hawk100_validation | defect | 100 | 0.8300 | 0.0000 | 0.6929 | 0.0000 |
| qlora_hawk100_validation | visibility | 100 | 0.8500 | 0.0000 | 0.7847 | 0.0000 |
| qlora_highres150_validation | part_scope | 100 | 0.9100 | 0.0000 | 0.6272 | 0.0000 |
| qlora_highres150_validation | part | 100 | 0.8400 | 2.0000 | 0.7691 | 0.0256 |
| qlora_highres150_validation | group6 | 100 | 0.8600 | 0.0000 | 0.8508 | 0.0000 |
| qlora_highres150_validation | group5 | 100 | 0.8800 | 0.0000 | 0.8649 | 0.0000 |
| qlora_highres150_validation | defect | 100 | 0.8400 | 1.0000 | 0.7383 | 0.0455 |
| qlora_highres150_validation | visibility | 100 | 0.8200 | -3.0000 | 0.7456 | -0.0391 |
| qlora_highres200_validation | part_scope | 100 | 0.9100 | 0.0000 | 0.6272 | 0.0000 |
| qlora_highres200_validation | part | 100 | 0.8000 | -2.0000 | 0.7186 | -0.0249 |
| qlora_highres200_validation | group6 | 100 | 0.8500 | -1.0000 | 0.8323 | -0.0185 |
| qlora_highres200_validation | group5 | 100 | 0.8700 | -1.0000 | 0.8427 | -0.0222 |
| qlora_highres200_validation | defect | 100 | 0.8300 | 0.0000 | 0.6918 | -0.0010 |
| qlora_highres200_validation | visibility | 100 | 0.8500 | 0.0000 | 0.7788 | -0.0058 |

| Run | Grounding n | Mean IoU | IoU@0.5 | Pointing Accuracy |
|---|---:|---:|---:|---:|
| qlora_hawk100_validation | 48 | 0.2913 | 0.3333 | 0.4792 |
| qlora_highres150_validation | 48 | 0.2918 | 0.3333 | 0.4792 |
| qlora_highres200_validation | 48 | 0.2944 | 0.3333 | 0.4792 |

### Consensus Results (Analysis Macro-F1)

공식 label 집합과 다른 분석 정의다. Δ는 분석 Full 기준이다. Group5와 grounding은 이 분석에서 평가하지 않았다.

| Method | Field | Accuracy | Δ Accuracy (pp) | Macro-F1 | Δ F1 |
|---|---|---:|---:|---:|---:|
| Full | part_scope | 0.9100 | +0.00 | 0.6272 | +0.0000 |
| Full | part | 0.8200 | +0.00 | 0.6884 | +0.0000 |
| Full | group6 | 0.8600 | +0.00 | 0.8508 | +0.0000 |
| Full | defect | 0.8300 | +0.00 | 0.6351 | +0.0000 |
| Full | visibility | 0.8500 | +0.00 | 0.7847 | +0.0000 |
| ResVote3 | part_scope | 0.9100 | +0.00 | 0.6272 | +0.0000 |
| ResVote3 | part | 0.8200 | +0.00 | 0.6782 | -0.0102 |
| ResVote3 | group6 | 0.8500 | -1.00 | 0.8323 | -0.0185 |
| ResVote3 | defect | 0.8300 | +0.00 | 0.6618 | +0.0266 |
| ResVote3 | visibility | 0.8500 | +0.00 | 0.7788 | -0.0058 |
| ResVote4 | part_scope | 0.9100 | +0.00 | 0.6272 | +0.0000 |
| ResVote4 | part | 0.8200 | +0.00 | 0.6782 | -0.0102 |
| ResVote4 | group6 | 0.8500 | -1.00 | 0.8323 | -0.0185 |
| ResVote4 | defect | 0.8300 | +0.00 | 0.6618 | +0.0266 |
| ResVote4 | visibility | 0.8500 | +0.00 | 0.7788 | -0.0058 |
| HAWKVote3 | part_scope | 0.9100 | +0.00 | 0.6272 | +0.0000 |
| HAWKVote3 | part | 0.8200 | +0.00 | 0.6817 | -0.0068 |
| HAWKVote3 | group6 | 0.8700 | +1.00 | 0.8646 | +0.0138 |
| HAWKVote3 | defect | 0.8400 | +1.00 | 0.6715 | +0.0363 |
| HAWKVote3 | visibility | 0.8600 | +1.00 | 0.7918 | +0.0071 |
| CombinedVote5 | part_scope | 0.9100 | +0.00 | 0.6272 | +0.0000 |
| CombinedVote5 | part | 0.8200 | +0.00 | 0.6715 | -0.0170 |
| CombinedVote5 | group6 | 0.8700 | +1.00 | 0.8646 | +0.0138 |
| CombinedVote5 | defect | 0.8400 | +1.00 | 0.6715 | +0.0363 |
| CombinedVote5 | visibility | 0.8700 | +2.00 | 0.7995 | +0.0148 |

## Analysis

### Observations

High150에서 defect F1이 개선되지만 High200으로 단조 증가하지 않는다. 더 많은 pixel이 항상 좋은 예측을 만드는 것은 이 결과에서 지지되지 않는다. Oracle의 이득은 실제 선택 가능 성능이 아니다.

### Metric Interpretation

High150의 defect 개선이 High200에서 유지되지 않으며 field별 응답도 다르다. Oracle와 voting은 다른 성능 개념이다.

### Hypotheses and Evidence

해상도가 바뀌며 시각 표현이 달라졌을 가능성은 있으나 어떤 특징이 원인인지는 추적하지 않았다.

### Implications

추가 후보를 늘리기 전에 후보 다양성의 이득과 선택 정책의 실패를 나누어 측정해야 한다.

## Limitations

refinement의 Macro-F1은 공식 evaluator와 label 집합이 다르다. 예를 들어 Full defect F1은 분석 0.6351, 공식 0.6929이다. Voting 결과는 다중 실행 비용을 합산하지 않으며 코드가 단일 실행 latency 필드를 제거한다. Oracle baseline visibility Accuracy=0.85와 confidence 실험의 0.86을 합쳐 쓰지 않는다.

## Reproduction

명령은 repository root 기준이다. 아래 명령은 **Static review only**: CLI와 경로를 코드에서 확인했지만 이번 작업에서 실행하지 않았으며, 원래 shell command 전체가 기록되었다고 주장하지 않는다. 기존 로그·metadata·결과는 **Historical run evidence**로 구분한다. GPU, 데이터 접근 권한, 호환 환경 및 adapter가 필요하다. 원본과 다른 `outputs/reproduction/`를 사용한다. 분석 스크립트는 기존 `outputs/preds/`와 `outputs/analysis/`를 하드코딩하므로 실행 전 원본 덮어쓰기 여부를 확인해야 한다.

```bash
cluvi-predict --config configs/inference/highres150.yaml --adapter outputs/adapters/qlora-v11-retry/epoch-3 --split validation --out outputs/reproduction/high150.jsonl
```

**Historical run evidence:** outputs/logs/highres_validation.log, [refinement](../results/analysis/refinement.json), [oracle](../results/analysis/oracle.json). 분석 구현 scripts/analyze_refinement.py, analyze_oracle.py, vote_predictions.py.

## Key Findings

- 해상도 확대의 효과는 단조롭지 않다.
- Oracle 상한과 실제 consensus 선택 성능은 분리해야 한다.
- 다음 실험은 여러 실행 대신 단일 생성의 confidence로 검수 우선순위를 평가한다.
