# Confidence Estimation

본 문서는 저장된 결과의 사후 정리이며 이번 정리 작업에서 GPU 실행이나 평가 재계산은 하지 않았다. [Dataset & Metrics](../docs/DATASET.md)와 [Training & Reproduction](../docs/TRAINING.md)의 공통 제약을 적용한다. Accuracy와 Macro-F1은 0–1 scale로 표시한다.

## Motivation

정확도 하나로는 어떤 개별 예측을 사람이 검수해야 하는지 알 수 없다. 추가 학습 없이 생성 token의 확률 정보를 재사용할 수 있다면 검수 우선순위를 정할 수 있다. 질문은 **불확실성 신호가 실제 오류를 순위화하는가**, **수용 coverage를 줄였을 때 잔여 오류와 검수 효율은 어떻게 변하는가**이다.

## Method

생성 JSON에서 field 문자열의 문자 범위를 찾고 tokenizer의 누적 decoding 경계와 겹치는 token 위치를 선택한다. 해당 token의 선택 확률, 전체 vocabulary entropy, top-2 logit 차이를 집계한다.

$$\overline{\ell}_f=\frac1{|T_f|}\sum_{t\in T_f}\log p_t(y_t),\quad H_t=-\sum_v p_t(v)\log p_t(v).$$

Geometric mean probability는 exp(mean logprob), MinProb는 선택 token 확률의 최솟값이다. Margin은 top-2 logits 차이의 평균이다. 오류를 positive로 두고 LogProb/MinProb/Margin의 부호를 뒤집어 오류 위험 방향으로 맞춘다. Confidence 문자열과 정규화 prediction이 일치하는 field만 분석한다.

위험이 낮은 순서로 k개를 수용할 때 coverage=k/n, risk=수용 오류 수/k이다. AURC는 k=1…n의 risk 평균이다. 이는 모델을 재학습하거나 확률을 calibration하는 절차가 아니다.

## Setup

| Setting | Value |
|---|---|
| Base model | Qwen/Qwen2.5-VL-7B-Instruct |
| Adapter | QLoRA epoch-3 (학습 비교에서는 B0 / E1 / E2 / E3) |
| Inference | 4-bit NF4; greedy; prompt v1.1 |
| Input / Output | 최대 이미지 4장; max_new_tokens=512 |
| Population | Silver Validation 100; Human Test와 구분 |
| Signals | LogProb / MinProb / Entropy / Margin |
| Coverage | 1.00 / .95 / .90 / .80 / .70 / .60 / .50 |
| Evaluation | Error AUROC, AUPRC, AURC; field별 유효 confidence |


## Results

| Field | Signal | Error AUROC | AURC | Accuracy at 80% coverage |
|---|---|---:|---:|---:|
| part_scope | Entropy | 0.8205 | 0.0252 | 0.9500 |
| part | Entropy | 0.6484 | 0.1213 | 0.8625 |
| group6 | MinProb | 0.8206 | 0.0443 | 0.9250 |
| defect | Margin | 0.7463 | 0.0952 | 0.9000 |
| visibility | MinProb | 0.8015 | 0.0445 | 0.9250 |


### All Signals

Error가 positive이며 AUPRC의 무작위 기준은 field error rate다. Group5·grounding confidence는 구현하지 않았다.

| Field | Signal | Error rate | AUROC | AUPRC |
|---|---|---:|---:|---:|
| part_scope | LogProb | 0.0900 | 0.8193 | 0.3897 |
| part_scope | MinProb | 0.0900 | 0.8181 | 0.3822 |
| part_scope | Entropy | 0.0900 | 0.8205 | 0.3544 |
| part_scope | Margin | 0.0900 | 0.8089 | 0.4477 |
| part | LogProb | 0.1800 | 0.6335 | 0.3939 |
| part | MinProb | 0.1800 | 0.6328 | 0.4078 |
| part | Entropy | 0.1800 | 0.6484 | 0.4178 |
| part | Margin | 0.1800 | 0.6172 | 0.3597 |
| group6 | LogProb | 0.1400 | 0.8148 | 0.4661 |
| group6 | MinProb | 0.1400 | 0.8206 | 0.5368 |
| group6 | Entropy | 0.1400 | 0.8015 | 0.4070 |
| group6 | Margin | 0.1400 | 0.7454 | 0.4210 |
| defect | LogProb | 0.1700 | 0.6960 | 0.5617 |
| defect | MinProb | 0.1700 | 0.6442 | 0.4833 |
| defect | Entropy | 0.1700 | 0.6995 | 0.5688 |
| defect | Margin | 0.1700 | 0.7463 | 0.5708 |
| visibility | LogProb | 0.1400 | 0.7733 | 0.3020 |
| visibility | MinProb | 0.1400 | 0.8015 | 0.3380 |
| visibility | Entropy | 0.1400 | 0.7666 | 0.2925 |
| visibility | Margin | 0.1400 | 0.5096 | 0.1421 |

## Analysis

### Observations

group6 MinProb AUROC 0.8206은 이 표본에서 오류 순위화 신호가 있음을 보여준다. Defect는 80%만 수용할 때 Accuracy 0.90이지만 전체 예측의 정확도 개선이 아니라 20%를 검수 대상으로 제외한 결과다. Part의 신호는 상대적으로 약하다.

### Metric Interpretation

Field별 최선 신호가 다르고 coverage를 낮춰도 Accuracy가 단조 증가하지 않는 구간이 있다.

### Hypotheses and Evidence

순위 신호는 일부 오류를 앞에 모으지만 모든 오류를 분리하지 못한다. AUROC가 높다는 사실만으로 확률 calibration을 주장할 수 없다.

### Implications

Signal 선택은 별도 calibration split에서 수행하고 고정 threshold를 독립 Human 집단에서 평가해야 한다.

## Limitations

calibration·ECE 검증은 없다. Signal 선택과 risk-coverage 보고가 같은 validation에 기반하므로 독립 평가 성능이 아니다. Confidence run과 다른 Full run의 field 값이 항상 같다고 가정하지 않는다.

## Reproduction

명령은 repository root 기준이다. 아래 명령은 **Static review only**: CLI와 경로를 코드에서 확인했지만 이번 작업에서 실행하지 않았으며, 원래 shell command 전체가 기록되었다고 주장하지 않는다. 기존 로그·metadata·결과는 **Historical run evidence**로 구분한다. GPU, 데이터 접근 권한, 호환 환경 및 adapter가 필요하다. 원본과 다른 `outputs/reproduction/`를 사용한다. 분석 스크립트는 기존 `outputs/preds/`와 `outputs/analysis/`를 하드코딩하므로 실행 전 원본 덮어쓰기 여부를 확인해야 한다.

```bash
cluvi-predict --config configs/qlora_v11.yaml --adapter outputs/adapters/qlora-v11-retry/epoch-3 --split validation --confidence --out outputs/reproduction/confidence.jsonl
```

**Historical run evidence:** qlora_confidence_validation.config.json 및 [confidence](../results/analysis/confidence.json), [risk_coverage](../results/analysis/risk_coverage.json). 분석 scripts/analyze_confidence.py, analyze_risk_coverage.py는 고정 입력 경로를 사용한다.

## Key Findings

- 오류 순위화 신호는 존재하나 field마다 강도가 다르다.
- 선택적 수용의 Accuracy 향상은 전체 예측 정확도 개선이 아니다.
- 다음 candidate 실험은 token likelihood를 검수 신호가 아닌 직접 선택 점수로 사용할 수 있는지 묻는다.
