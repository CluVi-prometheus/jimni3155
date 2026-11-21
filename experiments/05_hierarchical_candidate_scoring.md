# Hierarchical Candidate Scoring

본 문서는 저장된 결과의 사후 정리이며 이번 정리 작업에서 GPU 실행이나 평가 재계산은 하지 않았다. [Dataset & Metrics](../docs/DATASET.md)와 [Training & Reproduction](../docs/TRAINING.md)의 공통 제약을 적용한다. Accuracy와 Macro-F1은 0–1 scale로 표시한다.

## Motivation

Greedy generation은 각 token에서 국소 선택을 하며 가능한 taxonomy 조합 전체를 비교하지 않는다. 유효 후보를 모두 평가하면 잘못된 조합을 제한할 수 있지만, prefix likelihood가 분류 정답성과 일치한다는 보장은 없다. **27개 유효 조합의 likelihood 최대화가 greedy보다 좋은가**, **길이 정규화가 도움이 되는가**를 검증한다.

## Method

Taxonomy의 유효 group6–defect 27개 조합을 JSON prefix로 만들고 마지막 delimiter까지 token화한다. 모든 후보의 공통 prefix 길이를 찾은 뒤 이를 제외한 위치를 teacher forcing으로 점수화한다. 각 후보는 cache 없이 별도 forward한다.

$$s_{sum}(c)=\sum_{t\in T_c}\log p(c_t\mid x,c_{<t}),\qquad s_{mean}(c)=s_{sum}(c)/|T_c|.$$

두 점수의 argmax를 각각 선택해 기존 greedy prediction과 비교한다. 별도의 계층별 classifier나 전체 답변 재생성이 아니라 유효 조합 prefix의 joint scoring이다. 학습 모듈을 추가하거나 adapter를 갱신하지 않는다.

## Setup

| Setting | Value |
|---|---|
| Base model | Qwen/Qwen2.5-VL-7B-Instruct |
| Adapter | QLoRA epoch-3 (학습 비교에서는 B0 / E1 / E2 / E3) |
| Inference | 4-bit NF4; greedy; prompt v1.1 |
| Input / Output | 최대 이미지 4장; 후보는 teacher-forced prefix scoring. max_new_tokens=512는 baseline 생성 설정이며 scoring 길이 제한이 아님 |
| Population | Silver Validation 100; Human Test와 구분 |
| Candidates | 27 valid group6–defect pairs |
| Scores | SumLogProb / MeanLogProb |
| Baseline | 기존 confidence run의 greedy prediction |
| Forward | 후보별 실행; use_cache=False |


## Results

| Method | group6 Accuracy | group6 Macro-F1 | defect Accuracy | defect Macro-F1 |
|---|---:|---:|---:|---:|
| Greedy | 0.8600 | 0.8508 | 0.8300 | 0.6351 |
| SumLogProb | 0.5300 | 0.5694 | 0.4600 | 0.3293 |
| MeanLogProb | 0.4400 | 0.3890 | 0.3500 | 0.2344 |


### Error Transitions

이 실험은 group6·defect만 평가했다. 다른 field와 grounding의 개선은 주장하지 않는다. Macro-F1은 분석 정의다.

| Field | Method | Δ Accuracy (pp) | Δ Macro-F1 | W→C | C→W |
|---|---|---:|---:|---:|---:|
| group6 | SumLogProb | -33.00 | -0.2814 | 2 | 35 |
| group6 | MeanLogProb | -42.00 | -0.4618 | 1 | 43 |
| defect | SumLogProb | -37.00 | -0.3058 | 1 | 38 |
| defect | MeanLogProb | -48.00 | -0.4008 | 3 | 51 |

## Analysis

### Observations

SumLogProb defect는 Greedy 대비 오답→정답 1개, 정답→오답 38개다. Mean normalization도 회복하지 못했다. 이 scoring objective가 기존 생성보다 유리하다는 가설은 본 실험에서 지지되지 않았다.

### Metric Interpretation

Sum과 Mean 모두 Greedy보다 낮으며 길이 정규화가 성능을 복구하지 못했다.

### Hypotheses and Evidence

Prefix likelihood와 분류 목적의 불일치, token 길이 효과는 가능한 가설이다. 두 점수만으로 원인을 분리할 수 없고 confidence 낮은 샘플에만 유효한지도 검증하지 않았다.

### Implications

점수 정렬·prefix 경계 검증과 정답 후보 rank 분석을 먼저 수행한 뒤 모델 이해력 문제로 해석해야 한다.

## Limitations

길이 편향이나 prefix objective와 생성의 차이는 가능한 설명이지만 원인 분리 실험이 없다. 분석 Macro-F1은 gold/prediction 합집합이다. 과거 실행은 adapter와 baseline 파일을 하드코딩했다. 현재는 --adapter/CLUVI_ADAPTER 및 --baseline으로 지정할 수 있지만 실행 metadata 저장은 여전히 부족하다.

## Reproduction

명령은 repository root 기준이다. 아래 명령은 **Static review only**: CLI와 경로를 코드에서 확인했지만 이번 작업에서 실행하지 않았으며, 원래 shell command 전체가 기록되었다고 주장하지 않는다. 기존 로그·metadata·결과는 **Historical run evidence**로 구분한다. GPU, 데이터 접근 권한, 호환 환경 및 adapter가 필요하다. 원본과 다른 `outputs/reproduction/`를 사용한다. 분석 스크립트는 기존 `outputs/preds/`와 `outputs/analysis/`를 하드코딩하므로 실행 전 원본 덮어쓰기 여부를 확인해야 한다.

```bash
python scripts/run_candidate_scoring.py --out outputs/reproduction/candidate_validation.jsonl
```

**Historical run evidence:** outputs/logs/candidate_validation.log 및 [candidate.json](../results/analysis/candidate.json). Baseline outputs/preds/qlora_confidence_validation.jsonl이 별도로 필요하다.

## Key Findings

- 유효 후보 exhaustive scoring은 본 결과에서 Greedy를 개선하지 못했다.
- Mean normalization도 성능 저하를 해결하지 못했다.
- 다음 실험은 텍스트 기반 likelihood 비교를 넘어 이미지 교란에 대한 반응을 확인한다.
