# Visual Token Optimization

본 문서는 저장된 결과의 사후 정리이며 이번 정리 작업에서 GPU 실행이나 평가 재계산은 하지 않았다. [Dataset & Metrics](../docs/DATASET.md)와 [Training & Reproduction](../docs/TRAINING.md)의 공통 제약을 적용한다. Accuracy와 Macro-F1은 0–1 scale로 표시한다.

## Motivation

여러 이미지를 입력하는 VLM은 visual token 수에 따라 계산·메모리 부담이 커진다. 학습된 adapter를 고정하고 입력 정보량을 줄이는 접근이 필요하다. 연구 질문은 **decoder visual token을 줄여도 주요 field와 grounding을 유지할 수 있는가**, **HAWK 선택이 Random보다 유리한가**, **해상도 축소와 어떤 비용·품질 차이가 있는가**이다.

## Method

입력의 visual placeholder 수를 세고 HAWK wrapper에 keep ratio와 L2 score normalization을 전달한다. 생성 후 외부 HAWK가 보고한 원본·유지·제거 token 수와 prompt 길이의 일관성을 검사한다. 외부 scorer의 내부 계산은 이 저장소만으로 설명하거나 검증할 수 없다.

$$R=\frac{\sum_i K_i}{\sum_i V_i},\qquad L'_i=L_i-(V_i-K_i).$$

여기서 V는 원본 visual token, K는 유지 token이다. Completion slicing은 줄어든 prompt 길이를 사용한다. Random은 같은 HAWK 경로에서 selector만 교체하여 row ID와 seed에 따른 난수 순서로 token을 선택한다. Resolution은 processor의 min/max pixel budget을 줄여 visual encoder 입력부터 바꾼다. 따라서 같은 명목 비율도 같은 token 수나 같은 연산 절감량을 뜻하지 않는다.

## Setup

| Setting | Value |
|---|---|
| Base model | Qwen/Qwen2.5-VL-7B-Instruct |
| Adapter | QLoRA epoch-3 (학습 비교에서는 B0 / E1 / E2 / E3) |
| Inference | 4-bit NF4; greedy; prompt v1.1 |
| Input / Output | 최대 이미지 4장; max_new_tokens=512 |
| Population | Silver Validation 100; Human Test와 구분 |
| Keep ratios | 1.0 / 0.75 / 0.50 / 0.25 |
| Random seeds | 42 / 43 / 44 |
| Resolution configs | configs/optimization/ |
| External backend | HAWK; revision 미고정 |


## Results

| Run | group6 Accuracy | group6 Macro-F1 | defect Accuracy | defect Macro-F1 |
|---|---:|---:|---:|---:|
| qlora_hawk100_validation | 0.8600 | 0.8508 | 0.8300 | 0.6929 |
| qlora_hawk75_validation | 0.8700 | 0.8646 | 0.8400 | 0.7020 |
| qlora_hawk50_validation | 0.8700 | 0.8646 | 0.8400 | 0.7020 |
| qlora_hawk25_validation | 0.8700 | 0.8750 | 0.8200 | 0.6907 |
| qlora_resolution75_validation | 0.8600 | 0.8461 | 0.8400 | 0.7020 |
| qlora_resolution50_validation | 0.8600 | 0.8461 | 0.8400 | 0.7020 |
| qlora_resolution25_validation | 0.8500 | 0.8323 | 0.8200 | 0.6875 |


### Recorded Efficiency

| Run | Prefill median ms | E2E median ms | Peak allocated GB |
|---|---:|---:|---:|
| qlora_hawk100_validation | 529.665 | 1809.604 | 8.453 |
| qlora_hawk75_validation | 496.327 | 1754.733 | 7.985 |
| qlora_hawk50_validation | 441.696 | 1696.846 | 7.979 |
| qlora_hawk25_validation | 410.630 | 1622.538 | 7.979 |
| qlora_resolution25_validation | 232.058 | 1130.355 | 6.953 |

실측 집계이며 동일 장비의 반복 benchmark 분산은 제공하지 않는다. Random 9개 run의 원본 집계도 results/evaluation에 보존했다.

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
| qlora_hawk75_validation | part_scope | 100 | 0.9100 | 0.0000 | 0.6272 | 0.0000 |
| qlora_hawk75_validation | part | 100 | 0.8200 | 0.0000 | 0.7362 | -0.0073 |
| qlora_hawk75_validation | group6 | 100 | 0.8700 | 1.0000 | 0.8646 | 0.0138 |
| qlora_hawk75_validation | group5 | 100 | 0.8900 | 1.0000 | 0.8770 | 0.0121 |
| qlora_hawk75_validation | defect | 100 | 0.8400 | 1.0000 | 0.7020 | 0.0091 |
| qlora_hawk75_validation | visibility | 100 | 0.8600 | 1.0000 | 0.7918 | 0.0071 |
| qlora_hawk50_validation | part_scope | 100 | 0.9100 | 0.0000 | 0.6272 | 0.0000 |
| qlora_hawk50_validation | part | 100 | 0.8200 | 0.0000 | 0.7252 | -0.0183 |
| qlora_hawk50_validation | group6 | 100 | 0.8700 | 1.0000 | 0.8646 | 0.0138 |
| qlora_hawk50_validation | group5 | 100 | 0.8900 | 1.0000 | 0.8770 | 0.0121 |
| qlora_hawk50_validation | defect | 100 | 0.8400 | 1.0000 | 0.7020 | 0.0091 |
| qlora_hawk50_validation | visibility | 100 | 0.8700 | 2.0000 | 0.7995 | 0.0148 |
| qlora_hawk25_validation | part_scope | 100 | 0.9200 | 1.0000 | 0.7769 | 0.1497 |
| qlora_hawk25_validation | part | 100 | 0.8200 | 0.0000 | 0.7593 | 0.0158 |
| qlora_hawk25_validation | group6 | 100 | 0.8700 | 1.0000 | 0.8750 | 0.0242 |
| qlora_hawk25_validation | group5 | 100 | 0.9000 | 2.0000 | 0.8984 | 0.0335 |
| qlora_hawk25_validation | defect | 100 | 0.8200 | -1.0000 | 0.6907 | -0.0022 |
| qlora_hawk25_validation | visibility | 100 | 0.8600 | 1.0000 | 0.7923 | 0.0077 |
| qlora_resolution75_validation | part_scope | 100 | 0.9100 | 0.0000 | 0.6283 | 0.0012 |
| qlora_resolution75_validation | part | 100 | 0.8300 | 1.0000 | 0.7506 | 0.0071 |
| qlora_resolution75_validation | group6 | 100 | 0.8600 | 0.0000 | 0.8461 | -0.0047 |
| qlora_resolution75_validation | group5 | 100 | 0.8800 | 0.0000 | 0.8548 | -0.0101 |
| qlora_resolution75_validation | defect | 100 | 0.8400 | 1.0000 | 0.7020 | 0.0091 |
| qlora_resolution75_validation | visibility | 100 | 0.8500 | 0.0000 | 0.7783 | -0.0063 |
| qlora_resolution50_validation | part_scope | 100 | 0.9100 | 0.0000 | 0.6283 | 0.0012 |
| qlora_resolution50_validation | part | 100 | 0.8100 | -1.0000 | 0.7250 | -0.0185 |
| qlora_resolution50_validation | group6 | 100 | 0.8600 | 0.0000 | 0.8461 | -0.0047 |
| qlora_resolution50_validation | group5 | 100 | 0.8800 | 0.0000 | 0.8548 | -0.0101 |
| qlora_resolution50_validation | defect | 100 | 0.8400 | 1.0000 | 0.7020 | 0.0091 |
| qlora_resolution50_validation | visibility | 100 | 0.8600 | 1.0000 | 0.7923 | 0.0076 |
| qlora_resolution25_validation | part_scope | 100 | 0.9100 | 0.0000 | 0.6272 | 0.0000 |
| qlora_resolution25_validation | part | 100 | 0.8200 | 0.0000 | 0.6995 | -0.0440 |
| qlora_resolution25_validation | group6 | 100 | 0.8500 | -1.0000 | 0.8323 | -0.0185 |
| qlora_resolution25_validation | group5 | 100 | 0.8700 | -1.0000 | 0.8427 | -0.0222 |
| qlora_resolution25_validation | defect | 100 | 0.8200 | -1.0000 | 0.6875 | -0.0054 |
| qlora_resolution25_validation | visibility | 100 | 0.8400 | -1.0000 | 0.7658 | -0.0188 |
| qlora_random75_s42_validation | part_scope | 100 | 0.9100 | 0.0000 | 0.6272 | 0.0000 |
| qlora_random75_s42_validation | part | 100 | 0.8200 | 0.0000 | 0.7362 | -0.0073 |
| qlora_random75_s42_validation | group6 | 100 | 0.8700 | 1.0000 | 0.8646 | 0.0138 |
| qlora_random75_s42_validation | group5 | 100 | 0.8900 | 1.0000 | 0.8770 | 0.0121 |
| qlora_random75_s42_validation | defect | 100 | 0.8400 | 1.0000 | 0.7020 | 0.0091 |
| qlora_random75_s42_validation | visibility | 100 | 0.8700 | 2.0000 | 0.7995 | 0.0148 |
| qlora_random75_s43_validation | part_scope | 100 | 0.9100 | 0.0000 | 0.6272 | 0.0000 |
| qlora_random75_s43_validation | part | 100 | 0.8200 | 0.0000 | 0.7458 | 0.0023 |
| qlora_random75_s43_validation | group6 | 100 | 0.8600 | 0.0000 | 0.8508 | 0.0000 |
| qlora_random75_s43_validation | group5 | 100 | 0.8800 | 0.0000 | 0.8649 | 0.0000 |
| qlora_random75_s43_validation | defect | 100 | 0.8400 | 1.0000 | 0.7383 | 0.0455 |
| qlora_random75_s43_validation | visibility | 100 | 0.8600 | 1.0000 | 0.7923 | 0.0077 |
| qlora_random75_s44_validation | part_scope | 100 | 0.9100 | 0.0000 | 0.6272 | 0.0000 |
| qlora_random75_s44_validation | part | 100 | 0.8200 | 0.0000 | 0.7325 | -0.0110 |
| qlora_random75_s44_validation | group6 | 100 | 0.8600 | 0.0000 | 0.8508 | 0.0000 |
| qlora_random75_s44_validation | group5 | 100 | 0.8800 | 0.0000 | 0.8649 | 0.0000 |
| qlora_random75_s44_validation | defect | 100 | 0.8300 | 0.0000 | 0.6929 | 0.0000 |
| qlora_random75_s44_validation | visibility | 100 | 0.8600 | 1.0000 | 0.7923 | 0.0077 |
| qlora_random50_s42_validation | part_scope | 100 | 0.9100 | 0.0000 | 0.6283 | 0.0012 |
| qlora_random50_s42_validation | part | 100 | 0.8300 | 1.0000 | 0.7458 | 0.0023 |
| qlora_random50_s42_validation | group6 | 100 | 0.8700 | 1.0000 | 0.8646 | 0.0138 |
| qlora_random50_s42_validation | group5 | 100 | 0.8900 | 1.0000 | 0.8770 | 0.0121 |
| qlora_random50_s42_validation | defect | 100 | 0.8400 | 1.0000 | 0.7031 | 0.0102 |
| qlora_random50_s42_validation | visibility | 100 | 0.8600 | 1.0000 | 0.7918 | 0.0071 |
| qlora_random50_s43_validation | part_scope | 100 | 0.9100 | 0.0000 | 0.6272 | 0.0000 |
| qlora_random50_s43_validation | part | 100 | 0.8200 | 0.0000 | 0.7362 | -0.0073 |
| qlora_random50_s43_validation | group6 | 100 | 0.8600 | 0.0000 | 0.8461 | -0.0047 |
| qlora_random50_s43_validation | group5 | 100 | 0.8800 | 0.0000 | 0.8548 | -0.0101 |
| qlora_random50_s43_validation | defect | 100 | 0.8400 | 1.0000 | 0.7009 | 0.0080 |
| qlora_random50_s43_validation | visibility | 100 | 0.8500 | 0.0000 | 0.7734 | -0.0113 |
| qlora_random50_s44_validation | part_scope | 100 | 0.9100 | 0.0000 | 0.6272 | 0.0000 |
| qlora_random50_s44_validation | part | 100 | 0.8100 | -1.0000 | 0.7316 | -0.0119 |
| qlora_random50_s44_validation | group6 | 100 | 0.8600 | 0.0000 | 0.8508 | 0.0000 |
| qlora_random50_s44_validation | group5 | 100 | 0.8800 | 0.0000 | 0.8649 | 0.0000 |
| qlora_random50_s44_validation | defect | 100 | 0.8300 | 0.0000 | 0.6929 | 0.0000 |
| qlora_random50_s44_validation | visibility | 100 | 0.8500 | 0.0000 | 0.7852 | 0.0005 |
| qlora_random25_s42_validation | part_scope | 100 | 0.9100 | 0.0000 | 0.6283 | 0.0012 |
| qlora_random25_s42_validation | part | 100 | 0.8200 | 0.0000 | 0.7449 | 0.0014 |
| qlora_random25_s42_validation | group6 | 100 | 0.8500 | -1.0000 | 0.8387 | -0.0121 |
| qlora_random25_s42_validation | group5 | 100 | 0.8800 | 0.0000 | 0.8548 | -0.0101 |
| qlora_random25_s42_validation | defect | 100 | 0.8300 | 0.0000 | 0.6975 | 0.0046 |
| qlora_random25_s42_validation | visibility | 100 | 0.8200 | -3.0000 | 0.7513 | -0.0333 |
| qlora_random25_s43_validation | part_scope | 100 | 0.9100 | 0.0000 | 0.6272 | 0.0000 |
| qlora_random25_s43_validation | part | 100 | 0.8100 | -1.0000 | 0.7325 | -0.0110 |
| qlora_random25_s43_validation | group6 | 100 | 0.8500 | -1.0000 | 0.8387 | -0.0121 |
| qlora_random25_s43_validation | group5 | 100 | 0.8800 | 0.0000 | 0.8548 | -0.0101 |
| qlora_random25_s43_validation | defect | 100 | 0.8200 | -1.0000 | 0.6885 | -0.0044 |
| qlora_random25_s43_validation | visibility | 100 | 0.8500 | 0.0000 | 0.7783 | -0.0063 |
| qlora_random25_s44_validation | part_scope | 100 | 0.9200 | 1.0000 | 0.6550 | 0.0278 |
| qlora_random25_s44_validation | part | 100 | 0.8300 | 1.0000 | 0.7519 | 0.0084 |
| qlora_random25_s44_validation | group6 | 100 | 0.8700 | 1.0000 | 0.8636 | 0.0128 |
| qlora_random25_s44_validation | group5 | 100 | 0.8900 | 1.0000 | 0.8759 | 0.0109 |
| qlora_random25_s44_validation | defect | 100 | 0.8500 | 2.0000 | 0.7162 | 0.0233 |
| qlora_random25_s44_validation | visibility | 100 | 0.8600 | 1.0000 | 0.7855 | 0.0009 |

| Run | Grounding n | Mean IoU | IoU@0.5 | Pointing Accuracy |
|---|---:|---:|---:|---:|
| qlora_hawk100_validation | 48 | 0.2913 | 0.3333 | 0.4792 |
| qlora_hawk75_validation | 48 | 0.2978 | 0.3542 | 0.5000 |
| qlora_hawk50_validation | 48 | 0.2657 | 0.2500 | 0.4792 |
| qlora_hawk25_validation | 48 | 0.1670 | 0.1250 | 0.3125 |
| qlora_resolution75_validation | 48 | 0.3006 | 0.3542 | 0.4583 |
| qlora_resolution50_validation | 48 | 0.3183 | 0.3542 | 0.4792 |
| qlora_resolution25_validation | 48 | 0.2324 | 0.2500 | 0.3750 |
| qlora_random75_s42_validation | 48 | 0.2889 | 0.2917 | 0.5000 |
| qlora_random75_s43_validation | 48 | 0.2966 | 0.3125 | 0.4792 |
| qlora_random75_s44_validation | 48 | 0.3007 | 0.3333 | 0.5000 |
| qlora_random50_s42_validation | 48 | 0.2689 | 0.2917 | 0.5000 |
| qlora_random50_s43_validation | 48 | 0.2713 | 0.2708 | 0.4583 |
| qlora_random50_s44_validation | 48 | 0.2737 | 0.2917 | 0.5000 |
| qlora_random25_s42_validation | 48 | 0.2135 | 0.2083 | 0.3750 |
| qlora_random25_s43_validation | 48 | 0.1960 | 0.1667 | 0.3750 |
| qlora_random25_s44_validation | 48 | 0.2080 | 0.1458 | 0.4167 |

## Analysis

### Observations

HAWK50/75의 defect Accuracy는 baseline 대비 1 percentage point 높지만 Random에도 비슷한 값이 나온다. 100개 집단의 작은 차이만으로 중요도 선택의 우위를 확정할 수 없다. 강한 pruning의 group6 개선과 defect 악화는 field별 trade-off를 보여준다.

### Metric Interpretation

HAWK25에서 group6와 defect의 방향이 다르다. Token 절감과 E2E 감소도 비례하지 않는다.

### Hypotheses and Evidence

선택된 visual token의 정보 중복이 원인일 수 있으나 Random 대조군과 작은 표본 차이만으로 HAWK 중요도 품질을 입증할 수 없다.

### Implications

후속 선택 전략은 정확도만이 아니라 grounding·latency와 Random seed 변동까지 비교해야 한다.

## Limitations

HAWK 본체는 외부 패키지이며 이 저장소에 구현·revision이 고정되어 있지 않다. run_hawk.sh는 HAWK_ROOT와 로컬 runtime에 의존한다. Random monkey-patch도 해당 API에 결합되어 있다. pyproject만 설치해 재현된다고 보장할 수 없다. Latency는 장비·runtime 의존적이다.

## Reproduction

명령은 repository root 기준이다. 아래 명령은 **Static review only**: CLI와 경로를 코드에서 확인했지만 이번 작업에서 실행하지 않았으며, 원래 shell command 전체가 기록되었다고 주장하지 않는다. 기존 로그·metadata·결과는 **Historical run evidence**로 구분한다. GPU, 데이터 접근 권한, 호환 환경 및 adapter가 필요하다. 원본과 다른 `outputs/reproduction/`를 사용한다. 분석 스크립트는 기존 `outputs/preds/`와 `outputs/analysis/`를 하드코딩하므로 실행 전 원본 덮어쓰기 여부를 확인해야 한다.

```bash
bash scripts/run_hawk.sh -m cluvi.inference.predict --config configs/qlora_v11.yaml --adapter outputs/adapters/qlora-v11-retry/epoch-3 --method hawk --keep-ratio 0.5 --split validation --out outputs/reproduction/hawk50.jsonl
```

**Historical run evidence:** outputs/logs/hawk_validation.log, random_validation.log, resolution_validation.log와 prediction metadata. 공개 [evaluation](../results/evaluation/); 비교 구현 scripts/compare_optimization.py.

## Key Findings

- 작은 token budget에서도 일부 field 지표가 유지되지만 모든 field가 함께 개선되지는 않는다.
- Random 대조군과 표본 규모를 고려하면 HAWK의 우위를 확정할 수 없다.
- 다음 실험은 조건별 예측 차이를 해상도·consensus 선택에 활용한다.
