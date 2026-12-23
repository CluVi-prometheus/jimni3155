# Visual Contrastive Decoding

본 문서는 저장된 결과의 사후 정리이며 이번 정리 작업에서 GPU 실행이나 평가 재계산은 하지 않았다. [Dataset & Metrics](../docs/DATASET.md)와 [Training & Reproduction](../docs/TRAINING.md)의 공통 제약을 적용한다. Accuracy와 Macro-F1은 0–1 scale로 표시한다.

## Motivation

이미지 교란이 출력을 바꾼다면 원본과 왜곡 입력의 차이를 decoding 신호로 사용할 수 있다. 그러나 왜곡에 민감한 token이 반드시 정답인 것은 아니다. **두 branch의 logit 대비가 정확도를 높이는가**, **왜곡 종류와 대비 강도에 얼마나 민감한가**, **추가 계산 비용을 정당화하는가**를 검증한다.

## Method

원본·왜곡 이미지 branch를 같은 shape의 batch로 결합한다. Pixel 외 token·mask·grid 입력은 동일해야 한다. 각 step에서 두 branch의 prefix가 같은지 검사하고 결합 logit을 두 branch에 복제하여 같은 다음 token을 생성하게 한다.

$$z=(1+\alpha)z_o-\alpha z_d,\qquad \mathcal V_{allow}=\{v:z_o(v)\geq\max_u z_o(u)+\log\beta\}.$$

허용 vocabulary 밖은 음의 무한대로 mask한다. Alpha=0에서는 mask를 적용하는 대신 원본 logit을 그대로 반환한다. 생성 token 변화 수와 첫 step의 branch logit 차이를 기록한다. Full inference에만 적용하며 pruning과 결합하지 않는다.

## Setup

| Setting | Value |
|---|---|
| Base model | Qwen/Qwen2.5-VL-7B-Instruct |
| Adapter | QLoRA epoch-3 (학습 비교에서는 B0 / E1 / E2 / E3) |
| Inference | 4-bit NF4; greedy; prompt v1.1 |
| Input / Output | 최대 이미지 4장; max_new_tokens=512 |
| Population | Silver Validation 100; Human Test와 구분 |
| Alpha | 0 control / .25 / 1.0 |
| Beta | .1 |
| Distortion | blur=.05 / noise=75 |
| Seed | 42; 두 branch 동일 token 생성 |


## Results

| Run | group6 Accuracy | group6 Macro-F1 | defect Accuracy | defect Macro-F1 |
|---|---:|---:|---:|---:|
| qlora_vcd_control_validation | 0.8600 | 0.8508 | 0.8300 | 0.6929 |
| qlora_vcd_blur025_validation | 0.8600 | 0.8508 | 0.8300 | 0.6929 |
| qlora_vcd_blur100_validation | 0.8700 | 0.8617 | 0.8200 | 0.6838 |
| qlora_vcd_noise025_validation | 0.8600 | 0.8508 | 0.8300 | 0.6929 |
| qlora_vcd_noise100_validation | 0.8700 | 0.8582 | 0.8400 | 0.6983 |


### Recorded Cost

| Run | E2E median ms | Peak allocated GB |
|---|---:|---:|
| qlora_original_validation | 1647.260 | 8.325 |
| qlora_vcd_control_validation | 3890.125 | 10.735 |
| qlora_vcd_noise100_validation | 4334.353 | 10.735 |

### Field-level Metrics and Baseline Deltas

공식 evaluator 값이다. Δ Accuracy는 첫 run 대비 percentage points, Δ F1은 0–1 scale의 차이다. 반올림 전 저장값에서 차이를 계산했으며 평가를 재실행하지 않았다.

| Run | Field | n | Accuracy | Δ Accuracy (pp) | Macro-F1 | Δ F1 |
|---|---|---:|---:|---:|---:|---:|
| qlora_vcd_control_validation | part_scope | 100 | 0.9100 | 0.0000 | 0.6272 | 0.0000 |
| qlora_vcd_control_validation | part | 100 | 0.8200 | 0.0000 | 0.7435 | 0.0000 |
| qlora_vcd_control_validation | group6 | 100 | 0.8600 | 0.0000 | 0.8508 | 0.0000 |
| qlora_vcd_control_validation | group5 | 100 | 0.8800 | 0.0000 | 0.8649 | 0.0000 |
| qlora_vcd_control_validation | defect | 100 | 0.8300 | 0.0000 | 0.6929 | 0.0000 |
| qlora_vcd_control_validation | visibility | 100 | 0.8500 | 0.0000 | 0.7847 | 0.0000 |
| qlora_vcd_blur025_validation | part_scope | 100 | 0.9100 | 0.0000 | 0.6272 | 0.0000 |
| qlora_vcd_blur025_validation | part | 100 | 0.8100 | -1.0000 | 0.7221 | -0.0214 |
| qlora_vcd_blur025_validation | group6 | 100 | 0.8600 | 0.0000 | 0.8508 | 0.0000 |
| qlora_vcd_blur025_validation | group5 | 100 | 0.8800 | 0.0000 | 0.8649 | 0.0000 |
| qlora_vcd_blur025_validation | defect | 100 | 0.8300 | 0.0000 | 0.6929 | 0.0000 |
| qlora_vcd_blur025_validation | visibility | 100 | 0.8500 | 0.0000 | 0.7846 | -0.0001 |
| qlora_vcd_blur100_validation | part_scope | 100 | 0.9100 | 0.0000 | 0.7282 | 0.1010 |
| qlora_vcd_blur100_validation | part | 100 | 0.8000 | -2.0000 | 0.7424 | -0.0011 |
| qlora_vcd_blur100_validation | group6 | 100 | 0.8700 | 1.0000 | 0.8617 | 0.0109 |
| qlora_vcd_blur100_validation | group5 | 100 | 0.8800 | 0.0000 | 0.8692 | 0.0042 |
| qlora_vcd_blur100_validation | defect | 100 | 0.8200 | -1.0000 | 0.6838 | -0.0091 |
| qlora_vcd_blur100_validation | visibility | 100 | 0.8300 | -2.0000 | 0.8074 | 0.0227 |
| qlora_vcd_noise025_validation | part_scope | 100 | 0.9100 | 0.0000 | 0.6272 | 0.0000 |
| qlora_vcd_noise025_validation | part | 100 | 0.8200 | 0.0000 | 0.7385 | -0.0050 |
| qlora_vcd_noise025_validation | group6 | 100 | 0.8600 | 0.0000 | 0.8508 | 0.0000 |
| qlora_vcd_noise025_validation | group5 | 100 | 0.8800 | 0.0000 | 0.8649 | 0.0000 |
| qlora_vcd_noise025_validation | defect | 100 | 0.8300 | 0.0000 | 0.6929 | 0.0000 |
| qlora_vcd_noise025_validation | visibility | 100 | 0.8500 | 0.0000 | 0.7847 | 0.0000 |
| qlora_vcd_noise100_validation | part_scope | 100 | 0.9200 | 1.0000 | 0.7628 | 0.1357 |
| qlora_vcd_noise100_validation | part | 100 | 0.8200 | 0.0000 | 0.7594 | 0.0159 |
| qlora_vcd_noise100_validation | group6 | 100 | 0.8700 | 1.0000 | 0.8582 | 0.0074 |
| qlora_vcd_noise100_validation | group5 | 100 | 0.8800 | 0.0000 | 0.8649 | 0.0000 |
| qlora_vcd_noise100_validation | defect | 100 | 0.8400 | 1.0000 | 0.6983 | 0.0054 |
| qlora_vcd_noise100_validation | visibility | 100 | 0.8400 | -1.0000 | 0.7847 | 0.0001 |

| Run | Grounding n | Mean IoU | IoU@0.5 | Pointing Accuracy |
|---|---:|---:|---:|---:|
| qlora_vcd_control_validation | 48 | 0.3036 | 0.3542 | 0.4792 |
| qlora_vcd_blur025_validation | 48 | 0.3147 | 0.3750 | 0.5208 |
| qlora_vcd_blur100_validation | 48 | 0.3034 | 0.3750 | 0.4792 |
| qlora_vcd_noise025_validation | 48 | 0.3356 | 0.3958 | 0.5417 |
| qlora_vcd_noise100_validation | 48 | 0.3065 | 0.3542 | 0.5000 |

## Analysis

### Observations

Noise alpha=1에서 defect Accuracy가 0.84로 소폭 증가하지만 Blur alpha=1에서는 0.82로 감소한다. 왜곡과 alpha에 민감하며 일관된 개선은 아니다. 0.25 조건의 분류 지표가 control과 같아도 raw 출력 전체가 같다는 뜻은 아니다.

### Metric Interpretation

Noise alpha=1의 defect 개선은 1개 샘플 수준이며 Blur alpha=1은 악화한다. 동일 분류 지표도 raw/box 동일성을 뜻하지 않는다.

### Hypotheses and Evidence

왜곡에서 약해지는 token이 원본에서 강화되는 원리는 구현으로 확인되지만 그 token이 정답인지는 별도 문제다.

### Implications

왜곡·alpha를 독립 validation에서 고정한 뒤 Human Test와 반복 비용 측정을 수행하는 것이 다음 검증 과제다.

## Limitations

두 branch를 동시에 계산하므로 비용이 증가한다. 검증 100개에서 다수 조건을 탐색한 결과로 Human Test 일반화를 주장할 수 없다. Alpha=0의 동일성 검사는 분석 코드에 있으나 이번 작업에서 재실행하지 않았다.

## Reproduction

명령은 repository root 기준이다. 아래 명령은 **Static review only**: CLI와 경로를 코드에서 확인했지만 이번 작업에서 실행하지 않았으며, 원래 shell command 전체가 기록되었다고 주장하지 않는다. 기존 로그·metadata·결과는 **Historical run evidence**로 구분한다. GPU, 데이터 접근 권한, 호환 환경 및 adapter가 필요하다. 원본과 다른 `outputs/reproduction/`를 사용한다. 분석 스크립트는 기존 `outputs/preds/`와 `outputs/analysis/`를 하드코딩하므로 실행 전 원본 덮어쓰기 여부를 확인해야 한다.

```bash
cluvi-predict --config configs/qlora_v11.yaml --adapter outputs/adapters/qlora-v11-retry/epoch-3 --split validation --vcd-alpha 1 --vcd-beta 0.1 --vcd-distortion noise --vcd-strength 75 --seed 42 --out outputs/reproduction/vcd_noise100.jsonl
```

**Historical run evidence:** outputs/logs/vcd_validation.log, 각 VCD config metadata 및 [vcd.json](../results/analysis/vcd.json). 분석 scripts/analyze_vcd.py.

## Key Findings

- VCD는 조건별 개선과 악화가 공존한다.
- 두 branch 계산 비용까지 포함한 판단이 필요하다.
- 다음 단계는 조건을 고정한 독립 Human 평가이며 아직 수행된 결과가 아니다.
