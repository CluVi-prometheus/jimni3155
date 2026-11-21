# Domain Adaptation

본 문서는 저장된 결과의 사후 정리이며 이번 정리 작업에서 GPU 실행이나 평가 재계산은 하지 않았다. [Dataset & Metrics](../docs/DATASET.md)와 [Training & Reproduction](../docs/TRAINING.md)의 공통 제약을 적용한다. Accuracy와 Macro-F1은 0–1 scale로 표시한다.

## Motivation

범용 VLM의 자유 생성만으로는 상품 불만을 정해진 group6–defect taxonomy, 부위, visibility, box로 일관되게 변환하기 어렵다. 저장된 B0의 낮은 분류 지표는 이 프로젝트에서 적응 학습을 검토할 근거다. 연구 질문은 **언어 projection의 소규모 adapter 학습으로 구조화 예측이 개선되는가**, 그리고 **Silver Validation에서의 개선이 Human 검수 집단에도 관찰되는가**이다. 원래 실험 착수 시점의 의사결정 기록은 없으므로 이 질문은 구현과 비교 설계에서 재구성한 것이다.

## Method

학습 대상은 언어 모델의 q/k/v/o 및 gate/up/down projection이며 vision module은 제외한다. LoRA는 고정 가중치에 저차원 갱신을 더한다.

$$W'=W+\frac{\alpha}{r}BA,\qquad r=16,\ \alpha=32.$$

이미지와 prompt를 processor로 인코딩하고, 답변 JSON을 붙인 전체 sequence가 prompt를 정확한 prefix로 포함하는지 검사한다. Prompt 위치는 label=-100으로 제외한다. 다음 token을 예측하는 위치와 target을 정렬하여 답변 token의 cross-entropy를 계산한다.

$$\mathcal L=-\frac{1}{|A|}\sum_{t\in A}\log p_\theta(y_t\mid x,y_{<t}).$$

현재 구현은 `logits_to_keep`로 필요한 위치만 계산한다. Gradient clipping 후 optimizer/scheduler를 갱신하며 OOM 발생 샘플은 gradient·cache를 정리한 뒤 epoch 끝에 재시도한다. 이 해결 과정은 최종 retry 학습의 핵심이며 단순 실행 오류와 구분한다.

```mermaid
flowchart LR
    A[v4 rows selected by v3 IDs] --> B[Images and prompt v1.1]
    B --> C[Answer token supervision]
    C --> D[Language projection LoRA]
    D --> E[Epoch adapter and evaluation]
```


## Setup

| Setting | Value |
|---|---|
| Base model | Qwen/Qwen2.5-VL-7B-Instruct |
| Adapter | QLoRA epoch-3 (학습 비교에서는 B0 / E1 / E2 / E3) |
| Inference | 4-bit NF4; greedy; prompt v1.1 |
| Input / Output | 최대 이미지 4장; max_new_tokens=512 |
| Population | Silver Validation 100; Human Test와 구분 |
| Training rows | 881; v4 data / v3 train IDs |
| LoRA | r=16, alpha=32, dropout=0.05 |
| Optimization | lr=2e-5; batch=1; accumulation=1; epochs=3 |
| Sequence | max_length=8192 |
| Comparison | B0; epoch 1/2/3; Human subset 별도 |


## Results

| Run | group6 Accuracy | group6 Macro-F1 | defect Accuracy | defect Macro-F1 |
|---|---:|---:|---:|---:|
| b0_validation | 0.5700 | 0.5602 | 0.4400 | 0.2913 |
| qlora_e1_validation | 0.8400 | 0.8109 | 0.8100 | 0.6355 |
| qlora_e2_validation | 0.8600 | 0.8508 | 0.8100 | 0.6782 |
| qlora_e3_validation | 0.8600 | 0.8508 | 0.8300 | 0.6929 |

최종 학습은 2643 updates. Epoch 1 OOM 15건 모두 복구, epochs 2–3 OOM 0건.

Human test_blind의 group6 Accuracy는 B0 0.4074 → E3 0.5926, Macro-F1은 0.3847 → 0.6151 (n=54). Visibility Accuracy는 0.3519 → 0.7407, Macro-F1은 0.2876 → 0.7221 (n=54). 이 집단에는 defect 평가가 없다.

### Field-level Metrics and Baseline Deltas

공식 evaluator 값이다. Δ Accuracy는 첫 run 대비 percentage points, Δ F1은 0–1 scale의 차이다. 반올림 전 저장값에서 차이를 계산했으며 평가를 재실행하지 않았다.

| Run | Field | n | Accuracy | Δ Accuracy (pp) | Macro-F1 | Δ F1 |
|---|---|---:|---:|---:|---:|---:|
| b0_validation | part_scope | 100 | 0.6000 | 0.0000 | 0.2721 | 0.0000 |
| b0_validation | part | 100 | 0.3400 | 0.0000 | 0.2237 | 0.0000 |
| b0_validation | group6 | 100 | 0.5700 | 0.0000 | 0.5602 | 0.0000 |
| b0_validation | group5 | 100 | 0.6600 | 0.0000 | 0.5990 | 0.0000 |
| b0_validation | defect | 100 | 0.4400 | 0.0000 | 0.2913 | 0.0000 |
| b0_validation | visibility | 100 | 0.2700 | 0.0000 | 0.1978 | 0.0000 |
| qlora_e1_validation | part_scope | 100 | 0.9000 | 30.0000 | 0.4927 | 0.2206 |
| qlora_e1_validation | part | 100 | 0.8100 | 47.0000 | 0.6972 | 0.4735 |
| qlora_e1_validation | group6 | 100 | 0.8400 | 27.0000 | 0.8109 | 0.2506 |
| qlora_e1_validation | group5 | 100 | 0.8600 | 20.0000 | 0.8183 | 0.2193 |
| qlora_e1_validation | defect | 100 | 0.8100 | 37.0000 | 0.6355 | 0.3442 |
| qlora_e1_validation | visibility | 100 | 0.8800 | 61.0000 | 0.7831 | 0.5853 |
| qlora_e2_validation | part_scope | 100 | 0.9100 | 31.0000 | 0.6272 | 0.3551 |
| qlora_e2_validation | part | 100 | 0.8100 | 47.0000 | 0.7426 | 0.5189 |
| qlora_e2_validation | group6 | 100 | 0.8600 | 29.0000 | 0.8508 | 0.2906 |
| qlora_e2_validation | group5 | 100 | 0.8800 | 22.0000 | 0.8649 | 0.2660 |
| qlora_e2_validation | defect | 100 | 0.8100 | 37.0000 | 0.6782 | 0.3869 |
| qlora_e2_validation | visibility | 100 | 0.8200 | 55.0000 | 0.7496 | 0.5518 |
| qlora_e3_validation | part_scope | 100 | 0.9100 | 31.0000 | 0.6272 | 0.3551 |
| qlora_e3_validation | part | 100 | 0.8200 | 48.0000 | 0.7325 | 0.5088 |
| qlora_e3_validation | group6 | 100 | 0.8600 | 29.0000 | 0.8508 | 0.2906 |
| qlora_e3_validation | group5 | 100 | 0.8800 | 22.0000 | 0.8649 | 0.2660 |
| qlora_e3_validation | defect | 100 | 0.8300 | 39.0000 | 0.6929 | 0.4016 |
| qlora_e3_validation | visibility | 100 | 0.8600 | 59.0000 | 0.7923 | 0.5945 |

| Run | Grounding n | Mean IoU | IoU@0.5 | Pointing Accuracy |
|---|---:|---:|---:|---:|
| b0_validation | 48 | 0.0339 | 0.0208 | 0.0625 |
| qlora_e1_validation | 48 | 0.2465 | 0.2292 | 0.4375 |
| qlora_e2_validation | 48 | 0.3015 | 0.3542 | 0.5000 |
| qlora_e3_validation | 48 | 0.3061 | 0.3542 | 0.4792 |

### Test subset (일반 라벨)

| Run | Field | n | Accuracy | Δ Accuracy (pp) | Macro-F1 | Δ F1 |
|---|---|---:|---:|---:|---:|---:|
| b0_test | part_scope | 122 | 0.5574 | 0.0000 | 0.4482 | 0.0000 |
| b0_test | part | 122 | 0.3361 | 0.0000 | 0.3427 | 0.0000 |
| b0_test | group6 | 122 | 0.5082 | 0.0000 | 0.5405 | 0.0000 |
| b0_test | group5 | 122 | 0.5738 | 0.0000 | 0.5516 | 0.0000 |
| b0_test | defect | 122 | 0.3770 | 0.0000 | 0.3010 | 0.0000 |
| b0_test | visibility | 122 | 0.3197 | 0.0000 | 0.2977 | 0.0000 |
| qlora_e3_test | part_scope | 122 | 0.8689 | 31.1475 | 0.6154 | 0.1672 |
| qlora_e3_test | part | 122 | 0.6967 | 36.0656 | 0.5544 | 0.2116 |
| qlora_e3_test | group6 | 122 | 0.8279 | 31.9672 | 0.8014 | 0.2609 |
| qlora_e3_test | group5 | 122 | 0.8443 | 27.0492 | 0.8027 | 0.2511 |
| qlora_e3_test | defect | 122 | 0.7377 | 36.0656 | 0.6776 | 0.3765 |
| qlora_e3_test | visibility | 122 | 0.7131 | 39.3443 | 0.6686 | 0.3709 |

| Run | Grounding n | Mean IoU | IoU@0.5 | Pointing Accuracy |
|---|---:|---:|---:|---:|
| b0_test | 56 | 0.0465 | 0.0179 | 0.1607 |
| qlora_e3_test | 56 | 0.2775 | 0.2321 | 0.5536 |

### Human test_blind

| Run | Field | n | Accuracy | Δ Accuracy (pp) | Macro-F1 | Δ F1 |
|---|---|---:|---:|---:|---:|---:|
| b0_test | part_scope | 0 | — | — | — | — |
| b0_test | part | 0 | — | — | — | — |
| b0_test | group6 | 54 | 0.4074 | 0.0000 | 0.3847 | 0.0000 |
| b0_test | group5 | 54 | 0.4815 | 0.0000 | 0.4090 | 0.0000 |
| b0_test | defect | 0 | — | — | — | — |
| b0_test | visibility | 54 | 0.3519 | 0.0000 | 0.2876 | 0.0000 |
| qlora_e3_test | part_scope | 0 | — | — | — | — |
| qlora_e3_test | part | 0 | — | — | — | — |
| qlora_e3_test | group6 | 54 | 0.5926 | 18.5185 | 0.6151 | 0.2304 |
| qlora_e3_test | group5 | 54 | 0.7037 | 22.2222 | 0.6762 | 0.2671 |
| qlora_e3_test | defect | 0 | — | — | — | — |
| qlora_e3_test | visibility | 54 | 0.7407 | 38.8889 | 0.7221 | 0.4344 |

| Run | Grounding n | Mean IoU | IoU@0.5 | Pointing Accuracy |
|---|---:|---:|---:|---:|
| b0_test | 0 | — | — | — |
| qlora_e3_test | 0 | — | — | — |

### Mixed test overall

| Run | Field | n | Accuracy | Δ Accuracy (pp) | Macro-F1 | Δ F1 |
|---|---|---:|---:|---:|---:|---:|
| b0_test | part_scope | 122 | 0.5574 | 0.0000 | 0.4482 | 0.0000 |
| b0_test | part | 122 | 0.3361 | 0.0000 | 0.3427 | 0.0000 |
| b0_test | group6 | 176 | 0.4773 | 0.0000 | 0.5016 | 0.0000 |
| b0_test | group5 | 176 | 0.5455 | 0.0000 | 0.5103 | 0.0000 |
| b0_test | defect | 122 | 0.3770 | 0.0000 | 0.3010 | 0.0000 |
| b0_test | visibility | 176 | 0.3295 | 0.0000 | 0.2946 | 0.0000 |
| qlora_e3_test | part_scope | 122 | 0.8689 | 31.1475 | 0.6154 | 0.1672 |
| qlora_e3_test | part | 122 | 0.6967 | 36.0656 | 0.5544 | 0.2116 |
| qlora_e3_test | group6 | 176 | 0.7557 | 27.8409 | 0.7460 | 0.2443 |
| qlora_e3_test | group5 | 176 | 0.8011 | 25.5682 | 0.7656 | 0.2553 |
| qlora_e3_test | defect | 122 | 0.7377 | 36.0656 | 0.6776 | 0.3765 |
| qlora_e3_test | visibility | 176 | 0.7216 | 39.2045 | 0.6848 | 0.3903 |

| Run | Grounding n | Mean IoU | IoU@0.5 | Pointing Accuracy |
|---|---:|---:|---:|---:|
| b0_test | 56 | 0.0465 | 0.0179 | 0.1607 |
| qlora_e3_test | 56 | 0.2775 | 0.2321 | 0.5536 |

## Analysis

### Observations

Validation에서 분류 적응 효과가 관찰되지만 Human subset의 group6 Accuracy는 더 낮다. 집단·라벨 출처가 다르므로 차이를 과적합의 직접 증거로 단정하지 않는다.

### Metric Interpretation

Accuracy와 Macro-F1 모두 개선되지만 크기는 다르다. Macro-F1은 class별 평균이라 빈도에 민감한 Accuracy와 동일한 질문에 답하지 않는다.

### Hypotheses and Evidence

Taxonomy 형식과 언어 projection 적응이 도움이 되었을 가능성이 있으나, 형식 오류 감소와 의미 이해 개선의 기여는 분리되지 않았다.

### Implications

동일 Human 집단에서 field별 오류 유형·coverage를 분석하고 독립 seed로 학습 변동을 확인해야 한다.

## Limitations

초기 qlora-v11 run은 lr=1e-4, accumulation=8, planned_steps=333으로 최종 retry와 다르다. 현재 코드로 과거 accumulation=8 실행을 재현할 수 없다. 기타 smoke·실행 오류는 [Engineering Notes](../docs/ENGINEERING_NOTES.md)에 분리했다.

## Reproduction

명령은 repository root 기준이다. 아래 명령은 **Static review only**: CLI와 경로를 코드에서 확인했지만 이번 작업에서 실행하지 않았으며, 원래 shell command 전체가 기록되었다고 주장하지 않는다. 기존 로그·metadata·결과는 **Historical run evidence**로 구분한다. GPU, 데이터 접근 권한, 호환 환경 및 adapter가 필요하다. 원본과 다른 `outputs/reproduction/`를 사용한다. 분석 스크립트는 기존 `outputs/preds/`와 `outputs/analysis/`를 하드코딩하므로 실행 전 원본 덮어쓰기 여부를 확인해야 한다.

```bash
cluvi-predict --config configs/qlora_v11.yaml --split validation --adapter outputs/adapters/qlora-v11-retry/epoch-3 --out outputs/reproduction/e3_validation.jsonl
cluvi-evaluate outputs/reproduction/e3_validation.jsonl --config configs/qlora_v11.yaml --split validation --out outputs/reproduction/e3_validation_eval.json
```

**Historical run evidence:** 로컬 outputs/adapters/*/run_config.json 및 outputs/logs/qlora_v11_retry_3epoch.log. 공개 집계: [training](../results/analysis/training/), [evaluation](../results/evaluation/). 학습 명령은 TRAINING.md 참조.

## Key Findings

- Silver Validation의 group6·defect는 B0 대비 개선되었다.
- Human subset의 group6 개선도 관찰되지만 Silver 성능으로 대체할 수 없다.
- 다음 실험은 adapter를 고정하고 visual token 비용을 줄이는 문제를 다룬다.
