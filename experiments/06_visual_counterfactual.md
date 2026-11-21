# Visual Counterfactual / Perturbation

본 문서는 저장된 결과의 사후 정리이며 이번 정리 작업에서 GPU 실행이나 평가 재계산은 하지 않았다. [Dataset & Metrics](../docs/DATASET.md)와 [Training & Reproduction](../docs/TRAINING.md)의 공통 제약을 적용한다. Accuracy와 Macro-F1은 0–1 scale로 표시한다.

## Motivation

Confidence와 candidate likelihood만으로는 예측이 실제 시각 입력에 얼마나 의존하는지 설명하기 어렵다. 텍스트를 유지한 채 이미지를 교란하여 출력 변화와 오류 전이를 관찰한다. 질문은 **시각 정보 약화가 field별 정확도와 불확실성을 어떻게 바꾸는가**이다. 이는 시각 민감도 실험이며 의미론적 인과 효과를 직접 식별하는 설계는 아니다.

## Method

텍스트 prompt와 모델을 고정하고 builder의 이미지 입력만 교체한다. Blur는 이미지 짧은 변에 비례한 radius를 사용한다. Noise는 row ID·image index·seed로 난수 상태를 정하고 RGB pixel에 가산한다.

$$I'_{blur}=G_{\sigma}*I,\quad\sigma=s\min(W,H),\qquad I'_{noise}=\operatorname{clip}(I+\epsilon,0,255),\ \epsilon\sim\mathcal N(0,s^2).$$

Original control과 동일한 visual token 수인지 분석 코드에서 검사한다. Field별 prediction change, 오답→정답(W→C), 정답→오답(C→W), entropy 변화 및 gold visibility subgroup을 집계한다. Prediction change에는 오답에서 다른 오답으로 바뀐 경우도 포함되므로 순정확도 변화와 다르다.

## Setup

| Setting | Value |
|---|---|
| Base model | Qwen/Qwen2.5-VL-7B-Instruct |
| Adapter | QLoRA epoch-3 (학습 비교에서는 B0 / E1 / E2 / E3) |
| Inference | 4-bit NF4; greedy; prompt v1.1 |
| Input / Output | 최대 이미지 4장; max_new_tokens=512 |
| Population | Silver Validation 100; Human Test와 구분 |
| Blur strengths | .01 / .05 |
| Noise std | 25 / 75 in RGB pixel units |
| Seed | 42 |
| Control | original; confidence 수집 |


## Results

| Run | group6 Accuracy | group6 Macro-F1 | defect Accuracy | defect Macro-F1 |
|---|---:|---:|---:|---:|
| qlora_original_validation | 0.8600 | 0.8508 | 0.8300 | 0.6929 |
| qlora_blur_light_validation | 0.8300 | 0.8289 | 0.7900 | 0.6474 |
| qlora_blur_heavy_validation | 0.8400 | 0.8366 | 0.7900 | 0.6458 |
| qlora_noise_light_validation | 0.8300 | 0.8139 | 0.8100 | 0.6519 |
| qlora_noise_heavy_validation | 0.8300 | 0.8222 | 0.8000 | 0.6478 |


### Field-level Metrics and Baseline Deltas

공식 evaluator 값이다. Δ Accuracy는 첫 run 대비 percentage points, Δ F1은 0–1 scale의 차이다. 반올림 전 저장값에서 차이를 계산했으며 평가를 재실행하지 않았다.

| Run | Field | n | Accuracy | Δ Accuracy (pp) | Macro-F1 | Δ F1 |
|---|---|---:|---:|---:|---:|---:|
| qlora_original_validation | part_scope | 100 | 0.9100 | 0.0000 | 0.6272 | 0.0000 |
| qlora_original_validation | part | 100 | 0.8200 | 0.0000 | 0.7325 | 0.0000 |
| qlora_original_validation | group6 | 100 | 0.8600 | 0.0000 | 0.8508 | 0.0000 |
| qlora_original_validation | group5 | 100 | 0.8800 | 0.0000 | 0.8649 | 0.0000 |
| qlora_original_validation | defect | 100 | 0.8300 | 0.0000 | 0.6929 | 0.0000 |
| qlora_original_validation | visibility | 100 | 0.8600 | 0.0000 | 0.7923 | 0.0000 |
| qlora_blur_light_validation | part_scope | 100 | 0.9000 | -1.0000 | 0.6090 | -0.0182 |
| qlora_blur_light_validation | part | 100 | 0.7600 | -6.0000 | 0.6519 | -0.0806 |
| qlora_blur_light_validation | group6 | 100 | 0.8300 | -3.0000 | 0.8289 | -0.0219 |
| qlora_blur_light_validation | group5 | 100 | 0.8700 | -1.0000 | 0.8578 | -0.0071 |
| qlora_blur_light_validation | defect | 100 | 0.7900 | -4.0000 | 0.6474 | -0.0455 |
| qlora_blur_light_validation | visibility | 100 | 0.6600 | -20.0000 | 0.6001 | -0.1923 |
| qlora_blur_heavy_validation | part_scope | 100 | 0.8700 | -4.0000 | 0.4842 | -0.1429 |
| qlora_blur_heavy_validation | part | 100 | 0.7000 | -12.0000 | 0.5825 | -0.1500 |
| qlora_blur_heavy_validation | group6 | 100 | 0.8400 | -2.0000 | 0.8366 | -0.0142 |
| qlora_blur_heavy_validation | group5 | 100 | 0.8800 | 0.0000 | 0.8650 | 0.0001 |
| qlora_blur_heavy_validation | defect | 100 | 0.7900 | -4.0000 | 0.6458 | -0.0470 |
| qlora_blur_heavy_validation | visibility | 100 | 0.5700 | -29.0000 | 0.5101 | -0.2822 |
| qlora_noise_light_validation | part_scope | 100 | 0.9200 | 1.0000 | 0.6550 | 0.0278 |
| qlora_noise_light_validation | part | 100 | 0.8300 | 1.0000 | 0.7584 | 0.0259 |
| qlora_noise_light_validation | group6 | 100 | 0.8300 | -3.0000 | 0.8139 | -0.0369 |
| qlora_noise_light_validation | group5 | 100 | 0.8600 | -2.0000 | 0.8329 | -0.0321 |
| qlora_noise_light_validation | defect | 100 | 0.8100 | -2.0000 | 0.6519 | -0.0410 |
| qlora_noise_light_validation | visibility | 100 | 0.8000 | -6.0000 | 0.7316 | -0.0607 |
| qlora_noise_heavy_validation | part_scope | 100 | 0.9200 | 1.0000 | 0.5435 | -0.0837 |
| qlora_noise_heavy_validation | part | 100 | 0.8100 | -1.0000 | 0.6759 | -0.0566 |
| qlora_noise_heavy_validation | group6 | 100 | 0.8300 | -3.0000 | 0.8222 | -0.0286 |
| qlora_noise_heavy_validation | group5 | 100 | 0.8600 | -2.0000 | 0.8448 | -0.0201 |
| qlora_noise_heavy_validation | defect | 100 | 0.8000 | -3.0000 | 0.6478 | -0.0451 |
| qlora_noise_heavy_validation | visibility | 100 | 0.7700 | -9.0000 | 0.7087 | -0.0836 |

| Run | Grounding n | Mean IoU | IoU@0.5 | Pointing Accuracy |
|---|---:|---:|---:|---:|
| qlora_original_validation | 48 | 0.3061 | 0.3542 | 0.4792 |
| qlora_blur_light_validation | 48 | 0.1350 | 0.1250 | 0.1875 |
| qlora_blur_heavy_validation | 48 | 0.0580 | 0.0417 | 0.1042 |
| qlora_noise_light_validation | 48 | 0.3101 | 0.3958 | 0.5000 |
| qlora_noise_heavy_validation | 48 | 0.2389 | 0.2708 | 0.3333 |

## Analysis

### Observations

모든 perturbation 조건에서 defect Accuracy는 original 0.83보다 낮다. 시각 입력 변경이 영향을 준다는 관찰이며 모델이 특정 결함의 올바른 시각 근거를 사용한다는 증명은 아니다. Visibility subgroup의 전이·entropy는 [perturbation.json](../results/analysis/perturbation.json)에 보존했다.

### Metric Interpretation

Blur light에서 visibility는 0.86→0.66으로 감소하지만 group6는 0.86→0.83이다. 동일 교란도 field별 민감도가 다르다.

### Hypotheses and Evidence

시각 정보 손실과 분포 변화가 함께 발생하므로 변화 전체를 올바른 grounding 의존성으로 해석할 수 없다.

### Implications

왜곡 branch를 신호로 쓰는 VCD를 검토하되 original control과 비용·오류 전이를 함께 평가해야 한다.

## Limitations

의미론적 counterfactual 정답을 새로 만든 실험이 아니다. Blur/noise는 분포 밖 입력을 만들 수 있다. Wrapper의 perturbation parameter는 기본 metadata에 들어가지 않아 로그와 함께 해석해야 한다.

## Reproduction

명령은 repository root 기준이다. 아래 명령은 **Static review only**: CLI와 경로를 코드에서 확인했지만 이번 작업에서 실행하지 않았으며, 원래 shell command 전체가 기록되었다고 주장하지 않는다. 기존 로그·metadata·결과는 **Historical run evidence**로 구분한다. GPU, 데이터 접근 권한, 호환 환경 및 adapter가 필요하다. 원본과 다른 `outputs/reproduction/`를 사용한다. 분석 스크립트는 기존 `outputs/preds/`와 `outputs/analysis/`를 하드코딩하므로 실행 전 원본 덮어쓰기 여부를 확인해야 한다.

```bash
python scripts/run_perturbation.py --perturbation blur --strength 0.05 --perturbation-seed 42 --config configs/qlora_v11.yaml --adapter outputs/adapters/qlora-v11-retry/epoch-3 --split validation --confidence --out outputs/reproduction/blur_heavy.jsonl
```

**Historical run evidence:** outputs/logs/perturbation_validation.log와 공개 [evaluation](../results/evaluation/). 분석 scripts/analyze_perturbation.py.

## Key Findings

- 이미지 교란의 영향은 field별로 다르며 정확도 감소가 관찰된다.
- 민감도 관찰은 인과적 시각 이해의 증거와 다르다.
- 다음 VCD 실험은 원본·왜곡 logit 차이를 생성에 활용한다.
