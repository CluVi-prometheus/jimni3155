# Dataset & Evaluation Protocol

## Dataset Versions

현재 `src/cluvi/data/dataset.py`는 v4의 `full`에서 이미지·라벨을 읽고, v3의 train/validation/test `row_id` 집합으로 필터링한다. v3 라벨로 학습하는 것이 아니다. v4 행 순서를 유지한다. train=881, validation=100, test=185를 검사한다. `seed=42`, `val_size=100`은 설정에 있지만 현재 분할 함수에서 무작위 holdout 생성에 쓰이지 않는다. QUICKSTART의 독립 holdout 설명은 현재 코드와 달라 이 문서를 기준으로 읽어야 한다.

v3→v4의 전체 라벨 수정 이력과 이미지 동일성은 확인되지 않았다. 두 데이터셋 모두 revision이 고정되어 있지 않다. 현재 구현은 개수 검사만으로 ID 유일성·split 간 disjointness·스냅샷 동일성까지 보장하지 않는다. 평가 CLI는 v4 `text_only` configuration을 사용한다. 원본 데이터와 캐시는 공개하지 않는다.

## Populations & Denominators

아래는 저장된 공식 평가의 분모다. `test` CLI는 test와 test_blind를 함께 포함한다.

| Population | scope / part / defect | group6 / group5 / visibility | Grounding | Efficiency |
|---|---:|---:|---:|---:|
| Silver Validation | 100 | 100 | 48 | 100 |
| test subset | 122 | 122 | 56 | 122 |
| Human test_blind | 0 | 54 | 0 | 63 |
| test overall | 122 | 176 | 56 | 185 |

일반 validation 및 test subset은 일반 라벨을 사용한다. test_blind는 human_check_excluded가 아닌 행의 human_check_group6/group5/visibility만 사용한다. 전체 63개가 모두 평가되는 것은 아니다. test overall을 순수 Human Test로 부르면 안 된다. test subset 전체 라벨의 Human 검수 provenance는 이 코드만으로 확인할 수 없다.

## Metrics

Accuracy는 평가 가능한 gold가 있는 행 중 맞는 비율이다. Invalid prediction도 분모에 남는다. 다만 현재 공식 evaluator는 유효 예측 coverage가 0이면 Accuracy/F1을 null로 저장한다. group5 prediction은 damage/manufacturing을 physical_defect로 합친다.

공식 `evaluation/evaluate.py`의 Macro-F1은 `labels=sorted(set(y_true))`를 지정한다. `scripts/evaluate_candidate.py`, `analyze_refinement.py`는 labels를 지정하지 않아 gold와 prediction에 나타난 label 합집합을 사용한다. 정답에 없는 예측 label도 후자의 평균에 들어가므로 수치를 혼합하면 안 된다. Full defect의 공식 F1=0.6928899684, candidate/refinement 분석 F1=0.6351491377은 이 정의 차이와 함께 보존한다. 기존 결과를 재계산하거나 덮어쓰지 않았다.

Grounding은 localized gold와 유효 box가 있는 행에서 대표 prediction box(첫 번째)만 평가한다. 같은 image의 gold 중 최대 IoU, IoU≥0.5, center pointing을 계산한다. test_blind grounding은 제외한다.

Latency의 prefill은 GPU 입력 준비부터 첫 token까지, E2E는 이미지 준비부터 prediction parsing 등을 포함하는 측정이다. 둘은 같은 구간이 아니다. 집계 latency는 median, VRAM은 maximum allocated decimal GB이다. Resolution의 공식 retention은 해당 실행 입력 대비 비율이므로 Full 기준 절감률과 다르다. compare_optimization.py는 Full 입력 token 총합을 분모로 사용한다.

## Public Artifacts

`results/evaluation/`과 `results/analysis/`는 선택한 집계 원본을 byte-identical하게 복사했다. `results/manifest.json`은 상대 원본 경로·공개 경로·SHA-256을 기록한다. 개별 prediction, review 원문, row ID, 원본 로그, 모델 가중치는 제외했다. 집계 JSON의 key/value를 재귀 검사했으며 원본의 수치·정의는 변경하지 않았다.
