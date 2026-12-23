# Engineering Notes

## Scope

연구 결과와 직접 관련된 OOM retry 알고리즘과 과거 accumulation 설정 차이는 Domain Adaptation 및 TRAINING 문서에 유지한다. 여기에는 결과 해석의 중심이 아닌 실행 기록을 모았다. 새 GPU 실행이나 오류 재현은 수행하지 않았다.

## Recorded Issues

| Evidence | Observation | Interpretation boundary |
|---|---|---|
| Retry smoke epoch summary | 20개 중 18 updates; retry OOM 2개 | 최종 본 학습의 미복구 OOM으로 해석하지 않음 |
| B0 full log | Unknown domain: Misc | 과거 실행 중단 기록; 최종 평가 수치의 직접 원인으로 단정하지 않음 |
| B0 test resume log | 기존 prediction 파일로 FileExistsError | 출력 보호 관련 실행 오류; 모델 품질 지표가 아님 |
| failed smoke directories | 실패 이름과 run_config 존재 | 이름만으로 정확한 원인 확정 불가 |
| tests/test_common.py | Prefix JSON 기대와 strict parser 불일치 | 정적 관찰이며 이번 작업에서 테스트 실행·수정하지 않음 |

## Preservation

원본 로그·백업·실험 결과를 삭제하거나 수정하지 않았다. 로그의 개별 row·내부 경로는 공개 문서에 복사하지 않았다. 재현 명령의 Static review only 및 Historical run evidence 구분은 각 실험 문서에 유지했다.
