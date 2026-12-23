# Training & Reproduction

## Implementation

진입점은 pyproject.toml의 cluvi-train, cluvi-predict, cluvi-evaluate다. src/cluvi와 scripts의 파일 배치는 유지했다. 이후 경로 이식성 작업에서 내부 경로 해석과 외부 리소스 override를 변경했다. Qwen2.5-VL-7B에 NF4 double quantization을 적용하고 언어 q/k/v/o/gate/up/down projection에 LoRA를 학습한다. Rank=16, alpha=32, dropout=0.05이며 vision module은 대상에서 제외한다. Prompt v1.1을 사용하고 정규화 gold box를 processor 이미지 크기의 pixel 좌표로 변환한다.

현재 retry 학습은 batch=1, accumulation=1, lr=2e-5, epochs=3, max_length=8192, max_images=4다. max_length 초과는 truncation하지 않고 실패한다. AdamW, linear warmup scheduler, gradient clipping=1.0을 사용한다. OOM에서 gradient를 비우고 epoch 말 재시도한다. Collator 단계 실패까지 모든 오류를 복구하는 것은 아니다.

## Recorded Runs

| Run | Training rows | Planned updates | Notes |
|---|---:|---:|---|
| qlora-v11 | 881 | 333 | 과거 lr=1e-4, accumulation=8 |
| qlora-v11-retry | 881 | 2643 | 3 epochs 완료; 첫 epoch OOM 15개 복구 |
| qlora-v11-retry-smoke | 20 | 20 | 실제 18 updates, retry OOM 2개 |

현재 configs/qlora_v11.yaml은 retry 설정이다. 과거 이름이 같은 설정과 동일하다고 가정하면 안 된다. base.yaml 및 b0_v11.yaml의 accumulation=8은 현재 학습 코드의 제약과 맞지 않는다. 기존 설정·패치·백업은 삭제하지 않았다. 실패 smoke의 상세 원인 중 기록으로 확인되지 않은 내용은 추측하지 않는다.

## Dependencies

pyproject.toml은 Python>=3.11 및 torch, transformers, datasets, accelerate, peft, bitsandbytes, qwen-vl-utils, Pillow, PyYAML, scikit-learn의 하한만 지정한다. Exact lockfile이 아니며 NumPy도 perturbation에서 직접 사용한다. CUDA 단일 GPU를 가정하고 학습 autocast는 bf16을 사용한다. 환경 호환성과 당시 GPU·라이브러리 조합을 이번 작업에서 재검증하지 않았다.

HAWK는 외부 `hawk` API 및 runtime에 의존한다. scripts/run_hawk.sh의 HAWK_ROOT를 본인의 checkout에 맞게 지정해야 한다. 외부 revision·설치 근거는 ENVIRONMENT.md에 기록했지만 runtime 재구성을 검증하지 않았으므로 pip install만으로 HAWK/Random 재현을 보장하지 않는다. 내부 환경 경로를 새 문서나 공개 결과로 옮기지 않았다.

## Reproduction Status

기존 run_config, prediction metadata, logs와 평가 결과는 실행이 있었다는 Historical run evidence다. 정확한 shell command 전체가 확인된 것으로 취급하지 않는다. 모든 아래 명령은 Static review only이며 이번 정리에서 실행하지 않았다. 새 GPU 실행은 수행하지 않았다.

```bash
python -m pip install -e .
```

학습은 `cluvi-train --config configs/qlora_v11.yaml`이 현재 CLI에 맞지만, 설정 output_dir이 기존 run을 가리키고 mkdir(exist_ok=False)이므로 기존 디렉터리가 있으면 실패한다. 재실행하려면 설정을 별도 복사하여 training.output_dir을 새 위치로 변경한 뒤 다음처럼 지정한다. `NEW_CONFIG.yaml`은 사용자가 준비할 파일이며 제공된 설정 이름이 아니다.

```bash
cluvi-train --config NEW_CONFIG.yaml
```

각 실험 문서의 예제는 새 outputs/reproduction 경로를 사용한다. Adapter가 필요한 명령은 로컬 epoch-3을 참조하며 다운로드 없이 실행되지 않는다. 최종 adapter 별도 보관 위치는 `CluVi-prometheus/cluvi-qwen2.5-vl-7b-qlora`다. 원격 revision과 adapter 가중치의 로컬 epoch-3/final SHA256 일치는 확인했다. Tokenizer·processor 전체 동일성은 미검증이다. `--adapter`를 Hub ID로 지정하는 사용법도 PEFT 코드 경로상 가능하지만 동등한 결과를 검증하지 않았다.

## Existing Limitations

- 데이터와 base model revision이 고정되어 있지 않다.
- Candidate scoring은 --adapter/CLUVI_ADAPTER 및 --baseline으로 경로를 지정할 수 있다.
- 분석 스크립트는 outputs/preds를 읽고 outputs/analysis를 쓴다. 공개 results만으로 재계산할 수 없다.
- Perturbation wrapper는 강도·seed를 기본 metadata에 남기지 않는다. 로그가 추가 근거다.
- run_b0.sh는 b0_v11 설정을 명시하지 않는다. 저장된 B0는 metadata상 4bit이므로 파일 이름만으로 none quantization 실험이라 해석하면 안 된다.
- 최종 CPU 검증에서 오래된 prefix JSON 테스트 기대를 strict parser 규약에 맞게 수정했다. Parser 구현은 변경하지 않았고 경로 테스트를 포함한 7개 테스트가 통과했다.
- 기존 집계 수치와 학습·평가 알고리즘은 변경하지 않았다. 경로 이식성을 위해 코드의 리소스 로딩·경로 해석은 수정했다. README와 QUICKSTART는 이후 복원 절차와 검증 상태를 반영해 갱신했다.

## Repository Policy

공개 대상은 src, scripts, configs, tests, pyproject, experiments, docs 및 검토된 results다. data, outputs 원본, .runtime, 가중치, raw prediction, review 포함 변화 분석 JSONL, patcher, backup, egg-info, inventory는 로컬에 남기고 ignore한다. 전체 백업·git commit·push는 수행하지 않았다.

## Recorded Trainable Parameters

학습 로그에서 trainable parameters **40,370,176**, total parameters **8,332,536,832**, trainable ratio **0.4845%**를 확인했다. 출처: `outputs/logs/qlora_v11_retry_3epoch.log`. 이는 로그의 parameter accounting이며 GPU 메모리 비율을 뜻하지 않는다.

## Verified and Unverified Scope

| Status | Scope |
|---|---|
| 확인됨 | 저장된 epoch summary와 2643 step loss, parameter 수·비율, 공개 manifest 파일 해시 |
| 확인됨 | 현재 실험용 환경 distribution snapshot, HAWK checkout revision 및 patch 대상 2개 파일 해시 |
| 확인됨 | HF adapter LFS 가중치 SHA256과 로컬 epoch-3/final 가중치 일치 |
| 정적·경량 검사 | CLI 인자, shell/Python 문법, 다른 CWD에서 경로 helper 동작 |
| 미검증 | 새 서버 전체 설치, GPU 학습·추론, HAWK runtime 완전 재구성 |
| 미확정 | 모든 과거 실행 당시의 dependency·dataset revision, 학습 시간·peak memory |
| 미검증 | Tokenizer·processor 전체 동일성, 모든 분석 스크립트의 변경 후 end-to-end 실행 |

`requirements-lock.txt`는 현재 관측 환경 snapshot이며 과거 모든 실행의 완전한 lock이 아니다. [ENVIRONMENT](ENVIRONMENT.md)의 revision 및 검증 범위를 따른다.

## Excluded Inputs and Preparation

| Excluded resource | Preparation / boundary |
|---|---|
| Adapter weights | `bash scripts/download_adapter.sh`; pinned revision과 가중치 SHA256 검사. 기존 경로를 덮어쓰지 않음 |
| v4 data / v3 split data | 권한 있는 HF 계정으로 인증 후 loader 사용. CLUVI_DATASET / CLUVI_SPLIT_DATASET override 가능. 당시 snapshot 동일성은 미확정 |
| data/eval_cache | `python scripts/export_eval_data.py`로 재생성 가능하도록 구현됨. 실행 전 기존 cache 보호 필요; byte-identical 재생성 미검증 |
| HAWK checkout / runtime | ENVIRONMENT의 외부 checkout·설치 절차, HAWK_ROOT 지정. 별도 overlay 필요 |
| outputs/preds | 비공개 기존 artifact를 복원하거나 해당 실험의 새 추론으로 생성. results 집계로 raw prediction 복원 불가 |
| Candidate baseline | confidence inference로 생성한 JSONL을 `--baseline`에 지정. 기존 confidence 분석 입력과 같은 population 필요 |
| Epoch-1/2 adapters | 로컬 보존본 또는 별도 학습 필요. 공개 final adapter만으로 epoch별 결과 재실행 불가 |
| 과거 코드 backup | 로컬 보존. 현행 accumulation=1 코드로 과거 accumulation=8 실행을 재현할 수 없음 |

실험 예제의 outputs/reproduction 출력은 분석 스크립트가 기본으로 읽는 outputs/preds 이름과 자동 연결되지 않는다. 기존 원본을 덮어쓰지 않는 별도 checkout에서 요구 파일명을 준비하거나 분석 경로를 별도로 지정하는 코드 변경이 필요하다. 이번 문서 정리에서는 실행하지 않았다.

최종 CPU 테스트는 실험용 환경에 pytest가 없어 기존 HAWK runtime의 pytest를 사용했다. 새 설치나 다운로드는 하지 않았다. 전체 GPU 파이프라인 및 CLI end-to-end 실행은 여전히 미검증이다.
