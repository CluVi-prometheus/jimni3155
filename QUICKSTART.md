# Quickstart

## Restore a New Server

GitHub 저장소를 clone한 뒤 repository root에서 실행한다. 새 서버 전체 설치와 GPU 실행은 아직 검증하지 않았으며 아래는 Static review only 절차다. [환경과 revision](docs/ENVIRONMENT.md)을 먼저 확인한다.

```bash
bash scripts/setup.sh
source .venv/bin/activate
hf auth login
bash scripts/download_adapter.sh
python scripts/check_environment.py
```

setup은 Python 3.11과 호환 NVIDIA driver를 전제로 하며 기존 .venv를 덮어쓰지 않는다. 다운로드는 고정 revision과 가중치 SHA256을 검사하고 기존 adapter 디렉터리가 있으면 중단한다. HF 인증은 비공개 데이터 접근 권한이 있는 계정으로 수행한다. 토큰을 Git에 기록하지 않는다.

## Dataset Split

v4 full의 이미지·라벨을 사용하고 v3 row ID 집합으로 train 881 / validation 100 / test 185를 선택한다. seed로 새 holdout을 만드는 방식이 아니다. test는 일반 라벨 122개와 test_blind 63개이며 human-check group6/group5/visibility의 실제 분모는 54개다. [평가 규약](docs/DATASET.md)을 참조한다.

## Inference and Evaluation

다음은 GPU를 사용하는 새 실행 예제이며 이번 복원 작업에서 실행하지 않았다. 기존 원본 출력과 분리한다.

```bash
cluvi-predict --config configs/qlora_v11.yaml --split validation --adapter outputs/adapters/qlora-v11-retry/epoch-3 --out outputs/reproduction/validation.jsonl
cluvi-evaluate outputs/reproduction/validation.jsonl --config configs/qlora_v11.yaml --split validation --out outputs/reproduction/validation_eval.json
```

전체 validation 평가에는 100개 ID가 모두 필요하다. --limit 결과를 전체 split evaluator에 전달하면 ID 검사가 실패한다. 학습은 [TRAINING](docs/TRAINING.md), HAWK는 [ENVIRONMENT](docs/ENVIRONMENT.md)의 별도 환경 제약을 따른다.

## Portable Paths

Python entry points resolve relative config/input/output paths against the source repository root, independently of CWD. Direct scripts may be invoked by their absolute checkout path. Shell examples that name `scripts/...` still assume a shell at the repository root; otherwise pass the script's absolute path. Use editable installation; wheel-only resource discovery is not supported without `CLUVI_ROOT` (absolute path).

External resources: `HAWK_ROOT` is required for the HAWK wrapper. `CLUVI_MODEL`, `CLUVI_DATASET`, `CLUVI_SPLIT_DATASET` accept Hub IDs or explicit local paths; use `./` for repository-relative local resource paths. `CLUVI_ADAPTER` or `--adapter` selects adapter weights. `CLUVI_EVAL_CACHE` overrides the cache root. Local datasets must expose the same configurations/splits as the original Hub loader; arbitrary `save_to_disk` directories are not supported. HF cache/auth can be configured through Hugging Face environment variables. No private checkout path is assumed.
