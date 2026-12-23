# Environment & Restoration

## Evidence Status

2026-12-23 실험 로그가 참조하는 `cluvi` 환경을 조사했다. 아래는 **현재 남아 있는 환경 snapshot**이며 모든 11월 실행 시점의 버전을 확정하는 기록은 아니다. 현재 기본 shell Python은 별도 환경이므로 사용하지 않았다. GPU 학습·추론 및 새 환경 전체 설치는 실행하지 않았다.

| Component | Observed version |
|---|---|
| Python | 3.11.18 |
| PyTorch CUDA build | 12.8 |
| Current GPU | NVIDIA RTX PRO 5000 Blackwell |
| Current driver | 580.126.09 |
| torch | 2.8.0+cu128 |
| torchvision | 0.23.0+cu128 |
| transformers | 5.23.0 |
| peft | 0.21.3 |
| bitsandbytes | 0.50.2 |
| datasets | 5.2.0 |
| accelerate | 1.16.0 |
| qwen-vl-utils | 0.0.14 |
| huggingface-hub | 2.4.0 |
| numpy | 2.4.6 |
| Pillow | 13.0.0 |
| PyYAML | 6.0.3 |
| scikit-learn | 1.9.1 |

CUDA build는 PyTorch wheel의 runtime 버전이며 시스템 CUDA toolkit 버전과 같다고 단정하지 않는다. GPU·driver도 현재 관측값이다.

## Lockfile

requirements-lock.txt는 해당 환경의 설치 distribution 버전을 모두 고정한 snapshot이다. 로컬 파일 URL과 editable project 경로는 넣지 않았다. PyTorch cu128 index를 추가했다. 과거 모든 실험의 완전한 lock, wheel hash lock 또는 새 서버 설치 성공을 보장하는 파일은 아니다. Python 3.11 Linux 환경과 호환 NVIDIA driver가 필요하다. HAWK overlay는 별도다.

## Revisions

다음은 2026-12-23 HF API에서 확인한 현재 repository revision이다. 과거 실행 코드가 revision을 지정하지 않았으므로 당시 사용 revision이라고 단정하지 않는다.

| Artifact | Current verified revision |
|---|---|
| Qwen/Qwen2.5-VL-7B-Instruct | `cc594898137f460bfe9f0759e9844b3ce807cfb5` |
| CluVi-prometheus/cesamard-defect-v3 | `337e87094eab2e6eca6bffff57c0ce1804242aba` |
| CluVi-prometheus/cesamard-defect-v4 | `91ee897e0366ff62002803cd33a59f7ed1e77bd5` |
| CluVi-prometheus/cluvi-qwen2.5-vl-7b-qlora | `2791364287edea361a6ba932c1342e7c2f1c0db8` |

Adapter `adapter_model.safetensors`의 HF LFS SHA256과 로컬 epoch-3 및 final의 실제 SHA256이 모두 일치한다:

```text
74af8ca602c093a0eb6aafe4fee00c517781eaa836e35e36afee4aa8d6d3e5f0
```

이는 가중치 파일의 동일성 확인이다. 모든 tokenizer·processor·config 파일의 동일성을 확인한 것은 아니다. 다운로드 스크립트는 `2791364287edea361a6ba932c1342e7c2f1c0db8`를 고정하고 실제 다운로드 후 동일 해시를 검사한다.

## HAWK

외부 저장소: https://github.com/peppery77/HAWK

로컬 checkout HEAD: `3af20714738cb339f687fd9d110a39b257418104`. 추적 파일의 변경은 없었다. 다만 ignored runtime은 별개이며 당시 runtime 전체의 동일성을 보장하지 않는다. HAWK pyproject는 Transformers=4.52.0, tokenizers=0.21.1, huggingface-hub=0.31.4, qwen-vl-utils=0.0.11을 요구한다. 현재 기본 환경의 Transformers 5.23.0과 구분해야 한다. 로컬 patch manifest에도 patched Transformers 4.52.0이 기록되어 있다.

다음은 checkout README와 Makefile 경로를 확인한 **Static review only** 절차다. 이번에 실행하지 않았다. 별도 HAWK 환경에서 upstream requirements를 설치하고 runtime을 구축해야 하며 현재 CluVi lock과 무리하게 합쳐 설치하지 않는다.

```bash
git clone https://github.com/peppery77/HAWK.git hawk-upstream
cd hawk-upstream
git checkout 3af20714738cb339f687fd9d110a39b257418104
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
make setup PYTHON_BIN="$(command -v python)"
```

Upstream의 torch 2.5.1/cu121 예제는 현재 관측된 Blackwell/cu128 환경의 검증된 설치법이 아니다. 장비에 맞는 wheel을 별도로 검증해야 한다. CluVi의 run_hawk.sh는 HAWK_ROOT를 지정하면 해당 checkout의 src와 `.runtime/python`을 읽는다. CluVi `.runtime/hawk-deps`에는 datasets 3.6.0 overlay도 있었으며 기본 환경 datasets 5.2.0과 다르다. 따라서 baseline 복원 성공을 HAWK 재현 성공으로 간주하지 않는다.

## Restoration

[QUICKSTART](../QUICKSTART.md)의 setup 및 pinned adapter 다운로드를 사용한다. Base model과 datasets는 기존 코드가 Hub ID로 로드하며 revision을 강제하지 않는다. 위 revision을 내려받아 cache를 준비할 수 있지만 v3 split loader의 ID는 CLUVI_SPLIT_DATASET으로 override할 수 있지만 revision 인자는 여전히 강제하지 않는다. 완전한 revision 고정은 별도 검증이 필요하다. 경로 이식성 작업에서 리소스 로딩 경로는 수정했으며 학습·평가 알고리즘은 변경하지 않았다.

분석 재실행에는 공개하지 않은 raw prediction 또는 새로 생성한 prediction이 필요하다. 기존 학습 output_dir은 덮어쓰지 못하므로 새 학습은 설정 복사 후 output_dir을 바꿔야 한다. Prompt package-data의 wheel 포함은 검증하지 않았고 setup은 source editable 설치를 사용한다.

## Portable Paths

Python entry points resolve relative config/input/output paths against the source repository root, independently of CWD. Direct scripts may be invoked by their absolute checkout path. Shell examples that name `scripts/...` still assume a shell at the repository root; otherwise pass the script's absolute path. Use editable installation; wheel-only resource discovery is not supported without `CLUVI_ROOT` (absolute path).

External resources: `HAWK_ROOT` is required for the HAWK wrapper. `CLUVI_MODEL`, `CLUVI_DATASET`, `CLUVI_SPLIT_DATASET` accept Hub IDs or explicit local paths; use `./` for repository-relative local resource paths. `CLUVI_ADAPTER` or `--adapter` selects adapter weights. `CLUVI_EVAL_CACHE` overrides the cache root. Local datasets must expose the same configurations/splits as the original Hub loader; arbitrary `save_to_disk` directories are not supported. HF cache/auth can be configured through Hugging Face environment variables. No private checkout path is assumed.
