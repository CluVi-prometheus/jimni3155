#!/usr/bin/env bash
set -euo pipefail
unset CLUVI_MODEL CLUVI_DATASET CLUVI_ROOT
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
stage=${3:-2}
case "$stage" in
    2) source_run=amazon-preflight.IuPAxtru ;;
    3) source_run=amazon-stage2.5SeGFr8i ;;
    *) exit 2 ;;
esac
cfg=configs/amazon_v2_stage${stage}.yaml
work=${2:?expected outputs/adapters/amazon-stage${stage}.XXXXXXXX}
[[ "$work" =~ ^outputs/adapters/amazon-stage${stage}\.[[:alnum:]]+$ && -d "$work" && ! -L "$work" ]] || exit 2
exec 9>"$work/.pipeline.lock"
flock -n 9 || exit 1

run_stage() {
    echo "[$(date -Is)] $1"
    bash scripts/run_amazon.sh "$1" "$work" "$cfg"
}
stage_check() {
    CUDA_VISIBLE_DEVICES="" python scripts/amazon_stage2.py "$1" "$work" "$cfg" --stage "$stage"
}

case "${1:-}" in
    overnight)
        CUDA_VISIBLE_DEVICES="" python scripts/check_merger_adapter.py --config "$cfg" \
            --adapter "outputs/adapters/$source_run/train/final" \
            --require-steps 6537 --require-coverage
        run_stage check
        stage_check prepare
        run_stage smoke
        run_stage stress
        touch "$work/checks.ok"
        action=train
        ;;
    resume|evaluate)
        stage_check validate
        action=$1
        ;;
    *) echo "Expected overnight, resume or evaluate" >&2; exit 2 ;;
esac
[[ -f "$work/checks.ok" && -f "$work/stress/reload.ok" ]]
python scripts/amazon_stress.py "$work" --config "$cfg" --validate
if [[ "$action" != evaluate ]]; then run_stage "$action"; fi
run_stage verify
run_stage evaluate
stage_check compare
