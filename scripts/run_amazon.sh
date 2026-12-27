#!/usr/bin/env bash
# Run from the repository root with the project environment activated.
set -euo pipefail
stage=${1:?expected check, baseline, smoke, stress, train, resume, overnight, verify or evaluate}
work=${2:?expected a fresh experiment directory shared by these stages}
cfg=${3:-configs/amazon_v2_continued.yaml}
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1

check_adapter() {
    local adapter=$1 steps=$2
    shift 2
    python scripts/check_merger_adapter.py --config "$cfg" --adapter "$adapter" --require-steps "$steps" "$@"
}

evaluate_adapter() {
    local dir="$work/$1"
    mkdir "$dir"
    cluvi-predict --config "$cfg" --adapter "$2" --split validation --method full --keep-ratio 1 \
        --out "$dir/predictions.jsonl"
    cluvi-evaluate "$dir/predictions.jsonl" --config "$cfg" --split validation --out "$dir/metrics.json"
}

case "$stage" in
    check)
        CUDA_VISIBLE_DEVICES="" python scripts/check_amazon.py --config "$cfg" --out "$work/preflight.json"
        ;;
    baseline)
        initial=$(python -c 'from cluvi.core.common import load_config; import sys; print(load_config(sys.argv[1])["training"]["initial_adapter"])' "$cfg")
        check_adapter "$initial" 2643 --reload
        evaluate_adapter baseline "$initial"
        ;;
    smoke)
        limit=10
        checks=()
        if [[ "$cfg" == configs/amazon_v2_stage3.yaml ]]; then
            limit=3
            checks+=(--require-coverage)
        fi
        cluvi-train --config "$cfg" --output-dir "$work/smoke" --limit "$limit" --max-steps 3
        check_adapter "$work/smoke/final" 3 --reload "${checks[@]}"
        ;;
    stress)
        if [[ ! -f "$work/stress_ids.json" ]]; then
            CUDA_VISIBLE_DEVICES="" python scripts/amazon_stress.py "$work" --config "$cfg"
        fi
        python scripts/amazon_stress.py "$work" --config "$cfg" --validate
        status=0
        cluvi-train --config "$cfg" --output-dir "$work/stress" --row-ids "$work/stress_ids.json" || status=$?
        if [[ -f "$work/stress/attempts.jsonl" ]]; then
            python scripts/amazon_stress.py "$work" --summary
        fi
        if (( status )); then exit "$status"; fi
        check_adapter "$work/stress/final" 32 --require-coverage --reload
        touch "$work/stress/reload.ok"
        ;;
    train|resume)
        options=()
        if [[ "$stage" == resume ]]; then options+=(--resume); fi
        cluvi-train --config "$cfg" --output-dir "$work/train" "${options[@]}"
        check_adapter "$work/train/final" 6537 --require-coverage
        ;;
    verify)
        cat "$work/train/coverage.json"
        check_adapter "$work/train/final" 6537 --require-coverage --reload
        ;;
    evaluate)
        check_adapter "$work/train/final" 6537 --require-coverage
        evaluate_adapter continued "$work/train/final"
        ;;
    overnight)
        if [[ ! -d "$work/stress" ]]; then bash "$0" stress "$work" "$cfg"; fi
        python scripts/amazon_stress.py "$work" --config "$cfg" --validate
        if [[ ! -f "$work/stress/reload.ok" ]]; then
            echo "No successful stress reload. Inspect the stress run first." >&2
            exit 1
        fi
        check_adapter "$work/stress/final" 32 --require-coverage
        bash "$0" train "$work" "$cfg"
        bash "$0" verify "$work" "$cfg"
        bash "$0" evaluate "$work" "$cfg"
        ;;
    *) echo "Unknown stage: $stage" >&2; exit 2 ;;
esac
