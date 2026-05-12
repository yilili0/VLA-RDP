#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
TRAIN_SCRIPT="${REPO_ROOT}/train_rdp_yl1.sh"

if [ $# -lt 1 ]; then
    echo "Usage: bash reactive_diffusion_policy/scripts/run_wrench_preprocess_ablation.sh <case> [extra key=value ...]"
    echo ""
    echo "Available cases:"
    echo "  baseline      Disable wrench preprocessing"
    echo "  ma3           Causal moving average window=3"
    echo "  ma5           Causal moving average window=5"
    echo "  ewma          EWMA only"
    echo "  bias          Initial bias correction with first 5 frames"
    echo "  delta         MA(3) + delta clip"
    echo "  robust        Bias + MA(3) + delta clip + final clip"
    exit 1
fi

CASE_NAME="$1"
shift

COMMON_ARGS=()
CASE_ARGS=()

case "${CASE_NAME}" in
    baseline)
        CASE_ARGS+=(
            "task.wrench_preprocess.enabled=false"
        )
        ;;
    ma3)
        CASE_ARGS+=(
            "task.wrench_preprocess.enabled=true"
            "task.wrench_preprocess.moving_average_window=3"
            "task.wrench_preprocess.ewma_alpha=null"
        )
        ;;
    ma5)
        CASE_ARGS+=(
            "task.wrench_preprocess.enabled=true"
            "task.wrench_preprocess.moving_average_window=5"
            "task.wrench_preprocess.ewma_alpha=null"
        )
        ;;
    ewma)
        CASE_ARGS+=(
            "task.wrench_preprocess.enabled=true"
            "task.wrench_preprocess.moving_average_window=1"
            "task.wrench_preprocess.ewma_alpha=0.4"
        )
        ;;
    bias)
        CASE_ARGS+=(
            "task.wrench_preprocess.enabled=true"
            "task.wrench_preprocess.subtract_initial_bias=true"
            "task.wrench_preprocess.bias_frames=5"
            "task.wrench_preprocess.moving_average_window=3"
        )
        ;;
    delta)
        CASE_ARGS+=(
            "task.wrench_preprocess.enabled=true"
            "task.wrench_preprocess.moving_average_window=3"
            "task.wrench_preprocess.delta_clip_value=[0.5,0.5,0.5,0.2,0.2,0.2,0.5,0.5,0.5,0.2,0.2,0.2]"
        )
        ;;
    robust)
        CASE_ARGS+=(
            "task.wrench_preprocess.enabled=true"
            "task.wrench_preprocess.subtract_initial_bias=true"
            "task.wrench_preprocess.bias_frames=5"
            "task.wrench_preprocess.moving_average_window=3"
            "task.wrench_preprocess.delta_clip_value=[0.5,0.5,0.5,0.2,0.2,0.2,0.5,0.5,0.5,0.2,0.2,0.2]"
            "task.wrench_preprocess.clip_value=[8.0,8.0,8.0,2.5,2.5,2.5,8.0,8.0,8.0,2.5,2.5,2.5]"
        )
        ;;
    *)
        echo "Unknown case: ${CASE_NAME}"
        exit 1
        ;;
esac

echo "Running ablation case: ${CASE_NAME}"
echo "Train script: ${TRAIN_SCRIPT}"
echo "Case args:"
printf '  %s\n' "${CASE_ARGS[@]}"
if [ $# -gt 0 ]; then
    echo "Extra args:"
    printf '  %s\n' "$@"
fi

bash "${TRAIN_SCRIPT}" "${COMMON_ARGS[@]}" "${CASE_ARGS[@]}" "$@"
