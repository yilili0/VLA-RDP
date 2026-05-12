#!/bin/bash
# 使用方式:
#   bash train_rdp_pull_dex_stage2.sh [options] [key=value ...]
#
# 仅执行 Stage 2 (Latent Diffusion Policy) 的独立训练脚本。
# 默认任务配置:
#   task=unt_pull_dex
#
# 支持的特殊 flag：
#   --vae-ckpt=<path>        手动指定 Stage 1 产出的 VAE checkpoint
#   --at-config=<name>       手动指定 AT 配置名（默认: at_unt_fold）
#
# 额外的 key=value 参数会透传给 train.py（hydra override）

DEFAULT_VAE_CKPT="/mnt/nas/yili/RDP-VLA/reactive_diffusion_policy-main/data/outputs/2026.04.28/17.13.52_train_vae_at_unt_pull_dex_0428171347/checkpoints/latest.ckpt"
MANUAL_VAE_CKPT=""
AT_CONFIG=""
EXTRA_ARGS=()
NUM_WORKERS_ZERO=false

for arg in "$@"; do
    if [[ "$arg" == --vae-ckpt=* ]]; then
        MANUAL_VAE_CKPT="${arg#--vae-ckpt=}"
    elif [[ "$arg" == --at-config=* ]]; then
        AT_CONFIG="${arg#--at-config=}"
    else
        EXTRA_ARGS+=("$arg")
        if [[ "$arg" == "dataloader.num_workers=0" ]]; then
            NUM_WORKERS_ZERO=true
        fi
    fi
done

if [ "$NUM_WORKERS_ZERO" = true ]; then
    EXTRA_ARGS+=(
        "dataloader.prefetch_factor=null"
        "val_dataloader.prefetch_factor=null"
        "dataloader.persistent_workers=false"
        "val_dataloader.persistent_workers=false"
    )
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

for CONDA_TRY in \
    "$(conda info --base 2>/dev/null)" \
    "/mnt/data/miniconda3" \
    "/root/miniconda3" \
    "/opt/conda"; do
    if [ -f "${CONDA_TRY}/etc/profile.d/conda.sh" ]; then
        CONDA_BASE="${CONDA_TRY}"
        break
    fi
done
if [ -z "${CONDA_BASE}" ]; then
    echo "Error: 找不到 conda 安装目录，请手动激活 vlaRDP-yl 环境后重试"
    exit 1
fi
source "${CONDA_BASE}/etc/profile.d/conda.sh"
if [ -d "/mnt/data/miniconda3/envs/vlaRDP-yl" ]; then
    conda activate /mnt/data/miniconda3/envs/vlaRDP-yl
else
    conda activate vlaRDP-yl
fi

CUDA_INFO=$(python - <<'PY'
import sys
try:
    import torch
    is_available = torch.cuda.is_available()
    count = torch.cuda.device_count()
    print(f"CUDA_AVAILABLE={'1' if is_available else '0'}")
    print(f"CUDA_COUNT={count}")
    if is_available and count > 0:
        for idx in range(count):
            print(f"CUDA_NAME_{idx}={torch.cuda.get_device_name(idx)}")
except Exception as exc:
    print("CUDA_AVAILABLE=0")
    print("CUDA_COUNT=0")
    print(f"CUDA_ERROR={exc}")
PY
)
echo "${CUDA_INFO}"

if ! echo "${CUDA_INFO}" | grep -q "CUDA_AVAILABLE=1"; then
    echo "Error: 当前环境里 torch.cuda.is_available()=False，Stage 2 不能保证用到 GPU。"
    echo "请先确认 conda 环境、CUDA 驱动、以及是否设置了错误的 CUDA_VISIBLE_DEVICES。"
    exit 1
fi

NUM_GPUS=$(echo "${CUDA_INFO}" | awk -F= '/^CUDA_COUNT=/{print $2}')
if [ -z "$NUM_GPUS" ] || [ "$NUM_GPUS" -lt 1 ]; then
    echo "Error: torch 检测不到可用 GPU。"
    exit 1
fi
echo "检测到 ${NUM_GPUS} 张 GPU"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"

TASK_NAME="unt_pull_dex"
LOGGING_MODE="offline"
SEARCH_PATH="${SCRIPT_DIR}/data/outputs"
TASK_VAE_PATTERN="train_vae.*${TASK_NAME}|${TASK_NAME}.*train_vae"

if [ -z "$AT_CONFIG" ]; then
    AT_CONFIG="at_unt_fold"
fi
echo "使用 AT 配置: ${AT_CONFIG}"

if [ -n "$MANUAL_VAE_CKPT" ]; then
    AT_LOAD_DIR="$MANUAL_VAE_CKPT"
    echo "使用手动指定的 VAE 权重: ${AT_LOAD_DIR}"
elif [ -f "$DEFAULT_VAE_CKPT" ]; then
    AT_LOAD_DIR="$DEFAULT_VAE_CKPT"
    echo "使用默认 Stage 1 VAE 权重: ${AT_LOAD_DIR}"
else
    echo "Searching for the latest ${TASK_NAME} VAE checkpoint..."
    AT_LOAD_DIR=""
    while IFS= read -r vae_dir; do
        candidate="${vae_dir}checkpoints/latest.ckpt"
        if [ -f "$candidate" ]; then
            AT_LOAD_DIR="$candidate"
            break
        fi
    done < <(ls -td ${SEARCH_PATH}/*/*/ 2>/dev/null | grep "train_vae" | grep -E "${TASK_VAE_PATTERN}")
fi

if [ ! -f "${AT_LOAD_DIR}" ]; then
    echo "Error: 当前任务的 VAE 权重文件没找到！搜索路径: ${AT_LOAD_DIR}"
    echo ""
    echo "候选目录:"
    ls -td ${SEARCH_PATH}/*/*/ 2>/dev/null | grep "train_vae" | grep -E "${TASK_VAE_PATTERN}" | head -5 || echo "  (无)"
    echo ""
    echo "提示: 先运行 Stage 1，或用 --vae-ckpt=<path> 手动指定"
    exit 1
fi
echo "成功找到 VAE 权重: ${AT_LOAD_DIR}"

echo ""
echo "==========================================="
echo "Stage 2: training Latent Diffusion Policy (${TASK_NAME}, ${NUM_GPUS} GPU(s), AT: ${AT_CONFIG})..."
echo "==========================================="

TRAIN_ARGS=(
    --config-name=train_latent_diffusion_unet_real_image_workspace1
    task=${TASK_NAME}
    at=${AT_CONFIG}
    at_load_dir="${AT_LOAD_DIR}"
    logging.mode=${LOGGING_MODE}
    "${EXTRA_ARGS[@]}"
)

if [ "${NUM_GPUS}" -gt 1 ]; then
    echo "使用 accelerate 多卡启动。"
    accelerate launch \
        --num_processes="${NUM_GPUS}" \
        --multi_gpu \
        --mixed_precision=bf16 \
        train.py \
        "${TRAIN_ARGS[@]}"
else
    # 注释：单卡也统一走 accelerate，避免某些环境下直接 python 启动时 CUDA 初始化路径不一致。
    echo "使用 accelerate 单卡启动。"
    accelerate launch \
        --num_processes=1 \
        --mixed_precision=bf16 \
        train.py \
        "${TRAIN_ARGS[@]}"
fi
