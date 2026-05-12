#!/bin/bash
# 使用方式:
#   bash train_rdp_wipe_dex.sh [options] [key=value ...]
#
# 面向灵巧手擦黑板（Wipe）任务的独立训练脚本。
# 默认任务配置:
#   task=unt_wipe_dex
#
# 支持的特殊 flag（需放在最前面）：
#   --skip-vae               跳过 Stage 1，直接用已有 VAE checkpoint 进 Stage 2
#   --vae-ckpt=<path>        手动指定 VAE checkpoint 路径（跳过自动搜索）
#   --at-config=<name>       手动指定 AT 配置名（默认: at_wipe_lift）
#   --retrain-vae            强制重新训练 VAE（即使已有 checkpoint 存在）
#
# 额外的 key=value 参数会透传给 train.py（hydra override）

SKIP_VAE=false
RETRAIN_VAE=false
MANUAL_VAE_CKPT=""
MANUAL_AT_CONFIG=""
EXTRA_ARGS=()
NUM_WORKERS_ZERO=false

for arg in "$@"; do
    if [[ "$arg" == "--skip-vae" ]]; then
        SKIP_VAE=true
    elif [[ "$arg" == "--retrain-vae" ]]; then
        RETRAIN_VAE=true
    elif [[ "$arg" == --vae-ckpt=* ]]; then
        MANUAL_VAE_CKPT="${arg#--vae-ckpt=}"
    elif [[ "$arg" == --at-config=* ]]; then
        MANUAL_AT_CONFIG="${arg#--at-config=}"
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
conda activate vlaRDP-yl

NUM_GPUS=$(python -c "import torch; print(torch.cuda.device_count())" 2>/dev/null || echo "1")
if [ -z "$NUM_GPUS" ] || [ "$NUM_GPUS" -lt 1 ]; then
    NUM_GPUS=1
fi
echo "检测到 ${NUM_GPUS} 张 GPU"

TASK_NAME="unt_wipe_dex"
LOGGING_MODE="offline"
TIMESTAMP=$(date +%m%d%H%M%S)
SEARCH_PATH="${SCRIPT_DIR}/data/outputs"

# 只搜索当前任务自己的 VAE，避免误复用其它任务（如 unt_fold / unt_pull_dex）的旧权重。
TASK_VAE_PATTERN="train_vae.*${TASK_NAME}|${TASK_NAME}.*train_vae"

if [ "$RETRAIN_VAE" = false ] && [ "$SKIP_VAE" = false ]; then
    EXISTING_VAE_CKPT=""
    while IFS= read -r vae_dir; do
        candidate="${vae_dir}checkpoints/latest.ckpt"
        if [ -f "$candidate" ]; then
            EXISTING_VAE_CKPT="$candidate"
            break
        fi
    done < <(ls -td ${SEARCH_PATH}/*/*/ 2>/dev/null | grep "train_vae" | grep -E "${TASK_VAE_PATTERN}")

    if [ -n "$EXISTING_VAE_CKPT" ]; then
        echo "✓ 发现当前任务已有 VAE checkpoint: ${EXISTING_VAE_CKPT}"
        echo "  → 自动跳过 Stage 1（若需重训，请加 --retrain-vae）"
        SKIP_VAE=true
    fi
fi

if [ -n "$MANUAL_AT_CONFIG" ]; then
    AT_CONFIG="$MANUAL_AT_CONFIG"
else
    # Wipe 任务默认复用 wipe/lift 这套 AT 超参数。
    AT_CONFIG="at_wipe_lift"
fi
echo "使用 AT 配置: ${AT_CONFIG}"

if [ "$SKIP_VAE" = false ]; then
    echo ""
    echo "==========================================="
    echo "Stage 1: training VAE (${TASK_NAME}, AT config: ${AT_CONFIG})..."
    echo "==========================================="
    python train.py \
        --config-name=train_at_workspace \
        task=${TASK_NAME} \
        at=${AT_CONFIG} \
        task.name=at_${TASK_NAME}_${TIMESTAMP} \
        logging.mode=${LOGGING_MODE} \
        +task.dataset.skip_images=true \
        "${EXTRA_ARGS[@]}"

    if [ $? -ne 0 ]; then
        echo "Stage 1 失败，退出训练。"
        exit 1
    fi

    echo "Waiting for file system sync..."
    sleep 5
else
    echo "跳过 Stage 1。"
fi

if [ -n "$MANUAL_VAE_CKPT" ]; then
    AT_LOAD_DIR="$MANUAL_VAE_CKPT"
    echo "使用手动指定的 VAE 权重: ${AT_LOAD_DIR}"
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
    echo "提示: 先直接运行本脚本训练 Stage 1，或用 --vae-ckpt=<path> 手动指定"
    exit 1
fi
echo "成功找到 VAE 权重: ${AT_LOAD_DIR}"

echo ""
echo "==========================================="
echo "Stage 2: training Latent Diffusion Policy (${TASK_NAME}, ${NUM_GPUS} GPU(s), AT: ${AT_CONFIG})..."
echo "==========================================="

if [ "${NUM_GPUS}" -gt 1 ]; then
    ACCEL_EXTRA="--multi_gpu"
else
    ACCEL_EXTRA=""
fi

accelerate launch \
    --num_processes=${NUM_GPUS} \
    ${ACCEL_EXTRA} \
    train.py \
    --config-name=train_latent_diffusion_unet_real_image_workspace1 \
    task=${TASK_NAME} \
    at=${AT_CONFIG} \
    at_load_dir="${AT_LOAD_DIR}" \
    logging.mode=${LOGGING_MODE} \
    "${EXTRA_ARGS[@]}"
