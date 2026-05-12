#!/bin/bash
# 使用方式:
#   bash train_rdp_yl.sh [options] [key=value ...]
#
# 支持的特殊 flag（需放在最前面）：
#   --skip-vae               必须明确指定此标志，才会跳过 Stage 1 (VAE) 训练
#   --vae-ckpt=<path>        手动指定 VAE checkpoint 路径
#   --at-config=<name>       手动指定 AT 配置名（默认: at_unt_fold 用于新训练，at_peel 用于复用旧 ckpt）
#
# 额外的 key=value 参数会透传给 train.py

SKIP_VAE=false
MANUAL_VAE_CKPT=""
MANUAL_AT_CONFIG=""
EXTRA_ARGS=()
NUM_WORKERS_ZERO=false

for arg in "$@"; do
    if [[ "$arg" == "--skip-vae" ]]; then
        SKIP_VAE=true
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

TASK_NAME="unt_fold"
LOGGING_MODE="offline"
TIMESTAMP=$(date +%m%d%H%M%S)
SEARCH_PATH="${SCRIPT_DIR}/data/outputs"

if [ -n "$MANUAL_AT_CONFIG" ]; then
    AT_CONFIG="$MANUAL_AT_CONFIG"
elif [ "$SKIP_VAE" = false ]; then
    AT_CONFIG="at_unt_fold"
else
    AT_CONFIG="at_peel"
fi
echo "使用 AT 配置: ${AT_CONFIG}"

# ---------- Stage 1: 训练 VAE ----------
if [ "$SKIP_VAE" = false ]; then
    echo ""
    echo "==========================================="
    echo "Stage 1: training VAE (AT config: ${AT_CONFIG})..."
    echo "==========================================="
    # python train.py \
    #     --config-name=train_at_workspace \
    #     task=${TASK_NAME} \
    #     at=${AT_CONFIG} \
    #     task.name=at_${TASK_NAME}_${TIMESTAMP} \
    #     logging.mode=${LOGGING_MODE} \
    #     +task.dataset.skip_images=true \
    #     "${EXTRA_ARGS[@]}"

    accelerate launch \
        --num_processes=${NUM_GPUS} \
        ${ACCEL_EXTRA} \
        train.py \
        --config-name=train_at_workspace \
        task=${TASK_NAME} \
        at=${AT_CONFIG} \
        task.name=at_${TASK_NAME}_${TIMESTAMP} \
        logging.mode=${LOGGING_MODE} \
        +task.dataset.skip_images=true \
        "${EXTRA_ARGS[@]}"

    if [ $? -ne 0 ]; then
        echo "Error: Stage 1 训练失败，退出。"
        exit 1
    fi

    echo "等待文件系统同步..."
    sleep 5
else
    echo "已明确指定 --skip-vae，跳过 Stage 1 训练。"
fi

# ---------- 寻找 VAE 权重 ----------
if [ -n "$MANUAL_VAE_CKPT" ]; then
    AT_LOAD_DIR="$MANUAL_VAE_CKPT"
    echo "使用手动指定的 VAE 权重: ${AT_LOAD_DIR}"
else
    echo "正在查找最新的 VAE 权重..."
    AT_LOAD_DIR=""
    while IFS= read -r vae_dir; do
        candidate="${vae_dir}checkpoints/latest.ckpt"
        if [ -f "$candidate" ]; then
            AT_LOAD_DIR="$candidate"
            break
        fi
    done < <(ls -td ${SEARCH_PATH}/*/*/ 2>/dev/null | grep "train_vae")
fi

if [ ! -f "${AT_LOAD_DIR}" ]; then
    echo "Error: 未找到有效的 VAE 权重文件。"
    echo "搜索路径或手动指定路径: ${AT_LOAD_DIR}"
    exit 1
fi
echo "确认 VAE 权重路径: ${AT_LOAD_DIR}"

# ---------- Stage 2: 训练 Diffusion ----------
echo ""
echo "==========================================="
echo "Stage 2: training Latent Diffusion Policy (${NUM_GPUS} GPU(s), AT: ${AT_CONFIG})..."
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