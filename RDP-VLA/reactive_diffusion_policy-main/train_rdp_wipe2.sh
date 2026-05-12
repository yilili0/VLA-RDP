#!/bin/bash
# 使用方式:
#   bash train_rdp_wipe_dex_stage2.sh [options] [key=value ...]
#
# 仅执行 Stage 2 (Latent Diffusion Policy) 的独立训练脚本。
# 已经硬编码了指定的 Stage 1 VAE checkpoint。
#
# 支持的特殊 flag：
#   --at-config=<name>       手动指定 AT 配置名（默认: at_wipe_lift）
#
# 额外的 key=value 参数会透传给 train.py（hydra override）

EXTRA_ARGS=()
NUM_WORKERS_ZERO=false
AT_CONFIG=""

for arg in "$@"; do
    if [[ "$arg" == --at-config=* ]]; then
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

# 激活 Conda 环境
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

# 检测 GPU
NUM_GPUS=$(python -c "import torch; print(torch.cuda.device_count())" 2>/dev/null || echo "1")
if [ -z "$NUM_GPUS" ] || [ "$NUM_GPUS" -lt 1 ]; then
    NUM_GPUS=1
fi
echo "检测到 ${NUM_GPUS} 张 GPU"

TASK_NAME="unt_wipe_dex"
LOGGING_MODE="offline"

if [ -z "$AT_CONFIG" ]; then
    # Wipe 任务默认复用 wipe/lift 这套 AT 超参数。
    AT_CONFIG="at_wipe_lift"
fi
echo "使用 AT 配置: ${AT_CONFIG}"

# 写死 Stage 1 的 VAE 权重路径。
# 这里使用 latest.ckpt，避免文件名中的 '=' 被 Hydra override 解析成额外赋值。
AT_LOAD_DIR="/mnt/nas/yili/RDP-VLA/reactive_diffusion_policy-main/data/outputs/2026.04.21/18.30.36_train_vae_at_unt_wipe_dex_0421183032/checkpoints/latest.ckpt"

if [ ! -f "${AT_LOAD_DIR}" ]; then
    echo "Error: 指定的 VAE 权重文件没找到！路径: ${AT_LOAD_DIR}"
    exit 1
fi
echo "成功找到指定的 VAE 权重: ${AT_LOAD_DIR}"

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