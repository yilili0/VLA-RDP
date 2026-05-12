#!/bin/bash
# 使用方式:
#   bash train_rdp_yl.sh [options] [key=value ...]
#
# 支持的特殊 flag（需放在最前面）：
#   --skip-vae               跳过 Stage 1，直接用已有 VAE checkpoint 进 Stage 2
#   --vae-ckpt=<path>        手动指定 VAE checkpoint 路径（跳过自动搜索）
#   --at-config=<name>       手动指定 AT 配置名（默认: at_unt_fold 用于新训练，at_peel 用于复用旧 ckpt）
#   --retrain-vae            强制重新训练 VAE（即使已有 checkpoint 存在）
#
# 额外的 key=value 参数会透传给 train.py（hydra override）

# ---------- 解析特殊 flag ----------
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

# num_workers=0 时以下选项必须关闭，否则 PyTorch 报错
if [ "$NUM_WORKERS_ZERO" = true ]; then
    EXTRA_ARGS+=(
        "dataloader.prefetch_factor=null"
        "val_dataloader.prefetch_factor=null"
        "dataloader.persistent_workers=false"
        "val_dataloader.persistent_workers=false"
    )
fi

# ---------- 切换到脚本所在目录（DLC 兼容）----------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

# ---------- 激活 conda 环境（兼容非交互式 shell / DLC）----------
# 尝试多个常见 conda 安装位置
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

# ---------- 检测可用 GPU 数量 ----------
NUM_GPUS=$(python -c "import torch; print(torch.cuda.device_count())" 2>/dev/null || echo "1")
if [ -z "$NUM_GPUS" ] || [ "$NUM_GPUS" -lt 1 ]; then
    NUM_GPUS=1
fi
echo "检测到 ${NUM_GPUS} 张 GPU"

# 基础配置
TASK_NAME="unt_fold"
LOGGING_MODE="offline"
TIMESTAMP=$(date +%m%d%H%M%S)
SEARCH_PATH="${SCRIPT_DIR}/data/outputs"

# ---------- 决策：是否跳过 VAE 训练 ----------
# 自动检测已有 VAE checkpoint（除非 --retrain-vae 强制重训）
if [ "$RETRAIN_VAE" = false ] && [ "$SKIP_VAE" = false ]; then
    # 找最新的、真正有 checkpoint 的 train_vae 目录
    EXISTING_VAE_CKPT=""
    while IFS= read -r vae_dir; do
        candidate="${vae_dir}checkpoints/latest.ckpt"
        if [ -f "$candidate" ]; then
            EXISTING_VAE_CKPT="$candidate"
            break
        fi
    done < <(ls -td ${SEARCH_PATH}/*/*/ 2>/dev/null | grep "train_vae")

    if [ -n "$EXISTING_VAE_CKPT" ]; then
        echo "✓ 发现已有 VAE checkpoint: ${EXISTING_VAE_CKPT}"
        echo "  → 自动跳过 Stage 1（若需重训，请加 --retrain-vae）"
        SKIP_VAE=true
        if [ -z "$MANUAL_AT_CONFIG" ]; then
            MANUAL_AT_CONFIG="at_peel"
            echo "  → AT 配置自动设为 at_peel（与已有 checkpoint 匹配）"
        fi
    fi
fi

# 确定 AT 配置
if [ -n "$MANUAL_AT_CONFIG" ]; then
    AT_CONFIG="$MANUAL_AT_CONFIG"
elif [ "$SKIP_VAE" = false ]; then
    # 从头训练时使用 unt_fold 专用配置（8 latent dims）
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
    # VAE 只需要低维数据（state+wrench），skip_images=true 跳过图像加载大幅提速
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
fi

# ---------- 自动寻找 VAE 权重 ----------
if [ -n "$MANUAL_VAE_CKPT" ]; then
    AT_LOAD_DIR="$MANUAL_VAE_CKPT"
    echo "使用手动指定的 VAE 权重: ${AT_LOAD_DIR}"
else
    echo "Searching for the latest VAE checkpoint..."
    # 遍历所有 train_vae 目录，找第一个真正有 latest.ckpt 的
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
    echo "Error: VAE 权重文件没找到！搜索路径: ${AT_LOAD_DIR}"
    echo ""
    echo "候选目录:"
    ls -td ${SEARCH_PATH}/*/*/ 2>/dev/null | grep "train_vae" | head -5 || echo "  (无)"
    echo ""
    echo "提示: 先不带 --skip-vae 运行 Stage 1，或用 --vae-ckpt=<path> 手动指定"
    exit 1
fi
echo "成功找到 VAE 权重: ${AT_LOAD_DIR}"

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
