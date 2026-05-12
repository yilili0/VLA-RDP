#!/bin/bash
# 使用方式:
#   bash train_rdp_pull_dex.sh [options] [key=value ...]
#
# 面向灵巧手 Pull 任务的独立训练脚本。
# 默认任务配置:
#   task=unt_pull_dex
#
# 支持的特殊 flag（需放在最前面）：
#   --skip-vae               跳过 Stage 1，直接用已有 VAE checkpoint 进 Stage 2
#   --vae-ckpt=<path>        手动指定 VAE checkpoint 路径（跳过自动搜索）
#   --at-config=<name>       手动指定 AT 配置名（默认: at_unt_fold）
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

TASK_NAME="unt_pull_dex"
LOGGING_MODE="offline"
TIMESTAMP=$(date +%m%d%H%M%S)
SEARCH_PATH="${SCRIPT_DIR}/data/outputs"

# 只搜索当前任务自己的 VAE，避免误复用其它任务（如 unt_fold / unt_wipe_dex）的旧权重。
TASK_VAE_PATTERN="train_vae.*${TASK_NAME}|${TASK_NAME}.*train_vae"

# if [ "$RETRAIN_VAE" = false ] && [ "$SKIP_VAE" = false ]; then
#     EXISTING_VAE_CKPT=""
#     while IFS= read -r vae_dir; do
#         candidate="${vae_dir}checkpoints/latest.ckpt"
#         if [ -f "$candidate" ]; then
#             EXISTING_VAE_CKPT="$candidate"
#             break
#         fi
#     done < <(ls -td ${SEARCH_PATH}/*/*/ 2>/dev/null | grep "train_vae" | grep -E "${TASK_VAE_PATTERN}")
#
#     if [ -n "$EXISTING_VAE_CKPT" ]; then
#         echo "✓ 发现当前任务已有 VAE checkpoint: ${EXISTING_VAE_CKPT}"
#         echo "  → 自动跳过 Stage 1（若需重训，请加 --retrain-vae）"
#         SKIP_VAE=true
#     fi
# fi

if [ -n "$MANUAL_AT_CONFIG" ]; then
    AT_CONFIG="$MANUAL_AT_CONFIG"
else
    # Pull 任务默认复用 unt_fold 这套 AT 超参数。
    AT_CONFIG="at_unt_fold"
fi
echo "使用 AT 配置: ${AT_CONFIG}"

SPLIT_RECORD_DIR="${SEARCH_PATH}/split_records"
mkdir -p "${SPLIT_RECORD_DIR}"
SPLIT_RECORD_PATH="${SPLIT_RECORD_DIR}/${TIMESTAMP}_${TASK_NAME}_split.json"

python - "${SCRIPT_DIR}" "${TASK_NAME}" "${AT_CONFIG}" "${SPLIT_RECORD_PATH}" <<'PY'
import json
import math
import os
import re
import sys

script_dir, task_name, at_config, output_path = sys.argv[1:5]

task_cfg_path = os.path.join(
    script_dir, "reactive_diffusion_policy", "config", "task", f"{task_name}.yaml"
)
at_cfg_path = os.path.join(
    script_dir, "reactive_diffusion_policy", "config", "at", f"{at_config}.yaml"
)

def read_text(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()

task_text = read_text(task_cfg_path)
at_text = read_text(at_cfg_path)

dataset_match = re.search(r"dataset_dir:\s*(\S+)", task_text)
val_ratio_match = re.search(r"val_ratio:\s*([0-9.]+)", task_text)
horizon_match = re.search(r"^horizon:\s*(\d+)", at_text, flags=re.MULTILINE)

if dataset_match is None or val_ratio_match is None or horizon_match is None:
    raise RuntimeError("Failed to parse dataset_dir / val_ratio / horizon from configs.")

dataset_dir = dataset_match.group(1)
val_ratio = float(val_ratio_match.group(1))
horizon = int(horizon_match.group(1))

info_path = os.path.join(dataset_dir, "meta", "info.json")
with open(info_path, "r", encoding="utf-8") as f:
    info = json.load(f)

total_frames = int(info["total_frames"])
total_episodes = int(info["total_episodes"])
fps = info.get("fps")
total_samples = max(0, total_frames - horizon)
val_count = max(1, int(total_samples * val_ratio)) if val_ratio > 0 else 0
train_count = total_samples - val_count

if val_count > 0:
    train_range = [0, max(-1, train_count - 1)]
    val_range = [train_count, total_samples - 1]
else:
    train_range = [0, max(-1, total_samples - 1)]
    val_range = []

payload = {
    "task_name": task_name,
    "at_config": at_config,
    "dataset_dir": dataset_dir,
    "info_path": info_path,
    "fps": fps,
    "total_episodes": total_episodes,
    "total_frames": total_frames,
    "horizon": horizon,
    "total_samples_after_horizon_crop": total_samples,
    "val_ratio": val_ratio,
    "train_count": train_count,
    "val_count": val_count,
    "train_range": train_range,
    "val_range": val_range,
}

with open(output_path, "w", encoding="utf-8") as f:
    json.dump(payload, f, ensure_ascii=False, indent=2)

print(f"数据切分信息已写入: {output_path}")
print(
    f"train_count={train_count}, val_count={val_count}, "
    f"train_range={train_range}, val_range={val_range}"
)
PY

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
