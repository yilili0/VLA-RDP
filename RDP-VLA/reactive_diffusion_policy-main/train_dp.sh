#!/bin/bash

#CUDA_VISIBLE_DEVICES=0 accelerate launch train.py \
#    --config-name=train_diffusion_unet_real_image_workspace \
#    task=real_peel_image_gelsight_emb_dp_absolute_12fps \
#    task.dataset_path=/home/wendi/Desktop/record_data/peel_v3_downsample2_zarr \
#    task.name=real_peel_image_gelsight_emb_dp_absolute_12fps \
#    logging.mode=online

#!/bin/bash
#!/bin/bash
# 遇到报错立刻停止运行
set -e 

echo "========== [1/2] 正在初始化环境 =========="
source /mnt/data/miniconda3/bin/activate
conda activate vlaRDP-yl
echo "当前 Python 路径: $(which python)"

# 自动检测当前机器上有几张显卡
NUM_GPUS=$(nvidia-smi --list-gpus | wc -l)
echo "系统检测到 $NUM_GPUS 张可用显卡，准备全部接管..."

echo "========== [2/2] 正在启动 ${NUM_GPUS} 卡分布式训练 =========="
# 去掉 CUDA_VISIBLE_DEVICES 限制，动态传入显卡数量
accelerate launch --multi_gpu --num_processes=$NUM_GPUS train.py \
    --config-name=train_diffusion_unet_real_image_workspace1 \
    task=unt_fold \
    logging.mode=offline

echo "========== 训练任务执行完毕 =========="