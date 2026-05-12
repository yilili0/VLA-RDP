import torch
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
import torchvision.transforms as T
from PIL import Image
import os

# 1. 加载数据集
repo_id = "/mnt/data/yili/data/lerobot/unt/Fold"
dataset = LeRobotDataset(repo_id)

# 2. 读取第一个 episode 的第一帧
# LeRobotDataset 会自动处理 Parquet 中的张量数据
frame = dataset[0]

print("--- 数据集结构检查 ---")
print(f"包含的键值对: {list(frame.keys())}")

# 3. 提取并保存图像
# 假设你的图像键名包含 'image'
image_keys = [k for k in frame.keys() if "image" in k]

if not image_keys:
    print("错误：未在数据集中找到图像字段！")
else:
    for key in image_keys:
        img_tensor = frame[key]
        print(f"字段 {key} 形状: {img_tensor.shape}, 类型: {img_tensor.dtype}")
        
        # LeRobot 存储通常是 [C, H, W]，归一化在 [0, 1] 或 [0, 255]
        # 如果是 float 且在 0-1 之间，直接乘 255
        if img_tensor.dtype == torch.float32 and img_tensor.max() <= 1.0:
            img_tensor = (img_tensor * 255).byte()
            
        # 转换为 PIL Image 并保存
        img_pil = T.ToPILImage()(img_tensor)
        save_path = f"test_{key.replace('.', '_')}.png"
        img_pil.save(save_path)
        print(f"已成功保存预览图到: {os.path.abspath(save_path)}")

# 4. 检查动作数据 (Action)
if "action" in frame:
    print(f"动作数据示例 (Action): {frame['action'][:5]}")