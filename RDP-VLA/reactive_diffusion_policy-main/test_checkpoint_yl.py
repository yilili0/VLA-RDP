import os
import torch
import hydra
import pickle
from omegaconf import OmegaConf

# ========== 1. 替换为你的实际路径 ==========
# 使用绝对路径，确保 VAE 和 Diffusion 权重都能找到
BASE_DIR = "/mnt/data/yili/RDP-VLA/reactive_diffusion_policy-main"
# 3月23日的 Diffusion 训练输出目录
OUTPUT_DIR = os.path.join(BASE_DIR, "data/outputs/2026.03.23/11.26.01_train_latent_diffusion_unet_image_unt_fold")

CKPT_PATH = os.path.join(OUTPUT_DIR, "checkpoints/latest.ckpt")
CONFIG_PATH = os.path.join(OUTPUT_DIR, ".hydra/config.yaml")
NORMALIZER_PATH = os.path.join(OUTPUT_DIR, "normalizer.pkl")

# [关键修复] VAE 的实际路径 (请根据 ls 结果确认是 .43 还是 .49)
VAE_CKPT_PATH = os.path.join(BASE_DIR, "/data/outputs/2026.03.23/10.21.09_train_vae_at_unt_fold_0323102105/checkpoints/latest.ckpt")

def main():
    print("========== 正在加载配置与环境 ==========")
    # 注册 eval 解析器
    if not OmegaConf.has_resolver("eval"):
        OmegaConf.register_new_resolver("eval", eval, replace=True)
    
    cfg = OmegaConf.load(CONFIG_PATH)

    # --- 补丁：修复配置缺失与路径错误 ---
    OmegaConf.set_struct(cfg, False) 
    
    # 1. 强制覆盖 VAE 路径，防止其去找 19 号那个错误的目录
    if hasattr(cfg.policy, "at"):
        cfg.policy.at.load_dir = VAE_CKPT_PATH
        print(f"[INFO] 已重定向 VAE 路径至: {VAE_CKPT_PATH}")

    # 2. 补全 shape_meta
    if 'shape_meta' in cfg.task.dataset:
        if 'extended_obs' not in cfg.task.dataset.shape_meta:
            cfg.task.dataset.shape_meta.extended_obs = {}
            print("[INFO] 已自动补全缺失的 extended_obs 配置")
    
    # 3. 显卡设置 (改为 0)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] 当前使用设备: {device}")

    print("========== 正在初始化数据集取样 ==========")
    dataset = hydra.utils.instantiate(cfg.task.dataset)
    sample_data = dataset[0]  

    print("========== 正在加载网络与权重 ==========")
    # 实例化 policy
    policy = hydra.utils.instantiate(cfg.policy).to(device)
    
    # 加载 Diffusion 权重
    payload = torch.load(CKPT_PATH, map_location=device, weights_only=False)
    policy.load_state_dict(payload['state_dicts']['model'])
    policy.eval()

    # 加载归一化器
    with open(NORMALIZER_PATH, 'rb') as f:
        normalizer = pickle.load(f)
    policy.set_normalizer(normalizer)

    print("========== 开始执行推理预测 ==========")
    obs_dict = {k: v.unsqueeze(0).to(device) for k, v in sample_data['obs'].items()}
    gt_action = sample_data['action'].unsqueeze(0).to(device)

    # 获取下采样率，如果配置里没有，默认为 1
    # 注意：某些版本的 RDP 可能会在 cfg.task.dataset 下定义这个 ratio
    ratio = getattr(cfg.policy, "dataset_obs_temporal_downsample_ratio", 1)

    with torch.no_grad():
        # [核心修复]：传入缺失的 dataset_obs_temporal_downsample_ratio 参数
        result = policy.predict_action(
            obs_dict, 
            dataset_obs_temporal_downsample_ratio=ratio
        )
        
    pred_action = result['action_pred']

    print("\n[对比结果提取 (仅展示动作序列的第 0 步, 前 8 维核心数据)]")
    # 打印前 8 维，通常包含 [x, y, z, roll, pitch, yaw, gripper, ...]
    print(f"真实动作 (Ground Truth) : {gt_action[0, 0, :8].cpu().numpy()}")
    print(f"预测动作 (Model Predict)  : {pred_action[0, 0, :8].cpu().numpy()}")
    
    mse_loss = torch.nn.functional.mse_loss(pred_action, gt_action).item()
    print(f"\n当前单条测试样本的均方误差 (MSE)  : {mse_loss:.6f}")

if __name__ == "__main__":
    main()