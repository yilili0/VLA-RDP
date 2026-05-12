import hydra
from omegaconf import OmegaConf

CONFIG_PATH = "/mnt/data/yili/RDP-VLA/reactive_diffusion_policy-main/data/outputs/2026.03.13/15.07.37_train_diffusion_unet_image_unt_fold/.hydra/config.yaml"

def main():
    OmegaConf.register_new_resolver("eval", eval, replace=True)
    cfg = OmegaConf.load(CONFIG_PATH)
    
    dataset = hydra.utils.instantiate(cfg.task.dataset)
    sample = dataset[0]
    
    print("========== 数据维度与键值全面核查 ==========")
    print(f"1. 实际 Action 维度: {sample['action'].shape}")
    
    print("\n2. Obs 字典里真实存在的 keys:")
    for k in sample['obs'].keys():
        print(f"  - {k} : {sample['obs'][k].shape}")
        
    print("\n========== 图像归一化核查 ==========")
    # 自动找出一个图片 key (维度大于等于3通常是图片)
    img_keys = [k for k in sample['obs'].keys() if len(sample['obs'][k].shape) >= 3]
    if img_keys:
        img_key = img_keys[0]
        img = sample['obs'][img_key]
        print(f"正在检查图像特征: {img_key}")
        print(f"3. 图像数据类型: {img.dtype}")
        print(f"4. 图像最大值: {img.max().item():.4f} (如果 > 1.0，说明未归一化，网络必死)")
        print(f"5. 图像最小值: {img.min().item():.4f}")
    else:
        print("未在 obs 中找到图像数据！")

if __name__ == "__main__":
    main()