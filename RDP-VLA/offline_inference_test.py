import argparse
import sys
from pathlib import Path

import dill
import hydra
import matplotlib.pyplot as plt
import numpy as np
import torch
from omegaconf import OmegaConf


THIS_DIR = Path(__file__).resolve().parent
RDP_ROOT = THIS_DIR / "reactive_diffusion_policy-main"
if str(RDP_ROOT) not in sys.path:
    sys.path.insert(0, str(RDP_ROOT))

from reactive_diffusion_policy.common.pytorch_util import dict_apply
from reactive_diffusion_policy.workspace.base_workspace import BaseWorkspace


DEFAULT_CKPT = (
    "/mnt/nas/yili/RDP-VLA/reactive_diffusion_policy-main/"
    "data/outputs/2026.04.10/01.16.27_train_latent_diffusion_unet_image_unt_fold/"
    "checkpoints/latest.ckpt"
)


def parse_args():
    parser = argparse.ArgumentParser(description="离线检查单条样本上的动作预测结果。")
    parser.add_argument("--checkpoint", default=DEFAULT_CKPT, help="checkpoint 路径")
    parser.add_argument("--episode-idx", type=int, default=0, help="要评估的数据集样本索引")
    parser.add_argument(
        "--save-path",
        default="force_offline_inference_result.png",
        help="对比图输出路径",
    )
    return parser.parse_args()


def get_eval_device(cfg):
    device_str = cfg.get("eval_device", cfg.training.device)
    if isinstance(device_str, str) and device_str.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device_str)


def get_dataset_downsample_ratio(cfg):
    if "dataset_obs_temporal_downsample_ratio" in cfg:
        return int(cfg.dataset_obs_temporal_downsample_ratio)
    if "obs_temporal_downsample_ratio" in cfg.task.dataset:
        return int(cfg.task.dataset.obs_temporal_downsample_ratio)
    return 1


def load_workspace_from_checkpoint(ckpt_path):
    payload = torch.load(open(ckpt_path, "rb"), map_location="cpu", pickle_module=dill)
    cfg = payload["cfg"]

    if not OmegaConf.has_resolver("eval"):
        OmegaConf.register_new_resolver("eval", eval, replace=True)

    workspace_cls = hydra.utils.get_class(cfg._target_)
    workspace = workspace_cls(cfg)
    workspace: BaseWorkspace
    workspace.load_payload(payload, exclude_keys=None, include_keys=None)
    return cfg, workspace


def plot_prediction(gt_action, pred_action, mse, save_path):
    mse_str = repr(mse)
    action_dim = gt_action.shape[-1]
    fig, axes = plt.subplots(action_dim, 1, figsize=(10, 2 * action_dim), sharex=True)
    if action_dim == 1:
        axes = [axes]

    for i in range(action_dim):
        axes[i].plot(gt_action[:, i], label="Ground Truth", color="black", linestyle="--")
        axes[i].plot(pred_action[:, i], label="Prediction", color="red", alpha=0.8)
        axes[i].set_ylabel(f"Action {i}")
        axes[i].grid(True)
        if i == 0:
            axes[i].legend()
            axes[i].set_title(f"Offline Inference Alignment Check\nAligned MSE: {mse_str}")

    axes[-1].set_xlabel("Time Steps")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close(fig)


def main():
    args = parse_args()
    ckpt_path = Path(args.checkpoint).expanduser().resolve()
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint 不存在: {ckpt_path}")

    cfg, workspace = load_workspace_from_checkpoint(ckpt_path)
    device = get_eval_device(cfg)
    dataset_downsample_ratio = get_dataset_downsample_ratio(cfg)

    policy = workspace.ema_model if cfg.training.use_ema else workspace.model
    if hasattr(policy, "at"):
        policy.at.set_normalizer(policy.normalizer)
    policy.eval().to(device)

    dataset = hydra.utils.instantiate(cfg.task.dataset)
    if len(dataset) == 0:
        raise RuntimeError("数据集为空，无法执行离线推理。")

    sample_idx = max(0, min(int(args.episode_idx), len(dataset) - 1))
    sample = dataset[sample_idx]

    obs_dict = dict_apply(sample["obs"], lambda x: x.unsqueeze(0).to(device))
    gt_action = sample["action"].unsqueeze(0).to(device)

    print(f"[*] 使用设备: {device}")
    print(f"[*] Checkpoint: {ckpt_path}")
    print(f"[*] Policy 类型: {type(policy).__name__}")
    print(f"[*] 使用数据集: {cfg.task.dataset._target_}")
    print(f"[*] 数据目录: {cfg.task.dataset.dataset_dir}")
    print(f"[*] 数据集大小: {len(dataset)}")
    print(f"[*] 当前样本索引: {sample_idx}")
    print(f"[*] 观测键: {list(sample['obs'].keys())}")
    print(f"[*] 扩展观测键: {list(sample.get('extended_obs', {}).keys())}")
    print(f"[*] action shape: {tuple(sample['action'].shape)}")
    print(f"[*] dataset_obs_temporal_downsample_ratio: {dataset_downsample_ratio}")

    print("[*] 开始执行模型预测...")
    with torch.no_grad():
        if hasattr(policy, "at"):
            extended_obs_dict = dict_apply(
                sample["extended_obs"], lambda x: x.unsqueeze(0).to(device)
            )
            result = policy.predict_action(
                obs_dict,
                dataset_obs_temporal_downsample_ratio=dataset_downsample_ratio,
                extended_obs_dict=extended_obs_dict,
            )
        else:
            result = policy.predict_action(obs_dict)

    pred_action = result["action"]
    gt_start = int(cfg.n_obs_steps) * dataset_downsample_ratio - 1
    gt_end = gt_start + pred_action.shape[1]
    gt_eval = gt_action[:, gt_start:gt_end]

    if gt_eval.shape != pred_action.shape:
        raise RuntimeError(
            f"GT 与预测长度不匹配: gt_eval={tuple(gt_eval.shape)}, pred={tuple(pred_action.shape)}"
        )

    mse = torch.nn.functional.mse_loss(pred_action, gt_eval).item()
    pred_np = pred_action[0].detach().cpu().numpy()
    gt_np = gt_eval[0].detach().cpu().numpy()

    preview_dims = min(8, pred_np.shape[-1])
    print("[*] 预测完成.")
    print(f"[*] 对齐后的 GT 窗口: [{gt_start}, {gt_end})")
    print(f"[*] pred_action shape: {tuple(pred_action.shape)}")
    print(f"[*] gt_eval shape: {tuple(gt_eval.shape)}")
    print(f"[*] 对齐后 MSE: {repr(mse)}")
    print(f"[*] GT 首步前 {preview_dims} 维: {gt_np[0, :preview_dims]}")
    print(f"[*] Pred 首步前 {preview_dims} 维: {pred_np[0, :preview_dims]}")

    plot_prediction(gt_np, pred_np, mse, args.save_path)
    print(f"[*] 对比图已保存至: {args.save_path}")


if __name__ == "__main__":
    main()