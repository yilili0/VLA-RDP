import pathlib
import sys

import dill
import hydra
import torch
from omegaconf import OmegaConf

from reactive_diffusion_policy.common.pytorch_util import dict_apply
from reactive_diffusion_policy.policy.base_image_policy import BaseImagePolicy
from reactive_diffusion_policy.workspace.base_workspace import BaseWorkspace


OmegaConf.register_new_resolver("eval", eval, replace=True)


_CLI_EVAL_OVERRIDES = {}


def _extract_eval_cli_overrides():
    supported = {"ckpt_path", "sample_idx", "num_samples", "eval_device"}
    kept_argv = [sys.argv[0]]
    for arg in sys.argv[1:]:
        if "=" in arg:
            key, value = arg.split("=", 1)
            if key in supported:
                _CLI_EVAL_OVERRIDES[key] = value
                continue
        kept_argv.append(arg)
    sys.argv[:] = kept_argv


_extract_eval_cli_overrides()


def _get_eval_device(cfg):
    device_str = _CLI_EVAL_OVERRIDES.get("eval_device", cfg.get("eval_device", cfg.training.device))
    if isinstance(device_str, str) and device_str.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device_str)


def _get_dataset_downsample_ratio(cfg):
    if "dataset_obs_temporal_downsample_ratio" in cfg:
        return int(cfg.dataset_obs_temporal_downsample_ratio)
    if "obs_temporal_downsample_ratio" in cfg.task.dataset:
        return int(cfg.task.dataset.obs_temporal_downsample_ratio)
    return 1


@hydra.main(
    version_base=None,
    config_path=str(pathlib.Path(__file__).parent.joinpath("reactive_diffusion_policy", "config")),
    config_name="train_latent_diffusion_unet_real_image_workspace",
)
def main(cfg):
    ckpt_path = _CLI_EVAL_OVERRIDES.get("ckpt_path", cfg.get("ckpt_path"))
    if ckpt_path is None:
        raise RuntimeError(
            "Missing checkpoint path. Pass ckpt_path=/path/to/checkpoint.ckpt"
        )
    sample_idx = int(_CLI_EVAL_OVERRIDES.get("sample_idx", cfg.get("sample_idx", 0)))
    num_samples = int(_CLI_EVAL_OVERRIDES.get("num_samples", cfg.get("num_samples", 1)))
    device = _get_eval_device(cfg)
    dataset_downsample_ratio = _get_dataset_downsample_ratio(cfg)

    payload = torch.load(open(ckpt_path, "rb"), map_location="cpu", pickle_module=dill)

    # Align all runtime device fields before Hydra instantiation.
    OmegaConf.set_struct(cfg, False)
    cfg.training.device = str(device)
    if "policy" in cfg and "at" in cfg.policy:
        cfg.policy.at.device = str(device)
    OmegaConf.set_struct(cfg, True)

    cls = hydra.utils.get_class(cfg._target_)
    workspace = cls(cfg)
    workspace: BaseWorkspace
    workspace.load_payload(payload, exclude_keys=None, include_keys=None)

    policy: BaseImagePolicy = workspace.model
    if cfg.training.use_ema:
        policy = workspace.ema_model

    if "latent" in cfg.name:
        policy.at.set_normalizer(policy.normalizer)

    policy.eval().to(device)
    if "num_inference_steps" in cfg:
        policy.num_inference_steps = int(cfg.num_inference_steps)

    dataset = hydra.utils.instantiate(cfg.task.dataset)
    if len(dataset) == 0:
        raise RuntimeError("Dataset is empty, cannot run offline inference.")

    start_idx = max(0, min(sample_idx, len(dataset) - 1))
    end_idx = min(len(dataset), start_idx + max(1, num_samples))

    print(f"Checkpoint: {ckpt_path}")
    print(f"Device: {device}")
    print(f"Dataset size: {len(dataset)}")
    print(f"Sample range: [{start_idx}, {end_idx})")

    mse_values = []

    for idx in range(start_idx, end_idx):
        sample = dataset[idx]
        obs_dict = dict_apply(sample["obs"], lambda x: x.unsqueeze(0).to(device))
        gt_action = sample["action"].unsqueeze(0).to(device)

        with torch.no_grad():
            if "latent" in cfg.name:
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
        gt_start = cfg.n_obs_steps * dataset_downsample_ratio - 1
        gt_end = gt_start + pred_action.shape[1]
        gt_eval = gt_action[:, gt_start:gt_end]

        mse = torch.nn.functional.mse_loss(pred_action, gt_eval).item()
        mse_values.append(mse)

        preview_dims = min(8, pred_action.shape[-1])
        print("")
        print(f"[Sample {idx}]")
        print(f"pred_action shape: {tuple(pred_action.shape)}")
        print(f"gt_action shape:   {tuple(gt_eval.shape)}")
        print(f"MSE: {mse:.12f}")
        print(
            "GT first step:   "
            f"{gt_eval[0, 0, :preview_dims].detach().cpu().numpy()}"
        )
        print(
            "Pred first step: "
            f"{pred_action[0, 0, :preview_dims].detach().cpu().numpy()}"
        )

    print("")
    print(
        f"Mean MSE over {len(mse_values)} sample(s): "
        f"{sum(mse_values) / len(mse_values):.12f}"
    )


if __name__ == "__main__":
    main()
