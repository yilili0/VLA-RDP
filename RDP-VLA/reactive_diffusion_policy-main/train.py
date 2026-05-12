"""
Usage:
Training:
python train.py --config-name=train_diffusion_lowdim_workspace
"""

import sys
# use line-buffering for both stdout and stderr
sys.stdout = open(sys.stdout.fileno(), mode='w', buffering=1)
sys.stderr = open(sys.stderr.fileno(), mode='w', buffering=1)

import json
import hydra
from omegaconf import OmegaConf
import pathlib
import time
from reactive_diffusion_policy.workspace.base_workspace import BaseWorkspace

# allows arbitrary python code execution in configs using the ${eval:''} resolver
OmegaConf.register_new_resolver("eval", eval, replace=True)


# region agent log
def _append_debug_log(location: str, message: str, data: dict, hypothesis_id: str, run_id: str = "missing-target"):
    try:
        payload = {
            "id": f"log_{int(time.time() * 1000)}",
            "timestamp": int(time.time() * 1000),
            "location": location,
            "message": message,
            "data": data,
            "runId": run_id,
            "hypothesisId": hypothesis_id,
        }
        with open("/mnt/nas/yili/.cursor/debug.log", "a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=True) + "\n")
    except Exception:
        pass
# endregion

@hydra.main(
    version_base=None,
    config_path=str(pathlib.Path(__file__).parent.joinpath(
        'reactive_diffusion_policy','config'))
)
def main(cfg: OmegaConf):
    # resolve immediately so all the ${now:} resolvers
    # will use the same time.
    OmegaConf.resolve(cfg)
    if "_target_" not in cfg:
        # region agent log
        _append_debug_log(
            location="train.py:47",
            message="Hydra config missing workspace target",
            data={
                "argv": sys.argv,
                "cfg_keys": list(cfg.keys()),
            },
            hypothesis_id="H1",
        )
        # endregion
        raise RuntimeError(
            "Hydra did not receive the training config, so cfg._target_ is missing. "
            "Do not run train.py as a bare current file. "
            "Use 'bash train_rdp_yl1.sh' from the repo root, or a launch configuration "
            "that passes --config-name plus task/at arguments."
        )
    cls = hydra.utils.get_class(cfg._target_)
    workspace: BaseWorkspace = cls(cfg)
    workspace.run()

if __name__ == "__main__":
    main()
