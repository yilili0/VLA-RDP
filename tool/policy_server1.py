#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import asyncio
from collections import deque
import dataclasses
import logging
import pickle
import socket
import sys
import time
from pathlib import Path

import dill
import hydra
import msgpack
import msgpack_numpy
import numpy as np
import torch
import tyro
import websockets
from omegaconf import OmegaConf

# 给 msgpack 打补丁，使其原生支持 numpy 数组的序列化/反序列化
msgpack_numpy.patch()

PROJECT_ROOT = Path(__file__).resolve().parent / "reactive_diffusion_policy-main"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from reactive_diffusion_policy.real_world.real_inference_util import get_real_obs_dict

if not OmegaConf.has_resolver("eval"):
    OmegaConf.register_new_resolver("eval", eval, replace=True)

@dataclasses.dataclass
class Args:
    """服务端配置参数"""
    host: str = "0.0.0.0"
    port: int = 8003
    ckpt_path: str = "/mnt/data/yili/RDP-VLA/reactive_diffusion_policy-main/data/outputs/2026.03.23/11.26.01_train_latent_diffusion_unet_image_unt_fold/checkpoints/epoch=0360-train_loss=0.100.ckpt"
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

class CustomRDPServer:
    def __init__(self, args: Args):
        self.args = args
        self.device = torch.device(args.device)
        self.model_cfg = None
        self.dataset_obs_temporal_downsample_ratio = 1
        self.obs_keys = set()
        self.extended_obs_keys = set()
        self.shape_meta = {}
        self.n_obs_steps = 1
        self.extended_obs_horizon = 1
        self.model = self._load_model(args.ckpt_path)

    def _resolve_vae_ckpt_path(self, ckpt_path: str, cfg) -> str | None:
        candidate = getattr(cfg.policy.at, "load_dir", None)
        if candidate and Path(candidate).is_file():
            return candidate

        ckpt_file = Path(ckpt_path).resolve()
        try:
            date_dir = ckpt_file.parents[2]
        except IndexError:
            return candidate

        for matched in sorted(date_dir.glob("*train_vae*/checkpoints/latest.ckpt")):
            if matched.is_file():
                return str(matched)
        return candidate

    def _load_model(self, ckpt_path: str):
        """
        按 reactive_diffusion_policy 的训练方式恢复二阶段 RDP policy。
        """
        logging.info(f"正在从 {ckpt_path} 加载模型权重...")

        ckpt_file = Path(ckpt_path).resolve()
        if not ckpt_file.is_file():
            raise FileNotFoundError(f"找不到 checkpoint: {ckpt_file}")

        payload = torch.load(
            ckpt_file.open("rb"),
            map_location="cpu",
            pickle_module=dill,
            weights_only=False,
        )
        cfg = payload["cfg"]
        OmegaConf.set_struct(cfg, False)

        # 推理时强制使用当前服务端设备，避免配置里写死 cuda:0。
        cfg.training.device = str(self.device)
        cfg.policy.at.device = str(self.device)

        vae_ckpt = self._resolve_vae_ckpt_path(str(ckpt_file), cfg)
        if vae_ckpt is None or not Path(vae_ckpt).is_file():
            raise FileNotFoundError(
                f"未找到 Stage 1 VAE checkpoint，当前配置值: {getattr(cfg.policy.at, 'load_dir', None)}"
            )
        cfg.policy.at.load_dir = vae_ckpt

        model = hydra.utils.instantiate(cfg.policy)
        state_dict_key = "ema_model" if (
            getattr(cfg.training, "use_ema", False)
            and "ema_model" in payload["state_dicts"]
        ) else "model"
        model.load_state_dict(payload["state_dicts"][state_dict_key])

        normalizer_path = ckpt_file.parent.parent / "normalizer.pkl"
        if normalizer_path.is_file():
            with normalizer_path.open("rb") as f:
                normalizer = pickle.load(f)
            model.set_normalizer(normalizer)
        else:
            logging.warning(f"未找到 normalizer 文件: {normalizer_path}")

        model.to(self.device)
        model.eval()

        self.model_cfg = cfg
        self.shape_meta = OmegaConf.to_container(cfg.shape_meta, resolve=True)
        self.dataset_obs_temporal_downsample_ratio = int(
            getattr(
                cfg.task.dataset,
                "obs_temporal_downsample_ratio",
                getattr(cfg, "dataset_obs_temporal_downsample_ratio", 1),
            )
        )
        self.n_obs_steps = int(cfg.n_obs_steps)
        self.extended_obs_horizon = int(getattr(model, "original_horizon", cfg.horizon))
        self.obs_keys = set(cfg.shape_meta.obs.keys())
        self.extended_obs_keys = set(getattr(cfg.shape_meta, "extended_obs", {}).keys())

        logging.info(
            "模型加载完成: policy=%s, state_dict=%s, VAE=%s",
            cfg.policy._target_,
            state_dict_key,
            cfg.policy.at.load_dir,
        )
        return model

    def _canonicalize_obs_keys(self, obs_dict: dict) -> dict:
        key_aliases = {
            "observation/state": "state",
            "observation/wrench": "wrench",
            "/camera/head_color": "top_head",
            "/camera/hand_left_color": "hand_left",
            "/camera/hand_right_color": "hand_right",
        }
        canonical_obs = {}
        for key, value in obs_dict.items():
            canonical_obs[key_aliases.get(key, key)] = value
        return canonical_obs

    def _coerce_rgb_sequence(self, value) -> np.ndarray:
        arr = np.asarray(value)
        if arr.ndim == 3:
            if arr.shape[-1] == 3:
                return arr[None]
            if arr.shape[0] == 3:
                return np.moveaxis(arr, 0, -1)[None]
        if arr.ndim == 4:
            if arr.shape[-1] == 3:
                return arr
            if arr.shape[1] == 3:
                return np.moveaxis(arr, 1, -1)
        raise ValueError(f"图像输入维度无法解析: {arr.shape}")

    def _coerce_lowdim_sequence(self, value, expected_dim: int) -> np.ndarray:
        arr = np.asarray(value, dtype=np.float32)
        if arr.ndim == 1:
            return arr.reshape(1, -1)
        flattened_tail = int(np.prod(arr.shape[1:]))
        if flattened_tail == expected_dim:
            return arr.reshape(arr.shape[0], expected_dim)
        return arr.reshape(1, -1)

    def _append_sequence_to_history(self, history_dict: dict, key: str, values: np.ndarray, maxlen: int) -> None:
        if key not in history_dict:
            history_dict[key] = deque(maxlen=maxlen)
        for item in values:
            history_dict[key].append(np.asarray(item))

    def _history_to_array(self, history_dict: dict, key: str, required_steps: int) -> np.ndarray:
        if key not in history_dict or len(history_dict[key]) == 0:
            raise KeyError(f"缺少观测字段: {key}")
        sequence = list(history_dict[key])
        if len(sequence) < required_steps:
            pad = [sequence[0]] * (required_steps - len(sequence))
            sequence = pad + sequence
        else:
            sequence = sequence[-required_steps:]
        return np.stack(sequence, axis=0)

    def _preprocess_obs(self, obs_dict: dict, history: dict) -> tuple[dict, dict]:
        """
        将客户端的单帧/序列观测补成模型需要的时序输入。
        obs_dict 支持直接传训练键名，或 OpenPI 风格键名。
        """
        canonical_obs = self._canonicalize_obs_keys(obs_dict)

        for key, value in canonical_obs.items():
            if key in self.obs_keys:
                spec = self.shape_meta["obs"][key]
                if spec.get("type") == "rgb":
                    seq = self._coerce_rgb_sequence(value)
                else:
                    seq = self._coerce_lowdim_sequence(value, spec["shape"][0])
                self._append_sequence_to_history(history["obs"], key, seq, self.n_obs_steps)

            if key in self.extended_obs_keys:
                spec = self.shape_meta["extended_obs"][key]
                seq = self._coerce_lowdim_sequence(value, spec["shape"][0])
                self._append_sequence_to_history(
                    history["extended_obs"], key, seq, self.extended_obs_horizon
                )

        obs_np = {}
        for key in self.obs_keys:
            obs_np[key] = self._history_to_array(history["obs"], key, self.n_obs_steps)
        obs_np = get_real_obs_dict(obs_np, self.shape_meta)

        extended_obs_np = {}
        for key in self.extended_obs_keys:
            extended_obs_np[key] = self._history_to_array(
                history["extended_obs"], key, self.extended_obs_horizon
            )
        extended_obs_np = get_real_obs_dict(
            extended_obs_np, self.shape_meta, is_extended_obs=True
        )

        tensor_obs = {
            key: torch.from_numpy(value).unsqueeze(0).float().to(self.device)
            for key, value in obs_np.items()
        }
        tensor_extended_obs = {
            key: torch.from_numpy(value).unsqueeze(0).float().to(self.device)
            for key, value in extended_obs_np.items()
        }
        return tensor_obs, tensor_extended_obs

    @torch.no_grad()
    def infer(self, obs_dict: dict, history: dict) -> dict:
        """
        执行推理并返回动作字典。
        """
        start_time = time.time()

        tensor_obs, tensor_extended_obs = self._preprocess_obs(obs_dict, history)

        result = self.model.predict_action(
            tensor_obs,
            dataset_obs_temporal_downsample_ratio=self.dataset_obs_temporal_downsample_ratio,
            extended_obs_dict=tensor_extended_obs,
        )
        actions_np = result["action"].squeeze(0).detach().cpu().numpy().astype(np.float32)

        infer_time = (time.time() - start_time) * 1000  # ms

        response = {
            "actions": actions_np,
            "policy_timing": {"infer_ms": infer_time}
        }
        return response

    async def handle_client(self, websocket): # 兼容新版 websockets 的 handler 签名
        """WebSocket 消息处理循环"""
        client_address = websocket.remote_address
        logging.info(f"客户端已连接: {client_address}")

        history = {
            "obs": {},
            "extended_obs": {},
        }

        try:
            async for message in websocket:
                # 1. 解码 msgpack 数据
                obs_dict = msgpack.unpackb(message)

                # 2. 推理动作
                response_dict = self.infer(obs_dict, history)

                # 3. 编码 msgpack 数据并返回
                response_bytes = msgpack.packb(response_dict)
                await websocket.send(response_bytes)
                
        except websockets.exceptions.ConnectionClosed as e:
            logging.info(f"客户端 {client_address} 断开连接: {e}")
        except Exception as e:
            logging.error(f"处理客户端 {client_address} 请求时发生异常: {e}")
            # 发送错误信息给客户端
            error_response = msgpack.packb({"error": str(e)})
            await websocket.send(error_response)

async def main(args: Args):
    server_logic = CustomRDPServer(args)
    
    hostname = socket.gethostname()
    local_ip = socket.gethostbyname(hostname)
    logging.info(f"创建 WebSocket 策略服务 (host: {hostname}, ip: {local_ip}, port: {args.port})")
    
    # 启动 WebSocket 服务
    async with websockets.serve(server_logic.handle_client, args.host, args.port, max_size=None):
        await asyncio.Future()  # 永久运行

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        force=True
    )
    # 端口扫描 / 健康检查等会建立 TCP 但不发 WebSocket 握手，websockets 会以 ERROR 打印整段 traceback。
    # 将该库调到 CRITICAL 才不再输出 ERROR；调试握手问题时改回 INFO 或删掉下面一行。
    logging.getLogger("websockets").setLevel(logging.CRITICAL)

    args = tyro.cli(Args)
    asyncio.run(main(args))