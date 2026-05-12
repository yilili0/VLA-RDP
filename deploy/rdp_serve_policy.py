#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import asyncio
import argparse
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
import websockets
from omegaconf import OmegaConf

msgpack_numpy.patch()


@dataclasses.dataclass
class Args:
    host: str = "0.0.0.0"
    port: int = 8004
    project_root: str = "/mnt/nas/yili/RDP-VLA/reactive_diffusion_policy-main"
    ckpt_path: str = ""
    vae_ckpt_path: str | None = None
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


def _ensure_project_root(project_root: str) -> Path:
    root = Path(project_root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"RDP 项目目录不存在: {root}")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


class LiveRDPServer:
    def __init__(self, args: Args):
        self.args = args
        self.project_root = _ensure_project_root(args.project_root)
        self.device = torch.device(args.device)
        self.model = self._load_model(args.ckpt_path)

    def _resolve_vae_ckpt_path(self, ckpt_path: str, cfg) -> str | None:
        if self.args.vae_ckpt_path:
            explicit = Path(self.args.vae_ckpt_path).resolve()
            if not explicit.is_file():
                raise FileNotFoundError(f"显式指定的 VAE checkpoint 不存在: {explicit}")
            return str(explicit)

        candidate = getattr(cfg.policy.at, "load_dir", None)
        if candidate and Path(candidate).is_file():
            return candidate

        ckpt_file = Path(ckpt_path).resolve()
        for parent in ckpt_file.parents:
            for matched in sorted(parent.glob("*train_vae*/checkpoints/latest.ckpt")):
                if matched.is_file():
                    return str(matched)
        return candidate

    def _load_model(self, ckpt_path: str):
        from reactive_diffusion_policy.real_world.real_inference_util import get_real_obs_dict

        self.get_real_obs_dict = get_real_obs_dict
        if not OmegaConf.has_resolver("eval"):
            OmegaConf.register_new_resolver("eval", eval, replace=True)

        ckpt_file = Path(ckpt_path).resolve()
        if not ckpt_file.is_file():
            raise FileNotFoundError(f"RDP checkpoint 不存在: {ckpt_file}")

        logging.info("正在加载 RDP 模型: %s", ckpt_file)
        payload = torch.load(ckpt_file.open("rb"), map_location="cpu", pickle_module=dill, weights_only=False)
        cfg = payload["cfg"]
        OmegaConf.set_struct(cfg, False)
        cfg.training.device = str(self.device)
        cfg.policy.at.device = str(self.device)
        cfg.policy.at.load_dir = self._resolve_vae_ckpt_path(str(ckpt_file), cfg)
        if not cfg.policy.at.load_dir:
            raise FileNotFoundError("未能解析到 VAE checkpoint，请通过 --vae-ckpt-path 显式指定。")

        model = hydra.utils.instantiate(cfg.policy)
        state_dict_key = "ema_model" if getattr(cfg.training, "use_ema", False) else "model"
        model.load_state_dict(payload["state_dicts"][state_dict_key])

        normalizer_path = ckpt_file.parent.parent / "normalizer.pkl"
        if normalizer_path.is_file():
            with normalizer_path.open("rb") as f:
                model.set_normalizer(pickle.load(f))

        model.to(self.device)
        model.eval()

        self.shape_meta = OmegaConf.to_container(cfg.shape_meta, resolve=True)
        self.dataset_obs_temporal_downsample_ratio = int(
            getattr(cfg.task.dataset, "obs_temporal_downsample_ratio", getattr(cfg, "dataset_obs_temporal_downsample_ratio", 1))
        )
        self.n_obs_steps = int(cfg.n_obs_steps)
        self.extended_obs_horizon = int(getattr(model, "original_horizon", cfg.horizon))
        self.obs_keys = set(cfg.shape_meta.obs.keys())
        self.extended_obs_keys = set(getattr(cfg.shape_meta, "extended_obs", {}).keys())
        logging.info("模型加载完成，使用设备: %s，VAE: %s", self.device, cfg.policy.at.load_dir)
        return model

    def _append_sequence_to_history(self, history_dict: dict, key: str, values: np.ndarray, maxlen: int):
        if key not in history_dict:
            history_dict[key] = deque(maxlen=maxlen)
        for item in values:
            history_dict[key].append(np.asarray(item))

    def _history_to_array(self, history_dict: dict, key: str, required_steps: int) -> np.ndarray:
        sequence = list(history_dict[key])
        if len(sequence) < required_steps:
            sequence = [sequence[0]] * (required_steps - len(sequence)) + sequence
        else:
            sequence = sequence[-required_steps:]
        return np.stack(sequence, axis=0)

    def _preprocess_obs(self, obs_dict: dict, history: dict) -> tuple[dict, dict]:
        for key, value in obs_dict.items():
            if key in self.obs_keys:
                arr = np.asarray(value)
                if arr.ndim == 3 and arr.shape[-1] == 3:
                    arr = arr[None]
                elif arr.ndim == 1:
                    arr = arr.reshape(1, -1)
                self._append_sequence_to_history(history["obs"], key, arr, self.n_obs_steps)
            if key in self.extended_obs_keys:
                arr = np.asarray(value, dtype=np.float32).reshape(1, -1)
                self._append_sequence_to_history(history["extended_obs"], key, arr, self.extended_obs_horizon)

        obs_np = {k: self._history_to_array(history["obs"], k, self.n_obs_steps) for k in self.obs_keys}
        obs_np = self.get_real_obs_dict(obs_np, self.shape_meta)
        ext_obs_np = {
            k: self._history_to_array(history["extended_obs"], k, self.extended_obs_horizon)
            for k in self.extended_obs_keys
        }
        ext_obs_np = self.get_real_obs_dict(ext_obs_np, self.shape_meta, is_extended_obs=True)

        tensor_obs = {k: torch.from_numpy(v).unsqueeze(0).float().to(self.device) for k, v in obs_np.items()}
        tensor_ext_obs = {k: torch.from_numpy(v).unsqueeze(0).float().to(self.device) for k, v in ext_obs_np.items()}
        return tensor_obs, tensor_ext_obs

    @torch.no_grad()
    def infer(self, obs_dict: dict, history: dict) -> np.ndarray:
        tensor_obs, tensor_extended_obs = self._preprocess_obs(obs_dict, history)
        result = self.model.predict_action(
            tensor_obs,
            dataset_obs_temporal_downsample_ratio=self.dataset_obs_temporal_downsample_ratio,
            extended_obs_dict=tensor_extended_obs,
        )
        return result["action"].squeeze(0).detach().cpu().numpy().astype(np.float32)

    async def handle_client(self, websocket):
        client_address = websocket.remote_address
        logging.info("客户端已连接: %s", client_address)
        history = {"obs": {}, "extended_obs": {}}
        step_count = 0

        try:
            async for message in websocket:
                start_t = time.time()
                try:
                    obs_dict = msgpack.unpackb(message)
                except Exception as exc:
                    logging.error("解析客户端消息失败: %s", exc)
                    continue

                actions_np = self.infer(obs_dict, history)
                await websocket.send(msgpack.packb({"actions": actions_np}))

                infer_time = (time.time() - start_t) * 1000
                if step_count % 10 == 0:
                    logging.info("步数 %d, 单次推理耗时 %.1f ms", step_count, infer_time)
                step_count += 1
        except websockets.exceptions.ConnectionClosed:
            logging.info("客户端断开: %s", client_address)
        except Exception as exc:
            logging.exception("推理服务异常: %s", exc)


async def main(args: Args):
    server_logic = LiveRDPServer(args)
    hostname = socket.gethostname()
    local_ip = socket.gethostbyname(hostname)
    logging.info("启动 RDP 服务 host=%s ip=%s port=%s", args.host, local_ip, args.port)
    async with websockets.serve(
        server_logic.handle_client,
        args.host,
        args.port,
        max_size=None,
        ping_interval=20,
        ping_timeout=20,
    ):
        await asyncio.Future()


def parse_args() -> Args:
    parser = argparse.ArgumentParser(description="RDP websocket policy server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8004)
    parser.add_argument("--project-root", default="/mnt/nas/yili/RDP-VLA/reactive_diffusion_policy-main")
    parser.add_argument("--ckpt-path", required=True)
    parser.add_argument("--vae-ckpt-path", default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ns = parser.parse_args()
    return Args(
        host=ns.host,
        port=ns.port,
        project_root=ns.project_root,
        ckpt_path=ns.ckpt_path,
        vae_ckpt_path=ns.vae_ckpt_path,
        device=ns.device,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    logging.getLogger("websockets").setLevel(logging.CRITICAL)
    asyncio.run(main(parse_args()))
