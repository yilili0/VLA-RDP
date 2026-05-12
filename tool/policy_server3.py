#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import asyncio
from collections import deque
import dataclasses
import json
import logging
import pickle
import socket
import sys
import time
import os
from pathlib import Path
from typing import List, Dict, Any

import dill
import h5py
import cv2
import hydra
import msgpack
import msgpack_numpy
import numpy as np
import torch
import tyro
import websockets
from omegaconf import OmegaConf

# 给 msgpack 打补丁
msgpack_numpy.patch()

PROJECT_ROOT = Path(__file__).resolve().parent / "reactive_diffusion_policy-main"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from reactive_diffusion_policy.real_world.real_inference_util import get_real_obs_dict

if not OmegaConf.has_resolver("eval"):
    OmegaConf.register_new_resolver("eval", eval, replace=True)

CAMERA_RESIZE_SHAPES = {
    "/camera/head_color": (1280, 800),
    "/camera/hand_left_color": (848, 480),
    "/camera/hand_right_color": (848, 480),
}
DEBUG_LOG_PATH = Path("/mnt/data/yili/.cursor/debug.log")


def debug_log(location: str, message: str, data: dict, hypothesis_id: str, run_id: str = "breakpoint-check") -> None:
    payload = {
        "id": f"log_{int(time.time() * 1000)}",
        "timestamp": int(time.time() * 1000),
        "location": location,
        "message": message,
        "data": data,
        "runId": run_id,
        "hypothesisId": hypothesis_id,
    }
    DEBUG_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with DEBUG_LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def summarize_array(value: Any) -> dict:
    arr = np.asarray(value)
    summary = {
        "shape": list(arr.shape),
        "dtype": str(arr.dtype),
        "size": int(arr.size),
    }
    if arr.size > 0 and np.issubdtype(arr.dtype, np.number):
        flat = arr.reshape(-1)
        summary.update({
            "preview": flat[:8].tolist(),
            "min": float(np.min(flat)),
            "max": float(np.max(flat)),
        })
    return summary


# region agent log
debug_log(
    "policy_server3.py:startup",
    "Module imported",
    {
        "file": __file__,
        "cwd": os.getcwd(),
        "python_executable": sys.executable,
        "argv": sys.argv,
    },
    "H6",
)
# endregion

@dataclasses.dataclass
class Args:
    host: str = "0.0.0.0"
    port: int = 8003
    ckpt_path: str = "/mnt/data/yili/RDP-VLA/reactive_diffusion_policy-main/data/outputs/2026.03.23/11.26.01_train_latent_diffusion_unet_image_unt_fold/checkpoints/epoch=0360-train_loss=0.100.ckpt"
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

def load_initial_state_from_dataset(task_dir: str, episode_id: str) -> np.ndarray:
    """仅从服务端硬盘提取第0帧状态，用于机器人复位"""
    file_path = Path(task_dir) / f"{episode_id}" / 'aligned_ee.h5'
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"初始化数据文件不存在: {file_path}")

    with h5py.File(file_path, 'r') as f:
        state_end_position = np.array(f["state/end/position"])[0, :]
        state_end_orientation = np.array(f["state/end/orientation"])[0, :]
        left_pos, right_pos = state_end_position[:3], state_end_position[3:6]
        left_quat, right_quat = state_end_orientation[:4], state_end_orientation[4:8]
        state_ee_pose = np.hstack([left_pos, left_quat, right_pos, right_quat])
        
        state_left_grip = np.array(f["state/left_effector/position"])[0, :1]
        state_right_grip = np.array(f["state/right_effector/position"])[0, :1]
        
    init_state = np.hstack([state_ee_pose[:7], state_left_grip, state_ee_pose[7:], state_right_grip]).astype(np.float32)
    # region agent log
    debug_log(
        "policy_server3.py:70",
        "Loaded init_state from dataset",
        {
            "file_path": str(file_path),
            "init_state_shape": list(init_state.shape),
            "init_state_dtype": str(init_state.dtype),
            "init_state_preview": init_state[:8].tolist(),
            "left_grip": state_left_grip.tolist(),
            "right_grip": state_right_grip.tolist(),
        },
        "H1",
    )
    # endregion
    return init_state

class CustomRDPServer:
    def __init__(self, args: Args):
        self.args = args
        self.device = torch.device(args.device)
        self.model = self._load_model(args.ckpt_path)

    def _resolve_vae_ckpt_path(self, ckpt_path: str, cfg) -> str | None:
        candidate = getattr(cfg.policy.at, "load_dir", None)
        if candidate and Path(candidate).is_file(): return candidate
        ckpt_file = Path(ckpt_path).resolve()
        try: date_dir = ckpt_file.parents[2]
        except IndexError: return candidate
        for matched in sorted(date_dir.glob("*train_vae*/checkpoints/latest.ckpt")):
            if matched.is_file(): return str(matched)
        return candidate

    def _load_model(self, ckpt_path: str):
        logging.info(f"加载模型权重: {ckpt_path}")
        ckpt_file = Path(ckpt_path).resolve()
        payload = torch.load(ckpt_file.open("rb"), map_location="cpu", pickle_module=dill, weights_only=False)
        cfg = payload["cfg"]
        OmegaConf.set_struct(cfg, False)
        cfg.training.device = str(self.device)
        cfg.policy.at.device = str(self.device)
        cfg.policy.at.load_dir = self._resolve_vae_ckpt_path(str(ckpt_file), cfg)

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
        self.dataset_obs_temporal_downsample_ratio = int(getattr(cfg.task.dataset, "obs_temporal_downsample_ratio", getattr(cfg, "dataset_obs_temporal_downsample_ratio", 1)))
        self.n_obs_steps = int(cfg.n_obs_steps)
        self.extended_obs_horizon = int(getattr(model, "original_horizon", cfg.horizon))
        self.obs_keys = set(cfg.shape_meta.obs.keys())
        self.extended_obs_keys = set(getattr(cfg.shape_meta, "extended_obs", {}).keys())
        # region agent log
        debug_log(
            "policy_server3.py:159",
            "Loaded model runtime expectations",
            {
                "ckpt_path": str(ckpt_file),
                "device": str(self.device),
                "state_dict_key": state_dict_key,
                "normalizer_loaded": normalizer_path.is_file(),
                "n_obs_steps": self.n_obs_steps,
                "extended_obs_horizon": self.extended_obs_horizon,
                "dataset_obs_temporal_downsample_ratio": self.dataset_obs_temporal_downsample_ratio,
                "obs_keys": sorted(self.obs_keys),
                "extended_obs_keys": sorted(self.extended_obs_keys),
                "shape_meta_obs": {
                    key: self.shape_meta["obs"][key]
                    for key in sorted(self.shape_meta["obs"].keys())
                },
                "shape_meta_extended_obs": {
                    key: self.shape_meta["extended_obs"][key]
                    for key in sorted(self.shape_meta.get("extended_obs", {}).keys())
                },
            },
            "H5",
        )
        # endregion
        return model

    def _append_sequence_to_history(self, history_dict: dict, key: str, values: np.ndarray, maxlen: int):
        if key not in history_dict: history_dict[key] = deque(maxlen=maxlen)
        for item in values: history_dict[key].append(np.asarray(item))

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
                if arr.ndim == 3 and arr.shape[-1] == 3: arr = arr[None]
                elif arr.ndim == 1: arr = arr.reshape(1, -1)
                self._append_sequence_to_history(history["obs"], key, arr, self.n_obs_steps)
            if key in self.extended_obs_keys:
                arr = np.asarray(value, dtype=np.float32).reshape(1, -1)
                self._append_sequence_to_history(history["extended_obs"], key, arr, self.extended_obs_horizon)

        # region agent log
        debug_log(
            "policy_server3.py:197",
            "Preprocess obs after history append",
            {
                "incoming_obs_summary": {
                    key: summarize_array(value)
                    for key, value in obs_dict.items()
                },
                "obs_history_lengths": {
                    key: len(history["obs"].get(key, []))
                    for key in sorted(self.obs_keys)
                },
                "extended_obs_history_lengths": {
                    key: len(history["extended_obs"].get(key, []))
                    for key in sorted(self.extended_obs_keys)
                },
            },
            "H3",
        )
        # endregion
        obs_np = {k: self._history_to_array(history["obs"], k, self.n_obs_steps) for k in self.obs_keys}
        obs_np = get_real_obs_dict(obs_np, self.shape_meta)
        ext_obs_np = {k: self._history_to_array(history["extended_obs"], k, self.extended_obs_horizon) for k in self.extended_obs_keys}
        ext_obs_np = get_real_obs_dict(ext_obs_np, self.shape_meta, is_extended_obs=True)

        tensor_obs = {k: torch.from_numpy(v).unsqueeze(0).float().to(self.device) for k, v in obs_np.items()}
        tensor_ext_obs = {k: torch.from_numpy(v).unsqueeze(0).float().to(self.device) for k, v in ext_obs_np.items()}
        # region agent log
        debug_log(
            "policy_server3.py:219",
            "Prepared model tensors",
            {
                "obs_np_shapes": {
                    key: list(value.shape)
                    for key, value in obs_np.items()
                },
                "extended_obs_np_shapes": {
                    key: list(value.shape)
                    for key, value in ext_obs_np.items()
                },
                "tensor_obs_shapes": {
                    key: list(value.shape)
                    for key, value in tensor_obs.items()
                },
                "tensor_extended_obs_shapes": {
                    key: list(value.shape)
                    for key, value in tensor_ext_obs.items()
                },
                "tensor_obs_dtypes": {
                    key: str(value.dtype)
                    for key, value in tensor_obs.items()
                },
                "tensor_extended_obs_dtypes": {
                    key: str(value.dtype)
                    for key, value in tensor_ext_obs.items()
                },
            },
            "H4",
        )
        # endregion
        return tensor_obs, tensor_ext_obs

    @torch.no_grad()
    def infer(self, obs_dict: dict, history: dict) -> np.ndarray:
        tensor_obs, tensor_extended_obs = self._preprocess_obs(obs_dict, history)
        result = self.model.predict_action(
            tensor_obs,
            dataset_obs_temporal_downsample_ratio=self.dataset_obs_temporal_downsample_ratio,
            extended_obs_dict=tensor_extended_obs,
        )
        actions = result["action"].squeeze(0).detach().cpu().numpy().astype(np.float32)
        # region agent log
        debug_log(
            "policy_server3.py:256",
            "Model inference output",
            {
                "result_keys": sorted(result.keys()),
                "action_shape": list(actions.shape),
                "action_dtype": str(actions.dtype),
                "action_preview": actions.reshape(-1)[:12].tolist(),
                "action_has_nan": bool(np.isnan(actions).any()),
                "action_has_inf": bool(np.isinf(actions).any()),
                "action_min": float(np.min(actions)),
                "action_max": float(np.max(actions)),
            },
            "H5",
        )
        # endregion
        return actions

    def decode_client_image(self, jpg_bytes: bytes, target_shape: tuple) -> np.ndarray:
        """解压客户端传来的图像并缩放"""
        np_arr = np.frombuffer(jpg_bytes, np.uint8)
        img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        # region agent log
        debug_log(
            "policy_server3.py:164",
            "Decoded client image",
            {
                "jpg_bytes_len": len(jpg_bytes),
                "decode_success": img is not None,
                "decoded_shape": list(img.shape) if img is not None else None,
                "target_shape": list(target_shape),
            },
            "H2",
        )
        # endregion
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(img, target_shape)
        # region agent log
        debug_log(
            "policy_server3.py:175",
            "Resized client image",
            {
                "resized_shape": list(resized.shape),
                "dtype": str(resized.dtype),
                "pixel_min": int(resized.min()),
                "pixel_max": int(resized.max()),
                "pixel_mean": float(resized.mean()),
            },
            "H2",
        )
        # endregion
        return resized

    async def handle_client(self, websocket):
        logging.info(f"客户端已连接: {websocket.remote_address}")
        try:
            # 1. 握手
            init_msg = await websocket.recv()
            req = msgpack.unpackb(init_msg)
            # region agent log
            debug_log(
                "policy_server3.py:195",
                "Received start_eval request",
                {
                    "cmd": req.get("cmd"),
                    "task_dir": req.get("task_dir"),
                    "episode": req.get("episode"),
                    "replan_steps": req.get("replan_steps", 10),
                },
                "H3",
            )
            # endregion
            
            if req.get("cmd") != "start_eval":
                await websocket.send(msgpack.packb({"error": "Invalid command"}))
                return

            task_dir = req["task_dir"]
            episode = req["episode"]
            replan_steps = req.get("replan_steps", 10)
            
            logging.info(f"收到评估请求，加载数据集 {task_dir}/{episode} 的初始状态...")
            
            # 2. 发送初始状态供客户端复位
            init_state = load_initial_state_from_dataset(task_dir, episode)
            await websocket.send(msgpack.packb({"type": "init", "state": init_state}))
            
            # 等待复位完成
            client_ack = msgpack.unpackb(await websocket.recv())
            if client_ack.get("status") != "ok": 
                return
            
            logging.info("客户端复位完成，进入实时控制循环")
            history = {"obs": {}, "extended_obs": {}}
            
            # 3. 进入被动响应的闭环推理
            while True:
                # A. 接收客户端发来的真实观测
                client_msg = await websocket.recv()
                data = msgpack.unpackb(client_msg)
                
                if data.get("type") != "obs":
                    continue
                    
                obs_payload = data["obs"]
                
                # B. 重构 RDP 模型需要的 obs_dict
                obs_dict = {
                    "state": obs_payload["state"],
                    "wrench": obs_payload["wrench"],
                    "top_head": self.decode_client_image(obs_payload["top_head_jpg"], CAMERA_RESIZE_SHAPES["/camera/head_color"]),
                    "hand_left": self.decode_client_image(obs_payload["hand_left_jpg"], CAMERA_RESIZE_SHAPES["/camera/hand_left_color"]),
                    "hand_right": self.decode_client_image(obs_payload["hand_right_jpg"], CAMERA_RESIZE_SHAPES["/camera/hand_right_color"])
                }
                # region agent log
                debug_log(
                    "policy_server3.py:246",
                    "Built obs_dict before inference",
                    {
                        "state_len": int(np.asarray(obs_dict["state"]).size),
                        "wrench_len": int(np.asarray(obs_dict["wrench"]).size),
                        "state_preview": np.asarray(obs_dict["state"]).reshape(-1)[:8].tolist(),
                        "wrench_preview": np.asarray(obs_dict["wrench"]).reshape(-1)[:6].tolist(),
                        "top_head_shape": list(obs_dict["top_head"].shape),
                        "hand_left_shape": list(obs_dict["hand_left"].shape),
                        "hand_right_shape": list(obs_dict["hand_right"].shape),
                    },
                    "H4",
                )
                # endregion
                
                start_t = time.time()
                # C. 执行推理
                actions_np = self.infer(obs_dict, history)
                action_sequence = actions_np[:replan_steps]
                
                # D. 将动作轨迹发回客户端
                await websocket.send(msgpack.packb({"type": "action", "actions": action_sequence}))
                logging.info(f"推理下发完成, 耗时: {(time.time()-start_t)*1000:.1f}ms")

        except websockets.exceptions.ConnectionClosed:
            logging.info("客户端主动断开连接")
        except Exception as e:
            logging.error(f"异常: {e}")

async def main(args: Args):
    # region agent log
    debug_log(
        "policy_server3.py:main",
        "Entering main",
        {
            "host": args.host,
            "port": args.port,
            "device": args.device,
            "ckpt_path": args.ckpt_path,
        },
        "H6",
    )
    # endregion
    server_logic = CustomRDPServer(args)
    hostname = socket.gethostname()
    local_ip = socket.gethostbyname(hostname)
    logging.info(f"创建 RDP 驱动服务 (ip: {local_ip}, port: {args.port})")
    async with websockets.serve(server_logic.handle_client, args.host, args.port, max_size=None):
        await asyncio.Future()

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    logging.getLogger("websockets").setLevel(logging.CRITICAL)
    try:
        asyncio.run(main(tyro.cli(Args)))
    except Exception as e:
        # region agent log
        debug_log(
            "policy_server3.py:__main__",
            "Top-level exception",
            {
                "error_type": type(e).__name__,
                "error_message": str(e),
            },
            "H7",
        )
        # endregion
        raise