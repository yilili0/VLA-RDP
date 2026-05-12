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
import os
import re
from pathlib import Path
from typing import List, Dict, Any

import dill
import h5py
import cv2
import imageio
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

RDP_WRENCH_DIM = 12
CAMERA_RESIZE_SHAPES = {
    "/camera/head_color": (1280, 800),
    "/camera/hand_left_color": (848, 480),
    "/camera/hand_right_color": (848, 480),
}

@dataclasses.dataclass
class Args:
    host: str = "0.0.0.0"
    port: int = 8003
    ckpt_path: str = "/mnt/data/yili/RDP-VLA/reactive_diffusion_policy-main/data/outputs/2026.03.23/11.26.01_train_latent_diffusion_unet_image_unt_fold/checkpoints/epoch=0360-train_loss=0.100.ckpt"
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

def _ensure_2d_array(array_like: Any, name: str) -> np.ndarray:
    arr = np.asarray(array_like, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    elif arr.ndim > 2:
        arr = arr.reshape(arr.shape[0], -1)
    return arr

def _collapse_gripper_signal(array_like: Any, name: str) -> np.ndarray:
    arr = _ensure_2d_array(array_like, name)
    return arr[:, :1].astype(np.float32)

def _flatten_wrench(array_like: Any, name: str) -> np.ndarray:
    arr = np.asarray(array_like, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    elif arr.ndim > 2:
        arr = arr.reshape(arr.shape[0], -1)
    return arr.astype(np.float32)

def load_video_frames(video_path: str) -> List[np.ndarray]:
    video_path = str(video_path)
    if not os.path.exists(video_path):
        logging.warning(f"视频文件不存在: {video_path}")
        return []
    try:
        reader = imageio.get_reader(video_path, format="ffmpeg")
        frames = [np.asarray(frame) for frame in reader]
        reader.close()
        return frames
    except Exception as e:
        logging.warning(f"无法读取视频文件 {video_path}: {e}")
        return []

def load_server_dataset(task_dir: str, episode_id: str) -> list:
    """在服务端本地加载数据集"""
    src_path = Path(task_dir)
    video_dir = src_path / f"{episode_id}" / "observations" / "videos"
    proprio_dir = src_path / f"{episode_id}"
    file_path = proprio_dir / 'aligned_ee.h5'
    
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"数据文件不存在: {file_path}")

    with h5py.File(file_path, 'r') as f:
        state_end_position = np.array(f["state/end/position"])[:, :]
        state_end_orientation = np.array(f["state/end/orientation"])[:, :]
        left_pos, right_pos = state_end_position[:, :3], state_end_position[:, 3:6]
        left_quat, right_quat = state_end_orientation[:, :4], state_end_orientation[:, 4:8]
        state_ee_pose = np.hstack([left_pos, left_quat, right_pos, right_quat])
        
        state_left_grip = _collapse_gripper_signal(np.array(f["state/left_effector/position"]), "left")
        state_right_grip = _collapse_gripper_signal(np.array(f["state/right_effector/position"]), "right")
        state_wrench = _flatten_wrench(np.array(f["state/end/wrench"]), "wrench")

    states_value = np.hstack([state_ee_pose[:, :7], state_left_grip, state_ee_pose[:, 7:], state_right_grip]).astype(np.float32)

    top_head = load_video_frames(video_dir / "head_color.mp4")
    hand_left = load_video_frames(video_dir / "hand_left_color.mp4")
    hand_right = load_video_frames(video_dir / "hand_right_color.mp4")

    numeric_frame_count = len(states_value)
    frames = []
    for i in range(numeric_frame_count):
        frame = {
            "state": states_value[i],
            "wrench": state_wrench[i],
        }
        if i < len(top_head):
            img = cv2.resize(top_head[i], CAMERA_RESIZE_SHAPES["/camera/head_color"])
            frame["top_head"] = img
        if i < len(hand_left):
            img = cv2.resize(hand_left[i], CAMERA_RESIZE_SHAPES["/camera/hand_left_color"])
            frame["hand_left"] = img
        if i < len(hand_right):
            img = cv2.resize(hand_right[i], CAMERA_RESIZE_SHAPES["/camera/hand_right_color"])
            frame["hand_right"] = img
        frames.append(frame)

    if not frames:
        raise RuntimeError("数据加载后未生成任何有效帧。")
    return frames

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

        obs_np = {k: self._history_to_array(history["obs"], k, self.n_obs_steps) for k in self.obs_keys}
        obs_np = get_real_obs_dict(obs_np, self.shape_meta)
        ext_obs_np = {k: self._history_to_array(history["extended_obs"], k, self.extended_obs_horizon) for k in self.extended_obs_keys}
        ext_obs_np = get_real_obs_dict(ext_obs_np, self.shape_meta, is_extended_obs=True)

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
        logging.info(f"客户端已连接: {websocket.remote_address}")
        try:
            # 等待客户端发来启动指令
            init_msg = await websocket.recv()
            req = msgpack.unpackb(init_msg)
            
            if req.get("cmd") != "start_eval":
                await websocket.send(msgpack.packb({"error": "Invalid command"}))
                return

            task_dir = req["task_dir"]
            episode = req["episode"]
            replan_steps = req.get("replan_steps", 10)
            
            logging.info(f"收到评估请求: 加载服务端本地数据 {task_dir}/{episode}")
            frames = load_server_dataset(task_dir, episode)
            logging.info(f"数据加载完成，共 {len(frames)} 帧")

            history = {"obs": {}, "extended_obs": {}}
            t = 0
            
            # 向客户端下发初始状态，用于复位机器人
            init_state = frames[0]["state"]
            await websocket.send(msgpack.packb({"type": "init", "state": init_state}))
            await websocket.recv() # 等待客户端复位完成的 ACK

            # 开始逐帧推理下发
            while t < len(frames):
                start_t = time.time()
                obs_dict = frames[t]
                
                # 必须拥有三路相机才能推理
                if "top_head" not in obs_dict or "hand_left" not in obs_dict or "hand_right" not in obs_dict:
                    logging.warning(f"第 {t} 帧缺失图像数据，跳过")
                    t += replan_steps
                    continue

                actions_np = self.infer(obs_dict, history)
                action_sequence = actions_np[:replan_steps]
                
                # 下发推理动作
                payload = {"type": "action", "actions": action_sequence}
                await websocket.send(msgpack.packb(payload))
                
                # 等待客户端执行完毕的 ACK，保证节奏同步
                client_ack = msgpack.unpackb(await websocket.recv())
                if client_ack.get("status") != "ok":
                    break
                
                logging.info(f"执行进度: {t}/{len(frames)}, 耗时: {(time.time()-start_t)*1000:.1f}ms")
                t += replan_steps

            # 结束通知
            await websocket.send(msgpack.packb({"type": "done"}))
            logging.info("评估任务执行完毕。")

        except websockets.exceptions.ConnectionClosed:
            logging.info("客户端连接断开")
        except Exception as e:
            logging.error(f"异常: {e}")
            try:
                await websocket.send(msgpack.packb({"error": str(e)}))
            except:
                pass

async def main(args: Args):
    server_logic = CustomRDPServer(args)
    hostname = socket.gethostname()
    local_ip = socket.gethostbyname(hostname)
    logging.info(f"创建 RDP 驱动服务 (ip: {local_ip}, port: {args.port})")
    async with websockets.serve(server_logic.handle_client, args.host, args.port, max_size=None):
        await asyncio.Future()

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    logging.getLogger("websockets").setLevel(logging.CRITICAL)
    asyncio.run(main(tyro.cli(Args)))