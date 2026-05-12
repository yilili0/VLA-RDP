#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import contextlib
import logging
import math
import os
import pathlib
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import imageio
import msgpack
import msgpack_numpy
import numpy as np
import websockets.sync.client
from PIL import Image

msgpack_numpy.patch()

try:
    from kinematics.joint2ee import Joint2EE
except Exception:
    Joint2EE = None

CosineCamera = None
RobotController = None
RobotDds = None

RDP_STATE_DIM = 26
RDP_ACTION_DIM = 26
RDP_WRENCH_DIM = 12

RAW_CAMERA_NAMES = [
    "/camera/head_color",
    "/camera/hand_left_color",
    "/camera/hand_right_color",
]
RAW_TO_MODEL_CAMERA_KEY = {
    "/camera/head_color": "top_head",
    "/camera/hand_left_color": "hand_left",
    "/camera/hand_right_color": "hand_right",
}
CAMERA_RESIZE_SHAPES = {
    "/camera/head_color": (1280, 800),
    "/camera/hand_left_color": (848, 480),
    "/camera/hand_right_color": (848, 480),
}


def parse_args():
    parser = argparse.ArgumentParser(description="Online RDP dex client")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8004)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--replan-steps", type=int, default=10)
    parser.add_argument("--use-ee-control", action="store_true", default=True)
    parser.add_argument("--video-out-path", default="tmp/rdp/videos")
    parser.add_argument("--log-file-path", default="tmp/rdp/rdp_client.log")
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


def setup_logging(log_file_path: str) -> None:
    pathlib.Path(log_file_path).parent.mkdir(parents=True, exist_ok=True)
    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_file_path, mode="w"),
            logging.StreamHandler(sys.stdout),
        ],
    )


def convert_to_uint8(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
    if arr.dtype == np.uint8:
        return np.ascontiguousarray(arr)
    return np.ascontiguousarray(np.clip(arr, 0, 255).astype(np.uint8))


def resize_if_needed(image: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
    target_w, target_h = target_size
    if image.shape[1] == target_w and image.shape[0] == target_h:
        return image
    return cv2.resize(image, target_size, interpolation=cv2.INTER_AREA)


def flatten_wrench(array_like: Any, name: str) -> np.ndarray:
    arr = np.asarray(array_like, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    elif arr.ndim > 2:
        arr = arr.reshape(arr.shape[0], -1)
    if arr.shape[-1] != RDP_WRENCH_DIM:
        raise ValueError(f"{name} 维度错误，期望 {RDP_WRENCH_DIM} 维，实际为 {arr.shape}")
    return arr.astype(np.float32)


def validate_observation(obs: Dict[str, Any]) -> None:
    state = np.asarray(obs["observation/state"], dtype=np.float32).reshape(-1)
    wrench = np.asarray(obs["observation/wrench"], dtype=np.float32).reshape(-1)
    if state.shape[0] != RDP_STATE_DIM:
        raise ValueError(f"state 维度错误，期望 {RDP_STATE_DIM}，实际为 {state.shape[0]}")
    if wrench.shape[0] != RDP_WRENCH_DIM:
        raise ValueError(f"wrench 维度错误，期望 {RDP_WRENCH_DIM}，实际为 {wrench.shape[0]}")
    for camera_name in RAW_CAMERA_NAMES:
        image = np.asarray(obs[camera_name])
        if image.ndim != 3 or image.shape[-1] != 3:
            raise ValueError(f"{camera_name} 图像格式错误，实际为 {image.shape}")


def normalize_inference_actions(action_chunk: Any) -> List[np.ndarray]:
    if isinstance(action_chunk, dict):
        if "error" in action_chunk:
            raise RuntimeError(str(action_chunk["error"]))
        if "actions" in action_chunk:
            payload = action_chunk["actions"]
        elif "action" in action_chunk:
            payload = action_chunk["action"]
        else:
            raise ValueError(f"未预期的响应格式: {list(action_chunk.keys())}")
    else:
        payload = action_chunk

    payload = np.asarray(payload, dtype=np.float32)
    if payload.ndim == 3 and payload.shape[0] == 1:
        payload = payload[0]
    if payload.ndim == 1:
        return [payload]
    if payload.ndim == 2:
        return [payload[i] for i in range(payload.shape[0])]
    raise ValueError(f"动作返回维度无法解析: {payload.shape}")


class RDPWebsocketClient:
    def __init__(self, host: str, port: int):
        self.url = f"ws://{host}:{port}"
        self.ws = websockets.sync.client.connect(self.url, max_size=None)

    def infer(self, element: Dict[str, Any]) -> Dict[str, Any]:
        self.ws.send(msgpack.packb(element))
        return msgpack.unpackb(self.ws.recv())

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self.ws.close()


class UNTEnv:
    def __init__(self, use_ee_control: bool = True):
        global CosineCamera, RobotController, RobotDds
        if CosineCamera is None or RobotController is None or RobotDds is None:
            from a2d_sdk.robot import CosineCamera as _CosineCamera, RobotController as _RobotController, RobotDds as _RobotDds

            CosineCamera = _CosineCamera
            RobotController = _RobotController
            RobotDds = _RobotDds

        self.robot = RobotDds()
        self.robot_controller = RobotController()
        self.camera_names = list(RAW_CAMERA_NAMES)
        self.camera_group = CosineCamera(self.camera_names)
        self.use_ee_control = use_ee_control
        self.joint2ee = None
        if self.use_ee_control:
            self._init_joint2ee()

    def _init_joint2ee(self) -> None:
        if Joint2EE is None:
            raise RuntimeError("Joint2EE 模块不可用，无法使用末端位姿控制。")
        urdf_path = os.path.join("examples/unt/kinematics", "data", "A2D.urdf")
        if not os.path.exists(urdf_path):
            raise FileNotFoundError(f"URDF 文件不存在: {urdf_path}")
        with self._suppress_pybullet_output():
            self.joint2ee = Joint2EE(urdf_path)

    def _suppress_pybullet_output(self):
        class Suppressor:
            def __enter__(self_inner):
                self_inner.old_vars = {}
                for key in ["PYBULLET_DISABLE_LOGGING", "B3_DISABLE_LOGGING", "BULLET_DISABLE_LOGGING"]:
                    self_inner.old_vars[key] = os.environ.get(key)
                    os.environ[key] = "1"
                return self_inner

            def __exit__(self_inner, exc_type, exc_val, exc_tb):
                for key, old_value in self_inner.old_vars.items():
                    if old_value is None:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = old_value

        return Suppressor()

    def _limit_end_effector_pose(self, pose_dict, pose_name=""):
        x, y, z = pose_dict["x"], pose_dict["y"], pose_dict["z"]
        original_x, original_y, original_z = x, y, z
        if x <= 0.25:
            x = 0.25
        xy_distance = math.sqrt(x * x + y * y)
        if xy_distance <= 0.3 and xy_distance > 1e-6:
            scale_factor = 0.3 / xy_distance
            x *= scale_factor
            y *= scale_factor
        if z <= 0.7:
            z = 0.7
        elif z >= 1.2:
            z = 1.2
        if abs(x - original_x) > 1e-3 or abs(y - original_y) > 1e-3 or abs(z - original_z) > 1e-3:
            logging.warning(
                "%s位置被限制: (%.3f, %.3f, %.3f) -> (%.3f, %.3f, %.3f)",
                pose_name,
                original_x,
                original_y,
                original_z,
                x,
                y,
                z,
            )
        return {
            "x": x,
            "y": y,
            "z": z,
            "qx": pose_dict["qx"],
            "qy": pose_dict["qy"],
            "qz": pose_dict["qz"],
            "qw": pose_dict["qw"],
        }

    def get_obs(self) -> Dict[str, Any]:
        obs = {}
        for camera_name in self.camera_names:
            camera_image, _ = self.camera_group.get_latest_image(camera_name)
            if camera_image is None:
                raise RuntimeError(f"{camera_name} 图像为空")
            obs[camera_name] = np.array(Image.fromarray(camera_image))

        current_effector = np.asarray(self.robot.hand_joint_states()[0], dtype=np.float32)
        current_left_effector = current_effector[:6]
        current_right_effector = current_effector[6:]
        joint = self.robot.arm_joint_states()[0]
        waist = [
            self.robot.waist_joint_states()[0][0],
            self.robot.waist_joint_states()[0][1],
        ]
        wrench = flatten_wrench(self.robot.hand_force_states(), "robot.hand_force_states")

        if not self.use_ee_control or self.joint2ee is None:
            raise RuntimeError("在线 RDP 部署要求 use_ee_control=True。")

        joint_positions = np.concatenate([waist, joint]).reshape(1, -1)
        left_pos, left_ori, right_pos, right_ori = self.joint2ee.compute_forward_kinematics(joint_positions)
        left_ee_pose = np.concatenate([left_pos[0], left_ori[0]])
        right_ee_pose = np.concatenate([right_pos[0], right_ori[0]])
        state = np.hstack([left_ee_pose, current_left_effector, right_ee_pose, current_right_effector]).astype(np.float32)

        obs["observation/state"] = state
        obs["observation/wrench"] = wrench.reshape(-1).astype(np.float32)
        validate_observation(obs)
        return obs

    def expand_rdp_action(self, action: np.ndarray) -> np.ndarray:
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        if action.shape[0] == 32:
            return action
        if action.shape[0] != RDP_ACTION_DIM:
            raise ValueError(f"RDP 动作维度错误，期望 {RDP_ACTION_DIM} 或 32，实际为 {action.shape[0]}")
        current_head = np.array(self.robot.head_joint_states()[0], dtype=np.float32) * (np.pi / 180)
        current_waist = np.array(self.robot.waist_joint_states()[0], dtype=np.float32)
        current_wheel = np.zeros(2, dtype=np.float32)
        left_pose = action[:7]
        left_hand = action[7:13]
        right_pose = action[13:20]
        right_hand = action[20:26]
        return np.concatenate([left_pose, right_pose, left_hand, right_hand, current_head, current_waist, current_wheel]).astype(np.float32)

    def step(self, action: np.ndarray) -> Dict[str, Any]:
        left_ee_pose = action[:7]
        right_ee_pose = action[7:14]
        left_effector = action[14:20]
        right_effector = action[20:26]
        head = action[26:28]
        waist = action[28:30]
        wheel = action[30:32]

        waist[1] *= 100
        self.robot_controller.set_end_effector_pose_control(
            lifetime=0.5,
            control_group=["left_arm", "right_arm"],
            left_pose=self._limit_end_effector_pose(
                {
                    "x": left_ee_pose[0],
                    "y": left_ee_pose[1],
                    "z": left_ee_pose[2],
                    "qx": left_ee_pose[3],
                    "qy": left_ee_pose[4],
                    "qz": left_ee_pose[5],
                    "qw": left_ee_pose[6],
                },
                "末端左臂",
            ),
            right_pose=self._limit_end_effector_pose(
                {
                    "x": right_ee_pose[0],
                    "y": right_ee_pose[1],
                    "z": right_ee_pose[2],
                    "qx": right_ee_pose[3],
                    "qy": right_ee_pose[4],
                    "qz": right_ee_pose[5],
                    "qw": right_ee_pose[6],
                },
                "末端右臂",
            ),
        )
        self.robot.move_head_and_waist(head.tolist(), waist.tolist())
        self.robot.move_hand(left_effector.tolist() + right_effector.tolist())
        self.robot.move_wheel(wheel[0], wheel[1])
        return self.get_obs()

    def cleanup(self):
        if self.joint2ee is not None and hasattr(self.joint2ee, "cleanup"):
            with contextlib.suppress(Exception):
                self.joint2ee.cleanup()

    def close(self):
        self.cleanup()


def quaternion_angular_distance(q1: np.ndarray, q2: np.ndarray) -> float:
    q1 = q1 / np.linalg.norm(q1)
    q2 = q2 / np.linalg.norm(q2)
    dot_product = np.clip(np.abs(np.dot(q1, q2)), 0.0, 1.0)
    return 2 * np.arccos(dot_product)


def slerp_quaternion(q1: np.ndarray, q2: np.ndarray, t: float) -> np.ndarray:
    q1 = q1 / np.linalg.norm(q1)
    q2 = q2 / np.linalg.norm(q2)
    dot = np.dot(q1, q2)
    if dot < 0.0:
        q2 = -q2
        dot = -dot
    if dot > 0.9995:
        result = q1 + t * (q2 - q1)
        return result / np.linalg.norm(result)
    theta_0 = np.arccos(np.abs(dot))
    sin_theta_0 = np.sin(theta_0)
    theta = theta_0 * t
    sin_theta = np.sin(theta)
    s0 = np.cos(theta) - dot * sin_theta / sin_theta_0
    s1 = sin_theta / sin_theta_0
    return s0 * q1 + s1 * q2


def interpolate_actions(expanded_actions: List[np.ndarray]) -> List[np.ndarray]:
    if len(expanded_actions) <= 1:
        return expanded_actions
    interpolated = [expanded_actions[0]]
    for i in range(1, len(expanded_actions)):
        prev_action = expanded_actions[i - 1]
        curr_action = expanded_actions[i]
        prev_left_pos, prev_left_quat = prev_action[:3], prev_action[3:7]
        prev_right_pos, prev_right_quat = prev_action[7:10], prev_action[10:14]
        curr_left_pos, curr_left_quat = curr_action[:3], curr_action[3:7]
        curr_right_pos, curr_right_quat = curr_action[7:10], curr_action[10:14]
        max_displacement = max(
            np.linalg.norm(curr_left_pos - prev_left_pos),
            np.linalg.norm(curr_right_pos - prev_right_pos),
        )
        max_rotation = max(
            quaternion_angular_distance(prev_left_quat, curr_left_quat),
            quaternion_angular_distance(prev_right_quat, curr_right_quat),
        )
        displacement_steps = max(1, int(np.ceil(max_displacement / (0.5 / 200))))
        rotation_steps = max(1, int(np.ceil(max_rotation / (np.pi / 200))))
        num_steps = max(displacement_steps, rotation_steps)
        if num_steps <= 1:
            interpolated.append(curr_action)
            continue
        for step in range(1, num_steps + 1):
            alpha = step / num_steps
            action = prev_action + alpha * (curr_action - prev_action)
            action[3:7] = slerp_quaternion(prev_left_quat, curr_left_quat, alpha)
            action[10:14] = slerp_quaternion(prev_right_quat, curr_right_quat, alpha)
            interpolated.append(action)
    return interpolated


def build_policy_input(obs: Dict[str, Any]) -> Dict[str, Any]:
    processed_cameras = {}
    for raw_name, model_name in RAW_TO_MODEL_CAMERA_KEY.items():
        img = np.ascontiguousarray(obs[raw_name])
        img = convert_to_uint8(resize_if_needed(img, CAMERA_RESIZE_SHAPES[raw_name]))
        processed_cameras[model_name] = img
    element = {
        "state": np.asarray(obs["observation/state"], dtype=np.float32),
        "wrench": np.asarray(obs["observation/wrench"], dtype=np.float32),
    }
    element.update(processed_cameras)
    return element


def main():
    args = parse_args()
    np.random.seed(args.seed)
    pathlib.Path(args.video_out_path).mkdir(parents=True, exist_ok=True)
    setup_logging(args.log_file_path)
    logging.info("在线 RDP 客户端启动: ws=%s:%s", args.host, args.port)

    env = UNTEnv(use_ee_control=args.use_ee_control)
    client = RDPWebsocketClient(args.host, args.port)
    replay_images = []
    action_plan = collections.deque()

    try:
        obs = env.get_obs()
        validate_observation(obs)
        logging.info("初始实时状态读取成功，state shape=%s", np.asarray(obs["observation/state"]).shape)

        for t in range(args.max_steps):
            if not action_plan:
                policy_input = build_policy_input(obs)
                replay_images.append(policy_input["top_head"])
                infer_start = time.time()
                action_chunk = client.infer(policy_input)
                infer_cost = time.time() - infer_start
                actions = normalize_inference_actions(action_chunk)
                if not actions:
                    raise RuntimeError("服务端返回空动作序列。")
                expanded_actions = [env.expand_rdp_action(action) for action in actions[: args.replan_steps]]
                expanded_actions = interpolate_actions(expanded_actions)
                action_plan.extend(expanded_actions)
                logging.info("步骤 %d: 收到 %d 步动作, 推理耗时 %.3f 秒", t, len(expanded_actions), infer_cost)

            action = action_plan.popleft()
            obs = env.step(action)
            validate_observation(obs)

    finally:
        timestamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())
        if replay_images:
            output = pathlib.Path(args.video_out_path) / f"rdp_online_{timestamp}.mp4"
            imageio.mimwrite(output, [np.asarray(x) for x in replay_images], fps=10)
            logging.info("视频已保存: %s", output)
        client.close()
        env.close()


if __name__ == "__main__":
    main()
