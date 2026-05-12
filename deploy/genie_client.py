#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
UNT Genie Client - 机器人任务执行客户端
支持多种控制模式：关节控制、末端位置控制
当前推理主路径对齐 RDP 网络，支持 Replay 模式
"""

import os
import sys
import time
import logging
import pathlib
import dataclasses
import collections
import re
import signal
from pathlib import Path
from typing import Dict, Optional, Tuple, List, Any
from typing_extensions import override

# 第三方库导入
import numpy as np
import h5py
import cv2
import imageio
import websockets.sync.client
import tyro
from PIL import Image
import matplotlib
matplotlib.use("Agg")

# 本地模块导入
from openpi_client import image_tools, msgpack_numpy
from openpi_client import websocket_client_policy as _websocket_client_policy
from usb_camera_recorder import USBCameraRecorder

# ===== 常量定义 =====
TASK_NAME = 'Please fold the towel.'
RDP_STATE_DIM = 16
RDP_WRENCH_DIM = 12
RDP_ACTION_DIM = 16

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

# cv2.resize 使用 (width, height)
CAMERA_RESIZE_SHAPES = {
    "/camera/head_color": (1280, 800),
    "/camera/hand_left_color": (848, 480),
    "/camera/hand_right_color": (848, 480),
}

# 相机名称常量
HEAD_COLOR = "head_color"#used
HAND_LEFT_COLOR = "hand_left_color"#used
HAND_RIGHT_COLOR = "hand_right_color"#used
HEAD_CENTER_FISHEYE_COLOR = "head_center_fisheye_color"
HEAD_LEFT_FISHEYE_COLOR = "head_left_fisheye_color"
HEAD_RIGHT_FISHEYE_COLOR = "head_right_fisheye_color"
BACK_LEFT_FISHEYE_COLOR = "back_left_fisheye_color"
BACK_RIGHT_FISHEYE_COLOR = "back_right_fisheye_color"
HEAD_DEPTH = "head_depth"

# 全局模块变量声明
Joint2EE = None
RobotDds = None
RobotController = None
CosineCamera = None

# ===== 配置类 =====
@dataclasses.dataclass
class Args:
    """配置参数类"""
    # 数据配置（必选项）
    unt_task_dir: str  # 数据目录路径（必选项）
    jobid_episodeid: str  # 任务ID和episode ID， 如 "2389_15324"
    
    # 策略配置
    policy: str = "rdp"  # 当前文件默认用于 RDP 推理
    replan_steps: int = 10  # 每次推理/读取动作后，计划执行多少步
    max_steps: int = 1000   # 最大步数
    
    # 服务器配置
    host: str = "8.130.45.234"
    port: int = 8000
    
    # 执行配置
    is_replay: bool = False#True不走模型，回放数据集
    use_venv: bool = False#True使用虚拟环境，False使用真实环境
    
    # 相机配置
    use_depth_camera: bool = False  # 是否使用深度相机
    use_left_arm: bool = True  # 是否使用左手相机   
    use_ee_control: bool = True  # 是否使用末端位置控制模式
    
    # 输出配置
    video_out_path: str = "tmp/unt/videos"
    log_file_path: str = "tmp/unt/unt_test.log"
    
    # 其他配置
    seed: int = 7


# ===== 模块导入 =====
def import_modules():
    """导入必要的模块"""
    global Joint2EE, RobotDds, RobotController, CosineCamera
    modules_status = {}
    
    # 导入Joint2EE
    try:
        from kinematics.joint2ee import Joint2EE
        modules_status['joint2ee'] = True
        logging.info("✓ Joint2EE模块加载成功（kinematics）")
    
    except Exception as e:
        Joint2EE = None
        modules_status['joint2ee'] = False
        logging.warning(f"⚠ Joint2EE模块未找到或加载失败: {e}，末端位置控制功能将不可用")
    
    # 导入a2d_sdk
    try:
        from a2d_sdk.robot import RobotDds, RobotController, CosineCamera
        modules_status['a2d_sdk'] = True
        logging.info("✓ a2d_sdk模块加载成功")
    except ImportError as e:
        RobotDds = None
        RobotController = None
        CosineCamera = None
        modules_status['a2d_sdk'] = False
        logging.error(f"❌ a2d_sdk模块加载失败: {e}")
        raise
    
    return modules_status

# 初始化
modules_status = import_modules()
JOINT2EE_AVAILABLE = modules_status['joint2ee']

# ===== 工具函数 - 重构版本 =====
def _ensure_2d_array(array_like: Any, name: str) -> np.ndarray:
    """将输入转换为 [N, D] 的二维数组。"""
    arr = np.asarray(array_like, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    elif arr.ndim > 2:
        arr = arr.reshape(arr.shape[0], -1)
    return arr


def _collapse_gripper_signal(array_like: Any, name: str) -> np.ndarray:
    """训练侧 gripper 只使用每只手 1 维信号，这里统一压成 [N, 1]。"""
    arr = _ensure_2d_array(array_like, name)
    if arr.shape[1] > 1:
        logging.warning(
            f"{name} 的维度为 {arr.shape[1]}，RDP 训练仅使用 1 维夹爪信号；推理时默认取第 1 维对齐。"
        )
    return arr[:, :1].astype(np.float32)


def _flatten_wrench(array_like: Any, name: str) -> np.ndarray:
    """将双臂六维力统一整理为 12 维。"""
    arr = np.asarray(array_like, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    elif arr.ndim > 2:
        arr = arr.reshape(arr.shape[0], -1)
    if arr.shape[-1] != RDP_WRENCH_DIM:
        raise ValueError(f"{name} 维度错误，期望 {RDP_WRENCH_DIM} 维，实际为 {arr.shape}")
    return arr.astype(np.float32)


def _extract_gripper_scalar(hand_state: Any, hand_name: str) -> np.ndarray:
    """从当前机器人手部状态中提取 1 维夹爪量，和 RDP 训练输入保持一致。"""
    hand_state = np.asarray(hand_state, dtype=np.float32).reshape(-1)
    if hand_state.size == 0:
        raise ValueError(f"{hand_name} 当前手部状态为空，无法构造 RDP state")
    if hand_state.size > 1:
        logging.warning(
            f"{hand_name} 当前手部状态为 {hand_state.size} 维，RDP 仅使用 1 维夹爪量；默认取第 1 维对齐训练数据。"
        )
    return hand_state[:1].astype(np.float32)


def _build_hand_command_from_grip(
    grip_scalar: float,
    current_hand_state: Any,
    hand_name: str,
) -> np.ndarray:
    """将 RDP 的 1 维夹爪动作恢复成底层接口可接受的手部命令。"""
    current_hand_state = np.asarray(current_hand_state, dtype=np.float32).reshape(-1)
    if current_hand_state.size == 0:
        return np.array([grip_scalar], dtype=np.float32)
    command = current_hand_state.copy()
    command[0] = float(grip_scalar)
    if current_hand_state.size > 1:
        logging.debug(
            f"{hand_name} 当前底层手部接口为 {current_hand_state.size} 维，RDP 仅覆盖第 1 维夹爪量，其余维度保持当前值。"
        )
    return command


def _resize_if_needed(image: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
    """仅在尺寸不一致时 resize，避免破坏训练时原始分辨率。"""
    target_w, target_h = target_size
    if image.shape[1] == target_w and image.shape[0] == target_h:
        return image
    return cv2.resize(image, target_size, interpolation=cv2.INTER_AREA)


def _normalize_inference_actions(action_chunk: Any) -> List[np.ndarray]:
    """兼容 action/actions 两种返回格式，并规范为动作序列。"""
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


def _validate_rdp_observation(
    obs: Dict[str, Any],
    required_cameras: Optional[List[str]] = None,
) -> None:
    """校验 __get_obs__ 产出的观测是否符合 RDP 推理约定。"""
    if "observation/state" not in obs:
        raise KeyError("__get_obs__ 缺少 observation/state")
    if "observation/wrench" not in obs:
        raise KeyError("__get_obs__ 缺少 observation/wrench")

    state = np.asarray(obs["observation/state"], dtype=np.float32).reshape(-1)
    wrench = np.asarray(obs["observation/wrench"], dtype=np.float32).reshape(-1)

    if state.shape[0] != RDP_STATE_DIM:
        raise ValueError(f"observation/state 维度错误，期望 {RDP_STATE_DIM}，实际为 {state.shape[0]}")
    if wrench.shape[0] != RDP_WRENCH_DIM:
        raise ValueError(f"observation/wrench 维度错误，期望 {RDP_WRENCH_DIM}，实际为 {wrench.shape[0]}")

    if required_cameras is None:
        return

    for camera_name in required_cameras:
        if camera_name not in obs:
            raise KeyError(f"__get_obs__ 缺少相机观测: {camera_name}")
        image = np.asarray(obs[camera_name])
        if image.ndim != 3 or image.shape[-1] != 3:
            raise ValueError(f"{camera_name} 图像格式错误，期望 HxWx3，实际为 {image.shape}")
        if image.size == 0:
            raise ValueError(f"{camera_name} 图像为空")


def get_action_from_replay(replay_actions: List[np.ndarray], t: int, replan_steps: int) -> List[np.ndarray]:
    """从replay动作序列中获取动作 - 优化版本"""
    if t >= len(replay_actions):
        logging.warning(f"时间步{t}超出数据范围(总共{len(replay_actions)}帧)，使用最后一帧数据")
        return [replay_actions[-1]] * replan_steps
    elif t + replan_steps <= len(replay_actions):
        return replay_actions[t:t+replan_steps]
    else:
        remaining_frames = len(replay_actions) - t
        logging.warning(f"剩余帧数不足，只有{remaining_frames}帧，需要{replan_steps}帧")
        action_sequence = replay_actions[t:len(replay_actions)]
        # 用最后一帧填充不足的部分
        action_sequence.extend([replay_actions[-1]] * (replan_steps - len(action_sequence)))
        return action_sequence

def get_dynamic_camera_config(use_left_arm: bool, use_depth_camera: bool, policy: str):
    #决定使用哪些相机，返回相机名和尺寸
    """根据是否使用左手和深度相机动态返回相机名和尺寸"""
    camera_names = ["/camera/head_color"]
    camera_sizes = {"/camera/head_color": (320, 200)}  # 原图H*W: 1280*800
    if policy == "pi0":
        if use_left_arm:
            camera_names.append("/camera/hand_left_color")
            camera_sizes["/camera/hand_left_color"] = (283, 160)  # 原图H*W: 848*480
        if use_depth_camera:
            camera_names.append("/camera/head_depth")
            camera_sizes["/camera/head_depth"] = (320, 200)
        camera_names.append("/camera/hand_right_color")
        camera_sizes["/camera/hand_right_color"] = (283, 160)  # 原图H*W: 848*480
    else:  # act
        camera_names.append("/camera/hand_right_color")
        camera_sizes["/camera/hand_right_color"] = (320, 240)
        if use_depth_camera:
            camera_names.append("/camera/head_depth")
            camera_sizes["/camera/head_depth"] = (320, 200)
        if use_left_arm:
            # act模式下如需左手相机也加上
            camera_names.insert(1, "/camera/hand_left_color")
            camera_sizes["/camera/hand_left_color"] = (320, 240)
    return camera_names, camera_sizes

# ===== 动作执行函数=====
def execute_action_sequence(
    env, 
    action_sequence: List[np.ndarray], 
    action_mask: np.ndarray, 
    fixed_state_vector: np.ndarray
) -> Tuple[Dict, Optional[float], Optional[bool], Optional[Dict]]:
    """执行动作序列 - 优化版本"""
    
    def interpolate_actions_with_motion_limit(
        action_sequence: List[np.ndarray], 
        max_displacement_per_step: float = 0.0025, #最大平移步长
        max_rotation_per_step: float = np.pi/200, #最大旋转步长
        time_step: float = 0.005
    ) -> Tuple[List[np.ndarray], List[float]]:
        """根据位移和旋转限制对动作序列进行插值分解 保证平滑与安全 - 优化版本"""
        
        def quaternion_angular_distance(q1: np.ndarray, q2: np.ndarray) -> float:
            """计算两个四元数之间的角距离（弧度） - 优化版本"""
            # 确保四元数归一化
            q1 = q1 / np.linalg.norm(q1)
            q2 = q2 / np.linalg.norm(q2)
            
            # 计算点积并限制范围
            dot_product = np.clip(np.abs(np.dot(q1, q2)), 0.0, 1.0)
            
            return 2 * np.arccos(dot_product)

        def slerp_quaternion(q1: np.ndarray, q2: np.ndarray, t: float) -> np.ndarray:
            """四元数球面线性插值（SLERP） - 优化版本"""
            # 确保四元数归一化
            q1 = q1 / np.linalg.norm(q1)
            q2 = q2 / np.linalg.norm(q2)
            
            # 计算点积
            dot = np.dot(q1, q2)
            
            # 确保最短路径
            if dot < 0.0:
                q2 = -q2
                dot = -dot
            
            # 如果四元数非常接近，使用线性插值
            if dot > 0.9995:
                result = q1 + t * (q2 - q1)
                return result / np.linalg.norm(result)
            
            # 计算SLERP
            theta_0 = np.arccos(np.abs(dot))
            sin_theta_0 = np.sin(theta_0)
            
            theta = theta_0 * t
            sin_theta = np.sin(theta)
            
            s0 = np.cos(theta) - dot * sin_theta / sin_theta_0
            s1 = sin_theta / sin_theta_0
            
            return s0 * q1 + s1 * q2

        if len(action_sequence) <= 1:
            return action_sequence, [time_step] * len(action_sequence)
        
        interpolated_actions = [action_sequence[0]]
        delays = [time_step]
        
        for i in range(1, len(action_sequence)):
            prev_action = action_sequence[i-1]
            curr_action = action_sequence[i]
            
            # 提取位置和四元数
            prev_left_pos, prev_left_quat = prev_action[:3], prev_action[3:7]
            prev_right_pos, prev_right_quat = prev_action[7:10], prev_action[10:14]
            curr_left_pos, curr_left_quat = curr_action[:3], curr_action[3:7]
            curr_right_pos, curr_right_quat = curr_action[7:10], curr_action[10:14]
            
            # 计算最大位移和旋转
            max_displacement = max(
                np.linalg.norm(curr_left_pos - prev_left_pos),
                np.linalg.norm(curr_right_pos - prev_right_pos)
            )
            max_rotation = max(
                quaternion_angular_distance(prev_left_quat, curr_left_quat),
                quaternion_angular_distance(prev_right_quat, curr_right_quat)
            )
            
            # 计算需要的步数
            displacement_steps = max(1, int(np.ceil(max_displacement / max_displacement_per_step)))
            rotation_steps = max(1, int(np.ceil(max_rotation / max_rotation_per_step)))
            num_steps = max(displacement_steps, rotation_steps)
            
            if num_steps <= 1:
                interpolated_actions.append(curr_action)
                delays.append(time_step)
            else:
                # 记录分解原因
                reason = "位移" if displacement_steps > rotation_steps else "旋转"
                logging.info(f"检测到高速运动: {reason}，分解为{num_steps}步")
                
                # 插值分解
                for step in range(1, num_steps + 1):
                    alpha = step / num_steps
                    
                    # 位置线性插值
                    interpolated_action = prev_action + alpha * (curr_action - prev_action)
                    
                    # 四元数SLERP插值
                    interpolated_action[3:7] = slerp_quaternion(prev_left_quat, curr_left_quat, alpha)
                    interpolated_action[10:14] = slerp_quaternion(prev_right_quat, curr_right_quat, alpha)
                    
                    interpolated_actions.append(interpolated_action)
                    delays.append(time_step)
        
        return interpolated_actions, delays

    # 预处理动作序列
    processed_actions = []
    for action in action_sequence:
        action = np.asarray(action, dtype=np.float32)
        processed_actions.append(env.expand_rdp_action(action))
    
    # 根据控制模式执行
    if hasattr(env, 'use_ee_control') and env.use_ee_control:
        # 末端控制模式：应用运动限制
        fps = 200
        processed_actions, delays = interpolate_actions_with_motion_limit(
            processed_actions, 
            max_displacement_per_step=0.5/fps,
            max_rotation_per_step=np.pi/fps,
            time_step=1/fps
        )
        
        # 执行动作序列
        for action, delay in zip(processed_actions, delays):
            obs, reward, done, info = env.step(action)
            # 可选：添加延迟控制执行速度
            # if delay > 0:
            #     time.sleep(delay)
    else:
        # 关节控制模式：直接执行
        for action in processed_actions:
            obs, reward, done, info = env.step(action)
    
    return obs, reward, done, info

# ===== 环境类 =====
class UNTEnv:
    """UNT环境类 - 重构版本"""
    
    def __init__(self, camera_names: List[str] = None, use_ee_control: bool = False):
        # 检查模块是否可用
        if RobotDds is None or RobotController is None or CosineCamera is None:
            raise RuntimeError("a2d_sdk模块未正确加载，无法初始化机器人组件")
        
        # 初始化机器人组件
        self.robot = RobotDds()#机器人读写
        self.robot_controller = RobotController()
        self.camera_names = camera_names or ["/camera/head_color"]
        self.camera_group = CosineCamera(self.camera_names)

        # 末端控制模式
        self.use_ee_control = use_ee_control
        self.joint2ee = None
        
        if self.use_ee_control:
            self._init_joint2ee()
    
    def _init_joint2ee(self):
        """初始化Joint2EE模块"""
        if not JOINT2EE_AVAILABLE or Joint2EE is None:
            raise RuntimeError("Joint2EE模块不可用，无法使用末端位置控制模式")
        
        # 检查URDF文件
        urdf_path = os.path.join('examples/unt/kinematics', 'data', 'A2D.urdf')
        if not os.path.exists(urdf_path):
            raise FileNotFoundError(f"URDF文件不存在: {urdf_path}")
        
        logging.info("正在初始化Joint2EE...")
        
        # 临时抑制PyBullet输出
        with self._suppress_pybullet_output():
            self.joint2ee = Joint2EE(urdf_path)
        
        logging.info("✓ Joint2EE初始化完成")
        self._cache_joint2ee_params()
    
    def _suppress_pybullet_output(self):
        """上下文管理器：抑制PyBullet输出"""
        class PyBulletSuppressor:
            def __enter__(self):
                self.old_vars = {}
                suppress_vars = {
                    'PYBULLET_DISABLE_LOGGING': '1',
                    'B3_DISABLE_LOGGING': '1', 
                    'BULLET_DISABLE_LOGGING': '1'
                }
                for key, value in suppress_vars.items():
                    self.old_vars[key] = os.environ.get(key)
                    os.environ[key] = value
                return self
            
            def __exit__(self, exc_type, exc_val, exc_tb):
                for key, old_value in self.old_vars.items():
                    if old_value is None:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = old_value
        
        return PyBulletSuppressor()

    def _limit_end_effector_pose(self, pose_dict, pose_name=""):
        """
        限制末端执行器位置，确保满足安全约束：
        - x > 0.25
        - (x^2+y^2)^0.5 > 0.3  
        - 1.2 > z > 0.7
        
        Args:
            pose_dict: 包含x,y,z,qx,qy,qz,qw的位姿字典
            pose_name: 位姿名称，用于日志
            
        Returns:
            修正后的位姿字典
        """
        import math
        
        x, y, z = pose_dict['x'], pose_dict['y'], pose_dict['z']
        original_x, original_y, original_z = x, y, z
        
        # 限制 x > 0.25
        if x <= 0.25:
            x = 0.25
            
        # 限制 (x^2+y^2)^0.5 > 0.3
        xy_distance = math.sqrt(x*x + y*y)
        if xy_distance <= 0.3:
            # 按比例缩放x和y到满足距离要求
            scale_factor = 0.3 / xy_distance
            x *= scale_factor
            y *= scale_factor
            
        # 限制 1.2 > z > 0.7
        if z <= 0.7:
            z = 0.7
        elif z >= 1.2:
            z = 1.2
            
        # 如果位置被修正，打印警告
        if abs(x - original_x) > 0.001 or abs(y - original_y) > 0.001 or abs(z - original_z) > 0.001:
            logging.warning(f"⚠️ {pose_name}位置被限制: "
                  f"({original_x:.3f}, {original_y:.3f}, {original_z:.3f}) -> "
                  f"({x:.3f}, {y:.3f}, {z:.3f})")
        
        # 返回修正后的位姿
        return {
            'x': x, 'y': y, 'z': z,
            'qx': pose_dict['qx'], 'qy': pose_dict['qy'], 
            'qz': pose_dict['qz'], 'qw': pose_dict['qw']
        }

    def _cache_joint2ee_params(self):
        """缓存Joint2EE相关参数以提高计算速度"""
        if self.joint2ee is None:
            return
        
        # 这里可以缓存一些经常使用的参数
        # 例如关节索引、关节名称等
        self._cached_left_joints = getattr(self.joint2ee, 'left_arm_joints', [])
        self._cached_right_joints = getattr(self.joint2ee, 'right_arm_joints', [])
        self._cached_left_ee = getattr(self.joint2ee, 'left_ee', '')
        self._cached_right_ee = getattr(self.joint2ee, 'right_ee', '')
        
        logging.info(f"缓存参数 - 左臂关节: {len(self._cached_left_joints)}, 右臂关节: {len(self._cached_right_joints)}")
        logging.info(f"缓存参数 - 左臂末端: {self._cached_left_ee}, 右臂末端: {self._cached_right_ee}")

    def reset(self):
        pass
    
    def __get_obs__(self):
        obs = {}
        #获取相机图像
        for camera_name in self.camera_names:
            camera_image, camera_img_ts = self.camera_group.get_latest_image(camera_name)
            if camera_image is not None:
                if "depth" in camera_name:
                    # 需要处理成act相应的格式（RGB）
                    # camera_image = camera_image.reshape(1280, 800, 1)
                    
                    # 深度处理：大于1000的设为1000
                    depth_image = np.clip(camera_image, 0, 1000)
                    
                    # 先归一化到0-1范围
                    depth_normalized = depth_image / 1000.0 * 255.0
                    
                    # 组合成3通道图像并裁剪到uint8范围
                    depth_3channel = np.stack([depth_normalized, depth_normalized, depth_normalized], axis=-1)
                    camera_image = np.clip(depth_3channel, 0, 255).astype(np.uint8).squeeze()
                    
                    # resize到320x240
                    # cv2.imwrite(f"{self.save_root}/{camera_name}_{camera_img_ts}_{i}.png", camera_image)
                else:
                    camera_image = Image.fromarray(camera_image)

            else:
                raise RuntimeError(f"{camera_name} 图像为空，__get_obs__ 无法构造有效观测")
            obs[camera_name] = np.array(camera_image)
        
        #获取机器人状态
        current_effector = np.asarray(self.robot.hand_joint_states()[0], dtype=np.float32)
        current_left_effector = current_effector[:6] # 左手灵巧手6维
        current_right_effector = current_effector[6:] # 右手灵巧手6维
        joint = self.robot.arm_joint_states()[0]
        head = np.array(self.robot.head_joint_states()[0]) * (np.pi / 180)  # obot.head_joint_states()是角度，需要转为弧度
        waist = [
            self.robot.waist_joint_states()[0][0],  # 获得是弧度，注意，不用再转了弧度了
            self.robot.waist_joint_states()[0][1],  # robot.waist_joint_states()是米，需要转为CM
        ]
        wrench = _flatten_wrench(self.robot.hand_force_states(), "robot.hand_force_states") # TODO: wujianxiong:  六位力数据在这里拿到！
        left_grip = _extract_gripper_scalar(current_left_effector, "左手")
        right_grip = _extract_gripper_scalar(current_right_effector, "右手")
        
        # 如果使用末端位置控制模式，需要将关节角度转换为末端位置和姿态
        if self.use_ee_control and self.joint2ee is not None:
            # 准备关节数据：[pitch, lift, left_arm_7joints, right_arm_7joints]
            # waist: [pitch, lift]，joint: [left_arm_7joints, right_arm_7joints]
            joint_positions = np.concatenate([waist, joint])  # 2 + 14 = 16维
            joint_positions = joint_positions.reshape(1, -1)  # 添加batch维度
            
            # 计算末端位置和姿态
            left_pos, left_ori, right_pos, right_ori = self.joint2ee.compute_forward_kinematics(joint_positions)
            
            # 提取完整的位置和姿态信息
            left_ee_pose = np.concatenate([left_pos[0], left_ori[0]])  # [x,y,z,qx,qy,qz,qw] = 7维
            right_ee_pose = np.concatenate([right_pos[0], right_ori[0]])  # [x,y,z,qx,qy,qz,qw] = 7维
            
            # RDP 训练输入是 16 维：左臂 [位置3+四元数4+夹爪1] + 右臂 [位置3+四元数4+夹爪1]
            states_value = np.hstack(
                [left_ee_pose, left_grip, right_ee_pose, right_grip]
            ).astype(np.float32)
        else:
            raise RuntimeError("RDP 推理要求 use_ee_control=True，以保证 state/action 与训练数据一致。")
        
        obs['observation/state'] = states_value 
        obs['observation/wrench'] = wrench.reshape(-1).astype(np.float32)
        # TODO: wujianxiong: 两个字段：·obs['observation/state'] 16维！；·obs['observation/wrench'] 6x2维！
        _validate_rdp_observation(obs, required_cameras=self.camera_names)

        return obs

    def expand_rdp_action(self, action: np.ndarray) -> np.ndarray:
        """将 RDP 16 维动作恢复成机器人底层执行动作。"""
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        if action.shape[0] == 32:
            return action
        if action.shape[0] != RDP_ACTION_DIM:
            raise ValueError(f"RDP 动作维度错误，期望 {RDP_ACTION_DIM} 或 32，实际为 {action.shape[0]}")

        current_effector = np.asarray(self.robot.hand_joint_states()[0], dtype=np.float32)
        current_left_effector = current_effector[:6]
        current_right_effector = current_effector[6:]
        current_head = np.array(self.robot.head_joint_states()[0], dtype=np.float32) * (np.pi / 180)
        current_waist = np.array(self.robot.waist_joint_states()[0], dtype=np.float32)
        current_wheel = np.zeros(2, dtype=np.float32)

        left_pose = action[:7]
        left_grip = action[7]
        right_pose = action[8:15]
        right_grip = action[15]

        left_effector = _build_hand_command_from_grip(left_grip, current_left_effector, "左手")
        right_effector = _build_hand_command_from_grip(right_grip, current_right_effector, "右手")

        return np.concatenate([
            left_pose,
            right_pose,
            left_effector,
            right_effector,
            current_head,
            current_waist,
            current_wheel,
        ]).astype(np.float32)

    def set_init_state(self, initial_states):
        #把机器人放到episode初始状态
        initial_states = np.asarray(initial_states, dtype=np.float32).reshape(-1)
        if initial_states.shape[0] != RDP_STATE_DIM:
            raise ValueError(f"初始 state 维度错误，期望 {RDP_STATE_DIM}，实际为 {initial_states.shape[0]}")

        if not self.use_ee_control:
            raise RuntimeError("RDP 推理要求 use_ee_control=True，初始化也必须使用末端位姿。")

        left_ee_pose = initial_states[:7]
        left_grip = initial_states[7]
        right_ee_pose = initial_states[8:15]
        right_grip = initial_states[15]

        current_effector = np.asarray(self.robot.hand_joint_states()[0], dtype=np.float32)
        left_effector = _build_hand_command_from_grip(left_grip, current_effector[:6], "左手")
        right_effector = _build_hand_command_from_grip(right_grip, current_effector[6:], "右手")

        self.robot.move_hand((left_effector.tolist() + right_effector.tolist()))
        time.sleep(0.5)

        for i in range(10):
            self.robot_controller.set_end_effector_pose_control(
                lifetime=0.1,
                control_group=['left_arm', 'right_arm'],
                left_pose=self._limit_end_effector_pose({'x': left_ee_pose[0], 'y': left_ee_pose[1], 'z': left_ee_pose[2], 'qx': left_ee_pose[3], 'qy': left_ee_pose[4], 'qz': left_ee_pose[5], 'qw': left_ee_pose[6]}, "初始左臂末端"),
                right_pose=self._limit_end_effector_pose({'x': right_ee_pose[0], 'y': right_ee_pose[1], 'z': right_ee_pose[2], 'qx': right_ee_pose[3], 'qy': right_ee_pose[4], 'qz': right_ee_pose[5], 'qw': right_ee_pose[6]}, "初始右臂末端"),
            )
            time.sleep(0.1)

        time.sleep(2)  # 等待机器人到达初始位置
        logging.info("初始状态设置完成（RDP 16维 state）")
        return self.__get_obs__(), None, None, None

    def step(self, action):
        #动作执行核心
        if self.use_ee_control:
            # 末端位置控制模式：action前14维是左右手末端位置（左手7维 + 右手7维）
            left_ee_pose, right_ee_pose, left_effector, right_effector, head, waist, wheel = action[:7], action[7:14], action[14:20], action[20:26], action[26:28], action[28:30], action[30:32]
            
            waist[1] *= 100  # a2d_sdk内会把弧度转为角度，作为后续的控制； lift的控制是cm，因此需要*100
            
            # 使用末端位置控制
            # left_ee_pose和right_ee_pose各包含7个值：[x, y, z, qx, qy, qz, qw]
            # 正确的调用方式：分别传递左右手位姿
            self.robot_controller.set_end_effector_pose_control(
                lifetime=0.5,
                control_group=['left_arm', 'right_arm'],
                left_pose=self._limit_end_effector_pose({'x': left_ee_pose[0], 'y': left_ee_pose[1], 'z': left_ee_pose[2], 'qx': left_ee_pose[3], 'qy': left_ee_pose[4], 'qz': left_ee_pose[5], 'qw': left_ee_pose[6]}, "末端左臂"),
                right_pose=self._limit_end_effector_pose({'x': right_ee_pose[0], 'y': right_ee_pose[1], 'z': right_ee_pose[2], 'qx': right_ee_pose[3], 'qy': right_ee_pose[4], 'qz': right_ee_pose[5], 'qw': right_ee_pose[6]}, "末端右臂"),
            )
        else:
            # 原始关节控制模式
            joint_positions, left_effector, right_effector, head, waist, wheel = action[:14], action[14:20], action[20:26], action[26:28], action[28:30], action[30:32]  

            waist[1] *= 100  # a2d_sdk内会把弧度转为角度，作为后续的控制； lift的控制是cm，因此需要*100
            self.robot.move_arm(joint_positions.tolist())
        
        # 头部和腰部控制（两种模式都需要）
        if len(waist) > 0 and len(head) > 0:
            # time.sleep(0.005) 
            self.robot.move_head_and_waist(head.tolist(), waist.tolist())
    
        # 手部控制（两种模式都需要）
        left_effector_command = left_effector.tolist()
        right_effector_command = right_effector.tolist()
        
        # 对右手效应器命令进行条件限制
        # 0号索引：如果大于2.0就设置为3.84
        # 检查右手效应器命令的第一个值和后续值
        # if right_effector_command[0] > 3.5 or np.any(np.array(right_effector_command[1:5]) < 1.0):
        #     # 设置为完全打开状态
        #     right_effector_command[0] = 3.9
        #     right_effector_command[1:5] = [0.1] * 4
        # elif right_effector_command[0] < 2.0 or np.any(np.array(right_effector_command[1:5]) > 3.0):
        #     # 设置为完全闭合状态
        #     right_effector_command[0] = 1.69
        #     right_effector_command[1:5] = [3.4] * 4
        # 1~4号索引：如果小于0.14就设置为0.122
        # for i in range(1, 5):
        #     if i < len(right_effector_command) and right_effector_command[i] < 3.0:
        #         right_effector_command[i] = 0.1
        #     elif i < len(right_effector_command) and right_effector_command[i] > 3.0:
        #         right_effector_command[i] = 3.4
        effector_command = left_effector_command + right_effector_command

        self.robot.move_hand(effector_command)

        # 轮子控制（两种模式都需要）
        self.robot.move_wheel(wheel[0], wheel[1])

        return self.__get_obs__(), None, None, None
    
    def cleanup(self):
        """清理资源"""
        if self.joint2ee is not None:
            try:
                self.joint2ee.cleanup()
                logging.info("✓ Joint2EE资源已清理")
            except Exception as e:
                logging.warning(f"警告: 清理Joint2EE资源时出错: {e}")
    
    def close(self):
        """关闭环境，清理资源"""
        self.cleanup()
    
    def __del__(self):
        """析构函数，确保资源被正确清理"""
        self.cleanup()

# ===== 虚拟环境类 =====
class VENV():
    """虚拟环境类，用于数据回放"""
    def __init__(self):
        self.frame_id = 0
        self.data = []

    def set_h5(self, raw_datasets_chunk):
        self.data = raw_datasets_chunk

    def reset(self):
        self.frame_id = 0
        
    def close(self):
        pass
        
    def __get_obs__(self):
        # 直接返回当前帧观测；__get_obs__ 不应有推进时间步的副作用
        obs = {}
        obs["/camera/head_color"] = self.data[self.frame_id]['top_head']
        obs["/camera/hand_left_color"] = self.data[self.frame_id]['hand_left']
        obs["/camera/hand_right_color"] = self.data[self.frame_id]['hand_right']
        obs['observation/state'] = self.data[self.frame_id]['state']
        obs['observation/wrench'] = self.data[self.frame_id]['wrench']
        _validate_rdp_observation(obs, required_cameras=RAW_CAMERA_NAMES)
        return obs

    def set_init_state(self, action):
        return self.__get_obs__(), None, None, None
    
    def step(self, action):
        time.sleep(0.017)  # 1.0/30  实际机器人运动时间15-20ms
        if self.data:
            self.frame_id = min(self.frame_id + 1, len(self.data) - 1)
        return self.__get_obs__(), None, None, None

# ===== 数据处理函数 =====
def load_local_dataset(episode_id: int, src_path: str, use_ee_control: bool = False) -> list | None:
    """Load local dataset and return a dict with observations and actions
    
    Args:
        episode_id: 数据集ID
        src_path: 数据源路径
        use_ee_control: 是否使用末端位置控制模式
    从h5文件中读取数据
    """
    def load_imgs(root_dir: str, camera_name: str):
        """加载图像数据"""
        cam_path = Path(root_dir)
        all_imgs = list(cam_path.glob(f"*/{camera_name}*"))
        # 提取路径中数字部分进行排序
        def extract_number(path):
            flag = cam_path.name
            match = re.search(fr'/{re.escape(flag)}/(\d+)/', str(path))
            return int(match.group(1)) if match else -1
        # 排序
        all_imgs = sorted(all_imgs, key=extract_number)
        return [np.array(Image.open(f))for f in all_imgs]

    ob_dir = Path(src_path) / f"{episode_id}/camera"
    proprio_dir = Path(src_path) / f"{episode_id}"
    file_path = proprio_dir / 'aligned_ee.h5'
    # 检查文件是否存在并尝试读取
    if os.path.exists(file_path):
        logging.info(f"正在读取数据文件: {file_path}")
        with h5py.File(file_path, 'r') as f:
            # 递归读取 HDF5 文件中的所有数据集和组
            state_joint = np.array(f["state/joint/position"])[:, :]   # 14 :4   (0:7) (7:14)
            
            # 读取末端位姿数据（如果存在）
            try:
                state_end_position = np.array(f["state/end/position"])[:, :]  # 6维：left_xyz + right_xyz
                state_end_orientation = np.array(f["state/end/orientation"])[:, :]  # 8维：left_quat + right_quat
                
                # 组合成所需格式：[left_xyz, left_qxqyqzqw, right_xyz, right_qxqyqzqw] = 14维
                left_pos = state_end_position[:, :3]  # 左手位置 (N, 3)
                right_pos = state_end_position[:, 3:6]  # 右手位置 (N, 3)
                left_quat = state_end_orientation[:, :4]  # 左手四元数 (N, 4) 
                right_quat = state_end_orientation[:, 4:8]  # 右手四元数 (N, 4)
                
                # 组合成14维：[left_xyz(3), left_qxqyqzqw(4), right_xyz(3), right_qxqyqzqw(4)]
                state_ee_pose = np.hstack([left_pos, left_quat, right_pos, right_quat])  # (N, 14)
                
                logging.info(f"✓ 末端位姿数据读取成功: {state_ee_pose.shape}")
                logging.info(f"✓ 右手位置数据: {right_pos.shape}, 右手姿态数据: {right_quat.shape}")
            except KeyError as e:
                logging.warning(f"⚠ 未找到末端位姿数据，将使用关节数据")
                state_ee_pose = None
            
            state_left_grip = _collapse_gripper_signal(np.array(f["state/left_effector/position"]), "state/left_effector/position")
            state_right_grip = _collapse_gripper_signal(np.array(f["state/right_effector/position"]), "state/right_effector/position")
            state_wrench = _flatten_wrench(np.array(f["state/end/wrench"]), "state/end/wrench")
            
            action_joint = np.array(f["action/joint/position"])[:, :] # 14
            
            # 读取动作末端位姿数据（如果存在）
            try:
                action_end_position = np.array(f["action/end/position"])[:, :]  # 6维：left_xyz + right_xyz
                action_end_orientation = np.array(f["action/end/orientation"])[:, :]  # 8维：left_quat + right_quat
                
                # 组合成所需格式：[left_xyz, left_qxqyqzqw, right_xyz, right_qxqyqzqw] = 14维
                left_pos_action = action_end_position[:, :3]  # 左手位置 (N, 3)
                right_pos_action = action_end_position[:, 3:6]  # 右手位置 (N, 3)
                left_quat_action = action_end_orientation[:, :4]  # 左手四元数 (N, 4)
                right_quat_action = action_end_orientation[:, 4:8]  # 右手四元数 (N, 4)
                
                # 组合成14维：[left_xyz(3), left_qxqyqzqw(4), right_xyz(3), right_qxqyqzqw(4)]
                action_ee_pose = np.hstack([left_pos_action, left_quat_action, right_pos_action, right_quat_action])  # (N, 14)
                
                logging.info(f"✓ 动作末端位姿数据读取成功: {action_ee_pose.shape}")
            except KeyError as e:
                logging.warning(f"⚠ 未找到动作末端位姿数据，将从state数据构建")
                action_ee_pose = None
            
            action_left_grip = _collapse_gripper_signal(np.array(f["action/left_effector/position"]), "action/left_effector/position")
            action_right_grip = _collapse_gripper_signal(np.array(f["action/right_effector/position"]), "action/right_effector/position")
    else:
        logging.error(f"⚠ 数据文件不存在: {file_path}")
        exit()
    
    if not use_ee_control or state_ee_pose is None:
        raise RuntimeError("RDP 推理数据必须使用末端位姿 aligned_ee.h5，且 use_ee_control=True。")

    logging.info("使用 RDP 训练格式构建状态与动作")
    states_value = np.hstack(
        [state_ee_pose[:, :7], state_left_grip, state_ee_pose[:, 7:], state_right_grip]
    ).astype(np.float32)  # N*16
    
    if action_ee_pose is not None:
        logging.info("使用现有的末端位姿动作数据")
        action_value = np.hstack(
            [action_ee_pose[:, :7], action_left_grip, action_ee_pose[:, 7:], action_right_grip]
        ).astype(np.float32)  # N*16
    else:
        logging.warning("⚠ 未找到 action 末端位姿数据，回退为使用 state 末端位姿构建 replay 动作")
        action_value = np.hstack(
            [state_ee_pose[:, :7], state_left_grip, state_ee_pose[:, 7:], state_right_grip]
        ).astype(np.float32)

    top_head = load_imgs(ob_dir, HEAD_COLOR)
    hand_left = load_imgs(ob_dir, HAND_LEFT_COLOR)
    hand_right = load_imgs(ob_dir, HAND_RIGHT_COLOR)
    frames = [
        {
            "top_head": top_head[i],
            "hand_left": hand_left[i],
            "hand_right": hand_right[i],
            "state": states_value[i],
            "action": action_value[i],
            "wrench": state_wrench[i],
        }
        for i in range(min(len(action_value), len(states_value), len(state_wrench), len(top_head), len(hand_left), len(hand_right)))
    ]

    return frames

# ===== 主评估函数 =====
def eval_unt(args: Args) -> None:
    """主评估函数 - 重构版本"""
    # 初始化配置（包含日志配置）
    camera_names, camera_sizes = setup_evaluation(args)
    
    # 现在可以安全地使用logging
    logging.info("🚀 开始执行UNT评估任务")
    logging.info(f"📋 配置参数: policy={args.policy}, use_ee_control={args.use_ee_control}, is_replay={args.is_replay}")
    
    # 创建环境
    env = create_environment(args, camera_names)
    
    # 创建客户端（如果需要）
    client = create_client(args) if not args.is_replay else None
    
    # 执行评估
    run_evaluation(args, env, client, camera_sizes)
    
    # 清理资源
    cleanup_resources(env)
    
from typing import Tuple, List, Dict
import os
import sys
import logging
import pathlib
import numpy as np

def setup_evaluation(args) -> Tuple[List[str], Dict]:
    """设置评估环境"""
    # 验证必选项
    if not args.unt_task_dir:
        raise ValueError("unt_task_dir 是必选项，请指定数据目录路径")
    
    if not os.path.exists(args.unt_task_dir):
        raise FileNotFoundError(f"数据目录不存在: {args.unt_task_dir}")
    
    # 配置相机：环境使用原始相机名，推理时再映射到训练使用的 top_head/hand_left/hand_right
    camera_names = list(RAW_CAMERA_NAMES)
    camera_sizes = dict(CAMERA_RESIZE_SHAPES)
    
    # 设置日志
    os.makedirs(os.path.dirname(args.log_file_path), exist_ok=True)
    
    # 配置日志同时输出到文件和控制台
    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(args.log_file_path, mode='w'),
            logging.StreamHandler(sys.stdout)
        ]
    )
    
    # 设置随机种子
    np.random.seed(args.seed)
    
    # 创建输出目录
    pathlib.Path(args.video_out_path).mkdir(parents=True, exist_ok=True)
    
    # 日志输出
    logging.info("✓ 日志系统初始化完成")
    logging.info(f"✓ 数据目录: {args.unt_task_dir}")
    logging.info(f"✓ 任务ID: {args.jobid_episodeid}")
    
    logging.info(f"✓ 相机配置: 固定为 unt_fold 训练状态, 相机数量: {len(camera_names)}")
    for name in camera_names:
        size = camera_sizes.get(name)
        logging.info(f"  - {name}: 分辨率 {size[1]}x{size[0]}")

    return camera_names, camera_sizes
# def setup_evaluation(args: Args) -> Tuple[List[str], Dict]:
#     """设置评估环境"""
#     # 验证必选项
#     if not args.unt_task_dir:
#         raise ValueError("unt_task_dir 是必选项，请指定数据目录路径")
    
#     if not os.path.exists(args.unt_task_dir):
#         raise FileNotFoundError(f"数据目录不存在: {args.unt_task_dir}")
    
#     # 配置相机
#     camera_names, camera_sizes = get_dynamic_camera_config(
#         use_left_arm=args.use_left_arm,
#         use_depth_camera=args.use_depth_camera,
#         policy=args.policy
#     )
    
#     # 设置日志
#     os.makedirs(os.path.dirname(args.log_file_path), exist_ok=True)
    
#     # 配置日志同时输出到文件和控制台
#     # 清除现有的handlers
#     root_logger = logging.getLogger()
#     root_logger.handlers.clear()
    
#     # 重新配置日志
#     logging.basicConfig(
#         level=logging.INFO,
#         format='%(asctime)s - %(levelname)s - %(message)s',
#         handlers=[
#             logging.FileHandler(args.log_file_path, mode='w'),
#             logging.StreamHandler(sys.stdout)
#         ]
#     )
    
#     # 设置随机种子
#     np.random.seed(args.seed)
    
#     # 创建输出目录
#     pathlib.Path(args.video_out_path).mkdir(parents=True, exist_ok=True)
    
#     # 测试日志配置
#     logging.info("✓ 日志系统初始化完成")
#     logging.info(f"✓ 数据目录: {args.unt_task_dir}")
#     logging.info(f"✓ 任务ID: {args.jobid_episodeid}")
    
#     logging.info(f"✓ 相机配置: Policy: {args.policy}, 相机数量: {len(camera_names)}")
#     for name in camera_names:
#         size = camera_sizes.get(name, "未知尺寸")
#         logging.info(f"  - {name}: {size}")

#     return camera_names, camera_sizes

def create_environment(args: Args, camera_names: List[str]):
    """创建环境"""
    if args.use_venv:
        return VENV()
    else:
        return UNTEnv(
            camera_names=camera_names,
            use_ee_control=args.use_ee_control
        )

def create_client(args: Args):
    """创建客户端"""
    if args.is_replay:
        return None
    
    return _websocket_client_policy.WebsocketClientPolicy(
        args.host, 
        args.port, 
    )

def run_evaluation(args: Args, env, client, camera_sizes) -> Tuple[int, int]:
    # 获取任务数据
    task_path = args.unt_task_dir
    subdir = args.jobid_episodeid
    
    logging.info(f"📁 加载数据: {task_path}/{subdir}")
    
    # 加载数据
    raw_datasets_chunk = load_local_dataset(
        subdir, 
        src_path=task_path, 
        use_ee_control=args.use_ee_control, 
    )
    
    logging.info(f"✓ 数据加载完成，共{len(raw_datasets_chunk)}帧")
    
    if args.use_venv:
        env.set_h5(raw_datasets_chunk)
        logging.info("✓ 虚拟环境数据设置完成")
    
    # 初始化环境
    logging.info("🔄 初始化环境...")
    env.reset()
    obs = env.__get_obs__()
    _validate_rdp_observation(obs, required_cameras=RAW_CAMERA_NAMES)
    action_mask = np.ones(RDP_ACTION_DIM, dtype=np.float32) # TODO: wujianxiong: step1：这个一定要debug成功！！！
    
    # 设置初始状态
    logging.info("🔄 设置初始状态...")
    initial_states = raw_datasets_chunk[0]
    # TODO: wujianxiong: 这里是复位，要小心！这里先不要跑！！！！
    env.set_init_state(initial_states['state'])
    obs = env.__get_obs__()
    _validate_rdp_observation(obs, required_cameras=RAW_CAMERA_NAMES)
    
    # 保存固定状态向量
    fixed_state_vector = np.zeros(RDP_STATE_DIM, dtype=np.float32)
    current_obs_state = obs["observation/state"]
    copy_length = min(RDP_STATE_DIM, len(current_obs_state))
    fixed_state_vector[:copy_length] = current_obs_state[:copy_length]
    logging.info(f"固定状态向量已保存: {fixed_state_vector.shape}")

    # 预处理replay动作数据
    replay_actions = None
    if args.is_replay:
        replay_actions = preprocess_replay_actions(raw_datasets_chunk)
    
    # 执行episode
    logging.info("🎬 开始执行episode...")
    execute_episode(
        args, env, client, replay_actions,
        action_mask, fixed_state_vector, camera_sizes
    )
    
    logging.info(f"✅ Episode执行完成")
    
    return 

def preprocess_replay_actions(raw_datasets_chunk: List[Dict]) -> List[np.ndarray]:
    """预处理replay动作数据"""
    logging.info("🔄 预处理replay模式动作数据...")
    replay_actions = []
    for i, frame_data in enumerate(raw_datasets_chunk):
        if "action" in frame_data:
            replay_actions.append(frame_data["action"])
        else:
            logging.warning(f"第{i}帧缺少action数据")
    logging.info(f"✓ 预处理完成，共加载{len(replay_actions)}帧动作数据")
    return replay_actions

def execute_episode(args: Args, env, client, replay_actions, action_mask, fixed_state_vector, camera_sizes) -> Tuple[int, int]:
    """并行执行episode：模型推理与动作执行并行
    观测 -> 推理 -> 执行
    观测：获取当前状态
    推理：根据状态和任务构建观测数据，调用模型推理
    执行：根据推理结果执行动作
    """
    t = 0
    replay_images = []
    action_plan = collections.deque()
    
    # 设置最大步数
    if args.is_replay:
        actual_max_steps = min(args.max_steps, (len(replay_actions)//args.replan_steps-1)*args.replan_steps)
        logging.info(f"🔄 Replay模式: 动作序列长度为{len(replay_actions)}，实际执行步数为{actual_max_steps}")
    else:
        actual_max_steps = args.max_steps
        logging.info(f"🔄 推理模式: 最大执行步数为{actual_max_steps}")
    
    # 初始化obs，避免UnboundLocalError
    obs = env.__get_obs__()
    #会把原始相机图像映射成模型输入字典中的 key
    # recorder = USBCameraRecorder(auto_find_camera=True, output_dir="./")
    # camera_info = recorder.get_camera_info()
    # logging.info(f"当前相机信息: {camera_info}")
    # recorder.start_recording()

    logging.info(f"🎯 开始执行，目标步数: {actual_max_steps}")
    
    try:
        while t < actual_max_steps:
            # 每100步打印一次进度
            # if t % 100 == 0 and t > 0:
            logging.info(f"📊 执行进度: {t}/{actual_max_steps} ({t/actual_max_steps*100:.1f}%)")
            
            # 动态处理相机数据
            processed_cameras = {}
            
            # 处理三路 RGB，相机 key 必须和 unt_fold 训练配置保持一致
            if "/camera/head_color" in obs:
                img = np.ascontiguousarray(obs["/camera/head_color"])
                img = image_tools.convert_to_uint8(_resize_if_needed(img, camera_sizes["/camera/head_color"]))
                processed_cameras["top_head"] = img
                replay_images.append(img)  # 保存用于重播视频

            if "/camera/hand_left_color" in obs:
                hand_left_color = np.ascontiguousarray(obs["/camera/hand_left_color"])
                hand_left_color = image_tools.convert_to_uint8(_resize_if_needed(hand_left_color, camera_sizes["/camera/hand_left_color"]))
                processed_cameras["hand_left"] = hand_left_color
            
            if "/camera/hand_right_color" in obs:
                hand_right_color = np.ascontiguousarray(obs["/camera/hand_right_color"])
                hand_right_color = image_tools.convert_to_uint8(_resize_if_needed(hand_right_color, camera_sizes["/camera/hand_right_color"]))
                processed_cameras["hand_right"] = hand_right_color
            
            # 处理深度相机（如果存在且启用）
            if args.use_depth_camera and "/camera/head_depth" in obs:
                deep_img = np.ascontiguousarray(obs["/camera/head_depth"])
                deep_img = image_tools.convert_to_uint8(
                    cv2.resize(deep_img, camera_sizes["/camera/head_depth"], interpolation=cv2.INTER_AREA)
                )
                processed_cameras["observation/head_depth"] = deep_img

            if not action_plan:
                # Finished executing previous action chunk -- compute new chunk
                # 关节控制模式：前14维是关节角度
                # action_mask[7:14] = 1.0   # 冻结右手关节（原有逻辑）
                # action_mask[20:26] = 1.0  # 冻结右手爪子
                action_mask[:] = 1.0  # 均使用模型推理
                if not args.is_replay:
                    # 模型推理模式：构建观测数据并调用推理
                    element = {
                        "state": obs["observation/state"],
                        "wrench": obs["observation/wrench"],
                    }
                    # 添加所有处理过的相机数据
                    element.update(processed_cameras)
                    
                    # 仅在第一次打印相机信息
                    if t == 0:
                        logging.info(f"✓ 构建观测数据，包含相机: {list(processed_cameras.keys())}")

                    # Query model to get action
                    infer_start_time = time.time()
                    action_chunk = client.infer(element) # TODO: wujianxiong: step2：这个一定要debug成功！！！
                    infer_end_time = time.time()
                    policy_timing = action_chunk.get('policy_timing', {}) if isinstance(action_chunk, dict) else {}
                    infer_ms = policy_timing.get('infer_ms')
                    if infer_ms is not None:
                        logging.info(f"步骤 {t}: 推理时间:{infer_ms * 1e-3:.3f}秒，总延迟: {infer_end_time - infer_start_time:.3f}秒")
                    else:
                        logging.info(f"步骤 {t}: 总推理延迟: {infer_end_time - infer_start_time:.3f}秒")
                    action_sequence = _normalize_inference_actions(action_chunk)
                else:
                    # Replay模式：直接从预处理的动作数据中获取
                    if t % 100 == 0:
                        logging.info(f"步骤 {t}: Replay模式，从预处理数据中获取动作")
                    action_sequence = get_action_from_replay(replay_actions, t, args.replan_steps) # TODO: wujianxiong: 这一段忽略！！！
                action_plan.extend(action_sequence[:args.replan_steps])
                t += args.replan_steps

            # 执行动作
            if action_plan:
                current_actions = [action_plan.popleft()]  #  for _ in range(min(args.replan_steps, len(action_plan)))
                logging.info(f"🎬 开始执行动作，剩余动作计划: {len(action_plan)}")
                try:
                    start_action_time = time.time()
                    obs, reward, done, info = execute_action_sequence(env, current_actions, action_mask, fixed_state_vector) # TODO: wujianxiong: 这里先不能跑！！！！execute_action_sequence
                    action_end_time = time.time()
                    # time.sleep(1.0/30 - (action_end_time - start_action_time))
                    logging.info(f"✅ 动作执行完成，奖励: {reward}，执行时间15-20ms: {action_end_time - start_action_time:.3f}秒")
                except Exception as e:
                    logging.error(f"❌ 动作执行失败: {e}")
                    exit()

            # 在replay模式中，如果数据执行完毕，标记为成功
            if args.is_replay and t >= len(replay_actions):
                logging.info(f"🎉 Replay模式执行完毕！成功重播了{len(replay_actions)}帧动作数据")
                done = True
                break
            else:
                done = False

    except KeyboardInterrupt:
        logging.info("⚠️ 检测到用户中断信号 (Ctrl+C)，正在优雅地停止...")
        logging.info("🔄 正在停止录制和清理资源...")
    except Exception as e:
        logging.error(f"❌ 执行过程中发生错误: {e}")
        logging.info("🔄 正在清理资源...")
    finally:
        # 确保在任何情况下都停止录制并保存视频
        try:
            # Save a replay video of the episode
            task_segment = TASK_NAME.replace(" ", "_")
            # 生成时间戳字符串
            timestamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())
            # output_file = recorder.stop_recording()
            # logging.info(f"视频已保存到: {output_file}")
            
            if replay_images:  # 只有在有图像数据时才保存视频
                imageio.mimwrite(
                    pathlib.Path(args.video_out_path) / f"rollout_{task_segment}_{timestamp}.mp4",
                    [np.asarray(x) for x in replay_images],
                    fps=10,
                )
                logging.info(f"✅ 重播视频已保存到: {pathlib.Path(args.video_out_path) / f'rollout_{task_segment}_{timestamp}.mp4'}")
            else:
                logging.warning("⚠️ 没有图像数据，跳过视频保存")
                
        except Exception as e:
            logging.error(f"❌ 保存视频时发生错误: {e}")

    # Log current results
    logging.info(f"Success: {done if 'done' in locals() else 'Unknown'}")

    return

def cleanup_resources(env):
    """清理资源"""
    if hasattr(env, 'cleanup'):
        env.cleanup()
    env.close()


# ===== 主程序入口 =====
if __name__ == "__main__":
    tyro.cli(eval_unt)
