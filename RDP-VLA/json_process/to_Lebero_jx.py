"""
数据格式转换脚本：将本地数据转换为 LeRobot 格式

This project is built upon the open-source project 🤗 LeRobot: https://github.com/huggingface/lerobot 
We are grateful to the LeRobot team for their outstanding work and their contributions to the community. 
If you find this project useful, please also consider supporting and exploring LeRobot. 

输入数据结构：
── 210 (task id)
    ├── 228
    |---|---4177 (jobid_episodeid)
    |---|---4185 (jobid_episodeid)
    |---|---4201 (jobid_episodeid)
    |---|---4212 (jobid_episodeid)
    |---|---4375 (jobid_episodeid)


功能说明：
1. 读取已对齐的 H5 数据文件（包含关节角度、末端位姿等）
2. 加载对应的图像数据（头部、左手、右手相机）
3. 转换为 LeRobot 标准格式
4. 支持多线程并行处理
5. 自动内存管理和进度监控_


新增:
1. 基于夹爪开合， 记录提篮放置的位置(actual-placement-target)
2. 基于二维码检测，记录提篮放置的位置(ideal-placement-target)
"""

import os
os.environ["HF_LEROBOT_HOME"] = "/mnt/nas/yili/data/lerobot/"
import re
import cv2
# 必须在 import h5py 之前设置
os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"
import h5py
import json
import shutil
import glob
import argparse
import numpy as np
from PIL import Image
from PIL import Image
from tqdm import tqdm
from pathlib import Path
import threading
import queue
import time
import psutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock

#from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME
#from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
# 替换原来的 common 导入
try:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    # 新版本中常量可能被移动到了 constants 或直接不再导出
    from lerobot.common.constants import HF_LEROBOT_HOME 
except (ImportError, ModuleNotFoundError):
    # 如果上面还报 common 错，直接用下面的保底方案
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    # 直接手动定义，因为你脚本开头已经设置了环境变量
    HF_LEROBOT_HOME = Path(os.environ.get("HF_LEROBOT_HOME", "/mnt/nas/yili/data/lerobot/"))
import tyro

import sys
# ==================== 常量定义 ====================

######## 输入输出定义 ########
#数据集路径
SRC_PATH = "/mnt/nas/yili/RDP-VLA/data"
# 标签路径
LABEL_PATH = "/mnt/nas/yili/RDP-VLA/data/2387/wujianxiong_approved.json"
# 任务ID和作业ID
TASK_ID_JOB_ID = ["2387-3355"]
# repo_name: 输出名称
REPO_NAME = "unt/Pull"


# 输出路径配置
OUTPUT_PATH = HF_LEROBOT_HOME   
print(f"HF_LEROBOT_HOME: {HF_LEROBOT_HOME}")

# 视频帧率
VIDEO_FPS = 30.0

# 视频最大可用帧数
VIDEO_MAX_LENGTH = 1500

# 相机名称定义
HEAD_COLOR = "head_color"
HAND_LEFT_COLOR = "hand_left_color"
HAND_RIGHT_COLOR = "hand_right_color"

######## 标签定义 ########

# 起始位置
START_FRAME_Filter = \
"""
start_frame = None
for i in range(len(case['label_info']['action_config'])):
    if case['label_info']['action_config'][i]['action_text'] == "手指甲盖到达提篮上表面":
        start_frame = case['label_info']['action_config'][i]['start_frame']
"""   

# 结束位置
END_FRAME_Filter = \
"""
end_frame = None
for i in range(len(case['label_info']['action_config'])):
    if case['label_info']['action_config'][i]['action_text'] == "抠起提篮把手并提起提篮":
        end_frame = case['label_info']['action_config'][i]['end_frame']
""" 

# 选中依据
TASK_SELECT_Filter = \
"""
selected = False
if case['usability_score'] != 3: # 剔除采集质量差的数据
    selected = True
"""

# 任务描述（可根据实际任务修改）
TASK_NAME = 'Pick up the blackboard eraser on the cart'


######## 其他定义 ########
# 跳帧步长
SKIP_STEP = 1
# 并行线程数
# NUM_THREADS = 6
NUM_THREADS = 8

######## 零动过滤阈值定义 ########
START_VEL_THRES: float = 0.005  # m/s
END_VEL_THRES: float = 0.01  # m/s

####### 二维码计算定义 ########
sys.path.append("/mnt/data/wujianxiong/project/openpi/examples/unt/utils/DMP_dyn_cart_pick")
from dmp_tools.utils import TrajLib, TrajLibKnn, DrawTraj, DMPwithSupportSet
from dmp_tools.mk_trajlib import ComputeHead2Base, QRDet

class ImgFeatDet:
    """
    检测图像的特征码, 对于提篮放置，特征码由右手位置、提篮二维码位置、仿真平台二维码位置构成，为一个21维的向量
    """
    def __init__(self,
        urdf_path:str = "/mnt/data/wujianxiong/project/openpi/examples/unt/utils/DMP_dyn_cart_pick/assets/A2D.urdf",
        instrinsic_path:str = "/mnt/data/wujianxiong/project/openpi/examples/unt/utils/DMP_dyn_cart_pick/assets/head_intrinsic_params.json", # 内参JSON路径
        extrinsic_path:str = "/mnt/data/wujianxiong/project/openpi/examples/unt/utils/DMP_dyn_cart_pick/assets/head_extrinsic_params.json", # 外参JSON路径
        ):

        # 创建计算脑袋到基坐标系的实例
        self.compute_head2base = ComputeHead2Base(urdf_path=urdf_path)

        # 创建推车二维码
        self.qrdet_cart = QRDet(
            instrinsic_path=instrinsic_path, 
            extrinsic_path=extrinsic_path, 
            center_id=4,
            square_length_mm="42.0",
            marker_length_mm="35.0",
            dic="DICT_4X4_1000",
        )

        # 提篮顶部二维码
        self.qrdet_basket_top = QRDet(
            instrinsic_path=instrinsic_path, 
            extrinsic_path=extrinsic_path, 
            center_id=15,
            square_length_mm="30.0",
            marker_length_mm="25.0",
            dic="DICT_4X4_1000",
            marker_coordinates = {
			    11: (0, 0), 15: (1, 1)
			}
        )

        # 提篮侧面二维码
        # self.qrdet_basket_side = QRDet(
        #     instrinsic_path=instrinsic_path, 
        #     extrinsic_path=extrinsic_path, 
        #     center_id=20,
        # )

        # # 判断提蓝把手是向前的还是向后的
        # self.qrdet_basket_handle = QRDet(
        #     instrinsic_path=instrinsic_path, 
        #     extrinsic_path=extrinsic_path, 
        #     center_id=11,
        #     square_length_mm="30.0",
        #     marker_length_mm="25.0",
        #     dic="DICT_4X4_1000",
        #     marker_coordinates = {
		# 	    11: (1, 1),
		# 	}
        # )

    def __call__(self, img:np.ndarray, state:np.ndarray):
        # 计算脑袋到基坐标系的位姿
        R_h2b, t_h2b = self.compute_head2base(state)
        # 检测提篮顶部的二维码
        basket_top_qr_position = self.qrdet_basket_top(img, 15, R_h2b, t_h2b)
        if basket_top_qr_position is None:
            basket_top_qr_position = np.full(7, np.nan)
        # 检测仿真平台的二维码
        sim_qr_position = self.qrdet_cart(img, 4, R_h2b, t_h2b)
        if sim_qr_position is None:
            sim_qr_position = np.full(7, np.nan)
        return basket_top_qr_position, sim_qr_position

    
    def compute_aruco_position_from_genie_dir(self, case_dir:str = '/mnt/data/wujianxiong/data/unt/433/2756/114050', use_video:bool = False):
        """
        从case_dir中读取图片或视频，计算二维码位姿
        
        Args:
            case_dir: 数据目录路径
            use_video: 是否使用视频格式（True: 从 observations/videos/head_color.mp4 读取帧;
                        False: 从 camera/*/head_color.jpg 读取图片）
        """
        aligned_h5_path = str(case_dir + '/aligned_ee.h5')
        
        basket_qr_tqs = list()
        sim_qr_tqs = list()

        if use_video:
            # 从视频文件中读取帧
            video_path = str(case_dir + '/observations/videos/head_color.mp4')
            if not os.path.exists(video_path):
                raise FileNotFoundError(f'未找到视频文件: {video_path}')
            
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                raise FileNotFoundError(f'无法打开视频文件: {video_path}')
            
            total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            with h5py.File(aligned_h5_path, 'a') as f:
                n_frames = int(f['state/end/position'].shape[0])
                print(f"H5 帧数: {n_frames}, 视频帧数: {total_video_frames}")

                for k in range(min(n_frames, total_video_frames)):
                    # 从 H5 读取首帧腰/头关节（所有帧固定）
                    if 'state/waist' in f:
                        waist2 = np.array(f['state/waist']['position'][0], dtype=np.float64).reshape(2)
                    else:
                        waist2 = np.array(f['state/waist_joint_states']['position'][0], dtype=np.float64).reshape(2)
                    if 'state/head' in f:
                        head2 = np.array(f['state/head']['position'][0], dtype=np.float64).reshape(2)
                    else:
                        head2 = np.array(f['state/head_joint_states']['position'][0], dtype=np.float64).reshape(2)
                    state = np.zeros(32)
                    state[28:30] = waist2
                    state[26:28] = head2

                    cap.set(cv2.CAP_PROP_POS_FRAMES, k)
                    ret_read, img = cap.read()
                    if not ret_read:
                        print(f"⚠️ 无法读取视频第 {k} 帧，停止")
                        break

                    ret = self(img, state)
                    basket_qr_tqs.append(ret[0])
                    sim_qr_tqs.append(ret[1])
            
            cap.release()
        else:
            # 从图片帧读取（原有逻辑）
            cam_dir = str(case_dir + '/camera')
            image_glob = str(cam_dir + '/*/head_color.jpg')

            images = sorted(glob.glob(image_glob), key=lambda x: int(x.split('/')[-2]))
            if len(images) == 0:
                raise FileNotFoundError(f'未找到图片: {image_glob}')
            
            with h5py.File(aligned_h5_path, 'a') as f:
                n_frames = int(f['state/end/position'].shape[0])
                print(f"H5 帧数: {n_frames}, 图片数: {len(images)}")

                for k, img_path in enumerate(images):
                    if k >= n_frames:
                        print(f"⚠️ 超出H5帧数，停止: k={k}")
                        break

                    # 从 H5 读取首帧腰/头关节（所有帧固定）
                    if 'state/waist' in f:
                        waist2 = np.array(f['state/waist']['position'][0], dtype=np.float64).reshape(2)
                    else:
                        waist2 = np.array(f['state/waist_joint_states']['position'][0], dtype=np.float64).reshape(2)
                    if 'state/head' in f:
                        head2 = np.array(f['state/head']['position'][0], dtype=np.float64).reshape(2)
                    else:
                        head2 = np.array(f['state/head_joint_states']['position'][0], dtype=np.float64).reshape(2)
                    state = np.zeros(32)
                    state[28:30] = waist2
                    state[26:28] = head2
                    img = cv2.imread(img_path)

                    ret = self(img, state)
                    basket_qr_tqs.append(ret[0])
                    sim_qr_tqs.append(ret[1])
        
        return basket_qr_tqs, sim_qr_tqs

IMG_FEAT_DET = ImgFeatDet()


# ==================== 内存管理工具 ====================

def get_memory_usage():
    """获取当前内存使用情况（MB）"""
    process = psutil.Process(os.getpid())
    memory_info = process.memory_info()
    return memory_info.rss / 1024 / 1024

def log_memory_usage(description=""):
    """记录内存使用情况"""
    memory_mb = get_memory_usage()
    print(f"内存使用 {description}: {memory_mb:.2f} MB")
    return memory_mb

def cleanup_memory():
    """强制清理内存"""
    import gc
    gc.collect()
    # 清理numpy缓存
    # try:
    #     np._NoValue = None
    # except:
    #     pass

# ==================== 线程安全工具类 ====================

class ThreadSafeCounter:
    """线程安全的计数器"""
    def __init__(self):
        self._value = 0
        self._lock = Lock()
    
    def increment(self, amount=1):
        with self._lock:
            self._value += amount
            return self._value
    
    def get_value(self):
        with self._lock:
            return self._value

class ThreadSafeProgressBar:
    """线程安全的进度条"""
    def __init__(self, total, desc):
        self.total = total
        self.desc = desc
        self.current = 0
        self.lock = Lock()
        self.pbar = tqdm(total=total, desc=desc)
    
    def update(self, amount=1):
        with self.lock:
            self.current += amount
            self.pbar.update(amount)
    
    def close(self):
        self.pbar.close()

# ==================== 任务信息处理 ====================

def get_task_instruction(task_json_path: str) -> str:
    """从任务JSON文件中提取任务描述"""
    with open(task_json_path, "r") as f:
        task_info = json.load(f)
    task_name = json.loads(task_info['text'])['extra'][0]
    task_init_scene = json.loads(task_info['text'])['description']
    task_instruction = f"{task_name}.{task_init_scene}"
    print(f"获取任务描述: <{task_instruction}>")
    return task_instruction

# ==================== 数据读取工具 ====================

def safe_read_action_or_state(f, action_key, state_value, used_length):
    """安全读取action或state数据，如果不存在则使用state值替代"""
    if action_key in f:
        arr = np.array(f[action_key])
        if arr.ndim == 2 and arr.shape[1] == state_value.shape[1]:
            # 检查数据中是否包含无效值
            result = arr[:used_length, :]
            if np.any(np.isnan(result)) or np.any(np.isinf(result)):
                print(f"警告: {action_key} 包含无效值（NaN或Inf），使用state值替代")
                return state_value[:used_length, :].copy()
            return result
        else:
            print(f"警告: {action_key} shape={arr.shape}，使用state值替代")
            return state_value[:used_length, :].copy()
    else:
        print(f"警告: {action_key}不存在，使用state值替代")
        return state_value[:used_length, :].copy()

def validate_and_clean_array(arr, name="unknown"):
    """验证并清理numpy数组，处理无效值"""
    if arr is None:
        return None
    
    # 转换为numpy数组
    if not isinstance(arr, np.ndarray):
        arr = np.array(arr)
    
    # 检查是否包含NoValue类型或其他无效值
    try:
        # 强制转换为float32，这会将_NoValueType转换为NaN
        arr = arr.astype(np.float32)
        
        # 检查并处理NaN和Inf值
        if np.any(np.isnan(arr)) or np.any(np.isinf(arr)):
            print(f"警告: {name} 包含无效值，正在清理...")
            # 将NaN和Inf替换为0
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
            
        return arr
    except Exception as e:
        print(f"警告: 清理数组 {name} 时出错: {str(e)}")
        # 如果转换失败，尝试获取数组shape并创建零数组
        try:
            # 首先尝试获取原始shape
            shape = arr.shape
            return np.zeros(shape, dtype=np.float32)
        except:
            # 如果连shape都获取不了，返回None表示彻底失败
            print(f"错误: 无法处理数组 {name}，返回None")
            return None

def load_imgs(root_dir: str, camera_name: str, candidate_indices: list):
    """
    加载图像数据（从 camera/ 子文件夹中的图片帧读取）
    
    Args:
        root_dir: 图像根目录（如 .../episode_id/camera）
        camera_name: 相机名称（head_color/hand_left_color/hand_right_color）
        candidate_indices: 候选帧索引列表
    
    Returns:
        result_images: 加载的图像列表
        valid_indices: 有效的索引列表
    """
    cam_path = Path(root_dir)
    all_imgs = list(cam_path.glob(f"*/{camera_name}*"))

    if not all_imgs:
        print(f"警告: 在 {root_dir} 中未找到 {camera_name} 图像文件")
        return [], []

    # 提取路径中数字部分进行排序
    def extract_number(path):
        flag = cam_path.name
        match = re.search(fr'/{re.escape(flag)}/(\d+)/', str(path))
        return int(match.group(1)) if match else -1
    
    all_imgs = sorted(all_imgs, key=extract_number)
    max_index = len(all_imgs) - 1

    # 只加载存在的图像，不进行填充
    result_images = []
    valid_indices = []
    for idx in candidate_indices:
        if idx <= max_index:
            img_path = all_imgs[idx]
            # 显式关闭图像文件以避免内存泄漏
            with Image.open(img_path) as img:
                result_images.append(np.array(img))
            valid_indices.append(idx)
        else:
            break  # 遇到不存在的索引就停止
    
    return result_images, valid_indices


def load_imgs_from_video(video_dir: str, camera_name: str, candidate_indices: list):
    """
    从视频文件中提取指定帧的图像数据（适用于 observations/videos/ 目录下的 mp4 文件）
    
    Args:
        video_dir: 视频文件所在目录（如 .../episode_id/observations/videos）
        camera_name: 相机名称（head_color/hand_left_color/hand_right_color）
        candidate_indices: 候选帧索引列表
    
    Returns:
        result_images: 加载的图像列表（RGB格式 numpy 数组）
        valid_indices: 有效的索引列表
    """
    video_path = os.path.join(video_dir, f"{camera_name}.mp4")
    
    if not os.path.exists(video_path):
        print(f"警告: 视频文件不存在: {video_path}")
        return [], []
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"警告: 无法打开视频文件: {video_path}")
        return [], []
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    max_index = total_frames - 1
    
    result_images = []
    valid_indices = []
    
    for idx in candidate_indices:
        if idx > max_index:
            break  # 超出视频帧数就停止
        
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            # cv2 读取的是 BGR 格式，转换为 RGB 以兼容 PIL/numpy 格式
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result_images.append(frame_rgb)
            valid_indices.append(idx)
        else:
            print(f"警告: 无法读取视频 {video_path} 的第 {idx} 帧")
            break
    
    cap.release()
    return result_images, valid_indices


# ==================== 数据处理(数据质量管理)工具 ====================

# 零动(即机械臂末端执行器的速度<阈值，则视为零动)，对于一段轨迹的开头和结尾，如果存在零动，则剔除
def filter_zero_motion(
    frames: list[dict], 
    start_velocity_threshold: float = START_VEL_THRES, # m/s
    end_velocity_threshold: float = END_VEL_THRES, # m/s
    # mask = 3 * [True] + 4 * [False] + 3 * [True] + 4 * [False] + 28 * [False], # 只考虑左右末端位姿
    #mask = 7 * [False] + 7 * [True] + 28 , # 只考虑左右末端位姿
    # 7 (pos+ori) + 7 (pos+ori) = 14 位，后面补 21 位 False 凑齐 35 位
    # 16维中，我们只取位姿进行零动判断(前7维和第8到14维，完全避开索引7和15的夹爪)
    mask = 7 * [True] + [False] + 7 * [True] + [False],
    skip_step = int(VIDEO_FPS // 5), # 跳帧步长, 相当与200ms统计一次
    search_ratio = 0.2, # 搜索范围比例
    ):
    try:
        # 验证输入数据
        if not frames or len(frames) == 0:
            print("警告: frames为空，跳过零动过滤")
            return frames
            
        # 提取位置数据并验证
        positions = []
        for i in range(0, len(frames), skip_step):
            if i < len(frames):
                ee_state = frames[i]["state"]
                if ee_state is None:
                    print(f"警告: 第{i}帧ee_state为None，跳过零动过滤")
                    return frames
                
                # 验证并清理ee_state数据
                ee_state = validate_and_clean_array(ee_state, f"ee_state_{i}")
                if ee_state is None or len(ee_state) == 0:
                    print(f"警告: 第{i}帧ee_state数据无效，跳过零动过滤")
                    return frames
                
                # 应用mask并检查结果
                masked_state = ee_state[np.array(mask)]
                if np.any(np.isnan(masked_state)) or np.any(np.isinf(masked_state)):
                    print(f"警告: 第{i}帧ee_state包含无效值，跳过零动过滤")
                    return frames
                    
                positions.append(masked_state)
        
        if len(positions) < 2:
            print("警告: 位置数据点不足2个，跳过零动过滤")
            return frames
            
        # 计算位置差分
        position_diff = np.diff(positions, axis=0)
        velocity = np.linalg.norm(position_diff, axis=1) * VIDEO_FPS / skip_step # 速度(m/s)
        
        # 检查速度计算结果
        if np.any(np.isnan(velocity)) or np.any(np.isinf(velocity)):
            print("警告: 速度计算结果包含无效值，跳过零动过滤")
            return frames
            
        start_zero_motion = np.where(velocity < start_velocity_threshold)[0] * skip_step
        end_zero_motion = np.where(velocity < end_velocity_threshold)[0] * skip_step

        start_zero_motion = start_zero_motion[start_zero_motion < len(frames) * search_ratio] # 剔除开头零动
        end_zero_motion = end_zero_motion[end_zero_motion > len(frames) * (1 - search_ratio)] # 剔除结尾零动

        if start_zero_motion.shape[0] == 0:
            start_zero_motion = 0
        else:
            start_zero_motion = start_zero_motion[-1]
        if end_zero_motion.shape[0] == 0:
            end_zero_motion = len(frames)
        else:
            end_zero_motion = end_zero_motion[0] + skip_step

        # 确保索引有效
        start_zero_motion = max(0, min(start_zero_motion, len(frames)))
        end_zero_motion = max(start_zero_motion, min(end_zero_motion, len(frames)))

        return frames[start_zero_motion:end_zero_motion]
        
    except Exception as e:
        print(f"警告: 零动过滤时出错 {str(e)}，返回原始数据")
        return frames

# ==================== 核心数据处理函数 ====================
# ==================== 核心数据处理函数 ====================

def load_local_dataset(episode_id: str, label: dict, src_path: str, skip_step: int, max_length: int = 330) -> list | None:
    """
    加载单个episode的本地数据集
    
    Args:
        episode_id: episode ID
        src_path: 数据源路径
        skip_step: 跳帧步长
        max_length: 最大长度
    
    Returns:
        处理后的数据帧列表，如果失败返回None
    """
    episode_base_dir = Path(src_path) / f"{episode_id}"
    ob_dir = episode_base_dir / "camera"
    video_dir = episode_base_dir / "observations" / "videos"
    file_path = episode_base_dir / "aligned_ee.h5"

    # 自动检测数据格式：视频格式 or 图片帧格式
    use_video = video_dir.exists() and not list(ob_dir.glob("*/head_color*"))
    if use_video:
        print(f"检测到视频格式数据: {video_dir}")
    else:
        print(f"检测到图片帧格式数据: {ob_dir}")

    if not os.path.exists(file_path):
        print(f"文件不存在，跳过: {file_path}")
        return None

    try:
        # add by wujianixong: 预计算二维码 TODO
        basket_qr_tqs, sim_qr_tqs = IMG_FEAT_DET.compute_aruco_position_from_genie_dir(str(episode_base_dir), use_video=use_video)

        print(f"正在读取文件: {file_path}")
        with h5py.File(file_path, 'r') as f:
            # 获取实际数据长度
            state_joint_data = np.array(f["state/joint/position"])
            actual_length = len(state_joint_data)
            used_length = min(actual_length, max_length)
            print(f"实际长度: {actual_length}, 标准长度: {max_length}, 使用长度: {used_length}")

            # ---------------------------------------------------------
            # [核心修复 1]：提取纯净数据，坚决不补 0，不混入头部和腰部
            # ---------------------------------------------------------
            
            # 1. 提取夹爪 (严格保持1维: 开/合)
            state_left_grip = validate_and_clean_array(np.array(f["state/left_effector/position"])[:used_length], "state_l_grip").reshape(-1, 1)
            state_right_grip = validate_and_clean_array(np.array(f["state/right_effector/position"])[:used_length], "state_r_grip").reshape(-1, 1)
            action_left_grip = validate_and_clean_array(np.array(f["action/left_effector/position"])[:used_length], "action_l_grip").reshape(-1, 1)
            action_right_grip = validate_and_clean_array(np.array(f["action/right_effector/position"])[:used_length], "action_r_grip").reshape(-1, 1)

            # 2. 提取末端位姿 (位置+四元数)
            state_ee_position_raw = validate_and_clean_array(np.array(f["state/end/position"])[:used_length], "state_ee_pos")
            state_ee_orientation_raw = validate_and_clean_array(np.array(f["state/end/orientation"])[:used_length], "state_ee_ori")
            action_ee_position_raw = validate_and_clean_array(np.array(f["action/end/position"])[:used_length], "action_ee_pos")
            action_ee_orientation_raw = validate_and_clean_array(np.array(f["action/end/orientation"])[:used_length], "action_ee_ori")

            # 3. 提取六维力 (强制拉平为 12 维)
            state_wrench_raw = validate_and_clean_array(np.array(f["state/end/wrench"])[:used_length], "state_wrench")
            if state_wrench_raw.ndim == 3:
                state_wrench_raw = state_wrench_raw.reshape(state_wrench_raw.shape[0], -1)

        # 生成候选索引，基于使用长度
        candidate_indices = list(range(0, used_length, skip_step))
        if (used_length-1) not in candidate_indices:
            candidate_indices.append(used_length-1)
        candidate_indices.sort()

        # 按照要求filter 关键帧
        case = None
        for case in label:
            if case['episode_id'] == int(episode_id):
                break
        if case is None:
            print(f"警告: 未找到标签，跳过此episode")
            return None

        # 加载图像，获取实际可用的索引
        if use_video:
            top_head, valid_indices = load_imgs_from_video(str(video_dir), HEAD_COLOR, candidate_indices)
            hand_left, _ = load_imgs_from_video(str(video_dir), HAND_LEFT_COLOR, valid_indices)
            hand_right, _ = load_imgs_from_video(str(video_dir), HAND_RIGHT_COLOR, valid_indices)
        else:
            top_head, valid_indices = load_imgs(str(ob_dir), HEAD_COLOR, candidate_indices)
            hand_left, _ = load_imgs(str(ob_dir), HAND_LEFT_COLOR, valid_indices)
            hand_right, _ = load_imgs(str(ob_dir), HAND_RIGHT_COLOR, valid_indices)
            
        # 确保 valid_indices 中的最大值不超过 H5 数据的 used_length
        valid_indices = [i for i in valid_indices if i < used_length]
        
        # 裁剪图像和二维码列表
        top_head = top_head[:len(valid_indices)]
        hand_left = hand_left[:len(valid_indices)]
        hand_right = hand_right[:len(valid_indices)]
        basket_qr_tqs = [basket_qr_tqs[i] for i in valid_indices]
        sim_qr_tqs = [sim_qr_tqs[i] for i in valid_indices]

        if not top_head or not hand_left or not hand_right:
            print(f"警告: 图像加载失败，跳过此episode")
            return None

        final_length = len(valid_indices)
        print(f"有效数据帧数: {final_length}")

        # ---------------------------------------------------------
        # [核心修复 2]：拆解双臂，严格拼装出 16维、16维、12维
        # ---------------------------------------------------------

        # 区分 H5 保存的数据是 (N, 2, 3) 还是平铺的 (N, 6)
        if state_ee_position_raw.ndim == 3:
            p_state_l, p_state_r = state_ee_position_raw[:, 0, :], state_ee_position_raw[:, 1, :]
            o_state_l, o_state_r = state_ee_orientation_raw[:, 0, :], state_ee_orientation_raw[:, 1, :]
            p_action_l, p_action_r = action_ee_position_raw[:, 0, :], action_ee_position_raw[:, 1, :]
            o_action_l, o_action_r = action_ee_orientation_raw[:, 0, :], action_ee_orientation_raw[:, 1, :]
        else:
            p_state_l, p_state_r = state_ee_position_raw[:, :3], state_ee_position_raw[:, 3:6]
            o_state_l, o_state_r = state_ee_orientation_raw[:, :4], state_ee_orientation_raw[:, 4:8]
            p_action_l, p_action_r = action_ee_position_raw[:, :3], action_ee_position_raw[:, 3:6]
            o_action_l, o_action_r = action_ee_orientation_raw[:, :4], action_ee_orientation_raw[:, 4:8]

        # 拼接纯净的 State (16维: 左臂8维 + 右臂8维)
        state_value = validate_and_clean_array(np.hstack([
            p_state_l, o_state_l, state_left_grip,
            p_state_r, o_state_r, state_right_grip
        ])[valid_indices], "state_value") 

        # 拼接纯净的 Action (16维: 左臂8维 + 右臂8维)
        action_value = validate_and_clean_array(np.hstack([
            p_action_l, o_action_l, action_left_grip,
            p_action_r, o_action_r, action_right_grip
        ])[valid_indices], "action_value") 

        # 获取纯净的 Wrench (12维)
        wrench_value = validate_and_clean_array(state_wrench_raw[valid_indices], "wrench_value")

        if state_value is None or action_value is None or wrench_value is None:
            print(f"警告: 关键数据为None，跳过此episode")
            return None

        # ---------------------------------------------------------
        # [核心修复 3]：组装帧字典，丢弃旧的臃肿命名
        # ---------------------------------------------------------
        frames = [
            {
                "top_head": top_head[i],
                "hand_left": hand_left[i],
                "hand_right": hand_right[i],
                "state": state_value[i].astype(np.float32),      # 精简为 16 维
                "action": action_value[i].astype(np.float32),    # 精简为 16 维
                "wrench": wrench_value[i].astype(np.float32),    # 独立为 12 维
                "basket_AR_pos": np.array(basket_qr_tqs[i], dtype=np.float32) if basket_qr_tqs[i] is not None else np.full((7,), np.nan, dtype=np.float32),
                "sim_AR_pos": np.array(sim_qr_tqs[i], dtype=np.float32) if sim_qr_tqs[i] is not None else np.full((7,), np.nan, dtype=np.float32)
            }
            for i in range(final_length)
        ]

        # 移除零动
        frames = filter_zero_motion(frames)
        print(f"移除零动后帧数: {len(frames)}")

        open_hand_index = len(frames) - 1
        for i, f in enumerate(frames):
            f["index_distance_to_target"] = np.array([open_hand_index - i], dtype=np.int32)
            f["target_state"] = frames[open_hand_index]["state"].astype(np.float32)
            f["target_basket_AR_pos"] = frames[open_hand_index]["basket_AR_pos"].astype(np.float32)
            frames[i] = f

        frames = frames[: open_hand_index+1]
        print(f"放置结束的的帧号: {open_hand_index+1}")

        return frames

    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"处理文件时出现异常，跳过: {file_path}, 错误: {str(e)}")
        return None
        
# ==================== 多线程处理函数 ====================

def process_single_episode(args):
    """处理单个episode的函数，用于多线程"""
    episode_id, src_path, label, skip_step, thread_id, progress_bar, max_length = args
    
    try:
        raw_datasets_chunk = load_local_dataset(str(episode_id), label, src_path=src_path, skip_step=skip_step, max_length=max_length)

        if raw_datasets_chunk is None:
            progress_bar.update(1)
            return 0, 1, None, episode_id

        # 预处理数据
        processed_data = []
        for step in raw_datasets_chunk:
            step['task'] = TASK_NAME
            processed_data.append(step)
        
        # 清理原始数据以释放内存
        del raw_datasets_chunk
        
        progress_bar.update(1)
        return 1, 0, processed_data, episode_id
        
    except Exception as e:
        print(f"线程 {thread_id} 处理episode {episode_id} 时出错: {str(e)}")
        progress_bar.update(1)
        return 0, 1, None, episode_id
    finally:
        # 强制垃圾回收以释放内存
        import gc
        gc.collect()

def process_single_folder_multithreaded(data_dir: str, task_id: str, label: dict, skip_step: int, num_threads: int, 
                                      repo_name: str = "unknown", 
                                      shared_dataset=None, max_length: int = 330):
    """
    处理单个job_id文件夹的数据（多线程版本）
    
    Args:
        data_dir: 数据目录路径
        task_id: 任务ID
        skip_step: 跳帧步长
        num_threads: 线程数
        repo_name: 仓库名称
        shared_dataset: 共享数据集对象
        max_length: 最大长度
    
    Returns:
        processed_count: 成功处理的episode数
        skipped_count: 跳过的episode数
        shared_dataset: 更新后的数据集对象
    """
    job_path = data_dir
    
    if not os.path.exists(job_path):
        print(f"警告: job_id文件夹不存在: {job_path}")
        return 0, 0, None
    
    episode_folders = [f for f in os.listdir(job_path) if os.path.isdir(os.path.join(job_path, f))]


    if not episode_folders:
        print(f"警告: 在 {job_path} 中未找到episode子文件夹")
        return 0, 0, None

    # 获取任务描述信息
    first_episode_path = os.path.join(job_path, episode_folders[0])
    task_info_json = os.path.join(first_episode_path, "meta_info.json")
    
    if not os.path.exists(task_info_json):
        task_name = TASK_NAME
    else:
        task_name = get_task_instruction(task_info_json)

    episode_folders = sorted(episode_folders)
    total_episodes = len(episode_folders)
    processed_count = 0
    skipped_count = 0
    total_episodes = len(episode_folders)

    print(f"正在处理job文件夹: {job_path}")
    print(f"找到 {total_episodes} 个episode子文件夹，使用 {num_threads} 个线程")

    progress_bar = ThreadSafeProgressBar(total_episodes, f"处理 {Path(job_path).name}")

    # 创建数据集
    if shared_dataset is None:
        main_repo_id = repo_name
        shared_dataset = LeRobotDataset.create(
            repo_id=main_repo_id,
            robot_type="omnipicker",
            fps=int(VIDEO_FPS / skip_step),
            #yili修改
            features={
                "top_head": {"dtype": "image", "shape": (800, 1280, 3), "names": ["height", "width", "channel"]},
                "hand_left": {"dtype": "image", "shape": (480, 848, 3), "names": ["height", "width", "channel"]},
                "hand_right": {"dtype": "image", "shape": (480, 848, 3), "names": ["height", "width", "channel"]},
    
                # [核心修正] 只保留最纯净的指令与状态，完全抛弃臃肿的旧命名
                "state": {"dtype": "float32", "shape": (16, )},      
                "action": {"dtype": "float32", "shape": (16, )},    
                "wrench": {"dtype": "float32", "shape": (12, )},     
                
                "index_distance_to_target": {"dtype": "int32", "shape": (1, )},
                "target_state": {"dtype": "float32", "shape": (16, )}, 
                "target_basket_AR_pos": {"dtype": "float32", "shape": (7, )},
                "basket_AR_pos": {"dtype": "float32", "shape": (7, )},
                "sim_AR_pos": {"dtype": "float32", "shape": (7, )},
            },
        
            image_writer_threads=20,
            image_writer_processes=10,
            # image_writer_threads=10,
            # image_writer_processes=5,
        )
            
    
    # 创建任务列表
    tasks = [(episode_id, job_path, label, skip_step, i % num_threads, progress_bar, max_length) 
             for i, episode_id in enumerate(episode_folders)]

    # 多线程处理任务
    lock = Lock()
    with ThreadPoolExecutor(max_workers=num_threads) as executor:
        futures = {executor.submit(process_single_episode, task): task[0] for task in tasks}
        for future in as_completed(futures):
            current_episode_id = futures[future]
            try:
                proc_count, skip_count, processed_data, episode_id_from_future = future.result()
                processed_count += proc_count
                skipped_count += skip_count
                if processed_data is not None:
                    print(f"写入episode {current_episode_id}: {len(processed_data)} 个数据帧")
                    with lock:
                        for step in processed_data:
                            shared_dataset.add_frame(step)
                        shared_dataset.save_episode()
            except Exception as e:
                print(f"任务执行出错: {str(e)}")
                skipped_count += 1

    progress_bar.close()

    # 清理内存
    cleanup_memory()
    log_memory_usage(f"处理完 {Path(job_path).name}")

    print(f"job文件夹 {Path(job_path).name} 处理完成:")
    print(f"  总episode数: {total_episodes}")
    print(f"  成功处理: {processed_count}")
    print(f"  跳过数量: {skipped_count}")

    return processed_count, skipped_count, shared_dataset

# ==================== 主函数 ====================

def main(data_dirs: list, task_id: str, label: dict, skip_step: int, num_threads: int = 4, repo_name: str = "unknown"):
    """
    主处理函数
    
    Args:
        data_dirs: 数据目录列表
        task_id: 任务ID
        label: 标签数据
        skip_step: 跳帧步长
        num_threads: 线程数
        repo_name: 仓库名称
        max_length: 最大长度
    """
    # 性能监控
    import time
    start_time = time.time()
    
    # 内存监控
    initial_memory = log_memory_usage("初始")
    
    import multiprocessing
    cpu_count = multiprocessing.cpu_count()
    print(f"系统CPU核心数: {cpu_count}")
    print(f"使用线程数: {num_threads}")
    
    # 清理输出目录
    REPO_NAME = repo_name
    output_path = f"{OUTPUT_PATH}/{REPO_NAME}"
    if os.path.exists(output_path):
        response = input(f"输出路径 {output_path} 已存在，是否删除？(y/n): ")
        if response.lower() in ['y', 'yes', '是']:
            shutil.rmtree(output_path)
            print(f"已删除 {output_path}")
        else:
            print("操作已取消")
            return
    print("存储在", output_path)

    # 处理多个job文件夹
    total_processed_count = 0
    total_skipped_count = 0
    shared_dataset = None

    print(f"开始处理 {len(data_dirs)} 个job文件夹，使用 {num_threads} 个线程...")

    for i, data_dir in enumerate(data_dirs):
        print(f"\n=== 处理第 {i+1}/{len(data_dirs)} 个job文件夹 ===")

        if not os.path.exists(data_dir) or not os.path.isdir(data_dir):
            print(f"警告: 路径无效，跳过: {data_dir}")
            continue

        processed_count, skipped_count, shared_dataset = process_single_folder_multithreaded(
            data_dir, task_id, label, skip_step, num_threads, repo_name, shared_dataset, VIDEO_MAX_LENGTH)

        total_processed_count += processed_count
        total_skipped_count += skipped_count

    # 计算总耗时
    end_time = time.time()
    total_time = end_time - start_time
    
    # 最终内存监控
    final_memory = log_memory_usage("最终")
    memory_increase = final_memory - initial_memory
    print(f"内存增长: {memory_increase:.2f} MB")
    
    print(f"\n=== 处理完成 ===")
    print(f"总成功处理的episode数: {total_processed_count}")
    print(f"总跳过的episode数: {total_skipped_count}")
    print(f"总耗时: {total_time:.2f} 秒")
    print(f"数据已保存到: {output_path}")
    print("数据集处理完成")

# ==================== 命令行接口 ====================

if __name__ == "__main__":
    # 处理task_id-job_id参数
    target_paths = []
    task_ids = set()
    
    for task_job_id in TASK_ID_JOB_ID:
        if '-' not in task_job_id:
            print(f"错误: task_id_job_id 格式不正确: {task_job_id}，应该为 task_id-job_id")
            continue
            
        task_id, job_id = task_job_id.split('-', 1)
        task_ids.add(task_id)
        target_path = os.path.join(SRC_PATH, task_id, job_id)
        target_paths.append(target_path)
    
    if not target_paths:
        print("错误: 没有有效的目标路径")
        exit(1)
    
    if len(task_ids) > 1:
        print("错误: 所有的task_id-job_id必须具有相同的task_id")
        exit(1)
    
    task_id = list(task_ids)[0]
    
    print(f"源路径: {SRC_PATH}")
    print(f"任务ID: {task_id}")
    print(f"将处理以下 {len(target_paths)} 个路径:")
    for i, path in enumerate(target_paths):
        print(f"  {i+1}. {path}")

    # 读取标签数据
    with open(LABEL_PATH, "r") as f:
        label = json.load(f)

    main(target_paths, task_id, label, SKIP_STEP, NUM_THREADS, REPO_NAME)
