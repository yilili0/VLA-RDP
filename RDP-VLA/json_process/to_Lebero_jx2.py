"""
灵巧手版本的数据格式转换脚本：将本地数据转换为 LeRobot / RDP 训练格式。

本版本适配灵巧手 `aligned_ee.h5` 数据：
1. 从 H5 文件读取 双臂关节角度(Joint) 作为 low-dim state，而不是末端笛卡尔位姿。
2. `state` / `action` 定义为 26 维：
   左臂关节[7] + 左手灵巧手[6] + 右臂关节[7] + 右手灵巧手[6]。
3. RDP 慢分支使用图像 + `state`，快分支使用 `state` + `wrench(12)`。
4. 零动过滤监控双臂14维关节角的角速度变化，忽略灵巧手状态。

除上述变化外，其它数据读取、图像加载、二维码、wrench、并行写入逻辑与原脚本保持一致。
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

import to_Lebero_jx as base


HAND_DOF = 6
STATE_ACTION_DIM = 2 * (7 + HAND_DOF)  # 2 * (7 + 6) = 26 维


# --- 输出位置根目录 (必须在导入前或这里显式指定) ---
os.environ["HF_LEROBOT_HOME"] = "/mnt/nas/yili/data/lerobot/"

# --- 输入数据配置 ---
SRC_PATH = "/mnt/nas/yili/RDP-VLA/data_wjx"  # 数据源的根路径
LABEL_PATH = "/mnt/nas/yili/RDP-VLA/data_wjx/2387/wujianxiong_approved.json" # 标签JSON路径
TASK_ID_JOB_ID = ["2387-3355"] # 你的任务ID和JobID

# --- 输出数据集名称 ---
REPO_NAME = "unt/Pull"  # 最终输出位置将是：HF_LEROBOT_HOME/unt/Wipe

# --- 运行参数配置 ---
SKIP_STEP = base.SKIP_STEP
NUM_THREADS = 6  # ⚠️ 强烈建议改成 2 或 1，防止内存溢出被系统 Kill

def read_dexterous_hand(f, key: str, used_length: int, name: str) -> np.ndarray | None:
    """
    读取灵巧手状态/动作，统一整理为 [T, 6]。
    """
    arr = base.validate_and_clean_array(np.array(f[key])[:used_length], name)
    if arr is None:
        return None

    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    else:
        arr = arr.reshape(arr.shape[0], -1)

    if arr.size == 0:
        raise ValueError(f"{key} 数据完全为空。")

    if arr.shape[1] != HAND_DOF:
        raise ValueError(
            f"{key} 期望为 [T, {HAND_DOF}]，实际为 {arr.shape}。"
            "这说明当前数据集的灵巧手维度与脚本假设不一致。"
        )

    return arr


def read_required_block(
    f,
    key: str,
    used_length: int,
    name: str,
    expected_last_dim: int,
) -> np.ndarray:
    """
    读取 RDP 训练必需的低维矩阵块，并严格校验 shape。
    """
    arr = base.validate_and_clean_array(np.array(f[key])[:used_length], name)
    if arr is None:
        raise ValueError(f"{key} 读取失败。")

    if arr.size == 0:
        raise ValueError(f"{key} 数据完全为空。")

    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    elif arr.ndim > 2:
        arr = arr.reshape(arr.shape[0], -1)

    if arr.shape[0] == 0:
        raise ValueError(f"{key} 为空，无法生成 RDP 训练所需的 state/action。")
    if arr.shape[1] != expected_last_dim:
        raise ValueError(
            f"{key} 期望 shape 为 [T, {expected_last_dim}]，实际为 {arr.shape}。"
        )
    return arr


def read_required_wrench(f, key: str, used_length: int, name: str) -> np.ndarray:
    """
    读取 RDP 训练必需的双臂 wrench，统一为 [T, 12]。
    """
    arr = base.validate_and_clean_array(np.array(f[key])[:used_length], name)
    if arr is None:
        raise ValueError(f"{key} 读取失败。")

    if arr.size == 0:
        raise ValueError(f"{key} 数据完全为空。")

    if arr.ndim == 3:
        arr = arr.reshape(arr.shape[0], -1)
    elif arr.ndim == 1:
        arr = arr.reshape(1, -1)

    if arr.shape[0] == 0:
        raise ValueError(f"{key} 为空，无法生成 RDP 训练所需的 wrench。")
    if arr.shape[1] != 12:
        raise ValueError(f"{key} 期望 shape 为 [T, 12]，实际为 {arr.shape}。")
    return arr


def safe_select_optional_pose_list(pose_list, indices, name: str, pose_dim: int = 7):
    """
    二维码位姿不是当前 RDP 训练必需项。
    当检测失败、长度不足或单帧格式异常时，回退为 NaN，不阻断导出。
    """
    nan_pose = np.full((pose_dim,), np.nan, dtype=np.float32)
    safe_pose_list = []
    missing_count = 0

    if pose_list is None:
        pose_list = []

    for idx in indices:
        if 0 <= idx < len(pose_list) and pose_list[idx] is not None:
            try:
                pose = np.array(pose_list[idx], dtype=np.float32).reshape(-1)
                if pose.shape[0] == pose_dim:
                    safe_pose_list.append(pose)
                else:
                    missing_count += 1
                    safe_pose_list.append(nan_pose.copy())
            except Exception:
                missing_count += 1
                safe_pose_list.append(nan_pose.copy())
        else:
            missing_count += 1
            safe_pose_list.append(nan_pose.copy())

    if missing_count > 0:
        print(f"警告: {name} 有 {missing_count}/{len(indices)} 帧缺失或长度异常，已回退为 NaN")

    return safe_pose_list


def filter_zero_motion(
    frames: list[dict],
    start_velocity_threshold: float = base.START_VEL_THRES,
    end_velocity_threshold: float = base.END_VEL_THRES,
    skip_step: int = int(base.VIDEO_FPS // 5),
    search_ratio: float = 0.2,
):
    """
    零动过滤仅依赖双臂关节状态，忽略灵巧手状态。
    注意：此处的 velocity 已经是物理意义上的“关节角速度”。

    26 维 state 排布：
    左臂joint[7] + 左手[6] + 右臂joint[7] + 右手[6]
    因此 mask 为：7 True + 6 False + 7 True + 6 False
    """
    mask = 7 * [True] + HAND_DOF * [False] + 7 * [True] + HAND_DOF * [False]

    try:
        if not frames:
            print("警告: frames为空，跳过零动过滤")
            return frames

        positions = []
        for i in range(0, len(frames), skip_step):
            if i >= len(frames):
                break

            ee_state = frames[i]["state"]
            if ee_state is None:
                print(f"警告: 第{i}帧ee_state为None，跳过零动过滤")
                return frames

            ee_state = base.validate_and_clean_array(ee_state, f"ee_state_{i}")
            if ee_state is None or len(ee_state) == 0:
                print(f"警告: 第{i}帧ee_state数据无效，跳过零动过滤")
                return frames

            masked_state = ee_state[np.array(mask)]
            if np.any(np.isnan(masked_state)) or np.any(np.isinf(masked_state)):
                print(f"警告: 第{i}帧ee_state包含无效值，跳过零动过滤")
                return frames

            positions.append(masked_state)

        if len(positions) < 2:
            print("警告: 位置数据点不足2个，跳过零动过滤")
            return frames

        position_diff = np.diff(positions, axis=0)
        velocity = np.linalg.norm(position_diff, axis=1) * base.VIDEO_FPS / skip_step
        if np.any(np.isnan(velocity)) or np.any(np.isinf(velocity)):
            print("警告: 速度计算结果包含无效值，跳过零动过滤")
            return frames

        start_zero_motion = np.where(velocity < start_velocity_threshold)[0] * skip_step
        end_zero_motion = np.where(velocity < end_velocity_threshold)[0] * skip_step

        start_zero_motion = start_zero_motion[start_zero_motion < len(frames) * search_ratio]
        end_zero_motion = end_zero_motion[end_zero_motion > len(frames) * (1 - search_ratio)]

        start_zero_motion = 0 if start_zero_motion.shape[0] == 0 else start_zero_motion[-1]
        end_zero_motion = len(frames) if end_zero_motion.shape[0] == 0 else end_zero_motion[0] + skip_step

        start_zero_motion = max(0, min(start_zero_motion, len(frames)))
        end_zero_motion = max(start_zero_motion, min(end_zero_motion, len(frames)))
        return frames[start_zero_motion:end_zero_motion]

    except Exception as e:
        print(f"警告: 零动过滤时出错 {str(e)}，返回原始数据")
        return frames


def load_local_dataset(
    episode_id: str,
    label: dict,
    src_path: str,
    skip_step: int,
    max_length: int = 330,
) -> list | None:
    """
    加载单个 episode 的本地数据集。

    修改：将 state/action 拼成 `双臂 Joint 14 + hand 12` 的 26 维低维输入。
    """
    episode_base_dir = Path(src_path) / f"{episode_id}"
    ob_dir = episode_base_dir / "camera"
    video_dir = episode_base_dir / "observations" / "videos"
    file_path = episode_base_dir / "aligned_ee.h5"

    use_video = video_dir.exists() and not list(ob_dir.glob("*/head_color*"))
    if use_video:
        print(f"检测到视频格式数据: {video_dir}")
    else:
        print(f"检测到图片帧格式数据: {ob_dir}")

    if not os.path.exists(file_path):
        print(f"文件不存在，跳过: {file_path}")
        return None

    try:
        print(f"正在读取文件: {file_path}")
        with base.h5py.File(file_path, "r") as f:
            # 读取双臂 14 维关节角度 (假设格式统一存储为 14 维)
            state_joint_raw = read_required_block(
                f, "state/joint/position", max_length, "state_joint", 14
            )
            action_joint_raw = read_required_block(
                f, "action/joint/position", max_length, "action_joint", 14
            )

            actual_length = len(state_joint_raw)
            used_length = min(actual_length, max_length)
            print(f"实际长度: {actual_length}, 标准长度: {max_length}, 使用长度: {used_length}")

            state_left_hand = read_dexterous_hand(
                f, "state/left_effector/position", used_length, "state_l_hand"
            )
            state_right_hand = read_dexterous_hand(
                f, "state/right_effector/position", used_length, "state_r_hand"
            )
            action_left_hand = read_dexterous_hand(
                f, "action/left_effector/position", used_length, "action_l_hand"
            )
            action_right_hand = read_dexterous_hand(
                f, "action/right_effector/position", used_length, "action_r_hand"
            )

            state_wrench_raw = read_required_wrench(
                f, "state/end/wrench", used_length, "state_wrench"
            )

        try:
            basket_qr_tqs, sim_qr_tqs = base.IMG_FEAT_DET.compute_aruco_position_from_genie_dir(
                str(episode_base_dir), use_video=use_video
            )
        except Exception as qr_err:
            print(f"警告: 二维码检测失败，已回退为 NaN: {qr_err}")
            basket_qr_tqs, sim_qr_tqs = [], []

        candidate_indices = list(range(0, used_length, skip_step))
        if (used_length - 1) not in candidate_indices:
            candidate_indices.append(used_length - 1)
        candidate_indices.sort()

        # 使用更安全的方式匹配标签
        case = next((c for c in label if c["episode_id"] == int(episode_id)), None)
        if case is None:
            print("警告: 未找到标签，跳过此episode")
            return None

        if use_video:
            top_head, valid_indices = base.load_imgs_from_video(str(video_dir), base.HEAD_COLOR, candidate_indices)
            hand_left, _ = base.load_imgs_from_video(str(video_dir), base.HAND_LEFT_COLOR, valid_indices)
            hand_right, _ = base.load_imgs_from_video(str(video_dir), base.HAND_RIGHT_COLOR, valid_indices)
        else:
            top_head, valid_indices = base.load_imgs(str(ob_dir), base.HEAD_COLOR, candidate_indices)
            hand_left, _ = base.load_imgs(str(ob_dir), base.HAND_LEFT_COLOR, valid_indices)
            hand_right, _ = base.load_imgs(str(ob_dir), base.HAND_RIGHT_COLOR, valid_indices)

        valid_indices = [i for i in valid_indices if i < used_length]

        # 如果部分帧损坏，防止直接从尾部截断错位，这里假定 valid_indices 已代表所有相机都成功加载的交集帧
        top_head = [top_head[i] for i in range(len(valid_indices))] if top_head else []
        hand_left = [hand_left[i] for i in range(len(valid_indices))] if hand_left else []
        hand_right = [hand_right[i] for i in range(len(valid_indices))] if hand_right else []
        basket_qr_tqs = safe_select_optional_pose_list(basket_qr_tqs, valid_indices, "basket_AR_pos")
        sim_qr_tqs = safe_select_optional_pose_list(sim_qr_tqs, valid_indices, "sim_AR_pos")

        if not top_head or not hand_left or not hand_right:
            print("警告: 图像加载失败，跳过此episode")
            return None

        final_length = len(valid_indices)
        print(f"有效数据帧数: {final_length}")

        # 将 14 维的 joint 拆解为左臂 7 维与右臂 7 维
        state_arm_l, state_arm_r = state_joint_raw[:, :7], state_joint_raw[:, 7:14]
        action_arm_l, action_arm_r = action_joint_raw[:, :7], action_joint_raw[:, 7:14]

        # 26维重组：左臂(7) + 左手(6) + 右臂(7) + 右手(6)
        state_value = base.validate_and_clean_array(
            np.hstack(
                [
                    state_arm_l,
                    state_left_hand,
                    state_arm_r,
                    state_right_hand,
                ]
            )[valid_indices],
            "state_value",
        )

        action_value = base.validate_and_clean_array(
            np.hstack(
                [
                    action_arm_l,
                    action_left_hand,
                    action_arm_r,
                    action_right_hand,
                ]
            )[valid_indices],
            "action_value",
        )

        wrench_value = base.validate_and_clean_array(state_wrench_raw[valid_indices], "wrench_value")

        if state_value is None or action_value is None or wrench_value is None:
            print("警告: 关键数据为None，跳过此episode")
            return None

        frames = [
            {
                "top_head": top_head[i],
                "hand_left": hand_left[i],
                "hand_right": hand_right[i],
                "state": state_value[i].astype(np.float32),
                "action": action_value[i].astype(np.float32),
                "wrench": wrench_value[i].astype(np.float32),
                "basket_AR_pos": np.array(basket_qr_tqs[i], dtype=np.float32)
                if basket_qr_tqs[i] is not None
                else np.full((7,), np.nan, dtype=np.float32),
                "sim_AR_pos": np.array(sim_qr_tqs[i], dtype=np.float32)
                if sim_qr_tqs[i] is not None
                else np.full((7,), np.nan, dtype=np.float32),
            }
            for i in range(final_length)
        ]

        frames = filter_zero_motion(frames)
        print(f"移除零动后帧数: {len(frames)}")

        open_hand_index = len(frames) - 1
        for i, frame in enumerate(frames):
            frame["index_distance_to_target"] = np.array([open_hand_index - i], dtype=np.int32)
            frame["target_state"] = frames[open_hand_index]["state"].astype(np.float32)
            frame["target_basket_AR_pos"] = frames[open_hand_index]["basket_AR_pos"].astype(np.float32)
            frames[i] = frame

        frames = frames[: open_hand_index + 1]
        print(f"放置结束的的帧号: {open_hand_index + 1}")
        return frames

    except Exception as e:
        import traceback

        traceback.print_exc()
        print(f"处理文件时出现异常，跳过: {file_path}, 错误: {str(e)}")
        return None


def process_single_episode(args):
    episode_id, src_path, label, skip_step, thread_id, progress_bar, max_length = args

    try:
        raw_datasets_chunk = load_local_dataset(
            str(episode_id), label, src_path=src_path, skip_step=skip_step, max_length=max_length
        )

        if raw_datasets_chunk is None:
            progress_bar.update(1)
            return 0, 1, None, episode_id

        processed_data = []
        for step in raw_datasets_chunk:
            step["task"] = base.TASK_NAME
            processed_data.append(step)

        del raw_datasets_chunk
        progress_bar.update(1)
        return 1, 0, processed_data, episode_id

    except Exception as e:
        print(f"线程 {thread_id} 处理episode {episode_id} 时出错: {str(e)}")
        progress_bar.update(1)
        return 0, 1, None, episode_id
    finally:
        import gc

        gc.collect()


def process_single_folder_multithreaded(
    data_dir: str,
    task_id: str,
    label: dict,
    skip_step: int,
    num_threads: int,
    repo_name: str = "unknown",
    shared_dataset=None,
    max_length: int = 330,
):
    job_path = data_dir
    if not os.path.exists(job_path):
        print(f"警告: job_id文件夹不存在: {job_path}")
        return 0, 0, None

    episode_folders = [f for f in os.listdir(job_path) if os.path.isdir(os.path.join(job_path, f))]
    if not episode_folders:
        print(f"警告: 在 {job_path} 中未找到episode子文件夹")
        return 0, 0, None

    first_episode_path = os.path.join(job_path, episode_folders[0])
    task_info_json = os.path.join(first_episode_path, "meta_info.json")
    if not os.path.exists(task_info_json):
        task_name = base.TASK_NAME
    else:
        task_name = base.get_task_instruction(task_info_json)

    episode_folders = sorted(episode_folders)
    total_episodes = len(episode_folders)
    processed_count = 0
    skipped_count = 0

    print(f"正在处理job文件夹: {job_path}")
    print(f"找到 {total_episodes} 个episode子文件夹，使用 {num_threads} 个线程")

    progress_bar = base.ThreadSafeProgressBar(total_episodes, f"处理 {Path(job_path).name}")

    if shared_dataset is None:
        shared_dataset = base.LeRobotDataset.create(
            repo_id=repo_name,
            robot_type="skillhand",
            fps=int(base.VIDEO_FPS / skip_step),
            features={
                "top_head": {"dtype": "image", "shape": (800, 1280, 3), "names": ["height", "width", "channel"]},
                "hand_left": {"dtype": "image", "shape": (480, 848, 3), "names": ["height", "width", "channel"]},
                "hand_right": {"dtype": "image", "shape": (480, 848, 3), "names": ["height", "width", "channel"]},
                "state": {"dtype": "float32", "shape": (STATE_ACTION_DIM,)},
                "action": {"dtype": "float32", "shape": (STATE_ACTION_DIM,)},
                "wrench": {"dtype": "float32", "shape": (12,)},
                "index_distance_to_target": {"dtype": "int32", "shape": (1,)},
                "target_state": {"dtype": "float32", "shape": (STATE_ACTION_DIM,)},
                "target_basket_AR_pos": {"dtype": "float32", "shape": (7,)},
                "basket_AR_pos": {"dtype": "float32", "shape": (7,)},
                "sim_AR_pos": {"dtype": "float32", "shape": (7,)},
            },
            image_writer_threads=20,
            image_writer_processes=10,
        )

    tasks = [
        (episode_id, job_path, label, skip_step, i % num_threads, progress_bar, max_length)
        for i, episode_id in enumerate(episode_folders)
    ]

    lock = base.Lock()
    with ThreadPoolExecutor(max_workers=num_threads) as executor:
        futures = {executor.submit(process_single_episode, task): task[0] for task in tasks}
        for future in as_completed(futures):
            current_episode_id = futures[future]
            try:
                proc_count, skip_count, processed_data, _episode_id_from_future = future.result()
                processed_count += proc_count
                skipped_count += skip_count
                if processed_data is not None:
                    print(f"写入episode {current_episode_id}: {len(processed_data)} 个数据帧")
                    with lock:
                        for step in processed_data:
                            # 修复了硬编码带来的 task_name 覆盖问题，继承本级解析得到的 task_name
                            step["task"] = task_name 
                            shared_dataset.add_frame(step)
                        shared_dataset.save_episode()
            except Exception as e:
                print(f"任务执行出错: {str(e)}")
                skipped_count += 1

    progress_bar.close()
    base.cleanup_memory()
    base.log_memory_usage(f"处理完 {Path(job_path).name}")

    print(f"job文件夹 {Path(job_path).name} 处理完成:")
    print(f"  总episode数: {total_episodes}")
    print(f"  成功处理: {processed_count}")
    print(f"  跳过数量: {skipped_count}")

    return processed_count, skipped_count, shared_dataset


def patch_base_functions():
    """
    复用原脚本的 CLI 和主流程，只替换灵巧手相关函数。
    """
    base.filter_zero_motion = filter_zero_motion
    base.load_local_dataset = load_local_dataset
    base.process_single_episode = process_single_episode
    base.process_single_folder_multithreaded = process_single_folder_multithreaded


if __name__ == "__main__":
    patch_base_functions()

    target_paths = []
    task_ids = set()

    for task_job_id in TASK_ID_JOB_ID:
        if "-" not in task_job_id:
            print(f"错误: task_id_job_id 格式不正确: {task_job_id}，应该为 task_id-job_id")
            continue

        task_id, job_id = task_job_id.split("-", 1)
        task_ids.add(task_id)
        target_path = os.path.join(SRC_PATH, task_id, job_id)
        target_paths.append(target_path)

    if not target_paths:
        print("错误: 没有有效的目标路径")
        raise SystemExit(1)

    if len(task_ids) > 1:
        print("错误: 所有的task_id-job_id必须具有相同的task_id")
        raise SystemExit(1)

    task_id = list(task_ids)[0]

    print(f"源路径: {SRC_PATH}")
    print(f"任务ID: {task_id}")
    print(f"将处理以下 {len(target_paths)} 个路径:")
    for i, path in enumerate(target_paths):
        print(f"  {i + 1}. {path}")

    with open(LABEL_PATH, "r") as f:
        label = json.load(f)

    base.main(target_paths, task_id, label, SKIP_STEP, NUM_THREADS, REPO_NAME)