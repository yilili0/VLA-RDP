#!/usr/bin/env python3
"""
Joint2EE统一库 - 机器人末端执行器正向运动学计算
简化版本，只保留核心功能
Method 0 这个方法中，所有的action都使用state+1的值进行填充
"""

import h5py
import numpy as np
import os
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import tempfile
import re

try:
    import pybullet as p
    import pybullet_data
    PYBULLET_AVAILABLE = True
except ImportError:
    print("警告: PyBullet库未安装，将使用备用方法")
    PYBULLET_AVAILABLE = False

# 导入FK计算器
try:
    from .fk import ForwardKinematics
except ImportError:
    try:
        import sys
        sys.path.append(str(Path(__file__).parent))
        from fk import ForwardKinematics
    except ImportError:
        print("警告: 无法导入ForwardKinematics类")
        ForwardKinematics = None


class Joint2EE:
    """
    机器人正向运动学计算类
    将关节角度转换为末端执行器位置和姿态
    """
    
    def __init__(self, urdf_path: str):
        """初始化Joint2EE计算器"""
        self.urdf_path = Path(urdf_path)
        if not self.urdf_path.exists():
            raise FileNotFoundError(f"URDF文件不存在: {urdf_path}")
        
        self.simplified_urdf_path = None
        self.physics_client = None
        self.robot_id = None
        self.joint_info = {}
        self.pybullet_ready = False
        
        # 初始化FK计算器
        self.fk_calculator = None
        if ForwardKinematics is not None:
            try:
                self.fk_calculator = ForwardKinematics(str(self.urdf_path))
                print("✅ FK计算器初始化成功")
            except Exception as e:
                print(f"⚠️  FK计算器初始化失败: {e}")
                self.fk_calculator = None
        
        # 自动检测URDF格式并设置关节名称
        self._detect_urdf_format()
        
        print(f"Joint2EE初始化完成，URDF路径: {self.urdf_path}")
        print(f"检测到URDF格式: {self.urdf_format}")
        print(f"左臂末端执行器: {self.left_ee}")
        print(f"右臂末端执行器: {self.right_ee}")
    
    def _parse_urdf_for_names(self) -> Tuple[List[str], List[str]]:
        """从URDF文件解析关节和链接名称"""
        tree = ET.parse(self.urdf_path)
        root = tree.getroot()
        
        joint_names = []
        link_names = []
        
        for joint in root.findall('.//joint'):
            name = joint.get('name')
            if name:
                joint_names.append(name)
        
        for link in root.findall('.//link'):
            name = link.get('name')
            if name:
                link_names.append(name)
        
        return joint_names, link_names
    
    def _detect_urdf_format(self):
        """检测URDF文件的关节命名格式"""
        try:
            # 解析URDF获取关节和链接名称
            joint_names, link_names = self._parse_urdf_for_names()
            
            # 智能检测关节格式
            detected_format = self._intelligent_format_detection(joint_names, link_names)
            
            if detected_format:
                self.urdf_format = detected_format['format']
                self.left_arm_joints = detected_format['left_arm_joints']
                self.right_arm_joints = detected_format['right_arm_joints']
                self.left_ee = detected_format['left_ee_link']
                self.right_ee = detected_format['right_ee_link']
            else:
                print("未能自动检测格式，使用默认设置")
                self._set_default_format()
                
        except Exception as e:
            print(f"URDF格式检测失败: {e}")
            self._set_default_format()
    
    def _intelligent_format_detection(self, joint_names: List[str], link_names: List[str]) -> Optional[Dict]:
        """智能检测URDF格式"""
        # 模式1: idx05_left_arm_joint1 style (原始G1)
        pattern1_left = [name for name in joint_names if 'idx' in name and 'left_arm_joint' in name]
        pattern1_right = [name for name in joint_names if 'idx' in name and 'right_arm_joint' in name]
        
        # 模式2: Joint1_l style (G1_120s)
        pattern2_left = [name for name in joint_names if name.startswith('Joint') and name.endswith('_l') and any(char.isdigit() for char in name)]
        pattern2_right = [name for name in joint_names if name.startswith('Joint') and name.endswith('_r') and any(char.isdigit() for char in name)]
        
        # 模式3: idx21_arm_l_joint1 style (skillhands6)
        pattern3_left = [name for name in joint_names if re.match(r'idx2[1-7]_arm_l_joint[1-7]', name)]
        pattern3_right = [name for name in joint_names if re.match(r'idx6[1-7]_arm_r_joint[1-7]', name)]
        
        patterns = [
            (pattern1_left, pattern1_right, "G1_original"),
            (pattern2_left, pattern2_right, "G1_120s"),
            (pattern3_left, pattern3_right, "skillhands6")
        ]
        
        for left_joints, right_joints, format_name in patterns:
            if len(left_joints) >= 6 and len(right_joints) >= 6:
                if format_name == "skillhands6":
                    # skillhands6格式需要精确匹配7个关节
                    if len(left_joints) == 7 and len(right_joints) == 7:
                        left_sorted = self._sort_and_filter_joints(left_joints)
                        right_sorted = self._sort_and_filter_joints(right_joints)
                        left_ee, right_ee = self._detect_end_effectors(link_names, format_name)
                        
                        return {
                            'format': format_name,
                            'left_arm_joints': left_sorted,
                            'right_arm_joints': right_sorted,
                            'left_ee_link': left_ee,
                            'right_ee_link': right_ee
                        }
                else:
                    # 其他格式的处理
                    left_sorted = self._sort_and_filter_joints(left_joints)
                    right_sorted = self._sort_and_filter_joints(right_joints)
                    left_final = left_sorted[:7] if len(left_sorted) >= 7 else left_sorted
                    right_final = right_sorted[:7] if len(right_sorted) >= 7 else right_sorted
                    
                    left_ee, right_ee = self._detect_end_effectors(link_names, format_name)
                    
                    if len(left_final) >= 6 and len(right_final) >= 6:
                        return {
                            'format': format_name,
                            'left_arm_joints': left_final,
                            'right_arm_joints': right_final,
                            'left_ee_link': left_ee,
                            'right_ee_link': right_ee
                        }
        
        return None
    
    def _sort_and_filter_joints(self, joint_list: List[str]) -> List[str]:
        """对关节列表进行排序和过滤"""
        joint_with_numbers = []
        for joint in joint_list:
            numbers = re.findall(r'\d+', joint)
            if numbers:
                joint_num = int(numbers[-1])
                joint_with_numbers.append((joint_num, joint))
        
        joint_with_numbers.sort(key=lambda x: x[0])
        return [joint for _, joint in joint_with_numbers]
    
    def _detect_end_effectors(self, link_names: List[str], format_name: str) -> Tuple[str, str]:
        """检测末端执行器链接"""
        # skillhands6格式特殊处理 - 优先使用arm_end_link
        if format_name == "skillhands6":
            if 'arm_l_end_link' in link_names and 'arm_r_end_link' in link_names:
                return 'arm_l_end_link', 'arm_r_end_link'
            elif 'L_hand_base_link' in link_names and 'R_hand_base_link' in link_names:
                return 'L_hand_base_link', 'R_hand_base_link'
        
        ee_patterns = [
            # 优先级1: arm_end_link（手臂末端链接，最佳选择）
            (r'arm_.*_end_link|.*arm.*end.*link', r'arm_.*_end_link|.*arm.*end.*link'),
            # 优先级2: Link7相关（7DOF机器人的最后一个链接）
            (r'Link7_l|.*link7.*left.*|.*left.*link7.*', r'Link7_r|.*link7.*right.*|.*right.*link7.*'),
            # 优先级3: 通用end链接
            (r'.*end.*left.*|.*left.*end.*', r'.*end.*right.*|.*right.*end.*'),
            # 优先级4: gripper相关（夹具中心）
            (r'gripper_center|.*gripper.*center.*', r'right_gripper_center|.*right.*gripper.*center.*'),
            # 优先级5: tip相关
            (r'.*tip.*left.*|.*left.*tip.*', r'.*tip.*right.*|.*right.*tip.*'),
            # 优先级6: hand相关（手部基座）
            (r'.*hand.*left.*|.*left.*hand.*', r'.*hand.*right.*|.*right.*hand.*')
        ]
        
        left_ee = None
        right_ee = None
        
        for left_pattern, right_pattern in ee_patterns:
            if left_ee is None:
                for link in link_names:
                    if re.search(left_pattern, link, re.IGNORECASE):
                        left_ee = link
                        break
            
            if right_ee is None:
                for link in link_names:
                    if re.search(right_pattern, link, re.IGNORECASE):
                        right_ee = link
                        break
            
            if left_ee and right_ee:
                break
        
        # 如果仍未找到，使用默认值
        if not left_ee:
            left_ee = "arm_l_end_link"
        if not right_ee:
            right_ee = "arm_r_end_link"
        
        return left_ee, right_ee
    
    def _set_default_format(self):
        """设置默认格式"""
        self.urdf_format = "unknown"
        self.left_arm_joints = [
            'left_arm_joint1', 'left_arm_joint2', 'left_arm_joint3',
            'left_arm_joint4', 'left_arm_joint5', 'left_arm_joint6',
            'left_arm_joint7'
        ]
        self.right_arm_joints = [
            'right_arm_joint1', 'right_arm_joint2', 'right_arm_joint3',
            'right_arm_joint4', 'right_arm_joint5', 'right_arm_joint6',
            'right_arm_joint7'
        ]
        self.left_ee = "left_gripper_center"
        self.right_ee = "right_gripper_center"

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.cleanup()

    def _setup_pybullet(self) -> bool:
        """设置PyBullet物理引擎"""
        if not PYBULLET_AVAILABLE:
            return False
        
        try:
            if self.physics_client is None:
                self.physics_client = p.connect(p.DIRECT)
                p.setAdditionalSearchPath(pybullet_data.getDataPath())
            
            # 尝试直接加载URDF
            try:
                self.robot_id = p.loadURDF(str(self.urdf_path), useFixedBase=True)
            except:
                # 创建简化URDF
                simplified_urdf = self._create_simplified_urdf()
                if simplified_urdf:
                    self.robot_id = p.loadURDF(simplified_urdf, useFixedBase=True)
                else:
                    return False
            
            self._get_joint_info()
            return True
        except Exception as e:
            print(f"PyBullet设置失败: {e}")
            return False

    def _create_simplified_urdf(self) -> Optional[str]:
        """创建简化的URDF文件（去除visual和collision元素）"""
        try:
            tree = ET.parse(self.urdf_path)
            root = tree.getroot()
            
            # 移除所有visual和collision元素 - 改进的方法
            for link in root.findall('.//link'):
                # 收集要移除的元素
                visuals_to_remove = link.findall('visual')
                collisions_to_remove = link.findall('collision')
                
                # 移除visual元素
                for visual in visuals_to_remove:
                    link.remove(visual)
                
                # 移除collision元素
                for collision in collisions_to_remove:
                    link.remove(collision)
            
            # 创建临时文件
            fd, temp_path = tempfile.mkstemp(suffix='.urdf')
            os.close(fd)
            
            tree.write(temp_path, encoding='utf-8', xml_declaration=True)
            self.simplified_urdf_path = temp_path
            return temp_path
        except Exception as e:
            print(f"创建简化URDF失败: {e}")
            return None

    def _get_joint_info(self):
        """获取关节信息"""
        num_joints = p.getNumJoints(self.robot_id)
        self.joint_info = {}
        
        for i in range(num_joints):
            joint_info = p.getJointInfo(self.robot_id, i)
            joint_name = joint_info[1].decode('utf-8')
            self.joint_info[joint_name] = {
                'index': i,
                'type': joint_info[2],
                'lower_limit': joint_info[8],
                'upper_limit': joint_info[9]
            }

    def compute_forward_kinematics(self, joint_positions: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """计算正向运动学（强制16维输入）"""
        # 验证输入维度
        if joint_positions.ndim == 1:
            joint_positions = joint_positions.reshape(1, -1)
        
        if joint_positions.shape[1] != 16:
            raise ValueError(f"输入必须是16维（包含身体关节），但收到{joint_positions.shape[1]}维")
        
        # 优先使用FK计算器
        if self.fk_calculator is not None:
            try:
                return self.fk_calculator.compute_forward_kinematics(joint_positions)
            except Exception as e:
                print(f"⚠️  FK计算器计算失败: {e}")
                print("回退到原始PyBullet方法...")
        
        # 回退到原始PyBullet方法
        if not self.pybullet_ready:
            if not self._setup_pybullet():
                raise RuntimeError("PyBullet设置失败，无法进行计算")
            self.pybullet_ready = True
        
        n_timesteps = joint_positions.shape[0]
        left_positions = np.zeros((n_timesteps, 3))
        left_orientations = np.zeros((n_timesteps, 4))
        right_positions = np.zeros((n_timesteps, 3))
        right_orientations = np.zeros((n_timesteps, 4))
        
        # 查找末端执行器索引
        left_ee_idx = -1
        right_ee_idx = -1
        
        for i in range(p.getNumJoints(self.robot_id)):
            link_info = p.getJointInfo(self.robot_id, i)
            link_name = link_info[12].decode('utf-8')
            if link_name == self.left_ee:
                left_ee_idx = i
            elif link_name == self.right_ee:
                right_ee_idx = i
        
        if left_ee_idx < 0 or right_ee_idx < 0:
            print("警告: 未找到预期的末端执行器链接，尝试查找替代方案...")
            # 尝试查找包含关键词的链接
            for i in range(p.getNumJoints(self.robot_id)):
                link_info = p.getJointInfo(self.robot_id, i)
                link_name = link_info[12].decode('utf-8')
                if ('gripper' in link_name.lower() and 'center' in link_name.lower() and 'right' not in link_name.lower()):
                    left_ee_idx = i
                    self.left_ee = link_name
                    print(f"找到左臂gripper_center: {link_name}")
                elif ('gripper' in link_name.lower() and 'center' in link_name.lower() and 'right' in link_name.lower()):
                    right_ee_idx = i  
                    self.right_ee = link_name
                    print(f"找到右臂gripper_center: {link_name}")
        
        if left_ee_idx < 0 or right_ee_idx < 0:
            raise RuntimeError(f"未找到末端执行器链接: left={left_ee_idx}, right={right_ee_idx}")
        
        # 找到身体关节（升降和俯仰）
        body_joints = {}
        for joint_name, joint_info in self.joint_info.items():
            # 原有的通用识别
            if 'lift' in joint_name.lower() and 'body' in joint_name.lower():
                body_joints['lift'] = joint_info['index']
            elif 'pitch' in joint_name.lower() and 'body' in joint_name.lower():
                body_joints['pitch'] = joint_info['index']
            # skillhands6格式的特殊识别
            elif joint_name == 'idx01_body_joint1':  # 升降关节
                body_joints['lift'] = joint_info['index']
            elif joint_name == 'idx02_body_joint2':  # 俯仰关节
                body_joints['pitch'] = joint_info['index']
        
        for t in range(n_timesteps):
            joint_values = joint_positions[t]
            
            # 重置所有关节到默认位置
            for i in range(p.getNumJoints(self.robot_id)):
                p.resetJointState(self.robot_id, i, 0.0)
            
            # 设置身体关节（从16维输入数据中读取）
            # 注意：16维输入顺序是 [pitch, lift, left_arm_7joints, right_arm_7joints]
            if 'pitch' in body_joints:
                p.resetJointState(self.robot_id, body_joints['pitch'], joint_values[0])  # joint_body_pitch (俯仰)
            if 'lift' in body_joints:
                p.resetJointState(self.robot_id, body_joints['lift'], joint_values[1])  # joint_lift_body (升降)
            
            # 设置左臂关节（索引2-8）
            for i, joint_name in enumerate(self.left_arm_joints):
                if joint_name in self.joint_info:
                    joint_idx = self.joint_info[joint_name]['index']
                    p.resetJointState(self.robot_id, joint_idx, joint_values[i + 2])
            
            # 设置右臂关节（索引9-15）
            for i, joint_name in enumerate(self.right_arm_joints):
                if joint_name in self.joint_info:
                    joint_idx = self.joint_info[joint_name]['index']
                    p.resetJointState(self.robot_id, joint_idx, joint_values[i + 9])
            
            # 获取末端执行器状态（相对于base_link）
            if left_ee_idx >= 0:
                left_state = p.getLinkState(self.robot_id, left_ee_idx, computeForwardKinematics=True)
                left_positions[t] = left_state[0]
                left_orientations[t] = left_state[1]
            
            if right_ee_idx >= 0:
                right_state = p.getLinkState(self.robot_id, right_ee_idx, computeForwardKinematics=True)
                right_positions[t] = right_state[0]
                right_orientations[t] = right_state[1]
        
        return left_positions, left_orientations, right_positions, right_orientations

    def _align_action_with_state(self, action_joint_data: np.ndarray, state_joint_data: np.ndarray) -> np.ndarray:
        """
        只用state[序号+1]的方式对齐action和state数据，不再使用index
        Args:
            action_joint_data: 原始action关节数据
            state_joint_data: state关节数据
        Returns:
            对齐后的action关节数据
        """
        print(f"开始对齐action和state数据（仅用state+1填充，不用index）")
        print(f"原始action数据形状: {action_joint_data.shape}")
        print(f"State数据形状: {state_joint_data.shape}")

        # 创建与state长度相同的action数组
        aligned_action = np.zeros_like(state_joint_data)
        
        # 除了最后一帧，每一帧都等于state相应帧数+1的值
        for i in range(len(state_joint_data) - 1):
            aligned_action[i] = state_joint_data[i + 1]
        
        # 最后一帧保持不变（使用最后一帧的值）
        aligned_action[-1] = state_joint_data[-1]
        print(f"action[{len(state_joint_data)-1}] = state[-1] (最后一帧)")

        print(f"对齐完成，最终action数据形状: {aligned_action.shape}")
        return aligned_action

    def _align_waist_with_state(self, state_waist_data: np.ndarray) -> np.ndarray:
        """
        对齐waist数据：除了最后一帧，每一帧都等于state相应帧数+1的值
        """
        print(f"开始对齐waist数据")
        print(f"State waist数据形状: {state_waist_data.shape}")
        
        # 创建与state长度相同的waist数组
        aligned_waist = np.zeros_like(state_waist_data)
        
        # 除了最后一帧，每一帧都等于state相应帧数+1的值
        for i in range(len(state_waist_data) - 1):
            aligned_waist[i] = state_waist_data[i + 1]
        
        # 最后一帧保持不变
        aligned_waist[-1] = state_waist_data[-1]
        print(f"waist[{len(state_waist_data)-1}] = state_waist[-1] (最后一帧)")
        
        print(f"waist对齐完成，最终形状: {aligned_waist.shape}")
        return aligned_waist

    def _align_head_with_state(self, state_head_data: np.ndarray) -> np.ndarray:
        """
        对齐head数据：除了最后一帧，每一帧都等于state相应帧数+1的值
        """
        print(f"开始对齐head数据")
        print(f"State head数据形状: {state_head_data.shape}")
        
        # 创建与state长度相同的head数组
        aligned_head = np.zeros_like(state_head_data)
        
        # 除了最后一帧，每一帧都等于state相应帧数+1的值
        for i in range(len(state_head_data) - 1):
            aligned_head[i] = state_head_data[i + 1]
        
        # 最后一帧保持不变
        aligned_head[-1] = state_head_data[-1]
        print(f"head[{len(state_head_data)-1}] = state_head[-1] (最后一帧)")
        
        print(f"head对齐完成，最终形状: {aligned_head.shape}")
        return aligned_head

    def _read_joint_data(self, h5_filename: str) -> Dict[str, np.ndarray]:
        """从H5文件读取关节数据，使用state序号+1填充action数据"""
        with h5py.File(h5_filename, 'r') as h5_file:
            data = {}
            state_waist_data = None
            state_head_data = None
            
            # 优先使用state数据，其次是action数据
            data_groups = []
            if 'state' in h5_file:
                data_groups.append('state')
            if 'action' in h5_file:
                data_groups.append('action')
            
            for group_name in data_groups:
                group = h5_file[group_name]
                
                # 读取关节数据
                joint_data = None
                if isinstance(group, h5py.Group) and 'joint' in group:
                    joint_group = group['joint']
                    if isinstance(joint_group, h5py.Group) and 'position' in joint_group:
                        joint_data = np.array(joint_group['position'])
                        print(f"读取{group_name}/joint/position: {joint_data.shape}")
                
                # 读取腰部数据
                waist_data = None
                if isinstance(group, h5py.Group) and 'waist' in group:
                    waist_group = group['waist']
                    if isinstance(waist_group, h5py.Group) and 'position' in waist_group:
                        waist_data = np.array(waist_group['position'])
                        print(f"读取{group_name}/waist/position: {waist_data.shape}")
                        
                        # 检查腰部数据是否为空
                        if waist_data.size == 0:
                            print(f"警告：{group_name}/waist/position是空数组，跳过处理")
                            waist_data = None
                        elif len(waist_data.shape) < 2:
                            print(f"警告：{group_name}/waist/position维度不足，跳过处理")
                            waist_data = None
                        elif waist_data.shape[1] != 2:
                            print(f"警告：腰部数据维度不是2，实际为{waist_data.shape[1]}，将使用前两个维度或填充零值")
                            if waist_data.shape[1] > 2:
                                waist_data = waist_data[:, :2]  # 取前两个维度
                            else:
                                # 填充到2维
                                zeros_pad = np.zeros((waist_data.shape[0], 2 - waist_data.shape[1]))
                                waist_data = np.concatenate([waist_data, zeros_pad], axis=1)
                
                # 读取头部数据
                head_data = None
                if isinstance(group, h5py.Group) and 'head' in group:
                    head_group = group['head']
                    if isinstance(head_group, h5py.Group) and 'position' in head_group:
                        head_data = np.array(head_group['position'])
                        print(f"读取{group_name}/head/position: {head_data.shape}")
                        
                        # 检查头部数据是否为空
                        if head_data.size == 0:
                            print(f"警告：{group_name}/head/position是空数组，跳过处理")
                            head_data = None
                        elif len(head_data.shape) < 2:
                            print(f"警告：{group_name}/head/position维度不足，跳过处理")
                            head_data = None
                
                # 保存state数据供action使用
                if group_name == 'state':
                    if waist_data is not None:
                        state_waist_data = waist_data
                    if head_data is not None:
                        state_head_data = head_data
                
                # 组合关节数据：腰部(2维) + 手臂关节(14维)
                if joint_data is not None:
                    if waist_data is not None:
                        # 检查腰部数据和关节数据的长度是否匹配
                        if len(waist_data) != len(joint_data):
                            # 始终取较小的长度，截取较长的数据
                            min_length = min(len(waist_data), len(joint_data))
                            print(f"警告: {group_name} waist长度({len(waist_data)}) != joint长度({len(joint_data)})，截取到最小长度{min_length}")
                            
                            if len(waist_data) > min_length:
                                waist_data = waist_data[:min_length]
                                print(f"截断waist到长度: {len(waist_data)}")
                            
                            if len(joint_data) > min_length:
                                joint_data = joint_data[:min_length]
                                print(f"截断joint到长度: {len(joint_data)}")
                        
                        # 将腰部数据作为前两个维度
                        combined_data = np.concatenate([waist_data, joint_data], axis=1)
                        print(f"组合数据形状: 腰部{waist_data.shape} + 关节{joint_data.shape} = {combined_data.shape}")
                    else:
                        print(f"未找到{group_name}/waist/position，使用零值填充腰部数据")
                        # 如果没有腰部数据，填充零值
                        waist_zeros = np.zeros((joint_data.shape[0], 2))
                        combined_data = np.concatenate([waist_zeros, joint_data], axis=1)
                        print(f"使用零值腰部数据: {waist_zeros.shape} + 关节{joint_data.shape} = {combined_data.shape}")
                    
                    data[group_name] = combined_data
                else:
                    print(f"警告：未找到{group_name}/joint/position数据")
            
            # 如果存在action和state数据，进行对齐填充
            if 'action' in data and 'state' in data:
                print("检测到action和state数据，开始对齐填充...")
                
                # 对齐手臂关节数据（14维）
                state_joint_only = data['state'][:, 2:]  # 只取state的手臂关节部分（去掉腰部）
                aligned_joint = self._align_action_with_state(data['action'][:, 2:], state_joint_only)
                
                # 处理waist数据
                aligned_waist = self._align_waist_with_state(state_waist_data)
                
                # 检查对齐后的waist和joint数据长度是否匹配
                if len(aligned_waist) != len(aligned_joint):
                    min_length = min(len(aligned_waist), len(aligned_joint))
                    print(f"警告: 对齐后waist长度({len(aligned_waist)}) != joint长度({len(aligned_joint)})，截取到最小长度{min_length}")
                    
                    if len(aligned_waist) > min_length:
                        aligned_waist = aligned_waist[:min_length]
                        print(f"截断对齐后的waist到长度: {len(aligned_waist)}")
                    
                    if len(aligned_joint) > min_length:
                        aligned_joint = aligned_joint[:min_length]
                        print(f"截断对齐后的joint到长度: {len(aligned_joint)}")
                
                # 重新组合action数据：腰部2维 + 手臂14维
                data['action'] = np.concatenate([aligned_waist, aligned_joint], axis=1)
                print(f"重新组合action数据: waist{aligned_waist.shape} + joint{aligned_joint.shape} = {data['action'].shape}")
                
                # 处理head数据填充
                if state_head_data is not None:
                    print("使用对齐后的state head数据")
                    aligned_head = self._align_head_with_state(state_head_data)
                    print(f"使用对齐后的state头部数据: {aligned_head.shape}")
                else:
                    aligned_head = None
                
                # 保存对齐后的数据
                data['action_waist'] = aligned_waist
                if aligned_head is not None:
                    data['action_head'] = aligned_head
                
                print(f"✓ Action和state长度一致: {len(data['action'])}")
            else:
                print("未检测到完整的action、state数据，跳过处理")
            
            return data

    def _save_end_effector_data(self, h5_filename: str, action_ee_data: Optional[Dict], state_ee_data: Optional[Dict]):
        """保存末端执行器数据到H5文件"""
        with h5py.File(h5_filename, 'a') as h5_file:
            # 保存action末端执行器数据
            if action_ee_data is not None:
                if 'action' not in h5_file:
                    h5_file.create_group('action')
                action_group = h5_file['action']
                if isinstance(action_group, h5py.Group) and 'end' not in action_group:
                    action_group.create_group('end')
                
                action_group = h5_file['action']
                if isinstance(action_group, h5py.Group):
                    end_group = action_group['end']
                else:
                    print("警告: action不是Group类型，跳过保存")
                    return
                
                # 合并左右手位置数据
                combined_positions = np.concatenate([
                    action_ee_data['left_position'], 
                    action_ee_data['right_position']
                ], axis=1)
                
                # 合并左右手姿态数据
                combined_orientations = np.concatenate([
                    action_ee_data['left_orientation'], 
                    action_ee_data['right_orientation']
                ], axis=1)
                
                # 保存数据，如果已存在则覆盖
                if isinstance(end_group, h5py.Group):
                    if 'position' in end_group:
                        del end_group['position']
                    if 'orientation' in end_group:
                        del end_group['orientation']
                    
                    end_group.create_dataset('position', data=combined_positions)
                    end_group.create_dataset('orientation', data=combined_orientations)
                    print(f"保存action末端执行器数据: position{combined_positions.shape}, orientation{combined_orientations.shape}")
            
            # 保存state末端执行器数据
            if state_ee_data is not None:
                if 'state' not in h5_file:
                    h5_file.create_group('state')
                state_group = h5_file['state']
                if isinstance(state_group, h5py.Group) and 'end' not in state_group:
                    state_group.create_group('end')
                
                state_group = h5_file['state']
                if isinstance(state_group, h5py.Group):
                    end_group = state_group['end']
                else:
                    print("警告: state不是Group类型，跳过保存")
                    return
                
                # 合并左右手位置数据
                combined_positions = np.concatenate([
                    state_ee_data['left_position'], 
                    state_ee_data['right_position']
                ], axis=1)
                
                # 合并左右手姿态数据
                combined_orientations = np.concatenate([
                    state_ee_data['left_orientation'], 
                    state_ee_data['right_orientation']
                ], axis=1)
                
                # 保存数据，如果已存在则覆盖
                if isinstance(end_group, h5py.Group):
                    if 'position' in end_group:
                        del end_group['position']
                    if 'orientation' in end_group:
                        del end_group['orientation']
                    
                    end_group.create_dataset('position', data=combined_positions)
                    end_group.create_dataset('orientation', data=combined_orientations)
                    print(f"保存state末端执行器数据: position{combined_positions.shape}, orientation{combined_orientations.shape}")

    def process_single_file(self, input_h5_path: str, output_h5_path: Optional[str] = None) -> str:
        """处理单个H5文件，直接在原文件中添加末端执行器数据"""
        target_file = input_h5_path  # 直接在原文件中操作
        
        if output_h5_path is not None:
            # 如果指定了输出路径，则复制文件（如果存在同名文件则覆盖）
            if os.path.exists(output_h5_path):
                os.remove(output_h5_path)
                print(f"覆盖已存在的文件: {output_h5_path}")
            shutil.copy2(input_h5_path, output_h5_path)
            target_file = output_h5_path
        
        try:
            # 读取关节数据（包含腰部数据）
            joint_data_dict = self._read_joint_data(input_h5_path)
            
            action_ee_data = None
            state_ee_data = None
            
            # 处理action数据
            if 'action' in joint_data_dict:
                action_joint_data = joint_data_dict['action']
                print(f"处理action数据，形状: {action_joint_data.shape}")
                
                # 数据应该已经是16维（腰部2维+手臂14维）
                if action_joint_data.shape[1] == 16:
                    print(f"使用完整的16维action数据（包含腰部信息）")
                else:
                    print(f"警告：action数据维度异常: {action_joint_data.shape[1]}")
                
                left_pos, left_ori, right_pos, right_ori = self.compute_forward_kinematics(action_joint_data)
                action_ee_data = {
                    'left_position': left_pos,
                    'left_orientation': left_ori,
                    'right_position': right_pos,
                    'right_orientation': right_ori
                }

            # 新增：保存对齐后的joint、waist和head到h5
            with h5py.File(target_file, 'a') as h5_file:
                # 保存action/joint/position（只保存手臂14维，去掉腰部2维）
                if 'action' in joint_data_dict:
                    # 从16维数据中提取手臂14维（索引2-15）
                    action_joint_only = joint_data_dict['action'][:, 2:]  # 去掉前2维腰部数据
                    
                    if 'action' not in h5_file:
                        h5_file.create_group('action')
                    action_group = h5_file['action']
                    if 'joint' not in action_group:
                        action_group.create_group('joint')
                    joint_group = action_group['joint']
                    if 'position' in joint_group:
                        del joint_group['position']
                    joint_group.create_dataset('position', data=action_joint_only)
                    print(f"保存action/joint/position（手臂14维）: {action_joint_only.shape}")
                
                # 保存action/waist/position
                if 'action_waist' in joint_data_dict:
                    if 'action' not in h5_file:
                        h5_file.create_group('action')
                    action_group = h5_file['action']
                    if 'waist' not in action_group:
                        action_group.create_group('waist')
                    waist_group = action_group['waist']
                    if 'position' in waist_group:
                        del waist_group['position']
                    waist_group.create_dataset('position', data=joint_data_dict['action_waist'])
                    print(f"保存action/waist/position: {joint_data_dict['action_waist'].shape}")
                
                # 保存action/head/position
                if 'action_head' in joint_data_dict:
                    if 'action' not in h5_file:
                        h5_file.create_group('action')
                    action_group = h5_file['action']
                    if 'head' not in action_group:
                        action_group.create_group('head')
                    head_group = action_group['head']
                    if 'position' in head_group:
                        del head_group['position']
                    head_group.create_dataset('position', data=joint_data_dict['action_head'])
                    print(f"保存action/head/position: {joint_data_dict['action_head'].shape}")

            # 处理state数据
            if 'state' in joint_data_dict:
                state_joint_data = joint_data_dict['state']
                print(f"处理state数据，形状: {state_joint_data.shape}")
                
                # 数据应该已经是16维（腰部2维+手臂14维）
                if state_joint_data.shape[1] == 16:
                    print(f"使用完整的16维state数据（包含腰部信息）")
                else:
                    print(f"警告：state数据维度异常: {state_joint_data.shape[1]}")
                
                left_pos, left_ori, right_pos, right_ori = self.compute_forward_kinematics(state_joint_data)
                state_ee_data = {
                    'left_position': left_pos,
                    'left_orientation': left_ori,
                    'right_position': right_pos,
                    'right_orientation': right_ori
                }
            
            # 保存末端执行器数据到目标文件
            self._save_end_effector_data(target_file, action_ee_data, state_ee_data)
            
            print(f"✓ 处理完成: {target_file}")
            return target_file
            
        except ValueError as e:
            # 检查是否是维度不匹配错误
            if "数据维度不匹配" in str(e):
                print(f"⚠️ 数据维度不匹配，跳过文件: {e}")
                
                # 检查并删除可能已经生成的aligned_ee.h5文件
                folder_path = Path(input_h5_path).parent
                aligned_file = folder_path / "aligned_ee.h5"
                if aligned_file.exists():
                    aligned_file.unlink()
                    print(f"🗑️ 已删除无效文件: {aligned_file}")
                
                raise  # 重新抛出异常让调用者知道需要跳过
            else:
                # 其他ValueError，也重新抛出
                raise
        except Exception as e:
            # 其他异常也要检查并删除aligned_ee.h5文件
            print(f"❌ 处理过程中出现错误: {e}")
            
            folder_path = Path(input_h5_path).parent
            aligned_file = folder_path / "aligned_ee.h5"
            if aligned_file.exists():
                aligned_file.unlink()
                print(f"🗑️ 已删除无效文件: {aligned_file}")
            
            raise

    def cleanup(self):
        """清理资源"""
        # 清理FK计算器
        if self.fk_calculator is not None:
            try:
                self.fk_calculator.cleanup()
            except:
                pass
            self.fk_calculator = None
        
        if self.physics_client is not None:
            p.disconnect(self.physics_client)
            self.physics_client = None
            self.robot_id = None
            self.pybullet_ready = False
        
        if self.simplified_urdf_path and os.path.exists(self.simplified_urdf_path):
            os.remove(self.simplified_urdf_path)
            self.simplified_urdf_path = None 