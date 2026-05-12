#!/usr/bin/env python3
"""
H5文件末端执行器位姿计算入口脚本
输入: H5文件(包含关节数据) + URDF文件
输出: 包含末端执行器位姿的H5文件
"""
import os
import sys
import argparse
from pathlib import Path
from joint2ee import Joint2EE

def main():
    parser = argparse.ArgumentParser(description='计算机器人末端执行器位姿')
    parser.add_argument('input_h5_folder', help='输入H5文件路径')
    parser.add_argument('--urdf_file', '-u', default='examples/unt/kinematics/data/A2D.urdf', help='URDF文件路径')
    parser.add_argument('--overwrite', action='store_true', help='是否覆盖已存在的aligned_ee.h5文件')
    
    args = parser.parse_args()
    
    # 检查输入文件
    input_h5_folder = Path(args.input_h5_folder)
    urdf_file = Path(args.urdf_file)
    
    if not input_h5_folder.exists():
        print(f"错误: 输入H5文件不存在: {input_h5_folder}")
        return 1
    
    if not urdf_file.exists():
        print(f"错误: URDF文件不存在: {urdf_file}")
        return 1
    
    print(f"输入H5文件夹: {input_h5_folder}")
    print(f"输入URDF文件: {urdf_file}")
    print(f"覆盖模式: {'开启' if args.overwrite else '关闭'}")
    print("-" * 50)
    
    def find_h5_folders(folder_path):
        """递归查找包含aligned_joints.h5文件的文件夹"""
        folder_path = Path(folder_path)
        h5_folders = []
        
        # 获取当前文件夹下的所有子目录
        subdirs = [d for d in folder_path.iterdir() if d.is_dir()]
        
        for subdir in subdirs:
            aligned_joints_path = subdir / 'aligned_joints.h5'
            
            # 如果找到aligned_joints.h5文件，将此文件夹添加到结果中
            if aligned_joints_path.exists():
                h5_folders.append(str(subdir.relative_to(input_h5_folder)))
            else:
                # 检查子目录下是否全部都是文件夹
                subdir_contents = list(subdir.iterdir())
                subdirs_only = [item for item in subdir_contents if item.is_dir()]
                files = [item for item in subdir_contents if item.is_file()]
                
                # 如果没有文件，只有子文件夹，则递归查找
                if len(subdirs_only) > 0 and len(files) == 0:
                    print(f"深入查找子文件夹: {subdir}")
                    nested_folders = find_h5_folders(subdir)
                    h5_folders.extend(nested_folders)
        
        return h5_folders
    
    trajs = find_h5_folders(input_h5_folder)
    
    processed_count = 0
    skipped_count = 0
    
    # 创建Joint2EE实例并处理文件
    for traj in trajs:
        aligned_ee_path = os.path.join(input_h5_folder, traj, 'aligned_ee.h5')
        
        # 检查文件是否已存在
        if os.path.exists(aligned_ee_path) and not args.overwrite:
            print(f"跳过文件: {traj} (aligned_ee.h5已存在)")
            skipped_count += 1
            continue
            
        print(f"处理文件: {traj}")
        with Joint2EE(str(urdf_file)) as joint2ee:
            result_file = joint2ee.process_single_file(
                os.path.join(input_h5_folder, traj, 'aligned_joints.h5'), 
                aligned_ee_path
            )
            print(f"✓ 处理完成: {result_file}")
            processed_count += 1
            print("-" * 50)
    
    print(f"\n处理总结:")
    print(f"  - 处理完成: {processed_count} 个文件")
    print(f"  - 跳过文件: {skipped_count} 个文件")
    print(f"\n文件现在包含:")
    print(f"  - 完整的原始数据结构") 
    print(f"  - 腰部数据作为关节数据的前两个维度")
    print(f"  - state/end/position: 左右手位置 (6维)")
    print(f"  - state/end/orientation: 左右手四元数 (8维)")
    print(f"  - action/end/position: 左右手位置 (6维)")
    print(f"  - action/end/orientation: 左右手四元数 (8维)")
    
    return 0

if __name__ == "__main__":
    sys.exit(main()) 
