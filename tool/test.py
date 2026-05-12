import h5py

# 请替换为你目录下任意一个具体的 .h5 文件路径
file_path = "/mnt/data/yili/RDP-VLA/data/3854/17471/337092/aligned_joints.h5"

with h5py.File(file_path, 'r') as f:
    def print_structure(name, obj):
        print(name)
    
    print("文件内的所有数据项：")
    f.visititems(print_structure)

import h5py

with h5py.File(file_path, 'r') as f:
    wrench_data = f['state/end/wrench'][:]
    print(f"Wrench shape: {wrench_data.shape}")
    # 如果 shape 的最后一维是 6，则确定为六维力数据