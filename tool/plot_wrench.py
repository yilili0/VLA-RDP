import h5py
import matplotlib.pyplot as plt
import numpy as np

file_path = '/mnt/data/yili/RDP-VLA/data/3854/17471/336480/aligned_joints.h5' 

with h5py.File(file_path, 'r') as f:
    wrench = f['state/end/wrench'][:]  # (362, 12)

# 创建画布
fig, axs = plt.subplots(2, 1, figsize=(12, 10), sharex=True)

# 绘制前 6 维 (假设为左手 Left Effector)
for i in range(6):
    axs[0].plot(wrench[:, i], label=f'Dim {i}')
axs[0].set_title('Wrench Dimensions 0-5 ( Left Arm)')
axs[0].legend(loc='upper right', ncol=2)
axs[0].set_ylabel('Value')

# 绘制后 6 维 (假设为右手 Right Arm)
for i in range(6, 12):
    axs[1].plot(wrench[:, i], label=f'Dim {i}')
axs[1].set_title('Wrench Dimensions 6-11 ( Right Arm)')
axs[1].legend(loc='upper right', ncol=2)
axs[1].set_ylabel('Value')
axs[1].set_xlabel('Timesteps')

plt.tight_layout()
plt.savefig('/mnt/data/yili/wrench_visualization.png')
print("可视化图表已保存至: /mnt/data/yili/wrench_visualization.png")