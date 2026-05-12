import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from matplotlib.patches import Patch

# 1. 数据准备
data = {
    '节点名称': ['电动机', 'PLC', '继电器', '电网跳电', '励磁系统', '船舶电网', 
                 '主机控制系统', '短路', '受潮', '电磁制动器', '接触器', '热继电器误动作'],
    '节点度': [145, 33, 24, 18, 16, 15, 15, 14, 14, 14, 14, 14],
    '类别': ['装备', '装备', '装备', '故障现象', '装备', '装备', 
             '装备', '故障现象', '故障原因', '装备', '装备', '故障现象']
}

df = pd.DataFrame(data)
# 反转数据以使数值最大的排在最上方
df = df.iloc[::-1].reset_index(drop=True)

# 2. 全局样式与字体设置
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS'] # 适配不同系统的中文字体
plt.rcParams['axes.unicode_minus'] = False
fig, ax = plt.subplots(figsize=(8, 8), dpi=120) # 设置为正方形尺寸且不过大

# 3. 颜色与渐变设计
# 为每个类别定义基础色系
cmaps = {
    '装备': plt.cm.Blues,
    '故障现象': plt.cm.Reds,
    '故障原因': plt.cm.Oranges
}

# 动态计算每个柱子的渐变色（同类别内，数值越大颜色越深）
colors = []
for idx, row in df.iterrows():
    cat = row['类别']
    val = row['节点度']
    # 提取该类别的所有值用于归一化计算颜色深度
    cat_vals = df[df['类别'] == cat]['节点度']
    min_val, max_val = cat_vals.min(), cat_vals.max()
    
    # 归一化处理，避免颜色过浅 (范围限制在 0.4 到 0.8 之间)
    if max_val == min_val:
        intensity = 0.6
    else:
        intensity = 0.4 + 0.4 * ((val - min_val) / (max_val - min_val))
    
    colors.append(cmaps[cat](intensity))

# 4. 绘制水平条形图
bars = ax.barh(df['节点名称'], df['节点度'], color=colors, height=0.65, edgecolor='none')

# 5. 添加数值标签
for bar in bars:
    width = bar.get_width()
    ax.text(width + 2, bar.get_y() + bar.get_height()/2, f'{int(width)}', 
            va='center', ha='left', fontsize=10, color='#666666', fontweight='light')

# 6. 图例设计
legend_elements = [
    Patch(facecolor=cmaps['装备'](0.6), label='装备'),
    Patch(facecolor=cmaps['故障现象'](0.6), label='故障现象'),
    Patch(facecolor=cmaps['故障原因'](0.6), label='故障原因')
]
ax.legend(handles=legend_elements, loc='lower right', frameon=True, 
          fancybox=True, shadow=False, borderpad=0.8)

# 7. 细节美化
ax.set_title('Top中心节点度分析', fontsize=16, pad=20, color='#333333', fontweight='bold')
ax.set_xlabel('节点度（连接关系数）', fontsize=12, color='#555555')

# 隐藏右侧和上侧边框线，弱化左侧和下侧边框线
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_color('#dddddd')
ax.spines['bottom'].set_color('#dddddd')

# 添加弱化的垂直网格线
ax.grid(axis='x', linestyle='--', alpha=0.4, color='#cccccc')
ax.set_axisbelow(True) # 确保网格线在柱子底层

plt.tight_layout()
plt.show()