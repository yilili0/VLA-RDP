# `train_rdp_wipe_dex.sh` 实验梳理

这份文档只解释一条已经跑通的训练链路：

- 入口脚本：`train_rdp_wipe_dex.sh`
- 任务配置：`reactive_diffusion_policy/config/task/unt_wipe_dex.yaml`
- AT 配置：`reactive_diffusion_policy/config/at/at_wipe_lift.yaml`
- Stage 1 配置：`reactive_diffusion_policy/config/train_at_workspace.yaml`
- Stage 2 配置：`reactive_diffusion_policy/config/train_latent_diffusion_unet_real_image_workspace1.yaml`

重点回答：

1. 这条实验的数据是什么格式
2. 数据在训练前做了什么处理
3. 两个阶段分别训练什么
4. 每个关键脚本/模块的输入输出是什么
5. 这种两阶段设计的意义是什么

## 1. 一句话总结这条实验

`train_rdp_wipe_dex.sh` 跑的是一条面向 `unt_wipe_dex` 任务的两阶段 RDP 训练链：

1. Stage 1 先训练一个 AT/VAE
   用动作序列 `action` 作为重建目标，用 `extended_obs` 作为时序条件。

2. Stage 2 再训练一个 Latent Diffusion Policy
   用图像和低频状态 `obs` 预测 latent action，再调用 Stage 1 训练好的 AT/VAE 解码回真实动作。

所以它不是直接“图像 -> 动作”，而是：

```text
obs(图像+状态)
  -> latent diffusion
  -> latent action
  -> AT/VAE + extended_obs(高频状态/力觉)
  -> real action
```

## 2. 这个实验的数据格式是什么

### 2.1 数据源路径

在 `unt_wipe_dex.yaml` 里，数据集路径写死为：

`/mnt/nas/yili/data/lerobot/unt/Wipe`

这说明这条训练链用的是你自己的 LeRobot 风格数据集，不是旧的 zarr 回放缓存。

### 2.2 目录结构

从目录看，这个数据集大致是：

```text
/mnt/nas/yili/data/lerobot/unt/Wipe/
├── data/
│   └── chunk-000/
│       ├── file-000.parquet
│       ├── file-001.parquet
│       └── ...
├── images/
│   ├── hand_left/
│   ├── hand_right/
│   └── top_head/
└── meta/
    ├── info.json
    ├── stats.json
    ├── tasks.parquet
    └── episodes/
```

所以可以把它理解成：

- `parquet`：主表，存帧级低维数据，可能也包含图像引用/图像列
- `images/`：相机图像资源
- `meta/`：数据集元信息、episode 划分、统计信息

### 2.3 在这条任务里，样本字段长什么样

`unt_wipe_dex.yaml` 定义了这一任务的 `shape_meta`。

动作维度：

- `action.shape = [26]`

注释里写得很清楚，这 26 维是：

- 左臂：`pos3 + quat4 + hand6`
- 右臂：`pos3 + quat4 + hand6`

总计：

- `13 + 13 = 26`

观测分两类：

### `obs`

这是给扩散策略看的“慢分支/主分支输入”：

- `top_head`: `[3, 800, 1280]`
- `hand_left`: `[3, 480, 848]`
- `hand_right`: `[3, 480, 848]`
- `state`: `[26]`

### `extended_obs`

这是给 AT/VAE 解码器看的“高频/时序条件”：

- `state`: `[26]`
- `wrench`: `[12]`

其中 `wrench` 是双臂 6D 力/力矩，共 12 维。

## 3. 数据进入训练前做了什么处理

### 3.1 数据集类

这条实验真正使用的数据集实现是：

- `reactive_diffusion_policy/dataset/lerobot_dataset_yl.py`
- 类名：`LeRobotDPDataset`

它不是沿用原仓库的 `real_image_tactile_dataset.py`，而是你自己接入的 LeRobot 数据读取层。

### 3.2 加载策略

这个数据集类做了两件很关键的事：

1. 低维数据优先从 `parquet` 一次性加载进内存
2. 图像按需读取，优先走 `images_extracted`，否则回退到 LeRobotDataset

这里的目的很明确：

- 降低 NAS/CPFS 网络 IO
- 避免每次取样都频繁扫 parquet
- 图像不整包预加载，防止内存爆掉

### 3.3 一个训练样本是怎么切出来的

`LeRobotDPDataset.__getitem__` 最终会调用 `_build_sequence_sample(idx, include_images=...)`。

它会从某个起始帧 `idx` 开始切一段长度为 `horizon` 的序列。

对当前 `wipe_dex`：

- `horizon` 由 `at_wipe_lift.yaml` 提供，是 `32`
- `n_obs_steps` 是 `2`

所以一个样本的时间组织大致是：

- 前 `2` 步提供给 `obs`
- 全 `32` 步提供给 `action`
- 全 `32` 步提供给 `extended_obs`

输出结构是：

```python
{
    "obs": {
        "top_head": ...,
        "hand_left": ...,
        "hand_right": ...,
        "state": ...
    },
    "action": ...,
    "extended_obs": {
        "state": ...,
        "wrench": ...
    }
}
```

### 3.4 `wrench` 的预处理

`unt_wipe_dex.yaml` 里定义了 `wrench_preprocess`：

- `enabled: true`
- `moving_average_window: 3`
- `subtract_initial_bias: false`
- 其余 clip 相关项当前基本关闭

这意味着当前主要做的是比较保守的平滑处理：

- 对力觉序列做滑动平均
- 暂时不做初始偏置减除
- 暂时不做强硬裁剪

这一步的意义：

- 减少单帧毛刺
- 保留原始力信号的大趋势
- 先不引入太强的人为裁剪假设

### 3.5 `skip_images=true` 的意义

在 `train_rdp_wipe_dex.sh` 的 Stage 1 里，脚本传了：

`+task.dataset.skip_images=true`

这会让数据集在 Stage 1 不加载图像，只取低维部分。

原因很合理：

- Stage 1 训练的是 AT/VAE，核心是动作建模和时序条件解码
- 这一阶段不需要视觉编码器
- 跳过图像能大幅减小 IO 和训练负担

## 4. Hydra 配置是怎么层层覆盖到这条实验上的

这条脚本最容易看乱的地方，就是很多参数不是写在脚本里，而是从 Hydra 配置链里一层层灌进去。

## 4.1 Stage 1 配置链

Stage 1 命令本质是：

```bash
python train.py \
  --config-name=train_at_workspace \
  task=unt_wipe_dex \
  at=at_wipe_lift \
  task.name=at_unt_wipe_dex_${TIMESTAMP} \
  logging.mode=offline \
  +task.dataset.skip_images=true
```

配置来源分层如下：

1. 基础训练模板
   `train_at_workspace.yaml`

2. 任务配置覆盖
   `task=unt_wipe_dex`

3. AT 超参数覆盖
   `at=at_wipe_lift`

4. 命令行 override 覆盖
   例如：
   - `task.name=...`
   - `logging.mode=offline`
   - `+task.dataset.skip_images=true`

最终效果：

- 任务数据结构来自 `unt_wipe_dex.yaml`
- VAE 架构超参数来自 `at_wipe_lift.yaml`
- 训练入口与 workspace 类型来自 `train_at_workspace.yaml`

## 4.2 Stage 2 配置链

Stage 2 命令本质是：

```bash
accelerate launch \
  train.py \
  --config-name=train_latent_diffusion_unet_real_image_workspace1 \
  task=unt_wipe_dex \
  at=at_wipe_lift \
  at_load_dir=${AT_LOAD_DIR} \
  logging.mode=offline
```

配置来源分层如下：

1. 基础 LDP 训练模板
   `train_latent_diffusion_unet_real_image_workspace1.yaml`

2. 任务配置覆盖
   `task=unt_wipe_dex`

3. AT 配置覆盖
   `at=at_wipe_lift`

4. 命令行 override 覆盖
   - `at_load_dir=...`
   - `logging.mode=offline`
   - 你额外传进来的其他 `key=value`

最终效果：

- `shape_meta` 来自 `unt_wipe_dex`
- `horizon / n_obs_steps / dataset_obs_temporal_downsample_ratio` 来自 `at_wipe_lift`
- 策略类型是 `LatentDiffusionUnetImagePolicy`
- `policy.at.load_dir` 会被设置成 Stage 1 找到的 VAE checkpoint

## 4.3 这条实验最关键的几个 Hydra 变量

### `task`

定义：

- 数据长什么样
- 数据从哪来
- 每个字段的 shape 和 type

这里由 `unt_wipe_dex.yaml` 决定。

### `at`

定义：

- AT/VAE 的时间长度
- latent 维度
- 是否用 RNN 解码器
- 是否用 VQ

这里由 `at_wipe_lift.yaml` 决定。

### `shape_meta`

这是整个模型接线的核心元信息。

它告诉模型：

- 哪些键是 rgb
- 哪些键是 low_dim
- action 多大
- extended_obs 里有什么

### `at_load_dir`

只在 Stage 2 重要。

它把 Stage 1 训练出来的 VAE checkpoint 接回 Stage 2。

没有这个，Stage 2 的 latent diffusion 只能预测 latent，没法用正确的 AT 解码回动作。

## 5. Stage 1 具体训练什么

## 5.1 入口

Stage 1 走的是：

- `train.py`
- `train_at_workspace.py`
- `VAE` 模型：`reactive_diffusion_policy/model/vae/model.py`

## 5.2 输入

Stage 1 的一个 batch 主要包含：

- `action`: `[B, horizon, 26]`
- `extended_obs.state`: `[B, horizon, 26]`
- `extended_obs.wrench`: `[B, horizon, 12]`

图像会被 `skip_images=true` 跳过。

## 5.3 它学的是什么

Stage 1 的目标不是做最终控制，而是学一个“动作压缩 + 条件重建器”。

更具体地说：

1. 把真实动作序列 `action` 编码成 latent
2. 再从 latent 解码回动作
3. 解码时使用 `extended_obs` 作为时序条件

在你这个配置里：

- `use_conv_encoder: True`
- `use_rnn_decoder: True`
- `use_vq: False`

所以它更准确地说是：

- 卷积式动作编码器
- RNN 条件解码器
- 非 VQ，走高斯 posterior/KL 这条路

## 5.4 Stage 1 的输入输出

### 输入

- 动作序列 `action`
- 高频条件 `extended_obs`

### 输出

训练时直接产出的是：

- 一个训练好的 VAE/AT checkpoint
- 对应 normalizer
- loss 日志

模型内部学到的是：

- 怎样把 32 步、26 维动作压成 latent
- 怎样在给定 `state + wrench` 时，把 latent 解码回动作序列

## 5.5 Stage 1 的意义

这一步的核心意义是把“动作生成难题”拆成两半：

1. 先学会一个稳定的动作 latent 表示
2. 再让扩散模型只预测 latent，而不是直接预测长动作序列

这通常比直接从视觉到动作更稳，尤其在双臂、灵巧手、带力觉条件的任务里更明显。

## 6. Stage 2 具体训练什么

## 6.1 入口

Stage 2 走的是：

- `train.py`
- `train_diffusion_unet_image_workspace1.py`
- `LatentDiffusionUnetImagePolicy`

## 6.2 输入

Stage 2 的一个 batch 会完整包含：

- `obs`
  - 图像：`top_head / hand_left / hand_right`
  - 低维状态：`state`
- `action`
- `extended_obs`
  - `state`
  - `wrench`

## 6.3 它学的是什么

Stage 2 不是直接重建 `action`，而是：

1. 先用 Stage 1 的 AT encoder 把真实 `action` 编码成 latent action
2. 对这个 latent action 做 diffusion 建模
3. 用 `obs` 作为条件去预测 latent action

也就是说，训练目标已经变成了：

```text
predict latent_action
instead of
predict raw_action
```

## 6.4 为什么 `extended_obs` 在 Stage 2 里还存在

这是这条设计里最容易误解的点。

虽然 Stage 2 的扩散条件主输入是 `obs`，但 `extended_obs` 并没有消失，因为：

- latent diffusion 预测出来的是 latent action
- 最终还要通过 AT/VAE 解码回真实动作
- 你的 VAE 解码器是 `use_rnn_decoder=True`
- 这个解码器需要 `extended_obs` 作为 temporal condition

所以 `extended_obs` 在 Stage 2 的角色是：

- 不是扩散模型主视觉条件
- 而是 latent -> action 解码时的高频条件

## 6.5 Stage 2 的输入输出

### 输入

- `obs`
- `action`
- `extended_obs`
- Stage 1 的 VAE checkpoint

### 输出

- 一个 Latent Diffusion Policy checkpoint
- `normalizer.pkl`
- 训练日志 / 验证指标

其中 `normalizer.pkl` 很重要，因为它保存了：

- `action` 的归一化
- `state` / `wrench` 的归一化
- `latent_action` 的归一化

Stage 2 里还会显式计算 `latent_action` 的 normalizer，这一步是 LDP 必需的。

## 7. 关键脚本与模块的输入/输出

## 7.1 `train_rdp_wipe_dex.sh`

### 输入

- shell flags
  - `--skip-vae`
  - `--retrain-vae`
  - `--vae-ckpt=...`
  - `--at-config=...`
- 额外 Hydra overrides
  - 例如 `dataloader.num_workers=0`

### 输出

- 调起 Stage 1 和 Stage 2
- 自动决定是否复用已有 VAE checkpoint
- 最终在 `data/outputs/...` 生成训练产物

### 意义

- 把多阶段训练流程封装成一条可重复执行的实验命令

## 7.2 `unt_wipe_dex.yaml`

### 输入

- 无运行时输入，它是静态配置

### 输出

- 定义任务的数据结构和数据路径
- 约束模型输入输出 shape

### 意义

- 它是“你的任务如何接入 RDP 框架”的接口层

## 7.3 `LeRobotDPDataset`

### 输入

- `dataset_dir`
- `shape_meta`
- `horizon`
- `n_obs_steps`
- `skip_images`
- `wrench_preprocess`

### 输出

- 单个样本：
  - `obs`
  - `action`
  - `extended_obs`
- normalizer 统计

### 意义

- 把 LeRobot 风格存储转成 RDP 训练需要的 batch 结构

## 7.4 `TrainATWorkspace`

### 输入

- `cfg.policy`
- `cfg.task.dataset`
- `cfg.optimizer`
- `cfg.training`

### 输出

- 训练好的 AT/VAE checkpoint
- 日志

### 意义

- 管理 Stage 1 的训练循环

## 7.5 `TrainDiffusionUnetImageWorkspace`

### 输入

- LDP policy 配置
- dataset
- Stage 1 产出的 VAE
- normalizer 配置

### 输出

- LDP checkpoint
- `normalizer.pkl`
- 验证和采样误差

### 意义

- 管理 Stage 2 的训练与 checkpoint 保存

## 8. 这条实验里几个最关键的超参数关系

## `horizon = 32`

来自 `at_wipe_lift.yaml`。

含义：

- 每个训练样本的动作序列长度是 32 步
- `extended_obs` 也按这个长度组织

## `n_obs_steps = 2`

含义：

- 主扩散分支只看前 2 步 `obs`
- 这是“少量低频视觉观测 -> 长动作块”的典型 chunk policy 结构

## `dataset_obs_temporal_downsample_ratio = 2`

含义：

- 策略内部在对齐动作和观测窗口时，会按 2 倍时间比处理
- 这关系到从 `action_pred` 里截取哪一段作为最终有效动作

## `action dim = 26`

含义：

- 最终控制量是双臂 pose + dex hand 的联合动作

## `extended_obs = state + wrench`

含义：

- 解码动作时不仅看状态，还看双臂力觉序列
- 这是这条任务相对“纯视觉 DP”最关键的增强点

## 9. 最终产物怎么理解

跑完这条脚本后，你最终得到的是两类模型资产：

### Stage 1 资产

- VAE/AT checkpoint

它定义了：

- 你的动作 latent 空间
- latent 如何在 `state + wrench` 条件下解码回真实动作

### Stage 2 资产

- Latent Diffusion Policy checkpoint
- `normalizer.pkl`

它定义了：

- 视觉/状态条件下如何生成 latent action
- 如何通过 Stage 1 的 AT 还原成动作序列

所以严格地说，最终线上推理并不是只靠 Stage 2 checkpoint，就能独立工作；它还依赖与之匹配的 Stage 1 AT/VAE。

## 10. 为什么这样设计是有意义的

这套设计的意义主要有四点。

### 10.1 把难问题拆开

直接做：

- 多相机图像 + 双臂状态 + 力觉 -> 32 步、26 维动作序列

难度很高。

拆成：

1. 先学动作 latent
2. 再学视觉到 latent

通常更稳。

### 10.2 高频信息和低频信息分工明确

- `obs` 负责视觉语义和低频状态
- `extended_obs` 负责高频时序条件

这样不会强迫视觉分支去直接吃掉全部高频动力学。

### 10.3 Stage 1 可以不加载图像

这让训练成本更可控，也让动作建模和视觉建模分离。

### 10.4 便于复用

如果任务动作结构相近，你可以复用某套 AT 超参数，甚至在合适情况下复用 VAE。

`train_rdp_wipe_dex.sh` 里其实已经在做这件事：

- 自动搜索当前任务已有 VAE checkpoint
- 找到就跳过 Stage 1

## 11. 对这条实验的现实判断

这条 `wipe_dex` 训练链已经不是原始仓库 README 的标准流程，而是你自己的定制版本，而且已经比较完整：

- 有独立 task config
- 有独立训练脚本
- 有自己的 LeRobot 数据接入
- 有自动复用 VAE checkpoint 的机制

从工程角度看，它已经像一个“单独可复现实验配方”了。

后续如果你继续整理文档，我建议围绕这类“可跑通的实验配方”来写，而不是试图先统一整个仓库。

## 12. 还可以继续补什么

如果你要，我下一步可以继续补两类文档中的任意一种：

1. 更偏使用手册
   我可以把 `train_rdp_wipe_dex.sh` 的常见运行命令、常见 override、输出目录怎么找 checkpoint，再写成“怎么跑”的手册。

2. 更偏模型细节
   我可以继续把：
   - `obs` 在视觉编码器里怎么编码
   - latent action 维度到底怎么变化
   - 推理时为什么要 `dataset_obs_temporal_downsample_ratio`
   再细拆一版。
