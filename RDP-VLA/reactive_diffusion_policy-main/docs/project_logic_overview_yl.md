# Project Logic Overview

这份文档的目标不是重构项目，而是先把当前代码的实际逻辑讲清楚，方便后续你自己决定要不要整理目录。

## 1. 先说结论

这个仓库现在是两层结构叠在一起：

1. 官方/原始 RDP 主干
   位置主要在 `reactive_diffusion_policy/`、`train.py`、`teleop.py`、`camera_node_launcher.py`、`record_data.py`、`post_process_data.py`、`eval_real_robot_flexiv.py`、`README.md`。

2. 你后续为自己任务接入的定制层
   典型包括 `train_rdp_yl.sh`、`reactive_diffusion_policy/config/task/unt_fold.yaml`、`unt_pull_dex.yaml`、`unt_wipe_dex.yaml`、`policy_server4.py`，以及仓库外部的 `deploy/` 相关脚本。

所以它看起来“乱”，不是因为完全没逻辑，而是因为：

- 一个原始研究代码仓库本来就覆盖了采集、后处理、训练、评估、真机部署很多阶段。
- 你又在这个基础上加了自己任务的数据接口、训练脚本和在线推理服务。
- 这些新增内容目前是“接进来了”，但还没有完全按统一规范收口。

换句话说：能读懂，逻辑是通的，只是边界不够整齐。

## 2. 项目主线是什么

这个项目的核心目标是：

1. 采集机器人多模态数据
2. 把原始记录转换成训练集
3. 训练两阶段模型
4. 离线评估 checkpoint
5. 真机在线推理部署

如果按时间顺序看，主流程基本是：

```text
teleop / camera / recorder
    -> 原始 pkl 记录
    -> post_process_data.py 转 zarr 或任务数据集
    -> train.py + Hydra config
       -> Stage 1: train_at_workspace (VAE / AT)
       -> Stage 2: train_diffusion_unet_image_workspace1 (Latent Diffusion Policy)
    -> eval_offline_dataset.py / eval_real_robot_flexiv.py
    -> policy_server4.py 或你 deploy/ 下服务脚本做在线推理
```

## 3. 目录应该怎么理解

### 3.1 核心 Python 包

`reactive_diffusion_policy/` 是真正的核心代码区，里面大致可以这样看：

- `config/`
  Hydra 配置入口。训练跑什么、数据长什么样、模型怎么拼，主要都在这里定。
- `dataset/`
  数据集读取与样本组织。
- `policy/`
  策略模型定义，主要是 DP 和 Latent DP。
- `model/`
  更底层的视觉编码器、扩散模块、VAE 等。
- `workspace/`
  训练控制器。`train.py` 最终就是实例化某个 workspace 然后 `run()`。
- `real_world/`
  真机相关，包括机器人、相机、传感器发布、遥操作、数据记录、在线推理辅助等。
- `common/`
  通用工具，比如日志、checkpoint、normalizer、PyTorch 工具。

### 3.2 仓库根目录脚本

根目录这些脚本大体分五类：

- 采集链路
  `teleop.py`
  `camera_node_launcher.py`
  `record_data.py`

- 数据处理
  `post_process_data.py`
  `extract_images_from_parquet.py`

- 训练与评估
  `train.py`
  `train_dp.sh`
  `train_rdp.sh`
  `train_rdp_yl.sh`
  `train_rdp_pull_dex.sh`
  `train_rdp_wipe_dex.sh`
  `eval_offline_dataset.py`
  `eval_real_robot_flexiv.py`

- 在线推理 / 服务
  `policy_server4.py`
  `vcamera_server.py`

- 调试 / 一次性脚本
  `test_checkpoint_yl.py`
  `dataloader_test_yl.py`
  `offline_inference_test.py`
  `test.py`
  `test2.py`

### 3.3 现在看起来“杂”的地方

这些目录/文件更多是运行产物或实验痕迹：

- `data/outputs/`
  Hydra/WandB 训练输出
- `outputs/`
  其他运行输出
- `wandb/`
  WandB 记录
- `debug_plots/`
  调试图
- `train.log`
  单次训练日志

这些不代表逻辑混乱，只是“代码”和“运行产物”混放了。

## 4. 训练系统到底怎么跑起来

### 4.1 总入口：`train.py`

`train.py` 很薄，基本只做三件事：

1. 通过 Hydra 读取配置
2. 从配置里的 `_target_` 找到具体 workspace 类
3. 实例化 workspace 并执行 `workspace.run()`

也就是说，真正的训练逻辑不在 `train.py`，而在：

- `reactive_diffusion_policy/workspace/train_at_workspace.py`
- `reactive_diffusion_policy/workspace/train_diffusion_unet_image_workspace.py`
- `reactive_diffusion_policy/workspace/train_diffusion_unet_image_workspace1.py`

### 4.2 为什么是两阶段

你现在主要用的是 RDP 这条线，不是单纯 DP。

RDP 训练一般分两阶段：

1. Stage 1：训练 AT / VAE
   配置入口是 `reactive_diffusion_policy/config/train_at_workspace.yaml`

2. Stage 2：训练 Latent Diffusion Policy
   配置入口是 `reactive_diffusion_policy/config/train_latent_diffusion_unet_real_image_workspace1.yaml`

其中：

- Stage 1 学的是动作的 latent 表达
- Stage 2 用图像 + 状态 + 高频信息去预测 latent action，再解码成动作

### 4.3 `workspace` 的职责

可以把 workspace 理解成“训练总控”：

- 实例化模型
- 实例化 dataset / dataloader
- 建 optimizer / scheduler / EMA
- 恢复 checkpoint
- 训练与验证循环
- 保存 normalizer 和 checkpoint

你改任务时，如果只是换数据字段、换任务、换 checkpoint 路径，通常主要改的是 config 和 shell 脚本，不一定要改 workspace。

## 5. 你的定制训练链路

### 5.1 `train_rdp_yl.sh` 是你现在最关键的训练入口

这个脚本已经不是官方 README 里的通用脚本，而是你自己的任务封装。它做了这些事：

1. 解析额外参数
   支持 `--skip-vae`、`--vae-ckpt=...`、`--at-config=...`、`--retrain-vae`

2. 激活 conda 环境
   默认是 `vlaRDP-yl`

3. 检测 GPU 数量
   然后决定 `accelerate launch` 的方式

4. 自动搜索已有 VAE checkpoint
   如果找到，会自动跳过 Stage 1

5. Stage 1 跑 `train_at_workspace`
   给 `task=unt_fold`

6. Stage 2 跑 `train_latent_diffusion_unet_real_image_workspace1`
   同样给 `task=unt_fold`，并把找到的 VAE checkpoint 传给 `at_load_dir`

所以对你现在这个项目来说，训练主入口不是“直接改 `train.py`”，而是“先看 `train_rdp_yl.sh` 如何拼配置”。

### 5.2 `unt_fold.yaml` 是你自己的任务接口层

`reactive_diffusion_policy/config/task/unt_fold.yaml` 很关键，因为它定义了：

- 动作维度 `action.shape: [16]`
- 低频观测 `obs`
  - `top_head`
  - `hand_left`
  - `hand_right`
  - `state`
- 高频扩展观测 `extended_obs`
  - `state`
  - `wrench`

这说明你在把自己的任务映射到 RDP 原框架时，做了一个重要适配：

- 图像和常规状态走 `obs`
- 高频力觉/力传感相关量走 `extended_obs`

这是合理的，也符合 Latent Diffusion Policy 想处理“慢视觉 + 快触觉/力觉”的原始设计。

### 5.3 你自己的数据集实现

在 `reactive_diffusion_policy/dataset/` 里，新增或重点相关的是：

- `lerobot_dataset_yl.py`

从命名和 `unt_fold.yaml` 的 `_target_` 看，你已经没有完全沿用原始 zarr 数据集，而是接到了你自己的 LeRobot 风格目录：

- `dataset_dir: /mnt/nas/yili/data/lerobot/unt/Pull`

这意味着你的项目现在其实有两条数据路线：

1. 原始 RDP 路线
   `record_data.py` -> `post_process_data.py` -> zarr -> `real_image_tactile_*_dataset.py`

2. 你自己的路线
   自有数据目录 -> `lerobot_dataset_yl.py` -> `unt_*` task config

这是当前“看起来杂”的核心原因之一。不是谁错了，而是两套数据接入方式同时存在。

## 6. 数据采集和后处理链路

### 6.1 采集阶段

官方原始链路里，数据采集主要靠三个脚本协同：

- `teleop.py`
  启动机器人服务、遥操作服务、ROS publisher

- `camera_node_launcher.py`
  根据设备映射启动相机/触觉发布节点

- `record_data.py`
  订阅数据并保存为原始记录文件

这条链更偏“实验室真机数据采集基础设施”。

### 6.2 `camera_node_launcher.py`

它的职责是：

- 先启动 `DeviceMappingServer`
- 从接口获取设备映射
- 根据映射启动不同类型 camera publisher
  - Realsense
  - USB
  - GelSight
  - McTac

所以它本质是“设备编排器”，不是模型逻辑。

### 6.3 `teleop.py`

它主要做：

- 根据 config 决定机器人类型
  - `flexiv-rizon`
  - `franka`
- 启动 robot server
- 启动 teleop server
- 启动机器人状态 publisher

这部分是“采集/真机控制基础设施”。

### 6.4 `record_data.py`

它读取 `real_world_env` 配置，创建 `DataRecorder` 节点，并把采集到的消息写成原始文件。

这里有一个很重要的现实判断：

- 这个脚本明显还带有比较强的原作者本地路径痕迹
  例如 `base_dir = /home/wendi/Desktop/reactive_diffusion_policy/data/...`

所以它能说明项目原始思路，但不一定是你当前训练链路仍在直接使用的版本。

### 6.5 `post_process_data.py`

这个脚本是把原始 `pkl` 记录转成训练数据。

它做的核心事情是：

- 遍历原始记录
- 通过 `DataPostProcessingManager` 把 sensor message 变成 `obs_dict`
- 抽取图像、机器人状态、触觉 marker、PCA embedding
- 生成 `state` / `action`
- 最终写成 zarr replay buffer

它是原始 RDP 数据流里很核心的一步，但从你现在的 `unt_fold.yaml` 看，你已经不一定完全依赖这条路径。

## 7. 推理和评估链路

### 7.1 `eval_offline_dataset.py`

这个脚本是离线检查模型预测质量的：

- 读取 checkpoint
- 恢复 workspace / policy
- 实例化 dataset
- 从 dataset 取样本
- 跑 `predict_action`
- 计算预测动作和 GT 动作的 MSE

适合验证：

- checkpoint 能不能正常加载
- 数据 shape 对不对
- `extended_obs` 是否接通
- 下采样 ratio 是否一致

### 7.2 `eval_real_robot_flexiv.py`

这是原项目里的“真机 rollout”入口：

- 恢复 checkpoint
- 构建 policy
- 实例化 `env_runner`
- 直接 `env_runner.run(policy)`

更偏官方实验评估流程。

### 7.3 `policy_server4.py`

这是你现在更关键的在线推理层之一。

它的实际作用是：

- 加载训练好的 RDP checkpoint
- 自动寻找配套 VAE checkpoint
- 恢复 normalizer
- 维护一段观测历史
- 把客户端发来的实时观测转换成模型输入
- 调用 `model.predict_action(...)`
- 通过 websocket 把动作序列回给客户端

这个文件说明你已经把“离线训练好的模型”包装成了“在线可调用服务”。

它不是原始官方结构的一部分，更像是你面向部署做的桥接层。

## 8. 当前项目里实际存在的“两套世界”

为了后面整理不打乱，必须先把这点说清楚。

你现在的仓库大概率同时存在两套相互重叠但不完全相同的使用方式：

### 世界 A：原始 RDP 论文/开源仓路线

- 配置围绕 `real_peel / real_wipe / real_lift`
- 数据来源是原始采集 + zarr 后处理
- 入口脚本是 README 里那套

### 世界 B：你现在自己的任务路线

- 配置围绕 `unt_fold / unt_pull_dex / unt_wipe_dex`
- 数据来源更偏你自己的 LeRobot 目录或自定义数据组织
- 训练入口是 `train_rdp_yl.sh`、`train_rdp_pull_dex.sh`、`train_rdp_wipe_dex.sh`
- 推理入口偏 `policy_server4.py` 以及仓库外 `deploy/`

这两套世界共用同一个模型框架，但：

- 数据入口不同
- task config 不同
- 部署入口不同
- 一些路径约定也不同

所以后面如果要整理，正确方向不是“把所有文件硬删掉”，而是先按这两层分区。

## 9. 我对当前代码状态的判断

### 9.1 能读懂吗

能，而且主干是通的。

### 9.2 乱在哪里

主要乱在“边界混合”，不是“逻辑崩坏”：

- 官方代码和你自己的任务定制混在一起
- 通用脚本和一次性实验脚本混在根目录
- 代码、数据、输出、调试图混在同一层级
- 有些脚本仍保留原作者路径
- 在线部署脚本和训练脚本没有统一命名体系

### 9.3 最值得保留的主骨架

如果只看逻辑骨架，最值得保留和围绕它整理的是：

- `reactive_diffusion_policy/`
- `reactive_diffusion_policy/config/`
- `train.py`
- `train_rdp_yl.sh` 及同类任务脚本
- `eval_offline_dataset.py`
- `policy_server4.py`

采集相关脚本则属于另一条相对独立的链路。

## 10. 如果后面要整理，建议先按这个思路，而不是立刻动手

你要求“整理前先问意见”，这个要求是对的。因为这个项目不能一上来就搬文件。

我建议后面如果真要整理，先确认你想要的是哪一种目标：

### 方案 A：只补文档，不动结构

适合你现在还在频繁跑实验的时候。

做法：

- 把训练主入口、部署主入口、任务配置说明写清楚
- 标注哪些是历史脚本，哪些是当前主用脚本

优点：

- 风险最低
- 不影响现有流程

### 方案 B：轻量整理，不改 import 路径

做法：

- 先把说明文档补齐
- 新建 `scripts/`, `legacy/`, `notes/` 之类目录
- 只移动明显一次性脚本
- 主训练/主部署脚本先不动

优点：

- 可读性提升明显
- 风险可控

### 方案 C：按“官方主干 / 你的任务扩展 / 部署层”彻底重组

做法：

- 重新规划目录
- 合并脚本命名规范
- 清理路径硬编码
- 统一训练和推理入口

优点：

- 长期最好维护

风险：

- 容易打断你当前能跑通的流程
- 必须先逐条确认依赖关系

## 11. 我建议你现在怎么用这份仓库

如果你现在的目标是“先能稳定继续训练和部署”，建议先把项目按下面方式理解：

- `reactive_diffusion_policy/`：内核，不轻易乱动
- `config/task/unt_*`：你的任务接口层
- `train_rdp_*.sh`：你的训练入口层
- `policy_server4.py` 和 `deploy/`：你的部署桥接层
- 其余采集链路脚本：保留，但先视为独立子系统

这会比试图一次性“全部收拾干净”更稳。

## 12. 下一步可做但我还没动的事

按你的要求，我现在只做梳理，不主动改目录。

如果你同意，下一步我可以继续做两类工作中的任意一种：

1. 继续补文档版梳理
   我可以再写一版更细的：
   - 每个关键脚本的输入/输出
   - 训练时 Hydra 配置如何层层覆盖
   - `unt_fold` 这类任务配置与模型输入的对应关系

2. 出一个“整理方案草案”
   只给迁移计划，不动文件：
   - 哪些文件属于主流程
   - 哪些文件可以归档到 `legacy/`
   - 哪些运行产物应该移出仓库根目录

在你明确同意之前，我不会直接改结构。
