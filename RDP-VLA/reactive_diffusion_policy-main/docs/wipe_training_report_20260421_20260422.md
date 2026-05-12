# Wipe 任务训练结果说明

## 1. 说明范围

本文只说明一次完整的 `unt_wipe_dex` 训练结果，分为两阶段：

- 第一阶段：VAE / AT  
  路径：`/mnt/nas/yili/RDP-VLA/reactive_diffusion_policy-main/data/outputs/2026.04.21 wipe/18.30.36_train_vae_at_unt_wipe_dex_0421183032`

- 第二阶段：Latent Diffusion Policy  
  路径：`/mnt/nas/yili/RDP-VLA/reactive_diffusion_policy-main/data/outputs/2026.04.22/11.38.30_train_latent_diffusion_unet_image_unt_wipe_dex`

本文目标不是解释全部代码，而是回答三个问题：

1. 这次训练到底跑了什么
2. 当前结果客观上处于什么水平
3. 下一步怎样做离线推理验证

## 2. 训练对象

本次任务是 `unt_wipe_dex`，数据来自：

- `/mnt/nas/yili/data/lerobot/unt/Wipe`

任务输入输出结构如下：

- 输入观测 `obs`
  - `top_head` 图像
  - `hand_left` 图像
  - `hand_right` 图像
  - `state`，26 维

- 高频条件 `extended_obs`
  - `state`，26 维
  - `wrench`，12 维

- 动作目标 `action`
  - 26 维

整体方法沿用了 RDP 的两阶段训练思路，但任务、数据格式和机器人接口已经是本项目自己的定制版本，不是原作者论文实验的逐项复现。

## 3. 第一阶段结果：VAE / AT

### 3.1 训练配置

从保存的 `.hydra/config.yaml` 看，本阶段核心配置如下：

- task: `at_unt_wipe_dex_0421183032`
- dataset: `/mnt/nas/yili/data/lerobot/unt/Wipe`
- `horizon = 32`
- `n_obs_steps = 2`
- `training.device = cuda:0`
- `logging.mode = offline`
- `skip_images = true`

也就是说，第一阶段没有加载图像，主要学习动作序列和高频条件之间的编码/解码关系。

### 3.2 产物

本阶段最终产物包括：

- `checkpoints/latest.ckpt`
- `checkpoints/epoch=0600-train_loss=0.002628.ckpt`
- `logs.json.txt`

说明训练完整跑到了 600 epoch，并且成功保存了最终 checkpoint。

### 3.3 指标

从日志中可以直接读到：

- 最后一轮 `train_loss = 0.0026279`
- 最后一轮 `val_loss = 0.0026306`
- 最优 `train_loss ≈ 0.0013404`，出现在 epoch 595
- 最优 `val_loss ≈ 0.0026268`，也出现在 epoch 595

整体趋势是从初始：

- `train_loss ≈ 0.667`

下降到末期：

- `train_loss ≈ 0.0026`

从纯数值上看，第一阶段收敛是充分的。

### 3.4 对第一阶段结果的客观看法

这一阶段结果总体是好的，但有一个必须说明的限制：

- 当时 `unt_wipe_dex.yaml` 的 `val_ratio = 0.0`

在当前代码实现里，这意味着：

- 所谓 `val_loss` 不是独立验证集指标
- 它本质上还是在训练集上计算出来的

所以第一阶段可以得出两个结论：

- 可以确认模型已经学会了动作重建，训练本身是成功的
- 不能仅凭这个 `val_loss` 就证明泛化能力很好

换句话说，第一阶段结果“作为训练成功的证据”是成立的；“作为泛化已经可靠的证据”还不够。

## 4. 第二阶段结果：Latent Diffusion Policy

### 4.1 训练配置

从保存的 `.hydra/config.yaml` 看，本阶段使用了：

- task: `unt_wipe_dex`
- dataset: `/mnt/nas/yili/data/lerobot/unt/Wipe`
- `horizon = 32`
- `n_obs_steps = 2`
- `dataset_obs_temporal_downsample_ratio = 2`
- `at_load_dir = /mnt/nas/yili/RDP-VLA/reactive_diffusion_policy-main/data/outputs/2026.04.21/18.30.36_train_vae_at_unt_wipe_dex_0421183032/checkpoints/latest.ckpt`

即第二阶段确实正确接入了第一阶段的 VAE/AT checkpoint。

### 4.2 产物

本阶段最终产物包括：

- `checkpoints/latest.ckpt`
- `checkpoints/epoch=0330-train_loss=0.129.ckpt`
- `normalizer.pkl`
- `logs.json.txt`

这里有两个 checkpoint 需要区分：

- `latest.ckpt`：最后一次保存
- `epoch=0330-train_loss=0.129.ckpt`：按 `train_loss` 选出的 top-k checkpoint

从命名可以看出，当前保留下来的最佳训练 checkpoint 是 epoch 330。

### 4.3 指标

从训练日志中能读到几个相对可靠的信号：

- 初始 `train_loss` 大约在 `1.01 ~ 1.10`
- 训练后期 `train_loss` 大约落在 `0.10 ~ 0.15`
- 末期记录中可以看到 `train_action_mse_error ≈ 0.0069`

同时，top-k checkpoint 停在：

- `epoch = 330`
- `train_loss = 0.129`

而日志最后一轮是：

- `epoch = 400`
- `train_loss ≈ 0.133 ~ 0.154` 波动

这说明第二阶段在中后期没有持续稳定变好，330 轮附近已经接近这次训练的较优位置。

### 4.4 对第二阶段结果的客观看法

第二阶段结果不能说失败，但也不能说很理想。

可以比较客观地描述为：

- 训练确实收敛了，loss 从约 1.0 下降到了 0.1 左右
- 模型已经学到了一部分映射关系，不是完全没学到
- 但从训练后期波动和 best checkpoint 停在 330 epoch 这一点看，后期提升有限
- 当前缺少独立验证集和离线推理结果，无法证明它在未见样本上的表现稳定

更重要的是：

- 本阶段没有真正的 `val_loss`

原因不是代码坏了，而是：

- 当前 `unt_wipe_dex.yaml` 里 `val_ratio = 0.0`
- 第二阶段代码只会在 `val_ratio > 0` 时跑验证

因此当前第二阶段的结论只能写成：

- “训练完成且损失下降明显”
- 不能写成：
  - “模型效果已经可靠”
  - “泛化已经验证通过”

## 5. 对整体训练结果的结论

如果只从“有没有跑通”看：

- 第一阶段跑通了，而且收敛比较充分
- 第二阶段也跑通了，模型确实学到了东西

如果从“当前结果是否已经足够好”看：

- 第一阶段没问题，作为动作编码器/解码器可以继续用
- 第二阶段目前只能说是初步可用，证据还不够强

客观评价应该是：

- 这次训练达到了“方法接通、模型成型”的阶段
- 但还没到“效果可以放心宣称很好”的阶段

造成这个判断偏保守的原因不是单纯 loss 数字，而是：

1. 缺少真正独立的 holdout 验证
2. 缺少标准化的离线推理结果
3. 第二阶段后期 improvement 不明显

## 6. 当前日志体系的问题

本次产物里还有一个现实问题：

- 第二阶段 `logs.json.txt` 的写入格式不完全规范，后处理分析不方便

这不影响 checkpoint 本身是否可用，但会影响：

- 自动画曲线
- 稳定提取每个 epoch 的统计值
- 汇报时快速对比多次实验

这件事不需要现在立刻改训练代码，但后面如果继续做实验管理，建议单独收拾一下日志写法。

## 7. 下一步建议：先做离线推理，再谈继续调参

当前最值得做的不是立刻重训，而是先做一次标准化离线推理验证。

原因：

- 第一阶段已经有可用 checkpoint
- 第二阶段也有可用 checkpoint
- 现在最缺的是“它在离线样本上到底预测得怎样”

## 8. 离线推理建议方案

建议直接用项目里的：

- `eval_offline_dataset.py`

做法是固定使用第二阶段的 best checkpoint，先跑少量样本，再扩成一批样本统计。

推荐优先测试的 checkpoint：

- `/mnt/nas/yili/RDP-VLA/reactive_diffusion_policy-main/data/outputs/2026.04.22/11.38.30_train_latent_diffusion_unet_image_unt_wipe_dex/checkpoints/epoch=0330-train_loss=0.129.ckpt`

推荐的离线验证命令思路：

```bash
python eval_offline_dataset.py \
  --config-name=train_latent_diffusion_unet_real_image_workspace1 \
  task=unt_wipe_dex \
  at=at_wipe_lift \
  ckpt_path=/mnt/nas/yili/RDP-VLA/reactive_diffusion_policy-main/data/outputs/2026.04.22/11.38.30_train_latent_diffusion_unet_image_unt_wipe_dex/checkpoints/epoch=0330-train_loss=0.129.ckpt \
  sample_idx=0 \
  num_samples=20
```

离线推理至少要回答三个问题：

1. 动作 MSE 大概是多少
2. 预测动作的第一步与 GT 的偏差多大
3. 随机抽样时，误差是稳定的还是只在个别样本上好

如果离线推理结果还可以，再考虑：

- 真机在线部署
- 再调 Stage 2 超参数

如果离线推理结果明显一般，就优先从这些方向排查：

- 是否需要真正的 train/val 划分
- `wrench` 预处理是否合适
- 第二阶段是否训练过长
- 是否需要缩小或调整模型/学习率

## 8.1 本次离线推理结果

本次已经实际完成了一次离线推理检查，使用的是：

- Stage 1 VAE：  
  `/mnt/nas/yili/RDP-VLA/reactive_diffusion_policy-main/data/outputs/2026.04.21 wipe/18.30.36_train_vae_at_unt_wipe_dex_0421183032/checkpoints/latest.ckpt`

- Stage 2 LDP：  
  `/mnt/nas/yili/RDP-VLA/reactive_diffusion_policy-main/data/outputs/2026.04.22/11.38.30_train_latent_diffusion_unet_image_unt_wipe_dex/checkpoints/latest.ckpt`

- 数据集：  
  `/mnt/nas/yili/data/lerobot/unt/Wipe`

- 评估样本范围：  
  `sample_idx=0`, `num_samples=5`

模型输出结果如下：

- `Dataset size: 13051`
- `Sample range: [0, 5)`
- 每个样本输出动作形状：`(1, 29, 26)`
- 对齐后的 GT 动作形状：`(1, 29, 26)`

逐样本 MSE：

- Sample 0: `0.000000`
- Sample 1: `0.000000`
- Sample 2: `0.000000`
- Sample 3: `0.008444`
- Sample 4: `0.000000`

平均 MSE：

- `Mean MSE over 5 sample(s): 0.001689`

从打印出的第一步动作对比看，前 4 个样本里大多数维度已经非常接近 GT，误差量级非常小；但第 3 个样本存在明显更高的误差，把整体平均值拉高了。

### 对这次离线推理结果的判断

如果只看这 5 条样本，结果比“感觉一般般”要好一些，至少说明：

- 模型不是完全没学到
- 对部分样本，预测动作和 GT 已经相当接近
- 当前 checkpoint 可以认为具备基本可用性

但这组结果还不能直接得出“整体效果很好”，原因有三个：

1. 样本数太少  
   当前只看了前 5 条样本，代表性不足。

2. 样本不是随机抽取  
   现在评估的是 `[0, 5)` 这一段连续样本，不足以覆盖整个数据分布。

3. 结果里已经出现单样本误差抬高  
   Sample 3 的 `MSE=0.008444` 说明模型在局部片段上并不完全稳定。

因此，当前更稳妥的结论是：

- 这次训练得到的模型在离线数据上已经能给出较接近 GT 的动作预测
- 但还需要扩大离线评估样本范围，才能判断是否“整体稳定”

## 8.2 下一步建议的离线评估方式

建议至少再补三组离线推理：

1. 前段样本  
   例如 `sample_idx=0, num_samples=20`

2. 中段样本  
   例如 `sample_idx=3000, num_samples=20`

3. 后段样本  
   例如 `sample_idx=8000, num_samples=20`

这样可以判断：

- 模型是不是只对前面一小段样本效果好
- 中后段是否也保持相近误差水平
- 是否存在某些片段系统性失稳

## 8.3 现阶段要不要做图

建议：可以做，但不需要一上来就做很复杂的图。

当前最值得做的图只有两类：

1. 离线推理误差柱状图  
   横轴是 sample index，纵轴是 MSE。  
   用来直观看样本间误差波动。

2. 单个样本的动作曲线对比图  
   选 1 到 2 个维度，把 `pred_action` 和 `gt_action` 在 29 步上的变化画出来。  
   用来判断模型是整体有偏、局部抖动，还是只在个别时间点出错。

不建议现在先做太多图，原因是：

- 目前样本数还太少
- 先补足 20 到 60 条离线评估，再画图更有说服力

## 9. 建议的后续动作顺序

当前建议按这个顺序推进：

1. 用 epoch 330 checkpoint 做离线推理
2. 固定一批样本，形成可复用的离线评估集合
3. 记录 MSE 和若干可视化样例
4. 如果离线结果一般，再决定是否重训 Stage 2

不建议现在立刻下结论说：

- “模型效果很好”

更稳妥的表述应该是：

- “训练流程已经完整跑通，第一阶段收敛充分，第二阶段初步收敛，但当前仍需通过离线推理进一步验证效果。”


测试：
conda activate vlaRDP-yl

python eval_offline_dataset.py \
  --config-name=train_latent_diffusion_unet_real_image_workspace1 \
  task=unt_wipe_dex \
  at=at_wipe_lift \
  'at_load_dir=/mnt/nas/yili/RDP-VLA/reactive_diffusion_policy-main/data/outputs/2026.04.21 wipe/18.30.36_train_vae_at_unt_wipe_dex_0421183032/checkpoints/latest.ckpt' \
  ckpt_path=/mnt/nas/yili/RDP-VLA/reactive_diffusion_policy-main/data/outputs/2026.04.22/11.38.30_train_latent_diffusion_unet_image_unt_wipe_dex/checkpoints/latest.ckpt \
  sample_idx=0 \
  num_samples=5 \
  eval_device=cuda:0


离线推理结果表明，这次 wipe 任务训练出来的模型已经具备基本预测能力。在抽取的前 5 条离线样本中，4 条样本的动作预测误差都非常小，单样本 MSE 分别约为 4.58e-8、1.75e-7、4.75e-8 和 4.89e-8，预测动作与真实动作在首步对比上也基本重合。仅有 1 条样本出现了相对明显的偏差，MSE 为 8.44e-3，导致这 5 条样本的平均 MSE 被拉高到 0.001688882531。因此，这组结果不能简单归类为“整体效果一般”，更准确的判断是：模型在多数样本上已经能够较准确地复现目标动作，但稳定性还不完全一致，存在少数片段误差明显偏大的情况。现阶段可以认为模型已经学到了有效映射关系，具备继续验证和优化的价值，但还需要扩大离线评估样本范围，进一步判断这种异常点是个别现象，还是在某类动作片段上存在系统性问题。

 服务端启动示例：
python /mnt/nas/yili/deploy/rdp_serve_policy.py \
  --ckpt-path /mnt/nas/yili/RDP-VLA/reactive_diffusion_policy-main/data/outputs/2026.04.22/11.38.30_train_latent_diffusion_unet_image_unt_wipe_dex/checkpoints/latest.ckpt \
  --vae-ckpt-path '/mnt/nas/yili/RDP-VLA/reactive_diffusion_policy-main/data/outputs/2026.04.21 wipe/18.30.36_train_vae_at_unt_wipe_dex_0421183032/checkpoints/latest.ckpt' \
  --port 8004 \
  --device cuda




客户端启动示例：
python /mnt/nas/yili/deploy/rdp_client.py \
  --host 127.0.0.1 \
  --port 8004 \
  --max-steps 1000 \
  --replan-steps 10

