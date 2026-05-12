# Wrench Preprocess Ablation

这个清单用于验证 `wrench` 预处理是否真的改善了 RDP/AT 的稳定性，而不是只改变了输入分布。

## 当前实现

- 训练侧：`reactive_diffusion_policy/dataset/lerobot_dataset_yl.py`
- 部署侧：`reactive_diffusion_policy/env_runner/real_runner.py`
- 共享逻辑：`reactive_diffusion_policy/common/wrench_preprocess.py`
- `unt_fold` 默认配置：`reactive_diffusion_policy/config/task/unt_fold.yaml`

## 当前默认处理顺序

默认顺序已经调整为：

`bias -> outlier_clip -> smoothing -> delta_clip -> final_clip`

含义：

- `bias`：用前 `bias_frames` 帧均值做零偏参考，而不是单帧。
- `outlier_clip`：只用于抑制极端离群点，避免尖峰先污染平滑器。
- `smoothing`：支持因果滑动均值和 EWMA。
- `delta_clip`：限制相邻时刻最大跳变。
- `final_clip`：最后一步再做物理边界裁剪，保证最终输出绝对不越界。

## 推荐对照组

### 1. 基线组

关闭预处理：

```bash
bash train_rdp_yl1.sh task.wrench_preprocess.enabled=false
```

### 2. 保守平滑组

使用当前默认的 3 帧因果均值：

```bash
bash train_rdp_yl1.sh
```

### 3. 更强平滑组

如果毛刺依然明显，可以尝试更强一点的因果平滑：

```bash
bash train_rdp_yl1.sh task.wrench_preprocess.moving_average_window=5
```

如果更希望保留快速响应，也可以尝试只开 EWMA：

```bash
bash train_rdp_yl1.sh \
  task.wrench_preprocess.moving_average_window=1 \
  task.wrench_preprocess.ewma_alpha=0.4
```

### 4. 限制跳变组

如果问题主要是瞬时尖峰，而不是整体噪声，可以在平滑之外加跳变裁剪：

```bash
bash train_rdp_yl1.sh \
  task.wrench_preprocess.delta_clip_value="[0.5,0.5,0.5,0.2,0.2,0.2,0.5,0.5,0.5,0.2,0.2,0.2]"
```

数值需要按你的力/力矩单位重新调，不建议直接照搬。

### 5. 零偏校正组

如果怀疑每段数据起始存在静态偏置，可以打开前 N 帧均值扣除：

```bash
bash train_rdp_yl1.sh \
  task.wrench_preprocess.subtract_initial_bias=true \
  task.wrench_preprocess.bias_frames=5
```

## 建议优先看的指标

### Stage 1: AT / VAE

- `train_vae_recon_loss`
- `val_vae_recon_loss`
- `train_encoder_loss`
- `val_encoder_loss`

判断标准：

- loss 曲线是否更平滑，是否减少异常抖动。
- 收敛末期是否更低，或者至少更稳定。

### Stage 2: Latent Diffusion

- `train_loss`
- `train_action_mse_error`
- 如果你后面加了验证集，也看 `val_loss`

判断标准：

- `train_loss` 是否减少大幅抖动。
- `train_action_mse_error` 是否下降，或者相同水平下动作更平滑。

## 数据侧快速检查

建议在训练前先抽几段 episode，把原始和预处理后的 `wrench` 画出来，重点看：

- 每一维的峰值数量是否明显减少。
- 接触发生时的大趋势是否仍然保留。
- 是否出现明显滞后，导致接触反应变慢。
- 最终输出是否仍然严格落在 `clip_value` 物理边界内。

如果预处理后把真实接触峰也抹掉了，AT 往往会学到更“钝”的闭环反应。

## 部署侧检查

如果后续把同一配置传到 `env_runner`：

- 看输出动作是否少抖动。
- 看接触初期是否更稳。
- 看扰动后是否更快恢复，而不是更慢。

如果部署时感觉“稳了但反应慢了”，通常说明平滑过强，应先减小：

- `moving_average_window`
- 或关闭 `ewma_alpha`
- 或放宽 `delta_clip_value`

## 推荐调参顺序

1. 先只开 `moving_average_window=3`。
2. 如果尖峰仍明显，再加 `delta_clip_value`。
3. 如果仍有高频抖动，再尝试 `ewma_alpha`。
4. 除非确实有静态零偏问题，否则先不要开 `subtract_initial_bias`。

## 运行器接法

`RealRunner` 已支持 `wrench_preprocess` 参数。实际部署时，建议让运行配置复用任务里的同一组参数，例如：

```yaml
env_runner:
  wrench_preprocess: ${task.wrench_preprocess}
```

这样训练和部署才会保持同一份 `wrench` 预处理逻辑。部署侧当前会复用底层 `obs_buffer` 环形缓冲，并根据滤波配置自动请求足够长的历史窗口，避免滑动均值或 EWMA 只在极短切片上退化。
