# RDP 在线部署流程梳理

这份文档对应当前这两份文件：

- [rdp_serve_policy.py](/mnt/nas/yili/deploy/rdp_serve_policy.py)
- [rdp_client.py](/mnt/nas/yili/deploy/rdp_client.py)

目标是把在线部署流程拆清楚，方便你逐步检查哪一段有问题。

---

## 1. 整体结构

当前部署是典型的 `客户端 / 服务端` 结构。

### 服务端

服务端文件：

- [rdp_serve_policy.py](/mnt/nas/yili/deploy/rdp_serve_policy.py)

作用：

- 加载第二阶段 diffusion 权重
- 加载第一阶段 VAE / AT 权重
- 启动 websocket 服务
- 接收客户端观测
- 调 `predict_action(...)`
- 返回动作序列

### 客户端

客户端文件：

- [rdp_client.py](/mnt/nas/yili/deploy/rdp_client.py)

作用：

- 读取机器人当前实时观测
- 整理成 RDP 需要的输入格式
- 发给服务端推理
- 接收动作序列
- 展开成底层控制动作
- 执行到机器人

---

## 2. 在线推理主链路

当前在线部署不是读本地 episode，也不是先按数据集第一帧复位。

当前逻辑是：

1. 客户端启动
2. 客户端直接读取机器人当前实时状态
3. 客户端构造：
   - 三路图像
   - `state`
   - `wrench`
4. 客户端把这些观测发给服务端
5. 服务端内部调用 RDP 模型推理
6. 服务端返回 `actions`
7. 客户端把动作展开成底层控制格式
8. 客户端执行动作
9. 再读取下一帧实时观测，继续循环

一句话总结：

`实时观测 -> websocket -> RDP 推理 -> 动作返回 -> 机器人执行`

---

## 3. 模型内部推理逻辑

RDP 现在这套不是 diffusion 直接输出最终机器人动作。

内部逻辑是两段：

1. 第二阶段 diffusion policy 先生成 latent action
2. 第一阶段 VAE / AT 再把 latent 解码成具体动作

也就是：

`obs -> diffusion latent -> VAE/AT decode -> real action`

所以服务端必须同时加载两套权重：

- `--ckpt-path`
  第二阶段 diffusion 权重
- `--vae-ckpt-path`
  第一阶段 VAE / AT 权重

---

## 4. 客户端输入格式

客户端从机器人读取的原始观测字段是：

- `/camera/head_color`
- `/camera/hand_left_color`
- `/camera/hand_right_color`
- `observation/state`
- `observation/wrench`

其中：

- `observation/state` 是 `26` 维
- `observation/wrench` 是 `12` 维

### state 的定义

当前客户端按 `wipe/pull dex` 任务定义来拼：

- 左臂末端 pose：`7`
- 左手状态：`6`
- 右臂末端 pose：`7`
- 右手状态：`6`

总计：

- `7 + 6 + 7 + 6 = 26`

### 发给服务端前的字段映射

客户端不会把原始相机名直接发给服务端，而是会先映射成训练时使用的 key：

- `/camera/head_color` -> `top_head`
- `/camera/hand_left_color` -> `hand_left`
- `/camera/hand_right_color` -> `hand_right`

所以真正发给服务端的输入是：

```python
{
    "top_head": ...,
    "hand_left": ...,
    "hand_right": ...,
    "state": ...,
    "wrench": ...,
}
```

这和训练配置保持一致。

---

## 5. 服务端收到之后做什么

服务端收到客户端发来的这 5 个字段后，不是立刻单帧推理。

它会先做两件事：

1. 维护观测历史
   - `obs` 历史
   - `extended_obs` 历史
2. 按模型配置整理成张量

然后调用：

```python
self.model.predict_action(...)
```

这里内部已经包含：

- diffusion 采样 latent
- VAE / AT 解码动作

最后服务端返回：

```python
{
    "actions": ...
}
```

---

## 6. 客户端收到动作之后做什么

服务端返回的是 RDP 动作空间下的动作序列。

对于当前 dex 任务，单步动作是 `26` 维：

- 左臂 pose：`7`
- 左手：`6`
- 右臂 pose：`7`
- 右手：`6`

客户端收到后会先做两步：

1. 把 `26` 维动作展开成底层执行动作
2. 对相邻动作做插值，避免动作跳变过大

展开后的底层动作格式是：

- 左臂 pose：`7`
- 右臂 pose：`7`
- 左手：`6`
- 右手：`6`
- head：`2`
- waist：`2`
- wheel：`2`

总计：

- `32` 维

然后客户端调用机器人控制接口执行。

---

## 7. 启动顺序

### 第一步：启动服务端

先启动：

- [rdp_serve_policy.py](/mnt/nas/yili/deploy/rdp_serve_policy.py)

示例：

```bash
python /mnt/nas/yili/deploy/rdp_serve_policy.py \
  --ckpt-path /mnt/nas/yili/RDP-VLA/reactive_diffusion_policy-main/data/outputs/2026.04.22/11.38.30_train_latent_diffusion_unet_image_unt_wipe_dex/checkpoints/latest.ckpt \
  --vae-ckpt-path '/mnt/nas/yili/RDP-VLA/reactive_diffusion_policy-main/data/outputs/2026.04.21 wipe/18.30.36_train_vae_at_unt_wipe_dex_0421183032/checkpoints/latest.ckpt' \
  --port 8004 \
  --device cuda
```

### 第二步：启动客户端

再启动：

- [rdp_client.py](/mnt/nas/yili/deploy/rdp_client.py)

示例：

```bash
python /mnt/nas/yili/deploy/rdp_client.py \
  --host 127.0.0.1 \
  --port 8004 \
  --max-steps 1000 \
  --replan-steps 10
```

---

## 8. 每一步怎么检查

下面按排查顺序给。

### A. 服务端能不能起来

先检查：

```bash
python /mnt/nas/yili/deploy/rdp_serve_policy.py --help
```

如果这一步都不通，先别管模型。

启动服务端后，重点看日志里有没有：

- checkpoint 路径错误
- VAE checkpoint 路径错误
- `cuda` / `cpu` 设备错误
- 模型加载失败

正常情况下应该看到类似：

- 正在加载 RDP 模型
- 模型加载完成
- 启动 websocket 服务

### B. 客户端能不能起来

先检查：

```bash
python /mnt/nas/yili/deploy/rdp_client.py --help
```

如果 `--help` 都过不了，先解决环境依赖。

### C. 客户端能不能读取实时观测

客户端启动后，第一个关键点是：

- 是否能正常读取三路相机
- 是否能正常读取机器人状态
- 是否能正常读取 wrench

这里如果有问题，通常会报：

- 相机图像为空
- `state` 维度错误
- `wrench` 维度错误
- `Joint2EE` 不可用

### D. 服务端和客户端能不能通

如果服务端已经起了，客户端还报错，重点看：

- host / port 是否一致
- websocket 是否连通
- 服务端有没有收到消息

### E. 服务端返回的动作维度对不对

客户端收到服务端结果后，应该能解析出动作序列。

如果这一步有问题，通常表现为：

- 返回格式不是 `actions`
- 动作维度不是 `26`
- 服务端报推理异常

### F. 机器人执行是否正常

如果前面都通了，但机器人动作不对，重点就不再是 websocket，而是下面这三类语义问题：

- `state` 26 维定义和训练数据是否一致
- 手部 12 维顺序是否一致
- `Joint2EE` 输出的 pose / quat 顺序是否和训练一致

这一步最容易出现“代码能跑，但行为不对”。

---

## 9. 当前最可能出问题的地方

从工程角度看，最值得盯的不是网络通信，而是观测和动作语义。

### 风险 1：手部 12 维顺序不一致

客户端现在默认：

- 前 6 维是左手
- 后 6 维是右手

如果真机 SDK 返回顺序和训练采集时不一致，推理会错。

### 风险 2：四元数顺序不一致

当前默认按：

- `qx, qy, qz, qw`

如果训练或底层控制接口不是这个顺序，也会错。

### 风险 3：当前实时起始姿态偏离训练分布

现在在线部署是从机器人当前状态直接开始推理，不再按数据集初始帧复位。

这更符合在线部署，但也意味着：

- 如果当前姿态离训练分布太远
- 模型效果可能变差

### 风险 4：服务端 checkpoint 任务不匹配

例如：

- 用 `wipe` 的 checkpoint 跑 `pull` 场景

代码能跑，但动作未必对。

---

## 10. 推荐联调顺序

不要一上来就放机器人长时间执行。

推荐顺序：

### 第一步

先起服务端，确认模型加载成功。

### 第二步

起客户端，但只跑很短：

```bash
--max-steps 5
```

### 第三步

看客户端日志里：

- 初始 `state` 是否是 `26`
- `wrench` 是否是 `12`
- 服务端是否返回动作
- 每轮推理耗时是否正常

### 第四步

如果动作执行有问题，优先检查：

- 当前观测定义
- 手部顺序
- pose / quat 顺序

而不是先怀疑 websocket。

---

## 11. 一句话总结

这套在线部署现在的核心逻辑是：

- 客户端直接读取机器人当前实时观测
- 服务端内部先 diffusion 生成 latent
- 再 VAE / AT 解码成真实动作
- 客户端收到动作后展开执行

代码链路本身已经串起来了。

后面真正决定效果的，不是“能不能连上”，而是：

- 当前实时 `state / wrench / 图像`
- 是否和训练时的语义完全一致
