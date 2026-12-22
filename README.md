# Baseline 2 · D2-AFH

本分支从 D2-AFH 实验所用的 `4b0caad` 创建。固定起点为 `baseline2-v1.0`。后续实验可以从此标签建立独立工作树。

## 模型

- 术前和术中编码器分别学习 Stem 与 Layer1，共享 Layer2 和 FPN。
- 术前 FPN 经 Anchor Feature Head 后用于 3D 点采样。图像 token 直接使用原始 FPN。
- 每节椎体 32 个点，单头池化，保留完整 MProj。Pose Flow 从标准高斯噪声起步。
- 默认 seed 42，batch 12，学习率 1.4e-4，EMA 0.998，200 轮稳定训练加 30 轮 WSD。

## 可选实验 · M3 与物理分块 RoPE

| seed 42，均使用共享 QKV | Windows | exp_3090 |
| --- | --- | --- |
| 仅改掩码 | [M3](configs/v1_fpn_fast_d2_afh_m3_s42.json) | [M3](configs/v1_fpn_fast_d2_afh_m3_s42_3090.json) |
| M3 + 以下三项 | [完整方案](configs/v1_fpn_fast_d2_afh_m3_physics_s42.json) | [完整方案](configs/v1_fpn_fast_d2_afh_m3_physics_s42_3090.json) |

在 `uni_attn` 中独立设置各项，省略时保持 B2。Token 顺序为 A（术前点）、I（术中图像）、P（术前图像）。箭头表示左侧 Query 读取右侧 K/V。每个 Query 的所有可见 Key 共享一次 Softmax。

- `mask_mode` 默认 `baseline`。`m3` 允许 A 读 A/I、I 读 A/I/P、P 只读 P。AFH 仍采样术前图像，I 仍可传递 P 的信息。
- `aa_xyz_rope: true` 只改 A→A。头 1、2 保留 UV，头 3、4 按 6/6/4 对旋转共同渲染坐标 XYZ。三轴频率均从 1 到 π/16 对数采样，再除以等中心每 Patch 的毫米数（当前 15.13 mm，非等距像素取行列间距几何平均）。
- `projection_bias` 保留原 UV/UVD，在 A→I、I→A 或双向（`direction` 为 `a_to_i`、`i_to_a`、`both`）加上 `-min(cap, strength × d² / (2 × sigma_mm²))`。d 为从术前投影到 Patch 中心的偏移按该点深度换算的横向毫米数。示例宽度 20 mm、强度 0.25、上限 2 仅为实验初值，小位移偏好尚待验证，强度为 0 时关闭。
- `ip_partial_uv: true` 只改 I→P，每头 U、V 各保留覆盖最高和最低频的 4 对，其余相位归零，通道仍参与点积。I→I、P→P 不变。

开关不增加可学习参数。同一 `qkv_mode` 可严格加载旧权重，改变配置应另设输出目录。训练前按 [AGENTS.md](AGENTS.md) 做单轮检查。

## 入口

训练入口按平台选择 [Windows](configs/v1_fpn_fast_d2_afh_s42.json) 或 [exp_3090](configs/v1_fpn_fast_d2_afh_s42_3090.json)。
使用新实验名，避免与已有输出目录重复。以下命令只用于明确选择计算目标后的单轮检查。

```powershell
# Windows
C:\Users\bjy\.conda\envs\py310-rpf\python.exe -m b1_uniattn.train --output H:\code_space\b1-uniattn\runs\baseline2_s42_smoke1 --below-normal --stop-epoch 1

# exp_3090
.\scripts\remote.ps1 run baseline2_s42_smoke1 -ExtraArgs @("--stop-epoch", "1", "--below-normal")
```

远端单次运行默认 D2-AFH s42，`-SeedPair` 顺序运行 D2-AFH s42、s43。显式的 `-SeedPair -Fast` 和 `-SeedPair -Legacy` 仍用于旧基线。训练输出保存在工作树外，详见 [AGENTS.md](AGENTS.md)。

## 固定权重验证

原始权重位于 exp_3090 的 `/root/data-fs/b1-uniattn/runs/d2_afh_v1_s42/checkpoint_ema.pt`。Git 标签只保存代码与配置。

- SHA-256 `0887c928d6a604ba2a54b608578dce98a8a44e004d0dc355ece5d21344232b37`
- 训练第 230 轮最终 EMA，验证集 829 对，推理 seed 2026，4 步，batch 32。
- 原始 3090 结果为平均 TRE 2.397 mm，中位 1.751 mm，P95 5.302 mm。
- 在同一台 4090 上以本地数据路径分别运行原版和精简版，829 对样本的 TRE 最大绝对差为 0 mm。首批编码器侧向卷积、AFH、首次速度和最终位姿编码逐元素一致。此检查验证固定权重推理，不代表重新训练复现。

## 历史版本

保留共享编码器和无 AFH 路径以兼容旧基线权重和 D2 对照。非默认实验可在独立工作树中按下表恢复。运行目录、权重和本地笔记均不纳入 Git。

| 代码版本 | 适用实验 |
| --- | --- |
| `4b0caad` | 原版 D2-AFH、D4、SplitPatch、P2、A/E/R 系列及旧实验队列 |
| `3433dac` | DreamPose |
| `921bfc1` | SpineDiT |
| `4b7b43b` | G1、G2、G3 |
