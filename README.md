# Baseline 2 · D2-AFH

本分支从 D2-AFH 实验所用的 `4b0caad` 创建。固定起点为 `baseline2-v1.0`。后续实验可以从此标签建立独立工作树。

## 模型

- 术前和术中编码器分别学习 Stem 与 Layer1，共享 Layer2 和 FPN。
- 术前 FPN 经 Anchor Feature Head 后用于 3D 点采样。图像 token 直接使用原始 FPN。
- 每节椎体 32 个点，单头池化，保留完整 MProj。Pose Flow 从标准高斯噪声起步。
- 默认 seed 42，batch 12，学习率 1.4e-4，EMA 0.998，200 轮稳定训练加 30 轮 WSD。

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
