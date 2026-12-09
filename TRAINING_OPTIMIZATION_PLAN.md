# `b1-uniattn` 零缓存训练效率优化与 WSD 退火实施规范（v2 定稿）

> **版本**：v2.0（已整合 [notes/REVIEW.md](notes/REVIEW.md) 全部 P0/P1 及选定 P2 评审意见，可直接交付 Builder 实施）  
> **代码基线**：`5d5ffb2`（PyTorch 2.5.1+cu124，SciPy 1.15.2，NumPy 2.2.6）  
> **核心原则**：**零自定义数据缓存**、**零模型结构修改（`b1_uniattn/model/` 零改动）**、**100% 向后兼容基线配置与历史 Checkpoint**、**WSD 状态机全链路防坑**

---

## 1. 实测背景与架构决策

### 1.1 实测硬件与数据集基准（已由只读实测验证）
- **数据集规模**：训练集 **6,659 对**（`bs=6` 为 **1,110 步/轮**，`bs=12` 为 **555 步/轮**）；验证集 **829 对**（85 个病例，829 个独立 folder）。
- **模型规模**：273 个参数张量（5.94 M 参数）；2 个持久 buffer（`pose_flow.attention_mask`、`pose_flow.time_embedding.freqs`）。
- **数据加载实测**：
  - 训练 `__getitem__` 仅 `6.6–7.5 ms/样本`（`coarsen_mass` 含 5 次 `cdist` 仅占 `0.33 ms`）；`bs=12, num_workers=4` 在本地 Windows 吞吐约 `35 ms/批`（远快于 GPU 单步 >100 ms），主要额外开销是 Windows 非持久化每轮重新 spawn 耗时 `~6.7 s`。
  - 验证集主进程 `_eval_points_cache`（仅 ~6.4 MB）命中后每样本 `5.9 ms`，全量 829 对读盘约 `~5 s`（每 5 轮平摊 `< 1 s/轮`）。
- **双算力资源实测**：
  - **远端 `exp_3090`（主力共享机）**：RTX 3090 24 GB / 48 核 / 172 GiB RAM（可用 143 GiB，含 110 GiB Linux Page Cache）/ **`Swap: 0B`** / **`ulimit -n = 1024`** / `/root/data-tmp` 仅剩 31 GB（xfs）/ `/root/data-fs` 剩 4.1 TB（NFSv3）；基线 `bs=6` 单轮 ~125 s（~113 ms/step），GPU 利用率 47%，显存 1,980 MiB。
  - **本地 Windows**：RTX 4090 24 GB / 64 GiB RAM（可用 ~34.7 GiB）。
- **瓶颈定位**：两台机器均**不受数据 IO 限制**，主要瓶颈在于 `bs=6` 纯 FP32 算力闲置、每步 ~12 次 GPU→CPU 同步、每步 546 次 EMA 微小 kernel 启动，以及 `bs=1` 串行验证。

### 1.2 关键取舍与不变量
- **不做自定义数据缓存**：零额外磁盘文件、零进程死占内存，完全依托 Linux 可回收 Page Cache + 4 worker 异步 `DataLoader`。
- **不做持久化验证 worker**：验证留主进程（`val_num_workers=0`）直接复用 `_eval_points_cache` + `bs=32` 批量 GPU 推理，避免 FD 占用、内存翻倍、冷读 mask 和 RNG 污染。
- **不改 `b1_uniattn/model/`**：训练开 TF32 全程生效（经评估 2⁻¹¹ 相对截断约 ~0.04 mm，远小于 TRE 且 `forward` 内局部 `full_fp32` 护不住 `backward`），**仅对 `evaluate()` 强制 `@full_fp32()`** 确保跨实验评估可比。
- **不做 BF16、不做种子归因/正则化改动**：保持本次 PR 聚焦纯粹的训练效率与 WSD 退火。
- **不可破坏的不变量（[AGENTS.md §5](AGENTS.md#L57-L60)）**：
  - 保留 [b1_uniattn/dataset.py](b1_uniattn/dataset.py) 全部防泄漏与完整性检查，及 `train.py`/`evaluate.py` 的 NaN/Inf 守卫（loss 有限性检查保持在 `backward()` 之前）；
  - Windows 与 Linux 配置严格分离；原基线配置 `configs/v1_fpn_s{42,43}{,_3090}.json` 零修改；
  - 所有新配置键均为可选且**缺省行为严格等价于基线**；`model_config()` **绝不向配置字典注入未填写的缺省键**；
  - [tests/test_baseline.py](tests/test_baseline.py)、[tests/test_equivalence.py](tests/test_equivalence.py)、[tests/test_resume.py](tests/test_resume.py) 保持零修改全绿。

---

## 2. 改动文件清单

| 文件 | 类型 | 改动摘要 |
|---|---|---|
| [b1_uniattn/config.py](b1_uniattn/config.py) | 修改 | `allow_tf32` 控制、`@contextmanager full_fp32()`、新可选配置键严格校验（不注入缺省键） |
| [b1_uniattn/checkpoint.py](b1_uniattn/checkpoint.py) | 修改 | 新增单文件原子完整状态快照 `save_state_snapshot(...)`（含 `ema_state` 与 `best_ema`） |
| [b1_uniattn/evaluate.py](b1_uniattn/evaluate.py) | 修改 | `@full_fp32()`、外层 `fork_rng`、默认 `batch_size=1` 向后兼容、支持 `batch_size=32` 主进程批量推理、新增 `centroid_delta_lps_mm` / `eval_batch_size` / `inference_ms_per_batch` |
| [b1_uniattn/train.py](b1_uniattn/train.py) | 修改 | 显式 `persistent_workers` + 独立 sampler generator、压缩每步同步（~12→4）、`float64` `totals_gpu`、resume 后构建 `_foreach` EMA 参数对、可选 `fused_adamw`、`interim_case_count=None` 兼容、`stop_epoch` 不改评估日程、WSD 调度与 `--cooldown-from` 状态机、`timing`（含 `ckpt_sec`）与跨平台 `--below-normal` |
| [scripts/remote.ps1](scripts/remote.ps1) | 修改 | 启动命令 `> '$LOG_FILE'` 改为 `>> '$LOG_FILE'`，防止同 `ExpName` 续跑覆盖历史日志 |
| `configs/v1_fpn_fast_s{42,43}.json` | 新增 | 本地 Windows 方案 A 快速配置（`bs=12, lr=1.4e-4, ema_decay=0.998, allow_tf32=true`） |
| `configs/v1_fpn_fast_s{42,43}_3090.json` | 新增 | 远端 `exp_3090` 方案 A 快速配置（`num_workers=4, prefetch_factor=2` 适配 `ulimit -n=1024`） |
| `tests/test_efficiency_wsd.py` | 新增 | 覆盖全部 P0/P1 边界、持久化续跑等价、批量评估容差与 RNG 不变、WSD/Cooldown 状态机及 CUDA `_foreach` EMA 的 `unittest` 套件 |

> **零改动文件**：`b1_uniattn/dataset.py`、`b1_uniattn/model/*`、`b1_uniattn/pose_codec.py`、`b1_uniattn/geometry.py`、`configs/v1_fpn_s{42,43}{,_3090}.json`。

---

## 3. 逐模块实施规范（精确到函数、边界与防坑点）

### 3.1 `b1_uniattn/config.py`
1. **`runtime(config)`**：
   - `allow_tf32 = bool(config['training'].get('allow_tf32', False))`
   - 设置 `torch.backends.cuda.matmul.allow_tf32 = allow_tf32` 与 `torch.backends.cudnn.allow_tf32 = allow_tf32`；
   - 保留 `torch.set_num_threads(config['training']['cpu_threads'])`。
2. **`@contextmanager def full_fp32()`**：
   - 进入时保存 `matmul.allow_tf32` 与 `cudnn.allow_tf32`，均置为 `False`，在 `finally` 中恢复。
3. **`model_config(config)` 可选键校验（严格只读校验，不向返回字典注入任何缺省键）**：
   - `training.allow_tf32`：若存在，`type(v) is bool`。
   - `training.fused_adamw`：若存在，`type(v) is bool`。
   - `training.persistent_workers`：若存在，`type(v) is bool`；若为 `True`，须满足 `training['num_workers'] > 0`（否则抛 `ValueError`）。
   - `training.prefetch_factor`：若存在，须为 `None` 或 `type(v) is int and v >= 1`；若非 `None`，须满足 `training['num_workers'] > 0`。
   - `training.state_snapshot_every_epochs`：若存在，须为 `None` 或 `type(v) is int and v >= 1`。
   - `training.lr_schedule`：若存在，须为 `dict`：
     - `type == 'wsd'`，键集合 $\subseteq \{\text{'type'}, \text{'decay\_start'}, \text{'decay\_steps'}, \text{'floor'}\}$；
     - `decay_steps`：`type(v) is int` 且（`v == 0` 或 `v >= 2`）；
     - `decay_start`：`type(v) is int and v >= 0`，且当 `decay_steps > 0` 时 `decay_start >= training['warmup_steps']`；
     - `floor`：`type(v) in (int, float)`（排除 `bool`）、`math.isfinite(v)` 且 `0.0 <= v <= 1.0`。
   - `validation.val_batch_size`：若存在，`type(v) is int and v >= 1`。
   - `validation.interim_eval_raw`：若存在，`type(v) is bool`。
   - `validation.interim_case_count`：若存在，须为 `None` 或 `type(v) is int and v >= 1`。

---

### 3.2 `b1_uniattn/checkpoint.py`
1. **保留原有 `save_checkpoint`、`save_ema_checkpoint`、`save_snapshot`、`load_model` 签名与格式**；`save_checkpoint` 增加可选参数 `cumulative_lr_sum=None`（仅在传入非 `None` 时写入 `cumulative_lr_sum` 键，确保旧测试与旧格式兼容）。
2. **新增 `save_state_snapshot(path, model, ema_state, optimizer, scheduler, shuffle, config, epoch, step, best, best_ema, cumulative_lr_sum=None)`**：
   - 将完整训练状态（`save_checkpoint` 的全部字段）与 `ema_state`（转 CPU 张量）、`best_ema`（及可选 `cumulative_lr_sum`）写入**单个原子文件**（`_atomic_save`，例如 `snapshots/epoch0120_state.pt`，约 96 MB），并写入标记 `kind='state_snapshot'`。
   - 用途：允许在主线训练**仍在运行**或已跑过某轮之后，无竞态地从任意已保存的状态快照轮拉出 WSD Cooldown 分支。

---

### 3.3 `b1_uniattn/evaluate.py`
1. **`to_device(batch, device, non_blocking=False)`**：增加可选 `non_blocking=False`。
2. **`_make_batch_noise(indices, seed, q_shape, device)`**：
   - 对批内每个 `dataset_index` `idx` 分别 `torch.manual_seed(seed + int(idx))` 采样 `torch.randn(q_shape, device=device, dtype=torch.float32)` 再 `torch.stack`，保证与 `bs=1` 随机流完全一致。
3. **`evaluate(...)` 原地升级（默认 `batch_size=1` 保持基线完全兼容）**：
   ```python
   @torch.no_grad()
   @full_fp32()
   def evaluate(model, dataset, device, steps, seed, output,
                indices=None, selection_indices=None, save_pose=False,
                batch_size=1, num_workers=0):
   ```
   - 校验 `type(batch_size) is int and batch_size >= 1`、`type(num_workers) is int and num_workers >= 0`。
   - **全程外层 `fork_rng`**：将整个数据迭代与推理循环都包裹在 `with torch.random.fork_rng(devices=devices):` 内，确保调用 `evaluate()` 前后全局 CPU/CUDA RNG 状态零变化。
   - **两种加载路径**：
     - 当 `num_workers == 0`（默认与训练中验证路径）：直接在主进程按 `range(0, len(indices), batch_size)` 切分 `chunk`，读取 `samples = [dataset[i] for i in chunk]`（充分复用主进程 `dataset._eval_points_cache`），对 tensor 键执行 `torch.stack` 后 `to_device(..., device, non_blocking=False)`（若在 CUDA 上且 `batch_size > 1`，可对 stack 后张量 `.pin_memory()` 再 `non_blocking=True`）。
     - 当 `num_workers > 0`（仅独立 CLI 显式指定时）：用 `DataLoader(Subset(dataset, indices), batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=(device.type == 'cuda'), generator=torch.Generator().manual_seed(seed))` 迭代，并**逐批收集并断言 `seen_indices == indices`（含顺序完全一致）**。
   - **批内推理与统计**：
     - 噪声种子严格使用真实 `dataset_index`（`seed + int(idx)`），严禁使用批内位置 `position`。
     - 每批在 `model.predict_pose(inputs, steps, noise=noise)` 前后各执行 1 次 `torch.cuda.synchronize(device)`，记录 `batch_ms` 和 `per_sample_ms = batch_ms / len(chunk)`。
     - 保留全输出有限性校验（NaN/Inf 立即抛 `RuntimeError('Nonfinite evaluation output')`）。
     - 计算三维质心差 `centroid_delta = prediction['frame_intra_lps'][..., :3, 3] - batch['frame_intra_lps'][..., :3, 3]`，每条 case 写入 `centroid_delta_lps_mm`（`[5, 3]`）；保留 `save_pose=True` 写入 `pose_matrices`。
     - `summary` 新增 `eval_batch_size=batch_size` 与 `inference_ms_per_batch=distribution(batch_times_ms)`，并在 `inference_ms_semantics` 中标注 `'latency_ms'`（`bs==1`）或 `'amortized_throughput_ms'`（`bs>1`）。
     - 仅当 `selection_indices is not None` 时写入 `selection_num_samples` 与 `selection_mean_tre_mm`（不改变旧输出键集合）。
4. **CLI (`evaluate.py::main`)**：
   - 新增 `--batch-size`（int，默认 `1`，与旧行为对齐）与 `--num-workers`（int，默认 `0`）；
   - 指定 `--index` 单样本推理时强制 `batch_size=1, num_workers=0`。

---

### 3.4 `b1_uniattn/train.py`

#### A. DataLoader（修复 P0-1：续跑与连续训练严格同序）
```python
nw = t['num_workers']
persistent = bool(t.get('persistent_workers', False))
if persistent:
    sampler = RandomSampler(train, generator=shuffle)
    loader = DataLoader(
        train,
        batch_size=t['batch_size'],
        sampler=sampler,
        generator=torch.Generator().manual_seed(t['seed']),
        num_workers=nw,
        persistent_workers=True,
        pin_memory=(device.type == 'cuda'),
        prefetch_factor=t.get('prefetch_factor', 2),
    )
else:
    loader_kwargs = dict(
        batch_size=t['batch_size'],
        shuffle=True,
        generator=shuffle,
        num_workers=nw,
        pin_memory=(device.type == 'cuda'),
    )
    if nw > 0 and 'prefetch_factor' in t and t['prefetch_factor'] is not None:
        loader_kwargs['prefetch_factor'] = t['prefetch_factor']
    loader = DataLoader(train, **loader_kwargs)
```
- 当 `persistent_workers` 未设置或为 `False` 时，逐字保持基线 `DataLoader` 抽签行为，绝不影响旧配置续跑；
- 当 `persistent_workers=True` 时，`shuffle` 仅被 `RandomSampler` 的 `randperm` 消耗，断点续跑与连续训练的 batch 索引和 `shuffle_rng` 逐位一致；
- 验证阶段**不使用多进程验证 loader**，直接在主进程传 `batch_size=v.get('val_batch_size', 1), num_workers=0` 调用 `evaluate()`。

#### B. GPU 去冗余、向量化 EMA 与耗时统计（修复 P1-12、P2-1/3/4/5）
1. **压缩同步（~12 次 → 4 次，保留前向与梯度两道 NaN/Inf 守卫）**：
   - 保留 `train_step(model, batch, optimizer, scheduler, grad_clip)` 返回 `dict[str, float]`；新增内部 `_train_step_tensors(...)`：
     - `metric_keys = tuple(terms.keys())`
     - `metric_vec = torch.stack([terms[k].detach() for k in metric_keys])`
     - `if not torch.isfinite(metric_vec).all(): raise RuntimeError('Nonfinite training loss')`（在 `backward()` 之前拦截）
     - `terms['loss'].backward()`
     - `norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip, error_if_nonfinite=True)`
     - `optimizer.step(); scheduler.step()`
     - 返回 `metric_keys, torch.cat((metric_vec, norm.detach().reshape(1)))`
   - epoch 内在 GPU 上用 **`torch.float64`** 累加 `totals_gpu += n_b * step_vec.double()`，epoch 末 1 次 `.cpu().tolist()`。
2. **向量化 EMA（修复 P1-12：必须在 `if saved:` 之后构建参数对）**：
   - 辅助函数 `ema_pairs(ema_state, model)`：
     ```python
     ema_p = [ema_state[k] for k, _ in model.named_parameters()]
     mod_p = [p.detach() for _, p in model.named_parameters()]
     ema_b = [ema_state[k] for k, _ in model.named_buffers() if k in ema_state]
     mod_b = [b.detach() for k, b in model.named_buffers() if k in ema_state]
     if len(ema_p) != len(mod_p) or any(a.shape != b.shape for a, b in zip(ema_p, mod_p)):
         raise RuntimeError('EMA parameter mismatch')
     ```
   - `update_ema(ema_state, model, decay, step, pairs=None)`：未传 `pairs` 时当场构造（兼容外部单测调用）；浮点参数执行 `torch._foreach_mul_(ema_p, d)` + `torch._foreach_add_(ema_p, mod_p, alpha=1.0 - d)`，buffer 用循环 `for eb, mb in zip(ema_b, mod_b): eb.copy_(mb)`（覆盖全部 2 个持久 buffer）。
   - 在 `formal()` 中，**必须等到 `if saved:` 重建 `ema_state` 完成之后**再调用 `pairs = ema_pairs(ema_state, model)`！
3. **可选 `fused_adamw`**：
   - 拆出 `build_optimizer(model, settings)`：当 `bool(settings.get('fused_adamw', False))` 且 `next(model.parameters()).is_cuda` 时传 `fused=True` 给 `torch.optim.AdamW`；
   - 保留 `optimizer_for(model, settings, warmup)` 返回 `(optimizer, scheduler_for(optimizer, settings, warmup))` 以兼容 [tests/test_baseline.py](tests/test_baseline.py#L9)。
4. **耗时观测与跨平台低优先级**：
   - `--below-normal` 在 `main()` 最早期（**创建 worker 之前**）执行：Windows 调用 `SetPriorityClass(..., 0x00004000)`，Linux（`hasattr(os, 'nice')`）调用 `os.nice(5)`；
   - `metrics.jsonl` 每轮记录 `timing: {data_sec, train_sec, val_sec, epoch_sec, prev_ckpt_sec, peak_allocated_mib}`（metrics 行先于 checkpoint 写入，所以 `prev_ckpt_sec` 记录上一轮的写盘耗时，本进程首轮为 `null`）（`data_sec` 用迭代器包裹 `for batch in loader` 精确计入取批等待耗时；`ckpt_sec` 精确计入写盘耗时，便于观测 NFS 开销）。

#### C. 中期验证、评估日程与末轮角色（修复 P0-2、P0-4、P2-8）
- `subset = None if v.get('interim_case_count') is None else fixed_validation_indices(val.records, v['interim_case_count'], t['validation_seed'])`
- 统一选模打分函数：
  ```python
  def score_of(summary, subset):
      return summary['selection_mean_tre_mm'] if subset is not None else summary['point_tre_mm']['mean']
  ```
- **评估日程严格不依赖 `stop_epoch`（P0-4）**：只看 `validation_due(epoch, t['epochs'], v)`；`indices = None if epoch == t['epochs'] else subset`。
- **`interim_eval_raw = v.get('interim_eval_raw', True)`**：
  - 当 `interim_eval_raw` 为 `True`（所有旧配置）：行为与基线完全一致（中期评 Raw `log_steps` + EMA `pose_steps`，维护 `checkpoint_best.pt` 与 `checkpoint_ema_best.pt`，末轮 `final/` 评 `('best', 'last', 'ema_best', 'ema')`）；
  - 当 `interim_eval_raw` 为 `False`（新 fast 配置）：验证轮仅评 EMA，不维护 `checkpoint_best.pt`；到达 `last_epoch == t['epochs']` 时，`final/` **显式**评估 `('last', 'ema_best', 'ema')`（不再静默 `exists()` 跳过，防止掩盖保存 bug）。
- 若 `t.get('state_snapshot_every_epochs')` 非空且 `epoch % t['state_snapshot_every_epochs'] == 0`，写入单文件 `snapshots/epochXXXX_state.pt`。

#### D. WSD 学习率调度与 `--cooldown-from` 状态机（修复 P0-3、P1-7）
1. **`lr_factor` 与 `scheduler_for`（纯函数闭包，严禁 `partial` 或带属性类）**：
   ```python
   def lr_factor(step, warmup, decay_start=0, decay_steps=0, floor=0.1):
       if step < warmup:
           return (step + 1) / warmup
       if not decay_steps or step < decay_start:
           return 1.0
       progress = min(1.0, (step - decay_start) / (decay_steps - 1))
       return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))

   def scheduler_for(optimizer, settings, warmup, step=0):
       lr = settings['learning_rate']
       for group in optimizer.param_groups:
           if group.setdefault('initial_lr', lr) != lr:
               raise ValueError('Checkpoint initial_lr differs from learning_rate')
       schedule = settings.get('lr_schedule', {})
       d_start = schedule.get('decay_start', 0)
       d_steps = schedule.get('decay_steps', 0)
       floor = schedule.get('floor', 0.1)
       def factor(s):  # 必须是 types.FunctionType 闭包，防止 LambdaLR.load_state_dict 覆盖属性
           return lr_factor(s, warmup, d_start, d_steps, floor)
       return torch.optim.lr_scheduler.LambdaLR(optimizer, factor, last_epoch=step - 1)
   ```
2. **`cooldown_schedule(saved, settings, decay_epochs, steps_per_epoch, floor=None)`**：
   - 硬校验：
     1. 源配置 `lr_schedule.decay_steps` 必须为 `0`（禁止二次退火）；
     2. `saved['epoch'] >= 1` 且 `saved['global_step'] >= settings['warmup_steps']`（禁止 warmup 前退火）；
     3. `saved['global_step'] == saved['epoch'] * steps_per_epoch`（校验整轮步数完全一致，替代弱的取模检查）；
     4. `decay_steps = decay_epochs * steps_per_epoch >= 2`。
   - 返回 `{'type': 'wsd', 'decay_start': saved['global_step'], 'decay_steps': decay_steps, 'floor': resolved_floor}`。
3. **CLI、源目录解析与 Resume 状态机**：
   - 互斥组：`--resume PATH` vs `--cooldown-from PATH`；
   - `--decay-epochs INT`（与 `--cooldown-from` 成对出现，`>= 1`），可选 `--decay-floor FLOAT`（校验有限且在 `[0.0, 1.0]`）；
   - `--cooldown-from` 强制要求 `--output` 且不能与 `--until-epoch` 共用；
   - **源目录解析（支持单文件状态快照与已停止 run 的 `checkpoint_last.pt`）**：
     ```python
     ckpt_path = args.resume.resolve()
     source = ckpt_path.parent.parent if ckpt_path.parent.name == 'snapshots' else ckpt_path.parent
     ```
   - **EMA 加载**：
     - 若 `saved` 内已含 `'ema_state'`（单文件 `epochXXXX_state.pt`）：直接从中取 `ema_state` 与 `best_ema`（零竞态）；
     - 否则从 `source / 'checkpoint_ema.pt'` 加载并校验 `(epoch, global_step)` 一致。
   - **`metrics.jsonl` 校验**：
     - 普通 `--resume`（含 `--until-epoch`）：校验 `lines[-1]` 的 `(epoch, global_step)` 与 `saved` 一致；
     - `--cooldown-from`：在 `metrics.jsonl` 中查找 `row['epoch'] == saved['epoch']` 的唯一记录并校验 `row['global_step'] == saved['global_step']`（允许源主线继续运行而不报 `Metrics and checkpoint disagree`）。
   - **配置锁定与边界禁止**：
     - 若 `--until-epoch` 指向一个已含 `decay_steps > 0` 的 run，直接抛 `ValueError('Cannot extend a decayed WSD run with --until-epoch')`；
     - `--cooldown-from` 设置 `t['lr_schedule'] = cooldown_schedule(...)`、`t['epochs'] = saved['epoch'] + args.decay_epochs`、`extending = True`（新目录、`source != out`、`best = best_ema = inf`），并在 `write_json(out / 'config.json', cfg)` **之前**完成写入；
     - `cfg == target` 校验仅放行 `output_dir`、`epochs` 及（仅 cooldown 时）`lr_schedule`，其余所有配置严格锁死；
     - 普通 `--resume` 恢复中途被中断的 WSD/Cooldown run 时，若命令行 base config 未含 `lr_schedule` 而 `expected['training']` 含 `lr_schedule`，自动继承之。
   - **唯一 Scheduler 构建**：
     - 在 `formal()` 中：先 `optimizer = build_optimizer(model, t)`；
     - 若 `saved`：先 `optimizer.load_state_dict(saved['optimizer_state'])`；
       - 若 `cooldown`：构造 `schedule = scheduler_for(optimizer, t, t['warmup_steps'], step=saved['global_step'])`（**严禁** load 源 `scheduler_state`），并断言 `math.isclose(optimizer.param_groups[0]['lr'], t['learning_rate'], rel_tol=0, abs_tol=1e-12)`；
       - 若普通 resume：构造 `schedule = scheduler_for(optimizer, t, t['warmup_steps'], step=0)` 后 `schedule.load_state_dict(saved['scheduler_state'])`，并断言 `schedule.last_epoch == saved['global_step']`；
     - 若全新训练：`schedule = scheduler_for(optimizer, t, t['warmup_steps'], step=0)`。
   - **累计预算账本**：
     - 每轮 `metrics.jsonl` 记录 `lr_start`、`lr_end`、`epoch_lr_sum`、`cumulative_lr_sum`；
     - `cumulative_lr_sum` 写入 `checkpoint_last.pt` 与 `epochXXXX_state.pt`；从不含该键的旧 checkpoint 续跑/拉 Cooldown 时，按源 `lr_schedule`（或常数调度）用 `lr_factor` 累加 `0..saved['global_step']-1` 精确初始化。

---

## 4. 新增配置文件与 $\Sigma\text{lr}$ 预算表（6,659 对精确核算）

### 4.1 四份方案 A 快速配置（原有 `configs/v1_fpn_s{42,43}{,_3090}.json` 零改动）

| 配置项 | 基线（不动） | `v1_fpn_fast_s{42,43}.json`（本地 Windows） | `v1_fpn_fast_s{42,43}_3090.json`（远端 `exp_3090`） |
|---|---|---|---|
| `batch_size` | `6` | `12` | `12` |
| `learning_rate` | `0.0001` | `0.00014`（$\sqrt{2}$ 缩放） | `0.00014`（$\sqrt{2}$ 缩放） |
| `ema_decay` | `0.999` | `0.998`（$\beta^2$ 按轮对齐窗口） | `0.998`（$\beta^2$ 按轮对齐窗口） |
| `allow_tf32` / `fused_adamw` | *(未设 → False)* | `true` / `true` | `true` / `true` |
| `num_workers` / `persistent_workers` / `prefetch_factor` | `4` / *(False)* / *(2)* | `4` / `true` / `2` | `4` / `true` / `2`（安全适配 `ulimit -n=1024`） |
| `val_batch_size` | *(未设 → 1)* | `32`（主进程验证，复用 mask 缓存） | `32`（主进程验证，复用 mask 缓存） |
| `interim_case_count` / `interim_eval_raw` | `80` / *(True)* | `null` / `false` | `null` / `false` |
| `snapshot_every_epochs` / `state_snapshot_every_epochs` | `10` / *(None)* | `10` / `10` | `10` / `10` |
| `epochs` | `250` | `200`（Stable 主线，随时从任意状态快照拉 Cooldown） | `200`（Stable 主线，随时从任意状态快照拉 Cooldown） |

### 4.2 精确 $\Sigma\text{lr}$ 预算换算（6,659 训练对）

| 协议 | Steps/Epoch | 对齐旧 100 ep（$\Sigma\text{lr} \approx 11.10$） | 对齐旧 250 ep（$\Sigma\text{lr} \approx 27.75$） |
|---|---:|---|---|
| 基线（`bs=6, lr=1e-4`） | 1,110 | 100 ep | 250 ep |
| 方案 A 保守（`bs=12, lr=1e-4`） | 555 | 200 ep | 500 ep |
| 方案 A 推荐 Stable（`bs=12, lr=1.4e-4`） | 555 | **143 ep** | **357 ep** |
| 方案 A + WSD（`bs=12, lr=1.4e-4, floor=0.1`） | 555 | **120 ep Stable + 40 ep Cooldown**（总 160 ep，Cooldown 占 25%，有效 142 ep）或 **130+30 ep**（160 ep，Cooldown 占 19%，从 `epoch0130_state.pt` 拉分支） | **320 ep Stable + 60 ep Cooldown**（总 380 ep，Cooldown 占 16%，有效 353 ep） |

> 建议 Cooldown 占总步数 **15%–20%**，且通过 `--decay-floor` 可按需测试 `0.1` 或 `0.01`。

---

## 5. 验收测试矩阵（`unittest`）与实施顺序

### 5.1 必过回归 + 新增 `tests/test_efficiency_wsd.py`
1. **旧套件全绿（不改动旧测试）**：`test_baseline.py`、`test_equivalence.py`（`$env:B1_REFERENCE_ROOT`）、`test_resume.py`（`$env:B1_RUN_SMOKE=1`）。
2. **`tests/test_efficiency_wsd.py` 必测用例**：
   - **T1**：`runtime()`、`full_fp32()` 异常安全恢复、`model_config()` 全部非法值拦截（含 `persistent_workers=True` 配 `num_workers=0`、`prefetch_factor` 配 `num_workers=0`）且不向旧配置注入键；旧配置构造 DataLoader 与 `evaluate` 默认参数与基线完全一致。
   - **T2**：批量 `evaluate(batch_size=4)` vs `batch_size=1`（TRE & 质心 `atol=1e-3 mm`、旋转 `atol=1e-3°`、`degenerate` 完全相等、`centroid_delta_lps_mm` 范数自洽、`save_pose=True` 正常、`eval_batch_size` & `inference_ms_per_batch` 存在）；同时断言 `evaluate()` 前后 `torch.get_rng_state()`（及 CUDA RNG）完全不变。
   - **T3**：`_foreach` `update_ema` 与标量循环逐位一致（CPU + 无 GPU 跳过时的 CUDA 测试），覆盖全部参数与 2 个持久 buffer，以及**续跑重建 `ema_state` 后仍正确更新（不冻结）**。
   - **T4**：NaN/Inf 损失在 `backward()` 之前立即抛 `RuntimeError('Nonfinite training loss')`，不修改模型权重。
   - **T5**：`lr_factor` 与 `scheduler_for` 边界（`warmup=0` 与 `warmup>0`、峰值、精确中点、末步 `floor`、超步锁定 `floor`），以及 `LambdaLR.state_dict()` 中 `lr_lambdas` 为 `[None]`（验证闭包无状态污染）。
   - **T6**：端到端（临时小数据集子进程或函数级）：
     - **T6a（P0-1）**：CPU、`num_workers=2`、`persistent_workers=True` 下，中断续跑与连续训练的每轮样本索引序列和 `shuffle_rng` 逐位一致；
     - **T6b（P0-2）**：`interim_case_count=None` + `interim_eval_raw=False` 跑完 2 轮不崩溃，且 `final/` 只包含 `last/ema_best/ema`；
     - **T6c（P0-4）**：`--stop-epoch 1` + `--resume` 时 `checkpoint_best.pt` 与连续训练逐位一致；
     - **T6d（P0-3 & P1-7）**：从单文件状态快照 `snapshots/epochXXXX_state.pt` 拉 `--cooldown-from`（在 `metrics.jsonl` 已有后续轮次的情况下不报错、无竞态），首步精确命中 `lr_peak`、末步精确命中 `floor * lr_peak`、新目录隔离、源目录未改动、`cumulative_lr_sum` 连续；Cooldown 中断后普通 `--resume` 续跑与连续 Cooldown 逐位一致；旧无 `lr_schedule` 的 `checkpoint_last.pt` 也可拉 Cooldown；
     - **T6e（负面拦截）**：二次退火、warmup 前退火、对已退火 run 用 `--until-epoch`、改 `learning_rate`/`batch_size`、同目录覆盖均抛预期异常。
   - **T7（CUDA，无 GPU 跳过）**：`allow_tf32=True` + `fused_adamw=True` 前反向更新有限；且在 `allow_tf32=True` 环境中断言 `evaluate()` 内部 `matmul/cudnn.allow_tf32` 均为 `False`、退出后恢复 `True`。

### 5.2 推荐实施顺序
1. `config.py`（校验、`allow_tf32`、`full_fp32`）与 `checkpoint.py`（`save_state_snapshot`、`cumulative_lr_sum`）。
2. `evaluate.py`（默认 `bs=1`、外层 `fork_rng`、`@full_fp32()`、批量推理、三维质心、吞吐字段）。
3. `train.py` 训练主循环（显式 `persistent_workers` + 独立 sampler、合并同步 + `float64` `totals_gpu`、resume 后 `_foreach` EMA、可选 `fused_adamw`、`timing` + `ckpt_sec`、`--below-normal`）。
4. `train.py` 验证与状态机（`score_of` + `interim_case_count=None`、`stop_epoch` 不改日程、`interim_eval_raw=False` 显式 final 角色、状态快照写入、WSD + `--cooldown-from` + `cumulative_lr_sum`）。
5. `scripts/remote.ps1`（日志 `>>`）与 4 份 `configs/v1_fpn_fast_s{42,43}{,_3090}.json`。
6. `tests/test_efficiency_wsd.py` 与全量 `unittest`（含 `B1_REFERENCE_ROOT` 与 `B1_RUN_SMOKE=1`），结果写入 `notes/RESULT.md`。
7. **提交前注意**：若要把本方案文档随分支保留，请一并 `git add TRAINING_OPTIMIZATION_PLAN.md` 提交（否则 `scripts/remote.ps1 run` 会因未跟踪文件拒绝启动）。

---

## 6. 常用运行命令速查

```powershell
# 1. 全量单元测试（含数值等价与续跑回归）
$env:B1_REFERENCE_ROOT = "H:\code_space\dual_flow_reg_rec"
$env:B1_RUN_SMOKE = "1"
C:\Users\bjy\.conda\envs\py310-rpf\python.exe -m unittest discover -s tests -v

# 2. 本地 Windows 1-epoch smoke
C:\Users\bjy\.conda\envs\py310-rpf\python.exe -u -m b1_uniattn.train `
  --config configs/v1_fpn_fast_s42.json `
  --output H:\code_space\b1-uniattn\runs\smoke_fast_s42 `
  --stop-epoch 1 --below-normal

# 3. 远端 exp_3090 1-epoch smoke（先 commit）
.\scripts\remote.ps1 run smoke_fast_s42 `
  -Config configs/v1_fpn_fast_s42_3090.json `
  -ExtraArgs @("--stop-epoch", "1", "--below-normal")

# 4. 从远端任意状态快照拉 30 轮 WSD Cooldown 分支（主线无需停止）
.\scripts\remote.ps1 run v1_fpn_fast_s42_ep120_cd30 `
  -Config configs/v1_fpn_fast_s42_3090.json `
  -ExtraArgs @(
    "--cooldown-from", "/root/data-fs/b1-uniattn/runs/v1_fpn_fast_s42/snapshots/epoch0120_state.pt",
    "--decay-epochs", "30", "--below-normal"
  )

# 5. 独立批量全量评估（显式开启 bs=32）
C:\Users\bjy\.conda\envs\py310-rpf\python.exe -m b1_uniattn.evaluate `
  --checkpoint H:\code_space\b1-uniattn\runs\v1_fpn_fast_s42_ep120_cd30 `
  --role ema --steps 2 4 --batch-size 32 `
  --output H:\code_space\b1-uniattn\runs\v1_fpn_fast_s42_ep120_cd30\eval_ema
```
