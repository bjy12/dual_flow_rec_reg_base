# `b1-uniattn` Agent Instructions

## 1. Repository Overview
- Core package: `b1_uniattn/` (`model/`, `dataset.py`, `geometry.py`, `pose_codec.py`, `train.py`, `evaluate.py`, `checkpoint.py`, `config.py`).
- Configs:
  - **Baseline 2 (D2-AFH) default training plan (`bs=12`, `lr=1.4e-4`, `ema_decay=0.998`, TF32, fused AdamW, `val_batch_size=32`, 200 ep Stable + 30 ep WSD to `floor=0.01`, single-head pooling, full MProj)**:
    - `configs/v1_fpn_fast_d2_afh_s42.json` / `configs/v1_fpn_fast_d2_afh_s43.json` — Local Windows paths.
    - `configs/v1_fpn_fast_d2_afh_s42_3090.json` / `configs/v1_fpn_fast_d2_afh_s43_3090.json` — Remote Linux server (`exp_3090`) paths.
  - **Legacy baseline configs** (preserved untouched for `test_equivalence.py` and baseline reproducibility):
    - `configs/v1_fpn_s42.json` / `configs/v1_fpn_s43.json` — Local Windows paths.
    - `configs/v1_fpn_s42_3090.json` / `configs/v1_fpn_s43_3090.json` — Remote Linux server (`exp_3090`) paths.
- Remote helper: `scripts/remote.ps1` (`run`, `status`, `pull`, `stop`).
- Tests: `tests/` (use `unittest`; `pytest` is not installed).

## 2. Environments & Tests
- **Local Python**: `C:\Users\bjy\.conda\envs\py310-rpf\python.exe` (PyTorch 2.5.1).
- **Remote Python (`exp_3090`)**: `/root/miniconda3/envs/py310-rpf/bin/python` (PyTorch 2.5.1+cu124, RTX 3090 24GB).
- Run local tests before committing:
  ```powershell
  C:\Users\bjy\.conda\envs\py310-rpf\python.exe -m unittest discover -s tests -v
  ```
- When checking numerical equivalence against the original baseline, also set:
  ```powershell
  $env:B1_REFERENCE_ROOT = "H:\code_space\dual_flow_reg_rec"
  ```

## 3. Dual-Compute Workflow (Local Windows GPU & Remote `exp_3090`)
All code editing and unit testing happen **locally in the current worktree**. Never edit source files directly on the remote server (`/root/codespace/b1-uniattn` stays clean).

Training supports **two compute targets** and both may run simultaneously across separate worktrees. Always follow the user's target choice; if unspecified before launching a run, ask whether to run locally or on `exp_3090`.

- **Target A — Local Windows GPU**:
  - Default config: `configs/v1_fpn_fast_d2_afh_s42.json` (use `configs/v1_fpn_s42.json` only when reproducing the legacy `bs=6` baseline)
  - **Mandatory for every local launch, including smoke tests, resumes and serial queues.** Use Windows Task Scheduler to own the entire job. Orca can evict a session and terminate its child processes. Never launch training or the queue directly from Codex/Orca, even with a hidden window, detached shell or standalone `Start-Process`. If scheduling fails, report the blocker and do not fall back to a session-owned process.
  - Before launch, check GPU use, existing tasks, processes and output paths to avoid duplicate writers. Snapshot the exact package, configs and launcher under `H:\code_space\b1-uniattn\runs\_logs\<unique_queue_id>\`. Keep stdout, stderr and the queue log there. Run from this snapshot using absolute paths, independent of the worktree and its `notes/`. Keep each run's outputs in `H:\code_space\b1-uniattn\runs\<exp_name>\`.
  - Register a uniquely named, on-demand task with `Register-ScheduledTask` and run it via `Start-ScheduledTask`. Use the current user, limited privileges, an explicit working directory, hidden PowerShell, `MultipleInstances IgnoreNew` and no execution time limit. An interactive task requires the user to remain signed in. Do not assume survival across logout or reboot.
  - Inside the scheduled launcher, use `C:\Users\bjy\.conda\envs\py310-rpf\python.exe -u -m b1_uniattn.train` with explicit `--config` and `--output`. Set the child process priority to `BelowNormal` via PowerShell (the CLI flag previously raised WinError 6). Record each PID, wait for completion including final evaluation, and stop the queue on errors or missing expected outputs.
  - For resume, preserve the original snapshot and back up checkpoints, config and metrics. Confirm raw, EMA and metrics agree on epoch and global step before using `--resume` with the original output directory. Never silently restart from scratch.
  - Verify task state, training PID, GPU activity and stderr. Before reporting a successful start or resume, verify advancing metrics and matching raw/EMA checkpoints after at least one new epoch. Report the task name, PID, progress and log paths. For a completed smoke test, verify successful exit and its expected artifacts.
- **Target B — Remote Server `exp_3090` (RTX 3090, passwordless SSH)**:
  - Default config: `configs/v1_fpn_fast_d2_afh_s42_3090.json` (default of `scripts/remote.ps1`; pass `-Config configs/v1_fpn_s42_3090.json` or `-SeedPair -Legacy` for the legacy `bs=6` baseline)
  - Store every remote run under `/root/data-fs/b1-uniattn/runs/<exp_name>/`. This includes raw and EMA checkpoints, best weights, snapshots, metrics, validation files, and final evaluation results. Store launcher logs under `/root/data-fs/b1-uniattn/runs/_logs/`.
  - For standalone inference or evaluation, pass `--output /root/data-fs/b1-uniattn/runs/<exp_name>/inference/<evaluation_name>`. Use this directory for predicted poses, reports, and visualizations as well.
  - Keep the remote repository and its worktrees for source code only. Use the same data-fs output paths for manual launches.
  - Commit all changes first, then launch via `scripts/remote.ps1` (auto-pushes to `origin`, creates an isolated commit worktree on the server, and starts a detached `screen` session):
    ```powershell
    .\scripts\remote.ps1 run <exp_name> -ExtraArgs @("--below-normal")
    .\scripts\remote.ps1 run <exp_name> -SeedPair   # runs v1_fpn_fast_d2_afh s42 then s43
    .\scripts\remote.ps1 status <exp_name>
    .\scripts\remote.ps1 pull <exp_name>   # pulls lightweight metrics/logs to runs_remote/<exp_name>/
    .\scripts\remote.ps1 stop <exp_name>
    ```
  - For historical B0 full-convergence delivery (not an AFH result) (`350 ep Stable + 50 ep WSD, floor=0.01`, ~7.8 h, verified `EMA4 = 2.180 mm`), omit `lr_schedule` (or set `"decay_steps": 0`) to train Stable to ep350, then launch `--cooldown-from .../snapshots/epoch0350_state.pt --decay-epochs 50 --decay-floor 0.01 --below-normal`.
- **Smoke first**: After model architecture, loss, or data pipeline changes, run a 1-epoch smoke check (`--stop-epoch 1` locally, or `-ExtraArgs @("--stop-epoch", "1", "--below-normal")` remotely) before starting a full 230-epoch run.

## 4. Multi-Agent Collaboration (`notes/`)
- Use the gitignored `notes/` directory inside the current worktree as the shared blackboard:
  - `notes/PLAN.md` — Design & experiment plan (Architect / Gemini).
  - `notes/REVIEW.md` — Critical review & risk audit (Reviewer / Claude).
  - `notes/RESULT.md` — Implementation diff summary, test logs, and run metrics (Builder / Codex).
- **Single-writer rule**: Within a worktree, only the designated Builder modifies tracked source/config/test files; Architect and Reviewer stay read-only on code and communicate via `notes/*.md` or Orca session references.

## 5. Non-Negotiable Invariants
- Preserve all data-integrity and anti-leakage checks in `b1_uniattn/dataset.py` (split non-overlap, source/mass record matching, mass-cloud centroid equality, projector verification, detector bounds) and NaN/Inf guards in `train.py` / `evaluate.py`.
- Keep `configs/v1_fpn_s42.json` (Windows) and `configs/v1_fpn_s42_3090.json` (Linux) separated; never overwrite one machine's paths with the other's.
- Never commit `runs/`, `runs_remote/`, `notes/`, or `.run_trees/`.
