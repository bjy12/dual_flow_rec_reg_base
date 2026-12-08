# `b1-uniattn` Agent Instructions

## 1. Repository Overview
- Core package: `b1_uniattn/` (`model/`, `dataset.py`, `geometry.py`, `pose_codec.py`, `train.py`, `evaluate.py`, `checkpoint.py`, `config.py`).
- Configs:
  - `configs/v1_fpn_s42.json` — Local Windows paths.
  - `configs/v1_fpn_s42_3090.json` — Remote Linux server (`exp_3090`) paths.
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
  - Config: `configs/v1_fpn_s42.json`
  - Write outputs to the centralized runs folder on `H:` so removing a worktree never deletes trained weights:
    ```powershell
    C:\Users\bjy\.conda\envs\py310-rpf\python.exe -m b1_uniattn.train `
      --config configs/v1_fpn_s42.json `
      --output H:\code_space\b1-uniattn\runs\<exp_name>
    ```
- **Target B — Remote Server `exp_3090` (RTX 3090, passwordless SSH)**:
  - Config: `configs/v1_fpn_s42_3090.json`
  - Store every remote run under `/root/data-fs/b1-uniattn/runs/<exp_name>/`. This includes raw and EMA checkpoints, best weights, snapshots, metrics, validation files, and final evaluation results. Store launcher logs under `/root/data-fs/b1-uniattn/runs/_logs/`.
  - For standalone inference or evaluation, pass `--output /root/data-fs/b1-uniattn/runs/<exp_name>/inference/<evaluation_name>`. Use this directory for predicted poses, reports, and visualizations as well.
  - Keep the remote repository and its worktrees for source code only. Use the same data-fs output paths for manual launches.
  - Commit all changes first, then launch via `scripts/remote.ps1` (auto-pushes to `origin`, creates an isolated commit worktree on the server, and starts a detached `screen` session):
    ```powershell
    .\scripts\remote.ps1 run <exp_name> -Config configs/v1_fpn_s42_3090.json
    .\scripts\remote.ps1 status <exp_name>
    .\scripts\remote.ps1 pull <exp_name>   # pulls lightweight metrics/logs to runs_remote/<exp_name>/
    .\scripts\remote.ps1 stop <exp_name>
    ```
- **Smoke first**: After model architecture, loss, or data pipeline changes, run a 1-epoch smoke check (`--stop-epoch 1` locally, or `-ExtraArgs @("--stop-epoch", "1")` remotely) before starting a full 250-epoch run.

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
