import random

import numpy as np
import torch

from .config import resolve_data, runtime, model_config
from .model import UniAttnModel


def _atomic_save(path, value):
    temporary = path.with_suffix('.tmp')
    torch.save(value, temporary)
    temporary.replace(path)


def _training_state(model, optimizer, scheduler, shuffle, config, mode, epoch, step, best, cumulative_lr_sum):
    value = dict(config=config, mode=mode, epoch=epoch, global_step=step, best_tre=best,
                 model_state=model.state_dict(), optimizer_state=optimizer.state_dict(),
                 scheduler_state=scheduler.state_dict(), torch_rng=torch.get_rng_state(),
                 cuda_rng=torch.cuda.get_rng_state_all() if next(model.parameters()).is_cuda else None,
                 numpy_rng=np.random.get_state(), python_rng=random.getstate(), shuffle_rng=shuffle.get_state())
    if cumulative_lr_sum is not None:
        value['cumulative_lr_sum'] = cumulative_lr_sum
    return value


def save_checkpoint(path, model, optimizer, scheduler, shuffle, config, mode, epoch, step, best,
                    cumulative_lr_sum=None):
    _atomic_save(path, _training_state(model, optimizer, scheduler, shuffle, config, mode, epoch,
                                       step, best, cumulative_lr_sum))


def save_state_snapshot(path, model, ema_state, optimizer, scheduler, shuffle, config, epoch, step,
                        best, best_ema, cumulative_lr_sum=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    value = _training_state(model, optimizer, scheduler, shuffle, config, 'training', epoch,
                            step, best, cumulative_lr_sum)
    value.update(kind='state_snapshot', best_ema=best_ema,
                 ema_state={k: v.detach().cpu() for k, v in ema_state.items()})
    _atomic_save(path, value)


def save_ema_checkpoint(path, ema_state, cfg, mode, epoch, step, best_ema):
    path.parent.mkdir(parents=True, exist_ok=True)
    cpu_state = {k: v.detach().cpu() for k, v in ema_state.items()}
    _atomic_save(path, dict(config=cfg, mode=mode, epoch=epoch, global_step=step, best_tre=best_ema,
                    model_state=cpu_state))


def save_snapshot(path, model, config, epoch, step):
    """Weights-only checkpoint for later per-epoch diagnostics."""
    path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_save(path, dict(config=config, epoch=epoch, global_step=step, model_state=model.state_dict()))


def load_model(path, device, asset_root):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    config = model_config(saved["config"])
    if saved.get("mode", "training") != "training":
        raise ValueError("Expected a formal checkpoint or epoch snapshot")
    resolve_data(config, asset_root)
    runtime(config)
    model = UniAttnModel(config)
    model.load_state_dict(saved["model_state"], strict=True)
    return model.to(device).eval(), config
