import argparse
import json
import math
import os
import random
from time import perf_counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler

from .checkpoint import save_checkpoint, save_ema_checkpoint, save_snapshot, save_state_snapshot
from .config import model_config, read, resolve_data, runtime, validation_stages
from .dataset import UniAttnDataset
from .evaluate import evaluate, to_device, write_json
from .model import UniAttnModel


def validation_due(epoch, epochs, settings):
    if epoch == epochs:
        return True
    for stage in reversed(validation_stages(settings)):
        if epoch > stage['after_epoch']:
            return (epoch - stage['after_epoch']) % stage['every_epochs'] == 0
    first = settings.get('first_epoch', settings['every_epochs'])
    return epoch >= first and (epoch - first) % settings['every_epochs'] == 0


def snapshots_due(epoch, training, validated):
    """Periodic weight and state snapshots, optionally also at each validation."""
    extra = validated and training.get('snapshot_on_validation', False)
    weights = training['snapshot_every_epochs']
    state = training.get('state_snapshot_every_epochs')
    return (bool(weights and (extra or epoch % weights == 0)),
            bool(state and (extra or epoch % state == 0)))


def fixed_validation_indices(records, case_count, seed):
    by_case = {}
    for index, record in enumerate(records):
        by_case.setdefault(record['case_uid'], []).append((record['pair'], index))
    if type(case_count) is not int or not 1 <= case_count <= len(by_case):
        raise ValueError('Invalid number of validation cases')
    rng = random.Random(seed)
    cases = rng.sample(sorted(by_case), case_count)
    return sorted(rng.choice(sorted(by_case[case]))[1] for case in cases)


def _train_step_tensors(model, batch, optimizer, scheduler, grad_clip):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    terms = model(batch)
    keys = tuple(terms)
    metrics = torch.stack([terms[k].detach() for k in keys])
    if not torch.isfinite(metrics).all():
        raise RuntimeError('Nonfinite training loss')
    terms['loss'].backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip, error_if_nonfinite=True)
    optimizer.step()
    scheduler.step()
    return keys, torch.cat((metrics, norm.detach().reshape(1)))


def train_step(model, batch, optimizer, scheduler, grad_clip):
    keys, metrics = _train_step_tensors(model, batch, optimizer, scheduler, grad_clip)
    return dict(zip((*keys, 'gradient_norm'), metrics.tolist()))


def build_optimizer(model, settings):
    options = {}
    if settings.get('fused_adamw') and next(model.parameters()).is_cuda:
        options['fused'] = True
    return torch.optim.AdamW(model.parameters(), lr=settings['learning_rate'],
                             weight_decay=settings['weight_decay'], **options)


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

    def factor(s):
        return lr_factor(s, warmup, schedule.get('decay_start', 0),
                         schedule.get('decay_steps', 0), schedule.get('floor', 0.1))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor, last_epoch=step - 1)


def cooldown_schedule(saved, settings, decay_epochs, steps_per_epoch, floor=None):
    source = saved['config']['training'].get('lr_schedule', {})
    if source.get('decay_steps', 0):
        raise ValueError('Cannot cooldown a decayed WSD run')
    step = saved['global_step']
    if saved['epoch'] < 1 or step < settings['warmup_steps']:
        raise ValueError('Cooldown requires completed warmup and one epoch')
    if step != saved['epoch'] * steps_per_epoch:
        raise ValueError('Expected complete epochs at the current batch size')
    if type(decay_epochs) is not int or decay_epochs < 1 or decay_epochs * steps_per_epoch < 2:
        raise ValueError('Cooldown requires at least two updates')
    floor = source.get('floor', 0.1) if floor is None else floor
    if not 0 <= floor <= 1:
        raise ValueError('Invalid decay floor')
    return dict(type='wsd', decay_start=step, decay_steps=decay_epochs * steps_per_epoch, floor=floor)


def optimizer_for(model, settings, warmup):
    optimizer = build_optimizer(model, settings)
    return optimizer, scheduler_for(optimizer, settings, warmup)


def training_loader(train, t, device, shuffle):
    options = dict(batch_size=t['batch_size'], num_workers=t['num_workers'], pin_memory=device.type == 'cuda')
    if t.get('prefetch_factor') is not None:
        options['prefetch_factor'] = t['prefetch_factor']
    if t.get('persistent_workers', False):
        return DataLoader(train, sampler=RandomSampler(train, generator=shuffle), persistent_workers=True,
                          generator=torch.Generator().manual_seed(t['seed']), **options)
    return DataLoader(train, shuffle=True, generator=shuffle, **options)


def init_ema(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def ema_pairs(ema_state, model):
    params = [(ema_state[k], p.detach()) for k, p in model.named_parameters()]
    if any(a.shape != b.shape for a, b in params):
        raise RuntimeError('EMA parameter mismatch')
    buffers = [(ema_state[k], b.detach()) for k, b in model.named_buffers() if k in ema_state]
    return [a for a, _ in params], [b for _, b in params], buffers


@torch.no_grad()
def update_ema(ema_state, model, decay, step, pairs=None):
    d = min(decay, (1.0 + step) / (10.0 + step))
    ema, parameters, buffers = pairs if pairs is not None else ema_pairs(ema_state, model)
    torch._foreach_mul_(ema, d)
    torch._foreach_add_(ema, parameters, alpha=1.0 - d)
    for dest, src in buffers:
        dest.copy_(src)


def score_of(summary, subset):
    return summary['selection_mean_tre_mm'] if subset is not None else summary['point_tre_mm']['mean']


def with_state(model, state, fn):
    backup = init_ema(model)
    model.load_state_dict(state, strict=True)
    try:
        return fn()
    finally:
        model.load_state_dict(backup, strict=True)


def formal(model, train, cfg, device, out, shuffle, saved, ema_saved, extending, stop_epoch=None, cooldown=False):
    t, v = cfg['training'], cfg['validation']
    val = UniAttnDataset.from_config(cfg, split='validation', evaluation=True)
    if train.normalization != val.normalization:
        raise ValueError('Split normalization mismatch')
    subset = None
    if v.get('interim_case_count') is not None:
        subset = fixed_validation_indices(val.records, v['interim_case_count'], t['validation_seed'])
    eval_options = dict(batch_size=v.get('val_batch_size', 1), num_workers=0)
    optimizer = build_optimizer(model, t)
    loader = training_loader(train, t, device, shuffle)
    cumulative_lr_sum = 0.
    ema_state = init_ema(model)
    first, step, best, best_ema = 1, 0, float('inf'), float('inf')
    if saved:
        model.load_state_dict(saved['model_state'], strict=True)
        with_state(model, ema_saved['model_state'], lambda: None)
        ema_state = {k: val_t.to(device) for k, val_t in ema_saved['model_state'].items()}
        optimizer.load_state_dict(saved['optimizer_state'])
        if 'cumulative_lr_sum' in saved:
            cumulative_lr_sum = saved['cumulative_lr_sum']
        else:
            src = saved['config']['training']
            decay = {k: v for k, v in src.get('lr_schedule', {}).items() if k != 'type'}
            cumulative_lr_sum = sum(src['learning_rate'] * lr_factor(i, src['warmup_steps'], **decay)
                                    for i in range(saved['global_step']))
        shuffle.set_state(saved['shuffle_rng'])
        torch.set_rng_state(saved['torch_rng'])
        random.setstate(saved['python_rng'])
        np.random.set_state(saved['numpy_rng'])
        if device.type == 'cuda':
            if saved['cuda_rng'] is None:
                raise ValueError('Cannot resume CPU checkpoint on CUDA')
            torch.cuda.set_rng_state_all(saved['cuda_rng'])
        first, step = saved['epoch'] + 1, saved['global_step']
        if not extending:
            best = saved['best_tre']
            best_ema = ema_saved['best_tre']
    pairs = ema_pairs(ema_state, model)
    current_lrs = [g['lr'] for g in optimizer.param_groups]
    schedule = scheduler_for(optimizer, t, t['warmup_steps'], step=step if cooldown else 0)
    if cooldown:
        if not math.isclose(optimizer.param_groups[0]['lr'], t['learning_rate'], rel_tol=0, abs_tol=1e-12):
            raise ValueError('Cooldown must start at peak learning rate')
    elif saved:
        schedule.load_state_dict(saved['scheduler_state'])
        if schedule.last_epoch != step:
            raise ValueError('Scheduler and checkpoint disagree')
        # LambdaLR construction resets the optimizer LR, load_state_dict does not restore it.
        for group, lr in zip(optimizer.param_groups, current_lrs):
            group['lr'] = lr
    last_epoch = stop_epoch or t['epochs']
    prev_ckpt_sec = None
    for epoch in range(first, last_epoch + 1):
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        epoch_start = wait_start = perf_counter()
        data_sec = epoch_lr_sum = 0.
        lr_start = optimizer.param_groups[0]['lr']
        totals_gpu = None
        for batch in loader:
            data_sec += perf_counter() - wait_start
            lr_end = optimizer.param_groups[0]['lr']
            epoch_lr_sum += lr_end
            batch = to_device(batch, device, non_blocking=device.type == 'cuda')
            keys, metrics = _train_step_tensors(model, batch, optimizer, schedule, t['grad_clip'])
            step += 1
            update_ema(ema_state, model, t['ema_decay'], step, pairs)
            if totals_gpu is None:
                totals_gpu = torch.zeros_like(metrics, dtype=torch.float64)
            totals_gpu += len(batch['q_pre']) * metrics.double()
            wait_start = perf_counter()
        totals = dict(zip((*keys, 'gradient_norm'), totals_gpu.cpu().tolist()))
        val_start = perf_counter()
        cumulative_lr_sum += epoch_lr_sum
        validation = validation_steps = validation_ema = None
        improved = ema_improved = False
        if validation_due(epoch, t['epochs'], v):
            indices = None if epoch == t['epochs'] else subset
            if v.get('interim_eval_raw', True):
                by_step = {}
                for s in v['log_steps']:
                    by_step[s] = evaluate(model, val, device, s, t['validation_seed'],
                                          out / 'validation' / f'epoch{epoch:04d}_{s}steps.json',
                                          indices=indices, selection_indices=subset, **eval_options)
                validation = by_step[v['pose_steps']]
                validation_steps = {str(s): by_step[s] for s in v['log_steps']}
                score = score_of(validation, subset)
                if score < best:
                    best, improved = score, True
            validation_ema = with_state(
                model, ema_state,
                lambda: evaluate(model, val, device, v['pose_steps'], t['validation_seed'],
                                 out / 'validation' / f'epoch{epoch:04d}_ema_{v["pose_steps"]}steps.json',
                                 indices=indices, selection_indices=subset, **eval_options),
            )
            ema_score = score_of(validation_ema, subset)
            if ema_score < best_ema:
                best_ema, ema_improved = ema_score, True
        val_end = perf_counter()
        row = dict(lr_start=lr_start, lr_end=lr_end, epoch_lr_sum=epoch_lr_sum, cumulative_lr_sum=cumulative_lr_sum,
                   epoch=epoch, global_step=step, train={k: x / len(train) for k, x in totals.items()},
                   validation=validation, validation_steps=validation_steps, validation_ema=validation_ema)
        # Checkpoint writes follow the metrics row (baseline order), so their duration is logged one row later.
        row['timing'] = dict(data_sec=data_sec, train_sec=val_start - epoch_start - data_sec,
                             val_sec=val_end - val_start, epoch_sec=val_end - epoch_start,
                             prev_ckpt_sec=prev_ckpt_sec,
                             peak_allocated_mib=torch.cuda.max_memory_allocated(device)/2**20 if device.type == 'cuda' else 0)
        # A crash after this line leaves metrics one epoch ahead; deleting the trailing row restores --resume.
        with (out / 'metrics.jsonl').open('a', encoding='utf-8') as handle:
            print(json.dumps(row, allow_nan=False), file=handle)
        ckpt_start = perf_counter()
        for role in (('last', 'best') if improved else ('last',)):
            save_checkpoint(out / f'checkpoint_{role}.pt', model, optimizer, schedule, shuffle,
                            cfg, 'training', epoch, step, best, cumulative_lr_sum)
        for role in (('ema', 'ema_best') if ema_improved else ('ema',)):
            save_ema_checkpoint(out / f'checkpoint_{role}.pt', ema_state, cfg, 'training', epoch, step, best_ema)
        save_weights, save_state = snapshots_due(epoch, t, validation_ema is not None)
        if save_weights:
            save_snapshot(out / 'snapshots' / f'epoch{epoch:04d}.pt', model, cfg, epoch, step)
            with_state(model, ema_state,
                       lambda: save_snapshot(out / 'snapshots' / f'epoch{epoch:04d}_ema.pt', model, cfg, epoch, step))
        if save_state:
            # The metrics row for this epoch is already on disk, so a reader never sees a snapshot without it.
            save_state_snapshot(out / 'snapshots' / f'epoch{epoch:04d}_state.pt', model, ema_state,
                                optimizer, schedule, shuffle, cfg, epoch, step, best, best_ema, cumulative_lr_sum)
        prev_ckpt_sec = perf_counter() - ckpt_start
        print(json.dumps(row), flush=True)
    if last_epoch == t['epochs']:
        roles = ('best', 'last', 'ema_best', 'ema') if v.get('interim_eval_raw', True) else ('last', 'ema_best', 'ema')
        for role in roles:
            model.load_state_dict(torch.load(out / f'checkpoint_{role}.pt', map_location='cpu',
                                             weights_only=False)['model_state'], strict=True)
            for steps in v['final_steps']:
                evaluate(model, val, device, steps, t['validation_seed'], out / 'final' / f'{role}_{steps}steps.json',
                         **eval_options)


def verify_metrics(path, saved, cooldown):
    matches = []
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                # A writer may still be appending a later epoch to a live source.
                if cooldown and not line.endswith('\n'):
                    break
                raise
            identity = (row['epoch'], row['global_step'])
            if not cooldown:
                matches = [identity]
            elif row['epoch'] == saved['epoch']:
                matches.append(identity)
    if matches != [(saved['epoch'], saved['global_step'])]:
        hint = ''
        if not cooldown and matches and matches[0][0] == saved['epoch'] + 1:
            hint = (f'; metrics.jsonl ends at epoch {matches[0][0]} but the checkpoint is epoch {saved["epoch"]}. '
                    'The run probably stopped while writing checkpoints: delete the last metrics.jsonl line and resume')
        raise ValueError(f'Metrics and checkpoint disagree{hint}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--device', default='cuda', choices=('cpu', 'cuda'))
    parser.add_argument('--output', type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--resume', type=Path)
    group.add_argument('--cooldown-from', type=Path)
    parser.add_argument('--decay-epochs', type=int)
    parser.add_argument('--decay-floor', type=float)
    parser.add_argument('--below-normal', action='store_true')
    parser.add_argument('--asset-root', type=Path, help='Root for relative paths in legacy configs or checkpoints')
    parser.add_argument('--until-epoch', type=int)
    parser.add_argument('--stop-epoch', type=int)
    args = parser.parse_args()
    if args.below_normal:
        if os.name == 'nt':
            import ctypes
            from ctypes import wintypes
            kernel = ctypes.windll.kernel32
            # Preserve the pointer-sized pseudo-handle on 64-bit Windows.
            kernel.GetCurrentProcess.restype = wintypes.HANDLE
            kernel.SetPriorityClass.argtypes = (wintypes.HANDLE, wintypes.DWORD)
            if not kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x00004000):
                raise ctypes.WinError()
        elif hasattr(os, 'nice'):
            os.nice(5)
    cooldown = args.cooldown_from is not None
    if cooldown != (args.decay_epochs is not None) or (args.decay_floor is not None and not cooldown):
        parser.error('--decay-epochs and --cooldown-from are required together')
    if cooldown and (not args.output or args.until_epoch is not None or args.decay_epochs < 1):
        parser.error('Cooldown requires a new --output, positive --decay-epochs and no --until-epoch')
    cfg = read(args.config)
    resolve_data(cfg, args.asset_root or args.config.resolve().parent)
    runtime(cfg)
    t = cfg['training']
    if args.until_epoch is not None and not (args.resume and args.output):
        parser.error('--until-epoch requires --resume and --output')
    out = (args.output or Path(t['output_dir'])).resolve()
    t['output_dir'] = str(out)
    saved = None
    ema_saved = None
    extending = False
    checkpoint = args.resume or args.cooldown_from
    if checkpoint:
        checkpoint = checkpoint.resolve()
        source = checkpoint.parent
        if source.name == 'snapshots':
            source = source.parent
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
        if saved.get('mode') != 'training' or 'optimizer_state' not in saved:
            raise ValueError('Expected a complete training checkpoint')
        if cooldown and saved.get('kind') != 'state_snapshot' and checkpoint.name != 'checkpoint_last.pt':
            raise ValueError('Expected a state snapshot or checkpoint_last.pt')
        expected = model_config(saved['config'])
        resolve_data(expected, args.asset_root or args.config.resolve().parent)
        previous = expected['training']
        extending = cooldown or args.until_epoch is not None
        if args.until_epoch is not None and previous.get('lr_schedule', {}).get('decay_steps', 0):
            raise ValueError('Cannot extend a decayed WSD run with --until-epoch')
        if extending and source == out:
            raise ValueError('Expected a new output directory')
        if args.until_epoch is not None and args.until_epoch <= saved['epoch']:
            raise ValueError('Expected a later epoch')
        if 'lr_schedule' not in t and 'lr_schedule' in previous:
            t['lr_schedule'] = previous['lr_schedule']
        t['epochs'] = args.until_epoch or previous['epochs']
        target = dict(previous)
        if extending:
            target.update(output_dir=str(out), epochs=t['epochs'])
        if cooldown and 'lr_schedule' in t:
            # The branch replaces this one field with its derived schedule.
            target['lr_schedule'] = t['lr_schedule']
        if cfg != (expected | {'training': target}):
            raise ValueError('Resume settings differ')
        if 'ema_state' in saved:
            ema_saved = dict(model_state=saved['ema_state'], best_tre=saved['best_ema'])
        else:
            ema_saved = torch.load(source / 'checkpoint_ema.pt', map_location='cpu', weights_only=False)
            if (ema_saved['epoch'], ema_saved['global_step']) != (saved['epoch'], saved['global_step']):
                raise ValueError('EMA checkpoint and raw checkpoint disagree')
        verify_metrics(source / 'metrics.jsonl', saved, cooldown)
    train = UniAttnDataset.from_config(cfg, split='train')
    if cooldown:
        t['lr_schedule'] = cooldown_schedule(saved, t, args.decay_epochs,
                                             math.ceil(len(train) / t['batch_size']), args.decay_floor)
        t['epochs'] = saved['epoch'] + args.decay_epochs
    if args.stop_epoch is not None:
        start_epoch = (saved['epoch'] + 1) if saved else 1
        if not (start_epoch <= args.stop_epoch <= t['epochs']):
            parser.error(f'--stop-epoch must be in [{start_epoch}, {t["epochs"]}]')
    if (not saved or extending) and out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    seed = t['seed']
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed % 2**32)
    shuffle = torch.Generator().manual_seed(seed)
    device = torch.device(args.device)
    model = UniAttnModel(cfg).to(device)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / 'config.json', cfg)
    formal(model, train, cfg, device, out, shuffle, saved, ema_saved, extending, args.stop_epoch, cooldown)


if __name__ == '__main__':
    main()
