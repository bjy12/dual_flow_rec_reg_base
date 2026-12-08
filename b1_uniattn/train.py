import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .checkpoint import save_checkpoint, save_ema_checkpoint, save_snapshot
from .config import model_config, read, resolve_data, runtime
from .dataset import UniAttnDataset
from .evaluate import evaluate, to_device, write_json
from .model import UniAttnModel


def validation_due(epoch, epochs, settings):
    first = settings.get('first_epoch', settings['every_epochs'])
    return epoch == epochs or (epoch >= first and (epoch - first) % settings['every_epochs'] == 0)


def fixed_validation_indices(records, case_count, seed):
    by_case = {}
    for index, record in enumerate(records):
        by_case.setdefault(record['case_uid'], []).append((record['pair'], index))
    if type(case_count) is not int or not 1 <= case_count <= len(by_case):
        raise ValueError('Invalid number of validation cases')
    rng = random.Random(seed)
    cases = rng.sample(sorted(by_case), case_count)
    return sorted(rng.choice(sorted(by_case[case]))[1] for case in cases)


def train_step(model, batch, optimizer, scheduler, grad_clip):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    terms = model(batch)
    if not all(torch.isfinite(v).all() for v in terms.values()):
        raise RuntimeError('Nonfinite training loss')
    terms['loss'].backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip, error_if_nonfinite=True)
    optimizer.step()
    scheduler.step()
    return {k:float(v.detach()) for k,v in terms.items()} | {'gradient_norm':float(norm)}


def optimizer_for(model, settings, warmup):
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings['learning_rate'], weight_decay=settings['weight_decay'])
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(1., (step + 1) / max(1, warmup)))
    return optimizer, schedule


def init_ema(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


@torch.no_grad()
def update_ema(ema_state, model, decay, step):
    d = min(decay, (1.0 + step) / (10.0 + step))
    for k, p in model.named_parameters():
        ema_state[k].mul_(d).add_(p.detach(), alpha=1.0 - d)
    for k, b in model.named_buffers():
        if k in ema_state:
            ema_state[k].copy_(b.detach())


def with_state(model, state, fn):
    backup = init_ema(model)
    model.load_state_dict(state, strict=True)
    try:
        return fn()
    finally:
        model.load_state_dict(backup, strict=True)


def formal(model, train, cfg, device, out, shuffle, saved, ema_saved, extending, stop_epoch=None):
    t, v = cfg['training'], cfg['validation']
    val = UniAttnDataset.from_config(cfg, split='validation', evaluation=True)
    if train.normalization != val.normalization:
        raise ValueError('Split normalization mismatch')
    subset = fixed_validation_indices(val.records, v['interim_case_count'], t['validation_seed'])
    optimizer, schedule = optimizer_for(model, t, t['warmup_steps'])
    loader = DataLoader(train, batch_size=t['batch_size'], shuffle=True, generator=shuffle, num_workers=t['num_workers'])
    ema_state = init_ema(model)
    first, step, best, best_ema = 1, 0, float('inf'), float('inf')
    if saved:
        model.load_state_dict(saved['model_state'], strict=True)
        with_state(model, ema_saved['model_state'], lambda: None)
        ema_state = {k: val_t.to(device) for k, val_t in ema_saved['model_state'].items()}
        optimizer.load_state_dict(saved['optimizer_state'])
        schedule.load_state_dict(saved['scheduler_state'])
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
    last_epoch = stop_epoch or t['epochs']
    for epoch in range(first, last_epoch + 1):
        totals = {}
        for batch in loader:
            terms = train_step(model, to_device(batch, device), optimizer, schedule, t['grad_clip'])
            step += 1
            update_ema(ema_state, model, t['ema_decay'], step)
            for k, value in terms.items():
                totals[k] = totals.get(k, 0.) + len(batch['q_pre']) * value
        validation = validation_steps = validation_ema = None
        improved = ema_improved = False
        if validation_due(epoch, t['epochs'], v):
            indices = None if epoch == t['epochs'] else subset
            by_step = {}
            for s in v['log_steps']:
                by_step[s] = evaluate(model, val, device, s, t['validation_seed'],
                                      out / 'validation' / f'epoch{epoch:04d}_{s}steps.json',
                                      indices=indices, selection_indices=subset)
            validation = by_step[v['pose_steps']]
            validation_steps = {str(s): by_step[s] for s in v['log_steps']}
            score = validation['selection_mean_tre_mm']
            if score < best:
                best, improved = score, True
            validation_ema = with_state(
                model, ema_state,
                lambda: evaluate(model, val, device, v['pose_steps'], t['validation_seed'],
                                 out / 'validation' / f'epoch{epoch:04d}_ema_{v["pose_steps"]}steps.json',
                                 indices=indices, selection_indices=subset),
            )
            ema_score = validation_ema['selection_mean_tre_mm']
            if ema_score < best_ema:
                best_ema, ema_improved = ema_score, True
        row = dict(epoch=epoch, global_step=step, train={k: x / len(train) for k, x in totals.items()},
                   validation=validation, validation_steps=validation_steps, validation_ema=validation_ema)
        with (out / 'metrics.jsonl').open('a', encoding='utf-8') as handle:
            print(json.dumps(row, allow_nan=False), file=handle)
        for role in (('last', 'best') if improved else ('last',)):
            save_checkpoint(out / f'checkpoint_{role}.pt', model, optimizer, schedule, shuffle,
                            cfg, 'training', epoch, step, best)
        for role in (('ema', 'ema_best') if ema_improved else ('ema',)):
            save_ema_checkpoint(out / f'checkpoint_{role}.pt', ema_state, cfg, 'training', epoch, step, best_ema)
        if t['snapshot_every_epochs'] is not None and epoch % t['snapshot_every_epochs'] == 0:
            save_snapshot(out / 'snapshots' / f'epoch{epoch:04d}.pt', model, cfg, epoch, step)
            with_state(model, ema_state,
                       lambda: save_snapshot(out / 'snapshots' / f'epoch{epoch:04d}_ema.pt', model, cfg, epoch, step))
        print(json.dumps(row), flush=True)
    if last_epoch == t['epochs']:
        for role in ('best', 'last', 'ema_best', 'ema'):
            model.load_state_dict(torch.load(out / f'checkpoint_{role}.pt', map_location='cpu',
                                             weights_only=False)['model_state'], strict=True)
            for steps in v['final_steps']:
                evaluate(model, val, device, steps, t['validation_seed'], out / 'final' / f'{role}_{steps}steps.json')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--device', default='cuda', choices=('cpu', 'cuda'))
    parser.add_argument('--output', type=Path)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--asset-root', type=Path, help='Root for relative paths in legacy configs or checkpoints')
    parser.add_argument('--until-epoch', type=int)
    parser.add_argument('--stop-epoch', type=int)
    args = parser.parse_args()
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
    if args.resume:
        saved = torch.load(args.resume, map_location='cpu', weights_only=False)
        expected = model_config(saved['config'])
        resolve_data(expected, args.asset_root or args.config.resolve().parent)
        source = args.resume.resolve().parent
        ema_path = source / 'checkpoint_ema.pt'
        ema_saved = torch.load(ema_path, map_location='cpu', weights_only=False)
        if (ema_saved.get('epoch'), ema_saved.get('global_step')) != (saved['epoch'], saved['global_step']):
            raise ValueError('EMA checkpoint and raw checkpoint disagree')
        extending = args.until_epoch is not None
        if extending:
            if source == out or args.until_epoch <= saved['epoch']:
                parser.error('Expected a new output and later epoch')
            t['epochs'] = args.until_epoch
        elif expected['training']['epochs'] != t['epochs']:
            t['epochs'] = expected['training']['epochs']
        target = expected | {'training': expected['training'] | ({'output_dir': str(out), 'epochs': t['epochs']}
                                                                  if extending else {})}
        if saved.get('mode') != 'training' or cfg != target:
            raise ValueError('Resume settings differ')
        lines = [s for s in (source / 'metrics.jsonl').read_text(encoding='utf-8').splitlines() if s.strip()]
        if not lines:
            raise ValueError('Empty metrics.jsonl')
        last = json.loads(lines[-1])
        if (last['epoch'], last['global_step']) != (saved['epoch'], saved['global_step']):
            raise ValueError('Metrics and checkpoint disagree')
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
    train = UniAttnDataset.from_config(cfg, split='train')
    model = UniAttnModel(cfg).to(device)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / 'config.json', cfg)
    formal(model, train, cfg, device, out, shuffle, saved, ema_saved, extending, args.stop_epoch)


if __name__ == '__main__':
    main()
