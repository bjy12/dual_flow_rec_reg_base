from contextlib import contextmanager
import json
import math
from pathlib import Path

import torch


TRAINING_KEYS = frozenset((
    'epochs', 'batch_size', 'num_workers', 'learning_rate', 'weight_decay', 'warmup_steps', 'grad_clip',
    'seed', 'validation_seed', 'cpu_threads', 'precision', 'output_dir', 'snapshot_every_epochs', 'ema_decay',
    'allow_tf32', 'fused_adamw', 'persistent_workers', 'prefetch_factor', 'state_snapshot_every_epochs',
    'lr_schedule', 'time_sampling'))
VALIDATION_KEYS = frozenset((
    'first_epoch', 'interim_case_count', 'every_epochs', 'pose_steps', 'log_steps', 'final_steps',
    'val_batch_size', 'interim_eval_raw'))


def read(path):
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    # Catch misspelled or retired options in config files. Checkpoint configs skip this check.
    for section, known in (('training', TRAINING_KEYS), ('validation', VALIDATION_KEYS)):
        unknown = set(config[section]) - known
        if unknown:
            raise ValueError(f'Unknown {section} options: {sorted(unknown)}')
    return model_config(config)


def resolve_data(config, root):
    """Resolve stored relative data paths, including paths in legacy checkpoints."""
    for key in ("root", "mass_pointcloud_root"):
        config["data"][key] = str((Path(root) / config["data"][key]).resolve())


def _validate_options(t, v):
    for group, names in ((t, ('allow_tf32', 'fused_adamw', 'persistent_workers')),
                         (v, ('interim_eval_raw',))):
        for name in names:
            if name in group and type(group[name]) is not bool:
                raise ValueError(f'{name} must be a boolean')
    for group, name in ((t, 'prefetch_factor'), (t, 'state_snapshot_every_epochs'),
                        (v, 'interim_case_count'), (v, 'val_batch_size')):
        if name not in group:
            continue
        value = group[name]
        if value is None and name != 'val_batch_size':
            continue
        if type(value) is not int or value < 1:
            raise ValueError(f'{name} must be a positive integer')
    if (t.get('persistent_workers') or t.get('prefetch_factor') is not None) and t['num_workers'] <= 0:
        raise ValueError('Worker options require num_workers > 0')
    if t.get('time_sampling', 'uniform') not in ('uniform', 'pi0_low_t'):
        raise ValueError('Unsupported training time_sampling')
    if 'lr_schedule' in t:
        schedule = t['lr_schedule']
        if (not isinstance(schedule, dict) or set(schedule) != {'type', 'decay_start', 'decay_steps', 'floor'}
                or schedule['type'] != 'wsd'):
            raise ValueError('Invalid WSD schedule')
        steps, start, floor = (schedule[k] for k in ('decay_steps', 'decay_start', 'floor'))
        if type(steps) is not int or steps < 0 or steps == 1:
            raise ValueError('Invalid decay_steps')
        if type(start) is not int or start < 0 or (steps and start < t['warmup_steps']):
            raise ValueError('Invalid decay_start')
        if type(floor) not in (int, float) or not 0 <= floor <= 1 or not math.isfinite(floor):
            raise ValueError('Invalid decay floor')


def _validate_pose_model(pose):
    base_keys = frozenset(('d_model', 'depth', 'num_heads', 'ffn_dim'))
    arch = pose.get('arch', 'dual_expert')
    if arch == 'dual_expert':
        keys = set(pose)
        if not (base_keys <= keys <= (base_keys | {'arch'})):
            raise ValueError(f'Invalid dual_expert pose_model keys: {sorted(keys)}')
    elif arch == 'cross_attn_dit':
        expected = base_keys | {'arch', 'adaln_cond', 'pose_self_attn'}
        if set(pose) != expected:
            raise ValueError(f'Invalid cross_attn_dit pose_model keys: {sorted(pose)}')
        if pose['adaln_cond'] not in ('time', 'time_m'):
            raise ValueError(f"Unsupported adaln_cond: {pose['adaln_cond']}")
        if type(pose['pose_self_attn']) is not bool:
            raise ValueError('pose_self_attn must be a boolean')
    else:
        raise ValueError(f'Unsupported pose_model arch: {arch}')
    for name in base_keys:
        if type(pose[name]) is not int or pose[name] < 1:
            raise ValueError(f'{name} must be a positive integer')
    if pose['d_model'] % pose['num_heads']:
        raise ValueError('d_model must be divisible by num_heads')


def model_config(config):
    """Read baseline checkpoint settings and current training settings alike."""
    cfg = dict(config)
    pose, attn = dict(cfg['pose_model']), dict(cfg['uni_attn'])
    baseline = dict(point_memory=True, pose_pointnet=True, pose_token_attention=True)
    if cfg.pop('prune', baseline) != baseline:
        raise ValueError('Unsupported pruning configuration')
    if not attn.pop('include_pre_image', True) or attn.pop('anchor_reads_pre_image', False):
        raise ValueError('Unsupported attention mask')
    if cfg['model_type'] != 'b1_uni_attn_v1' or cfg['training']['precision'] != 'fp32':
        raise ValueError('Expected FP32 B1 UniAttn V1')
    encoder = dict(cfg['encoder'])
    channels = encoder.pop('out_channels')
    legacy = dict(type='resnet50_fpn_layer12', weights=None, input_channels=1, views=[12], normalization='group')
    if encoder and encoder != legacy:
        raise ValueError('Unsupported legacy encoder settings')
    if cfg.pop('initialization', 'random') != 'random':
        raise ValueError('Expected random encoder initialization')
    _validate_options(cfg['training'], cfg['validation'])
    pose.pop('pointnet', None)
    _validate_pose_model(pose)
    return cfg | dict(encoder={'out_channels': channels}, pose_model=pose, uni_attn=attn)


def runtime(config):
    allow = bool(config['training'].get('allow_tf32', False))
    torch.backends.cuda.matmul.allow_tf32 = allow
    torch.backends.cudnn.allow_tf32 = allow
    torch.set_num_threads(config['training']['cpu_threads'])


@contextmanager
def full_fp32():
    matmul, cudnn = torch.backends.cuda.matmul, torch.backends.cudnn
    previous = matmul.allow_tf32, cudnn.allow_tf32
    try:
        matmul.allow_tf32 = cudnn.allow_tf32 = False
        yield
    finally:
        matmul.allow_tf32, cudnn.allow_tf32 = previous
