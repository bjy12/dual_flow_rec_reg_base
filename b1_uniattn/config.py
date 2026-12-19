from contextlib import contextmanager
import json
import math
from pathlib import Path

import torch


TRAINING_KEYS = frozenset((
    'epochs', 'batch_size', 'num_workers', 'learning_rate', 'weight_decay', 'warmup_steps', 'grad_clip',
    'seed', 'validation_seed', 'cpu_threads', 'precision', 'output_dir', 'snapshot_every_epochs', 'ema_decay',
    'allow_tf32', 'fused_adamw', 'persistent_workers', 'prefetch_factor', 'state_snapshot_every_epochs',
    'lr_schedule', 'snapshot_on_validation'))
VALIDATION_KEYS = frozenset((
    'first_epoch', 'interim_case_count', 'every_epochs', 'pose_steps', 'log_steps', 'final_steps',
    'val_batch_size', 'interim_eval_raw', 'late_schedule'))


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


def validation_stages(settings):
    """Accept the original single stage or an ordered list without rewriting checkpoint configs."""
    if 'late_schedule' not in settings:
        return ()
    late = settings['late_schedule']
    return late if isinstance(late, list) else (late,)


def _validate_options(t, v):
    for group, names in ((t, ('allow_tf32', 'fused_adamw', 'persistent_workers', 'snapshot_on_validation')),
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
    stages = validation_stages(v)
    if 'late_schedule' in v and not stages:
        raise ValueError('Invalid validation late_schedule')
    earliest = v.get('first_epoch', v['every_epochs'])
    for late in stages:
        if (not isinstance(late, dict) or set(late) != {'after_epoch', 'every_epochs'}
                or any(type(n) is not int or n < 1 for n in late.values())
                or not earliest <= late['after_epoch'] < t['epochs']):
            raise ValueError('Invalid validation late_schedule')
        earliest = late['after_epoch'] + 1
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
    if arch == 'direct_regression':
        if set(pose) != {'arch', 'd_model'} or type(pose['d_model']) is not int or pose['d_model'] < 1:
            raise ValueError('direct_regression requires only arch and a positive integer d_model')
        return
    if arch == 'dual_expert':
        keys = set(pose)
        if not (base_keys <= keys <= (base_keys | {'arch', 'anchor_memory', 'm_proj_mode', 'local_mode'})):
            raise ValueError(f'Invalid dual_expert pose_model keys: {sorted(keys)}')
        if pose.get('m_proj_mode', 'full') not in ('full', 'off', 'mean', 'detach'):
            raise ValueError('Invalid m_proj_mode')
        if type(pose.get('anchor_memory', False)) is not bool:
            raise ValueError('anchor_memory must be a boolean')
        if pose.get('local_mode', 'plain') not in ('plain', 'gated'):
            raise ValueError('Invalid local_mode')
        if 'local_mode' in pose and not pose.get('anchor_memory'):
            raise ValueError('local_mode requires anchor_memory=true')
    elif arch == 'spine_dit':
        if set(pose) != base_keys | {'arch', 'centered_skip', 'anchor_memory'}:
            raise ValueError(f'Invalid spine_dit pose_model keys: {sorted(pose)}')
        if type(pose['centered_skip']) is not bool or type(pose['anchor_memory']) is not bool:
            raise ValueError('spine_dit centered_skip and anchor_memory must be booleans')
        if pose['anchor_memory'] and not pose['centered_skip']:
            raise ValueError('S3 anchor memory requires centered_skip')
    elif arch == 'dream_pose':
        if set(pose) != base_keys | {'arch', 'anchor_memory', 'pose_self_attn'}:
            raise ValueError(f'Invalid dream_pose pose_model keys: {sorted(pose)}')
        if pose['anchor_memory'] is not True:
            raise ValueError('dream_pose requires anchor_memory=true')
        if type(pose['pose_self_attn']) is not bool:
            raise ValueError('pose_self_attn must be a boolean')
    elif arch == 'cross_attn_dit':
        expected = base_keys | {'arch', 'adaln_cond', 'pose_self_attn'}
        if set(pose) != expected:
            raise ValueError(f'Invalid cross_attn_dit pose_model keys: {sorted(pose)}')
        if pose['adaln_cond'] not in ('time', 'time_m', 'time_m_g'):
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
    if arch in ('dream_pose', 'spine_dit') and (pose['d_model'] < 4 or pose['d_model'] % 2):
        raise ValueError(f'{arch} requires an even time embedding width >= 4')


def _validate_head(head, name='aux_head'):
    if (not isinstance(head, dict) or set(head) != {'hidden_dim'}
            or type(head['hidden_dim']) is not int or head['hidden_dim'] < 1):
        raise ValueError(f'{name} requires a positive integer hidden_dim')


def _validate_direct(cfg):
    if 'shared_aux' in cfg:
        raise ValueError('Direct regression does not support shared_aux')
    _validate_head(cfg.get('aux_head'))
    if cfg['pose_model']['d_model'] != cfg['uni_attn']['out_dim']:
        raise ValueError('Direct regression requires d_model == uni_attn.out_dim')
    if 'flow_source' in cfg:
        raise ValueError('Direct regression does not use flow_source')
    weights = cfg['loss_weights']
    if (not isinstance(weights, dict) or set(weights) != {'pose_mse', 'geo'}
            or any(type(w) not in (int, float) or not math.isfinite(w) for w in weights.values())
            or weights['pose_mse'] <= 0 or weights['geo'] < 0):
        raise ValueError('Direct regression requires finite pose_mse > 0 and geo >= 0')
    v = cfg['validation']
    if type(v.get('pose_steps')) is not int or v['pose_steps'] != 0:
        raise ValueError('Direct regression requires pose_steps=0')
    for key in ('log_steps', 'final_steps'):
        if v.get(key) != [0] or type(v[key][0]) is not int:
            raise ValueError(f'Direct regression requires {key}=[0]')


def _validate_aux(cfg):
    has_aux = 'aux_head' in cfg
    weights = cfg['loss_weights']
    if has_aux:
        _validate_head(cfg['aux_head'])
        value = weights.get('aux')
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError('aux_head requires a positive finite loss_weights.aux')
    elif 'aux' in weights:
        raise ValueError('loss_weights.aux requires aux_head')

    if 'shared_aux' in cfg:
        if has_aux:
            raise ValueError('shared_aux cannot be combined with aux_head')
        _validate_head(cfg['shared_aux'], 'shared_aux')
        if cfg['uni_attn']['out_dim'] != cfg['pose_model']['d_model']:
            raise ValueError('shared_aux requires matching condition and pose widths')
        value = weights.get('shared_aux')
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError('shared_aux requires a positive finite loss_weights.shared_aux')
    elif 'shared_aux' in weights:
        raise ValueError('loss_weights.shared_aux requires shared_aux')

    source = cfg.get('flow_source', {'type': 'gaussian'})
    if not isinstance(source, dict) or source.get('type') not in ('gaussian', 'aux_structured'):
        raise ValueError('Unknown flow source')
    if source['type'] == 'aux_structured':
        if not has_aux or cfg['pose_model'].get('arch') != 'cross_attn_dit':
            raise ValueError('aux_structured requires aux_head and cross_attn_dit')
        if set(source) != {'type', 'global_mm', 'local_mm', 'rotation_deg'}:
            raise ValueError('Invalid aux_structured parameters')
        for key in ('global_mm', 'local_mm'):
            if not isinstance(source[key], list) or len(source[key]) != 3:
                raise ValueError(f'{key} requires three LPS scales')
        scales = [*source['global_mm'], *source['local_mm'], source['rotation_deg']]
        if any(type(x) not in (int, float) or not math.isfinite(x) or x < 0 for x in scales) or not any(scales):
            raise ValueError('Structured noise requires finite nonnegative scales and at least one positive scale')
    elif set(source) != {'type'}:
        raise ValueError('Gaussian flow source takes no parameters')

    validation = cfg['validation']
    main_steps = validation.get('pose_steps', 4)
    if type(main_steps) is not int or main_steps < 1:
        raise ValueError('pose_steps must be a positive integer')
    for key in ('final_steps', 'log_steps'):
        for steps in validation.get(key, ()):
            if type(steps) is not int or steps < 0 or (steps == 0 and not has_aux):
                raise ValueError(f'Invalid {key}: zero steps requires aux_head')


def model_config(config):
    """Read baseline checkpoint settings and current training settings alike."""
    cfg = dict(config)
    pose, attn = dict(cfg['pose_model']), dict(cfg['uni_attn'])
    baseline = dict(point_memory=True, pose_pointnet=True, pose_token_attention=True)
    if cfg.pop('prune', baseline) != baseline:
        raise ValueError('Unsupported pruning configuration')
    if not attn.pop('include_pre_image', True) or attn.pop('anchor_reads_pre_image', False):
        raise ValueError('Unsupported attention mask')
    if type(attn.get('anchor_feature_head', False)) is not bool:
        raise ValueError('anchor_feature_head must be a boolean')
    heads = attn.get('m_pool_heads', 1)
    if type(heads) is not int or heads not in (1, 4) or attn['dim'] % heads:
        raise ValueError('m_pool_heads must be 1 or 4 and divide the feature width')
    if type(attn.get('split_patch_embed', False)) is not bool:
        raise ValueError('split_patch_embed must be a boolean')
    if attn.get('anchor_feature_head') and attn['dim'] % 32:
        raise ValueError('anchor_feature_head requires a width divisible by 32 for GroupNorm')
    if cfg['model_type'] != 'b1_uni_attn_v1' or cfg['training']['precision'] != 'fp32':
        raise ValueError('Expected FP32 B1 UniAttn V1')
    encoder = dict(cfg['encoder'])
    channels = encoder.pop('out_channels')
    sharing = encoder.pop('sharing', 'shared')
    if sharing not in ('shared', 'split_layer1', 'independent'):
        raise ValueError(f'Unsupported encoder sharing: {sharing}')
    legacy = dict(type='resnet50_fpn_layer12', weights=None, input_channels=1, views=[12], normalization='group')
    if encoder and encoder != legacy:
        raise ValueError('Unsupported legacy encoder settings')
    # Keep the original shared config identical for strict resume comparisons.
    encoder = {'out_channels': channels}
    if sharing != 'shared':
        encoder['sharing'] = sharing
    if cfg.pop('initialization', 'random') != 'random':
        raise ValueError('Expected random encoder initialization')
    _validate_options(cfg['training'], cfg['validation'])
    direct = pose.get('arch') == 'direct_regression'
    if not direct and pose.get('arch') != 'spine_dit':
        pose.pop('pointnet', None)
    _validate_pose_model(pose)
    if pose.get('arch') == 'spine_dit' and attn['out_dim'] != pose['d_model']:
        raise ValueError('spine_dit requires matching condition and pose widths')
    if pose.get('anchor_memory', False):
        if attn['num_points'] != 32 or attn['dim'] != pose['d_model'] or attn['out_dim'] != pose['d_model']:
            raise ValueError('Anchor memory requires 32 anchors and matching UniAttention, condition and pose widths')
    if direct:
        _validate_direct(cfg)
    else:
        _validate_aux(cfg)
    return cfg | dict(encoder=encoder, pose_model=pose, uni_attn=attn)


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
