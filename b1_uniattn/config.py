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
    if pose.pop('arch', 'dual_expert') != 'dual_expert' or set(pose) != base_keys:
        raise ValueError('Expected the standard dual-expert PoseFlow configuration')
    for name in base_keys:
        if type(pose[name]) is not int or pose[name] < 1:
            raise ValueError(f'{name} must be a positive integer')
    if pose['d_model'] % pose['num_heads']:
        raise ValueError('d_model must be divisible by num_heads')


def _validate_flow(cfg):
    if 'aux_head' in cfg or 'aux' in cfg['loss_weights'] or cfg.get('flow_source', {'type': 'gaussian'}) != {'type': 'gaussian'}:
        raise ValueError('Baseline 2 uses Gaussian flow without auxiliary heads')
    validation = cfg['validation']
    main_steps = validation.get('pose_steps', 4)
    if type(main_steps) is not int or main_steps < 1:
        raise ValueError('pose_steps must be a positive integer')
    for key in ('final_steps', 'log_steps'):
        for steps in validation.get(key, ()):
            if type(steps) is not int or steps < 1:
                raise ValueError(f'Invalid {key}: expected positive steps')


def validate_block_attention(mask_mode='baseline', aa_xyz_rope=False, ip_partial_uv=False,
                             projection_bias=None):
    if mask_mode not in ('baseline', 'm3'):
        raise ValueError('Unsupported uni_attn.mask_mode')
    if type(aa_xyz_rope) is not bool or type(ip_partial_uv) is not bool:
        raise ValueError('aa_xyz_rope and ip_partial_uv must be booleans')
    if projection_bias is None:
        return
    if not isinstance(projection_bias, dict) or set(projection_bias) != {
            'direction', 'sigma_mm', 'strength', 'cap'}:
        raise ValueError('Invalid uni_attn.projection_bias fields')
    if projection_bias['direction'] not in ('a_to_i', 'i_to_a', 'both'):
        raise ValueError('Invalid projection_bias.direction')
    for key in ('sigma_mm', 'strength', 'cap'):
        value = projection_bias[key]
        if (type(value) not in (int, float) or not math.isfinite(value)
                or value < 0 or (key != 'strength' and value == 0)):
            raise ValueError(f'Invalid projection_bias.{key}')


def validate_expert_mode(expert_mode, rope_mode, qkv):
    if expert_mode not in ('shared', 'anchor_image'):
        raise ValueError('Unknown uni_attn.expert_mode')
    if expert_mode == 'anchor_image' and (rope_mode != 'm3_point_ray' or qkv != 'shared'):
        raise ValueError('anchor_image experts require m3_point_ray without a qkv_mode override')


def validate_attention_rope(mode, mask, qkv, heads, dim, projector, aa, ip, bias):
    if mode == 'legacy':
        return
    if mode != 'm3_point_ray':
        raise ValueError('Unknown attention_rope_mode')
    if (mask, qkv, heads, dim) != ('m3', 'shared', 4, 128) or aa or ip or bias is not None:
        raise ValueError('m3_point_ray requires M3, shared QKV, 4x32 heads and no legacy block overrides')
    if not isinstance(projector, dict) or projector.get('angle_degrees') != 90:
        raise ValueError('m3_point_ray requires the AP90 projector for signed renderer-y depth')
    spacing = projector.get('dDetector')
    if not isinstance(spacing, (tuple, list)) or len(spacing) != 2:
        raise ValueError('Expected row and column detector spacing')
    lengths = (*spacing, projector.get('DSO'), projector.get('DSD'))
    if any(type(x) not in (int, float) or not math.isfinite(x) or x <= 0 for x in lengths):
        raise ValueError('Invalid point-ray projection distances')
    if projector['DSO'] >= projector['DSD']:
        raise ValueError('Expected DSO < DSD')


def validate_anchor_coords(mode, mean, std, projector):
    if mode == 'legacy':
        return
    if mode != 'skel_wam_uvd':
        raise ValueError('Unsupported uni_attn.anchor_coord_mode')
    if not isinstance(projector, dict) or not {'DSO', 'angle_degrees', 'nDetector'} <= projector.keys():
        raise ValueError('skel_wam_uvd requires a projector with detector size and projection geometry')
    size = projector['nDetector']
    if (not isinstance(size, (list, tuple)) or len(size) != 2
            or any(type(n) is not int or n <= 0 for n in size)):
        raise ValueError('skel_wam_uvd requires positive detector height and width')
    if (any(type(projector[k]) not in (int, float) or not math.isfinite(projector[k])
            for k in ('DSO', 'angle_degrees')) or projector['DSO'] <= 0):
        raise ValueError('skel_wam_uvd requires a positive DSO and a finite projection angle')
    for key, values in [('anchor_uvd_mean', mean), ('anchor_uvd_std', std)]:
        if (not isinstance(values, (list, tuple)) or len(values) != 3
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in values)):
            raise ValueError(f'{key} requires three finite numbers in (u, v, depth_mm) order')
    if min(std) <= 0:
        raise ValueError('anchor_uvd_std must be positive')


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
    if attn.get('qkv_mode', 'shared') not in ('shared', 'split_three', 'anchor_image'):
        raise ValueError('Unsupported uni_attn.qkv_mode')
    validate_block_attention(attn.get('mask_mode', 'baseline'), attn.get('aa_xyz_rope', False),
                             attn.get('ip_partial_uv', False), attn.get('projection_bias'))
    validate_anchor_coords(attn.get('anchor_coord_mode', 'legacy'), attn.get('anchor_uvd_mean'),
                           attn.get('anchor_uvd_std'), cfg.get('geometry', {}).get('projector'))
    validate_expert_mode(attn.get('expert_mode', 'shared'), attn.get('attention_rope_mode', 'legacy'),
                         attn.get('qkv_mode', 'shared'))
    validate_attention_rope(attn.get('attention_rope_mode', 'legacy'), attn.get('mask_mode', 'baseline'),
                            attn.get('qkv_mode', 'shared'), attn['num_heads'], attn['dim'],
                            cfg.get('geometry', {}).get('projector'), attn.get('aa_xyz_rope', False),
                            attn.get('ip_partial_uv', False), attn.get('projection_bias'))
    if attn.pop('split_patch_embed', False) is not False:
        raise ValueError('Baseline 2 uses shared patch embedding')
    if attn.get('anchor_feature_head') and attn['dim'] % 32:
        raise ValueError('anchor_feature_head requires a width divisible by 32 for GroupNorm')
    if cfg['model_type'] != 'b1_uni_attn_v1' or cfg['training']['precision'] != 'fp32':
        raise ValueError('Expected FP32 B1 UniAttn V1')
    encoder = dict(cfg['encoder'])
    channels = encoder.pop('out_channels')
    sharing = encoder.pop('sharing', 'shared')
    if sharing not in ('shared', 'split_layer1'):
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
    pose.pop('pointnet', None)
    _validate_pose_model(pose)
    _validate_flow(cfg)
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
