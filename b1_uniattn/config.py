import json
from pathlib import Path

import torch


def read(path):
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    return model_config(config)


def resolve_data(config, root):
    """Resolve stored relative data paths, including paths in legacy checkpoints."""
    for key in ("root", "mass_pointcloud_root"):
        config["data"][key] = str((Path(root) / config["data"][key]).resolve())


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
    pose.pop('pointnet', None)
    return cfg | dict(encoder={'out_channels': channels}, pose_model=pose, uni_attn=attn)


def runtime(config):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(config['training']['cpu_threads'])
