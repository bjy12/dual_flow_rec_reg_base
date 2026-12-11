"""Three-point 9D pose encoding; columns are local axes in LPS."""
import math

import torch
from torch.nn import functional as F


def encode(position, rotation, delta=0.2):
    if not math.isfinite(delta) or delta <= 0:
        raise ValueError('delta must be positive and finite')
    return torch.cat((position, position + delta * rotation[..., :, 0],
                      position + delta * rotation[..., :, 1]), dim=-1)


def decode(q, delta=0.2, eps=1e-6):
    """Gram-Schmidt with deterministic right-handed fallback; returns invalid mask.

    Thresholds apply to direction lengths after dividing by delta. A short first
    direction becomes +X. A short/parallel second direction uses the world axis
    least aligned with the first. No projection is performed inside integration.
    """
    if delta <= 0 or eps <= 0 or not math.isfinite(delta):
        raise ValueError('Invalid decoder parameters')
    if q.shape[-1] != 9 or not torch.isfinite(q).all():
        raise ValueError('Expected finite 9D poses')
    a, b, d = q.split(3, dim=-1)
    x, y = (b - a) / delta, (d - a) / delta
    short_x = torch.linalg.vector_norm(x, dim=-1) < eps
    default_x = torch.zeros_like(x)
    default_x[..., 0] = 1
    x = F.normalize(torch.where(short_x[..., None], default_x, x), dim=-1, eps=eps)
    residual = y - (y * x).sum(-1, keepdim=True) * x
    short_y = torch.linalg.vector_norm(residual, dim=-1) < eps
    world_axis = F.one_hot(x.abs().argmin(-1), 3).to(q)
    fallback = world_axis - (world_axis * x).sum(-1, keepdim=True) * x
    y = F.normalize(torch.where(short_y[..., None], fallback, residual), dim=-1, eps=eps)
    z = torch.cross(x, y, dim=-1)
    return a, torch.stack((x, y, z), dim=-1), short_x | short_y


def so3_exp(omega):
    """World-frame rotation vector (radians) to a rotation matrix."""
    x, y, z = omega.unbind(-1)
    zero = torch.zeros_like(x)
    skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).unflatten(-1, (3, 3))
    angle = omega.norm(dim=-1)[..., None, None]
    eye = torch.eye(3, device=omega.device, dtype=omega.dtype)
    first = torch.sinc(angle / math.pi)
    second = 0.5 * torch.sinc(angle / (2 * math.pi)).square()
    return eye + first * skew + second * (skew @ skew)


def perturb_q(q, shift, rotvec, delta=0.2):
    """Apply a normalized translation and a world-frame rotation about the anchor."""
    position, rotation, invalid = decode(q, delta)
    return encode(position + shift, so3_exp(rotvec) @ rotation, delta), invalid


def frame_from_q(q, origin, scale, delta=0.2):
    position, rotation, invalid = decode(q, delta)
    frame = torch.eye(4, device=q.device, dtype=q.dtype).expand(*q.shape[:-1], 4, 4).clone()
    frame[..., :3, :3] = rotation
    frame[..., :3, 3] = position * scale[..., None, None] + origin[..., None, :]
    return frame, invalid


def motion_from_frame(intra, pre):
    """Local-to-world poses -> world-to-world rigid motion."""
    rotation = intra[..., :3, :3] @ pre[..., :3, :3].transpose(-1, -2)
    motion = torch.eye(4, device=intra.device, dtype=intra.dtype).expand_as(intra).clone()
    motion[..., :3, :3] = rotation
    motion[..., :3, 3] = intra[..., :3, 3] - (rotation @ pre[..., :3, 3, None]).squeeze(-1)
    return motion


def rotation_error_rad(predicted, target):
    """Geodesic rotation angle for each pair of rigid transforms."""
    rel = predicted[..., :3, :3] @ target[..., :3, :3].transpose(-1, -2)
    cosine = ((rel.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1)
    skew = torch.stack((rel[..., 2, 1] - rel[..., 1, 2], rel[..., 0, 2] - rel[..., 2, 0],
                        rel[..., 1, 0] - rel[..., 0, 1]), dim=-1)
    return torch.atan2(0.5 * torch.linalg.vector_norm(skew, dim=-1), cosine)
