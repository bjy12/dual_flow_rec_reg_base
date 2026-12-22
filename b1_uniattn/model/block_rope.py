"""Relation-specific Q/K rotations for the [anchor, intra, pre] sequence."""
import torch
from torch.nn import functional as F

from ..geometry import projection_depth
from .position import rotate


def projection_bias_mm(pixels, renderer, centers_px, projector, opts):
    """Bounded logit penalty [B,A,I] on each anchor's depth plane."""
    depth = projection_depth(renderer.float().flatten(1, 2), projector)
    anchors = pixels.float().flatten(1, 2)
    offsets = centers_px.float()[None, None] - anchors[:, :, None]  # row, col in pixels
    mm = offsets * anchors.new_tensor(projector['dDetector']) * (depth / projector['DSD'])[..., None, None]
    penalty = opts['strength'] * mm.square().sum(-1) / (2 * opts['sigma_mm'] ** 2)
    if not torch.isfinite(penalty).all():
        raise ValueError('Nonfinite projection penalty')
    return -penalty.clamp_max(opts['cap'])


def make_sdpa_mask(allowed, bias, direction):
    b, a, j = bias.shape
    mask = bias.new_zeros(b, 1, *allowed.shape)
    if direction in ('a_to_i', 'both'):
        mask[:, 0, :a, a:a+j] = bias
    if direction in ('i_to_a', 'both'):
        mask[:, 0, a:a+j, :a] = bias.transpose(1, 2)
    return mask.masked_fill_(~allowed, float('-inf'))


def partial_uv_pairs(axis_idx):
    """Select four log-spaced pairs per UV axis, including both endpoints."""
    keep = torch.zeros_like(axis_idx, dtype=torch.bool)
    for head, axes in enumerate(axis_idx):
        for axis in (0, 1):
            indices = torch.where(axes == axis)[0]
            if len(indices) < 4:
                raise ValueError('ip_partial_uv requires at least four pairs per UV axis')
            keep[head, indices[torch.linspace(0, len(indices) - 1, 4).round().long()]] = True
    return keep[None, :, None, :]


def _mixed_row(q1, k1, q2, k2, values, mask):
    # One denominator per query over all visible sources. Bias is in scaled logit units.
    scores = torch.cat((q1 @ k1.transpose(-2, -1), q2 @ k2.transpose(-2, -1)), dim=-1)
    scores = scores * q1.size(-1) ** -0.5
    if mask.dtype == torch.bool:
        scores = scores.masked_fill(~mask, float('-inf'))
    else:
        scores = scores + mask
    return scores.softmax(-1) @ values


def block_attention(q0, k0, v, phases, mask, anchors, aa_phases=None, ip_phases=None):
    q, k = rotate(q0, phases), rotate(k0, phases)
    a = anchors
    p = a + (q.size(2) - a) // 2  # first P token
    if aa_phases is None:
        oa = F.scaled_dot_product_attention(q[:, :, :a], k[:, :, :p], v[:, :, :p],
                                            attn_mask=mask[..., :a, :p])
    else:
        # Only the last two heads change for AA. AI and IA retain the original depth RoPE.
        qa = torch.cat((q[:, :2, :a], rotate(q0[:, 2:, :a], aa_phases)), dim=1)
        ka = torch.cat((k[:, :2, :a], rotate(k0[:, 2:, :a], aa_phases)), dim=1)
        oa = _mixed_row(qa, ka, q[:, :, :a], k[:, :, a:p], v[:, :, :p], mask[..., :a, :p])
    if ip_phases is None:
        oi = F.scaled_dot_product_attention(q[:, :, a:p], k, v, attn_mask=mask[..., a:p, :])
    else:
        qi = rotate(q0[:, :, a:p], ip_phases)
        kp = rotate(k0[:, :, p:], ip_phases)
        oi = _mixed_row(q[:, :, a:p], k[:, :, :p], qi, kp, v, mask[..., a:p, :])
    op = F.scaled_dot_product_attention(q[:, :, p:], k, v, attn_mask=mask[..., p:, :])
    return torch.cat((oa, oi, op), dim=2)
