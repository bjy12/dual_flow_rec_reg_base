import math

import torch
from torch import nn
from torch.nn import functional as F

from ..config import validate_block_attention
from ..geometry import pixel_to_grid, sample_2d
from .anchor_feature_head import AnchorFeatureHead
from .block_rope import block_attention, make_sdpa_mask, partial_uv_pairs, projection_bias_mm
from .position import (Rotary3D, patch_centers_pixels, rope_coords_anchor,
                       rope_coords_patch, rotate, sincos_2d)


class PatchEmbed(nn.Module):
    def __init__(self, in_channels, embed_dim, patch_size):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, embed_dim, patch_size, stride=patch_size)

    def forward(self, x):
        p = self.proj.kernel_size[0]
        if any(size % p for size in x.shape[-2:]):
            raise ValueError('Patch size must divide the input grid')
        return self.proj(x).flatten(2).transpose(1, 2)


def sample_pre_features(pre, pixels):
    grid = pixel_to_grid(pixels.flatten(1, 2), feature_hw=pre.shape[-2:], stride=4)
    return sample_2d(pre, grid).reshape(*pixels.shape[:-1], pre.shape[1])


class UniAttnBlock(nn.Module):
    def __init__(self, dim, heads, ratio, eps):
        super().__init__()
        self.heads = heads
        self.qkv_mode = 'shared'
        self.norm1 = nn.LayerNorm(dim, eps)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim, eps)
        self.mlp = nn.Sequential(nn.Linear(dim, int(dim * ratio)), nn.GELU(), nn.Linear(int(dim * ratio), dim))

    def project_qkv(self, tokens):
        if self.qkv_mode == 'shared':
            return self.qkv(tokens)
        anchors = self.qkv(tokens[:, :self.anchor_count])
        images = tokens[:, self.anchor_count:]
        if self.qkv_mode == 'anchor_image':
            return torch.cat((anchors, self.qkv_image(images)), dim=1)
        intra, pre = images.chunk(2, dim=1)
        return torch.cat((anchors, self.qkv_intra(intra), self.qkv_pre(pre)), dim=1)

    def forward(self, tokens, phases, mask, aa_phases=None, ip_phases=None):
        b, length, dim = tokens.shape
        packed = self.project_qkv(self.norm1(tokens))
        packed = packed.reshape(b, length, 3, self.heads, dim // self.heads)
        q, k, v = packed.permute(2, 0, 3, 1, 4).unbind(0)
        if aa_phases is None and ip_phases is None:
            q, k = rotate(q, phases), rotate(k, phases)
            attended = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        else:
            attended = block_attention(q, k, v, phases, mask, self.anchor_count, aa_phases, ip_phases)
        tokens = tokens + self.proj(attended.transpose(1, 2).reshape(b, length, dim))
        return tokens + self.mlp(self.norm2(tokens))


class UniAttnCondition(nn.Module):
    def __init__(self, num_points, grid, patch_size, dim, depth, num_heads, mlp_ratio,
                 rope_pair_split_per_head, depth_min_mm, depth_span_mm, out_dim, layer_norm_eps,
                 anchor_feature_head=False, qkv_mode='shared', mask_mode='baseline',
                 aa_xyz_rope=False, ip_partial_uv=False, projection_bias=None, projector=None):
        super().__init__()
        if qkv_mode not in ('shared', 'split_three', 'anchor_image'):
            raise ValueError('Unsupported uni_attn.qkv_mode')
        validate_block_attention(mask_mode, aa_xyz_rope, ip_partial_uv, projection_bias)
        self.patch_size = patch_size
        self.num_points = num_points
        side = grid // patch_size
        eps = layer_norm_eps
        self.appearance_norm = nn.LayerNorm(dim, eps)
        self.anchor_app_proj = nn.Linear(dim, dim, bias=False)
        self.anchor_geo_mlp = nn.Sequential(nn.Linear(8, dim), nn.GELU(), nn.Linear(dim, dim, bias=False))
        self.anchor_in_norm = nn.LayerNorm(dim, eps)
        self.vertebra_embed = nn.Embedding(5, dim)
        self.type_embed = nn.Embedding(3, dim)
        self.patch_embed = PatchEmbed(dim, dim, patch_size)
        self.patch_norm = nn.LayerNorm(dim, eps)
        self.img_app_proj = nn.Linear(dim, dim, bias=False)
        self.img_coord_proj = nn.Linear(dim, dim, bias=False)
        self.img_in_norm = nn.LayerNorm(dim, eps)
        centers = patch_centers_pixels(side, patch_size)
        self.register_buffer('patch_sincos', sincos_2d(centers, dim, side, patch_size), persistent=False)
        self.register_buffer('patch_coords', rope_coords_patch(side, patch_size), persistent=False)
        self.rope = Rotary3D(rope_pair_split_per_head, side, depth_min_mm, depth_span_mm)
        anchors = 5 * num_points
        length = anchors + 2 * len(centers)
        mask = torch.ones(length, length, dtype=torch.bool)
        mask[:anchors, anchors + len(centers):] = False
        if mask_mode == 'm3':
            mask[anchors + len(centers):, :anchors + len(centers)] = False
        self.register_buffer('attn_mask', mask, persistent=False)
        self.projector = projector
        self.projection_bias = projection_bias if projection_bias and projection_bias['strength'] else None
        if (self.projection_bias or aa_xyz_rope) and projector is None:
            raise ValueError('Projection bias and XYZ RoPE require a projector')
        if self.projection_bias:
            self.register_buffer('centers_px', centers, persistent=False)
        self.xyz_rope = None
        if aa_xyz_rope:
            if num_heads != 4 or list(map(tuple, rope_pair_split_per_head)) != [(8, 8, 0)] * 2 + [(6, 6, 4)] * 2:
                raise ValueError('aa_xyz_rope requires the four B2 head splits')
            dr, dc = projector['dDetector']
            self.patch_mm = 4 * patch_size * math.sqrt(dr * dc) * projector['DSO'] / projector['DSD']
            # Normalize all three axes by the same isocenter length. Each spans [1, pi/side].
            self.xyz_rope = Rotary3D(rope_pair_split_per_head[2:], side, depth_min_mm=1, depth_span_mm=side)
        self.ip_partial_uv = ip_partial_uv
        if ip_partial_uv:
            self.register_buffer('ip_pairs', partial_uv_pairs(self.rope.axis_idx), persistent=False)
        self.blocks = nn.ModuleList(UniAttnBlock(dim, num_heads, mlp_ratio, eps) for _ in range(depth))
        for block in self.blocks:
            block.anchor_count = anchors
        self.out_norm = nn.LayerNorm(dim, eps)
        self.m_attn_score = nn.Linear(dim, 1)
        self.g_attn_score = nn.Linear(dim, 1)
        self.m_out_proj = nn.Linear(2 * dim, out_dim)
        self.g_out_proj = nn.Linear(dim, out_dim)
        self.m_out_norm = nn.LayerNorm(out_dim, eps)
        self.g_out_norm = nn.LayerNorm(out_dim, eps)
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if getattr(module, 'bias', None) is not None:
                    nn.init.zeros_(module.bias)
        nn.init.kaiming_normal_(self.anchor_geo_mlp[0].weight, mode='fan_in', nonlinearity='relu')
        self.anchor_feature_head = nn.Identity()
        if anchor_feature_head:
            # Keep Pose Flow initialization and subsequent sampling paired with D2.
            with torch.random.fork_rng(devices=[]):
                self.anchor_feature_head = AnchorFeatureHead(dim)
        if qkv_mode != 'shared':
            # Draw all intra/image projections first so Q1 and Q2 pair across depth.
            names = ('qkv_intra', 'qkv_pre') if qkv_mode == 'split_three' else ('qkv_image',)
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(torch.initial_seed() ^ 0x514B56)
                for name in names:
                    for block in self.blocks:
                        block.qkv_mode = qkv_mode
                        layer = nn.Linear(dim, 3 * dim)
                        nn.init.trunc_normal_(layer.weight, std=0.02)
                        nn.init.zeros_(layer.bias)
                        setattr(block, name, layer)

    def image_tokens(self, features, coords, kind):
        # Type 1 is intra-op, type 2 is pre-op. Both use the same projection after patching.
        appearance = self.img_app_proj(self.patch_norm(self.patch_embed(features)))
        return self.img_in_norm(appearance + coords) + self.type_embed.weight[kind]

    def forward(self, pre, intra, local, renderer, pixels, weights, scale):
        geometry = torch.cat((local / 50, renderer / scale.reshape(-1, 1, 1, 1), pixels / 127.5 - 1), -1)
        anchor_features = self.anchor_feature_head(pre)
        appearance = self.anchor_app_proj(self.appearance_norm(sample_pre_features(anchor_features, pixels)))
        anchors = self.anchor_in_norm(appearance + self.anchor_geo_mlp(geometry))
        anchors = anchors + self.vertebra_embed.weight[None, :, None, :] + self.type_embed.weight[0]
        positions = self.img_coord_proj(self.patch_sincos)
        seq = torch.cat((anchors.flatten(1, 2), self.image_tokens(intra, positions, 1),
                         self.image_tokens(pre, positions, 2)), dim=1)
        image_coords = self.patch_coords.expand(len(pre), -1, -1)
        coords = torch.cat([rope_coords_anchor(pixels, renderer, self.patch_size).flatten(1, 2),
                            image_coords, image_coords], 1)
        phases = self.rope(coords)
        count = 5 * self.num_points
        aa_phases = ip_phases = None
        if self.xyz_rope is not None:
            aa_phases = self.xyz_rope(renderer.float().flatten(1, 2) / self.patch_mm)
        if self.ip_partial_uv:
            # I and P share detector centers. Neutral pairs still contribute to the dot product.
            cos, sin = (x[:, :, count:count + len(self.patch_coords)] for x in phases)
            ip_phases = (cos.masked_fill(~self.ip_pairs, 1), sin.masked_fill(~self.ip_pairs, 0))
        mask = self.attn_mask
        if self.projection_bias:
            bias = projection_bias_mm(pixels, renderer, self.centers_px, self.projector, self.projection_bias)
            mask = make_sdpa_mask(mask, bias, self.projection_bias['direction'])
        for block in self.blocks:
            seq = block(seq, phases, mask, aa_phases, ip_phases)
        seq = self.out_norm(seq)
        points = seq[:, :count].reshape_as(anchors)
        mass = weights / weights.sum(-1, keepdim=True).clamp_min(1e-12)
        pooled = torch.cat(((points * mass[..., None]).sum(2),
                            (points * self.m_attn_score(points).softmax(2)).sum(2)), -1)
        m = self.m_out_norm(self.m_out_proj(pooled))
        image = seq[:, count:count + len(self.patch_coords)]
        g = self.g_out_norm(self.g_out_proj((image * self.g_attn_score(image).softmax(1)).sum(1)))
        return m, g
