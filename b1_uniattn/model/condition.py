from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from ..geometry import pixel_to_grid, sample_2d
from .anchor_feature_head import AnchorFeatureHead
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
        self.norm1 = nn.LayerNorm(dim, eps)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim, eps)
        self.mlp = nn.Sequential(nn.Linear(dim, int(dim * ratio)), nn.GELU(), nn.Linear(int(dim * ratio), dim))

    def forward(self, tokens, phases, mask):
        b, length, dim = tokens.shape
        packed = self.qkv(self.norm1(tokens)).reshape(b, length, 3, self.heads, dim // self.heads)
        q, k, v = packed.permute(2, 0, 3, 1, 4).unbind(0)
        q, k = rotate(q, phases), rotate(k, phases)
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        tokens = tokens + self.proj(attended.transpose(1, 2).reshape(b, length, dim))
        return tokens + self.mlp(self.norm2(tokens))


class UniAttnCondition(nn.Module):
    def __init__(self, num_points, grid, patch_size, dim, depth, num_heads, mlp_ratio,
                 rope_pair_split_per_head, depth_min_mm, depth_span_mm, out_dim, layer_norm_eps,
                 anchor_feature_head=False, split_patch_embed=False, m_pool_heads=1):
        super().__init__()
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
        # Keep the original pre-op key and match D2's initialization without drawing new weights.
        self.intra_patch_embed = deepcopy(self.patch_embed) if split_patch_embed else None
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
        self.register_buffer('attn_mask', mask, persistent=False)
        self.blocks = nn.ModuleList(UniAttnBlock(dim, num_heads, mlp_ratio, eps) for _ in range(depth))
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

        # Expand only after D2's initializer has visited every original layer.
        # All heads start identical, then receive different value-channel gradients.
        self.m_pool_heads = m_pool_heads
        if m_pool_heads != 1:
            if type(m_pool_heads) is not int or m_pool_heads != 4 or dim % m_pool_heads:
                raise ValueError('MH4 requires four equal channel groups')
            original = self.m_attn_score
            with torch.random.fork_rng(devices=[]), torch.no_grad():
                self.m_attn_score = nn.Linear(dim, m_pool_heads)
                self.m_attn_score.weight.copy_(original.weight.expand(m_pool_heads, -1))
                self.m_attn_score.bias.copy_(original.bias.expand(m_pool_heads))

    def attention_pool(self, points):
        # Scores see all D channels. Normalize each head over the N anchors.
        alpha = self.m_attn_score(points).softmax(dim=2)  # [B,5,N,H]
        if self.m_pool_heads == 1:
            return (points * alpha).sum(2)
        values = points.unflatten(-1, (self.m_pool_heads, -1))  # [B,5,N,H,D/H]
        return (values * alpha.unsqueeze(-1)).sum(2).flatten(-2)

    def image_tokens(self, features, coords, kind):
        # Type 1 is intra-op, type 2 is pre-op. Both use the same projection after patching.
        embed = self.intra_patch_embed if kind == 1 and self.intra_patch_embed is not None else self.patch_embed
        appearance = self.img_app_proj(self.patch_norm(embed(features)))
        return self.img_in_norm(appearance + coords) + self.type_embed.weight[kind]

    def forward(self, pre, intra, local, renderer, pixels, weights, scale, *, return_memory=False):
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
        for block in self.blocks:
            seq = block(seq, phases, self.attn_mask)
        seq = self.out_norm(seq)
        count = 5 * self.num_points
        points = seq[:, :count].reshape_as(anchors)
        mass = weights / weights.sum(-1, keepdim=True).clamp_min(1e-12)
        pooled = torch.cat(((points * mass[..., None]).sum(2),
                            self.attention_pool(points)), -1)
        m = self.m_out_norm(self.m_out_proj(pooled))
        image = seq[:, count:count + len(self.patch_coords)]
        g = self.g_out_norm(self.g_out_proj((image * self.g_attn_score(image).softmax(1)).sum(1)))
        return (m, g, points) if return_memory else (m, g)
