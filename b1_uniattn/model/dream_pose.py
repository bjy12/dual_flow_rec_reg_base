"""Pose-only expert with time-gated joint attention and per-vertebra context."""

import math
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .pose_flow import SinusoidalTimeEmbedding, _merge_heads, _split_heads


class KV(NamedTuple):
    key: Tensor
    value: Tensor


class LayerContext(NamedTuple):
    observation: KV  # [B, heads, 6, head_dim]
    anatomy: KV      # [B*5, heads, 33, head_dim]


def _ffn(dim, hidden):
    return nn.Sequential(nn.Linear(dim, hidden), nn.GELU(approximate='tanh'), nn.Linear(hidden, dim))


class KeyValueProjection(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.kv = nn.Linear(dim, 2 * dim)
        self.key_norm = nn.RMSNorm(dim, eps=1e-6)

    def forward(self, tokens: Tensor) -> KV:
        k, v = self.kv(tokens).chunk(2, dim=-1)
        return KV(_split_heads(self.key_norm(k), self.heads), _split_heads(v, self.heads))


class Attention(nn.Module):
    """The optional prefix participates in the same softmax as the dynamic keys."""

    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.query = nn.Sequential(nn.Linear(dim, dim), nn.RMSNorm(dim, eps=1e-6))
        self.out = nn.Linear(dim, dim)

    def forward(self, tokens: Tensor, kv: KV, *, prefix: KV | None = None,
                mask: Tensor | None = None) -> Tensor:
        q = _split_heads(self.query(tokens), self.heads)
        k, v = kv
        if prefix is not None:
            k = torch.cat((prefix.key, k), dim=2)
            v = torch.cat((prefix.value, v), dim=2)
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.out(_merge_heads(attended))


class ObservationBlock(nn.Module):
    """Process only [m_1,...,m_5,g]. Neither x_t nor t enters this path."""

    def __init__(self, dim, heads, hidden, last):
        super().__init__()
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.kv = KeyValueProjection(dim, heads)
        self.last = last
        if not last:
            self.attn = Attention(dim, heads)
            self.ffn = nn.Sequential(nn.LayerNorm(dim, eps=1e-6), _ffn(dim, hidden))

    def forward(self, obs: Tensor) -> tuple[Tensor, KV]:
        z = self.norm(obs)
        kv = self.kv(z)
        # This layer's pose queries read the input K/V, before the observation update.
        if not self.last:
            obs = obs + self.attn(z, kv)
            obs = obs + self.ffn(obs)
        return obs, kv


class DreamPoseBlock(nn.Module):
    def __init__(self, dim, heads, hidden):
        super().__init__()
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / math.sqrt(dim))
        self.attn_norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.pose_kv = KeyValueProjection(dim, heads)
        self.joint = Attention(dim, heads)
        self.local_norm = nn.LayerNorm(dim, eps=1e-6)
        self.anatomy_kv = KeyValueProjection(dim, heads)
        self.local = Attention(dim, heads)
        self.ffn_norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.ffn = _ffn(dim, hidden)

    def forward(self, pose: Tensor, time_mod: Tensor, context: LayerContext, mask: Tensor) -> Tensor:
        # Each [B,1,D] shift, scale or gate is shared by the five pose positions.
        b1, s1, gate1, b2, s2, gate2 = (time_mod + self.modulation).chunk(6, dim=1)
        z = (1 + s1) * self.attn_norm(pose) + b1
        pose = pose + gate1 * self.joint(z, self.pose_kv(z), prefix=context.observation, mask=mask)

        # A separate softmax per vertebra. Only its own 32 points and pre-pose are visible.
        q = self.local_norm(pose).flatten(0, 1).unsqueeze(1)
        pose = pose + self.local(q, context.anatomy).reshape_as(pose)

        z = (1 + s2) * self.ffn_norm(pose) + b2
        return pose + gate2 * self.ffn(z)


class DreamPoseFlow(nn.Module):
    """Gaussian to five 9D poses, using a per-call visual and anatomy cache."""

    def __init__(self, d_model, depth, num_heads, ffn_dim, *, anchor_memory, pose_self_attn):
        super().__init__()
        if anchor_memory is not True or type(pose_self_attn) is not bool:
            raise ValueError('Expected anchor_memory=True and a boolean pose_self_attn')
        if (depth < 1 or num_heads < 1 or ffn_dim < 1 or d_model < 4
                or d_model % 2 or d_model % num_heads):
            raise ValueError('Invalid DreamPoseFlow dimensions')
        self.d_model, self.depth = d_model, depth
        self.pose_self_attn = pose_self_attn
        self.pose_in = nn.Linear(9, d_model)
        self.pre_pose_proj = nn.Linear(9, d_model)
        self.vertebra_embedding = nn.Parameter(torch.empty(5, d_model))
        self.obs_embedding = nn.Parameter(torch.empty(6, d_model))
        self.anatomy_type = nn.Parameter(torch.empty(2, d_model))
        for embedding in (self.vertebra_embedding, self.obs_embedding, self.anatomy_type):
            nn.init.normal_(embedding, std=0.02)
        self.time_embedding = SinusoidalTimeEmbedding(d_model)
        self.time_mlp = nn.Sequential(
            nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_model),
            nn.SiLU(), nn.Linear(d_model, 6 * d_model),
        )
        self.condition_blocks = nn.ModuleList(
            ObservationBlock(d_model, num_heads, ffn_dim, last=i == depth - 1) for i in range(depth)
        )
        self.pose_blocks = nn.ModuleList(
            DreamPoseBlock(d_model, num_heads, ffn_dim) for _ in range(depth)
        )
        self.final_norm = nn.RMSNorm(d_model, eps=1e-6)
        self.velocity_out = nn.Linear(d_model, 9)
        mask = torch.ones(5, 11, dtype=torch.bool)
        if not pose_self_attn:
            mask[:, 6:] = torch.eye(5, dtype=torch.bool)
        # Derived from config so loading shared weights never changes the selected mask.
        self.register_buffer('attention_mask', mask, persistent=False)

    def prepare_context(self, m: Tensor, g: Tensor, q_pre: Tensor,
                        memory: Tensor) -> list[LayerContext]:
        if m.ndim != 3 or m.shape[1:] != (5, self.d_model) or g.shape != (len(m), self.d_model):
            raise ValueError('Expected m [B,5,D] and g [B,D]')
        if q_pre.shape != (len(m), 5, 9):
            raise ValueError('Expected q_pre [B,5,9]')
        if memory is None or memory.shape != (len(m), 5, 32, self.d_model):
            raise ValueError('Expected anchor memory [B,5,32,D]')
        obs = torch.cat((m, g[:, None]), dim=1) + self.obs_embedding
        pre = self.pre_pose_proj(q_pre) + self.anatomy_type[1]
        anatomy = torch.cat((memory + self.anatomy_type[0], pre.unsqueeze(2)), dim=2).flatten(0, 1)
        layers = []
        for condition_block, pose_block in zip(self.condition_blocks, self.pose_blocks):
            obs, kv = condition_block(obs)
            layers.append(LayerContext(kv, pose_block.anatomy_kv(anatomy)))
        return layers

    def _step(self, x_t: Tensor, t: Tensor, context: list[LayerContext]) -> Tensor:
        batch = context[0].observation.key.shape[0]
        if x_t.shape != (batch, 5, 9) or t.shape != (batch,):
            raise ValueError('Expected x_t [B,5,9] and t [B] matching the observation batch')
        pose = self.pose_in(x_t) + self.vertebra_embedding
        time_mod = self.time_mlp(self.time_embedding(t)).reshape(batch, 6, self.d_model)
        for block, layer in zip(self.pose_blocks, context):
            pose = block(pose, time_mod, layer, self.attention_mask)
        return self.velocity_out(self.final_norm(pose))

    def forward(self, x_t, t, m, g, q_pre, memory=None):
        return self._step(x_t, t, self.prepare_context(m, g, q_pre, memory))

    @torch.no_grad()
    def integrate(self, x0, m, g, q_pre, n_steps=10, memory=None):
        if type(n_steps) is not int or n_steps < 1:
            raise ValueError('Expected a positive integer step count')
        context = self.prepare_context(m, g, q_pre, memory)
        pose = x0.clone()
        for step in range(n_steps):
            t = x0.new_full((len(x0),), step / n_steps)
            pose = pose + self._step(pose, t, context) / n_steps
        return pose
