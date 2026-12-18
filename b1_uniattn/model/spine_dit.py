"""SpineDiT with static spine context, optional centered velocity and gated anchor readout."""

import math
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .pose_flow import AdaLN, GatedFFN, SinusoidalTimeEmbedding, _merge_heads, _split_heads


class KV(NamedTuple):
    key: Tensor
    value: Tensor


class LayerContext(NamedTuple):
    observation: KV          # [B, heads, 6, head_dim]
    anchors: KV | None       # [B*5, heads, 32, head_dim] or None


class SpineCache(NamedTuple):
    pose_pre_bias: Tensor    # [B, 5, D]
    static_cond: Tensor      # [B, 5, D]: W_g g + W_m m_i
    layers: list[LayerContext]


def decouple_pre(q_pre: Tensor, delta: float) -> Tensor:
    """Use relative centroids and the two encoded axes in both static geometry paths."""
    a, b, d = q_pre.split(3, dim=-1)
    relative = a - a.mean(dim=1, keepdim=True)
    return torch.cat((relative, (b - a) / delta, (d - a) / delta), dim=-1)


def augment_centered(x_tilde: Tensor) -> Tensor:
    """Expose both raw centered 3-point coordinates and lever-arm differences linearly."""
    a, b, d = x_tilde.split(3, dim=-1)
    return torch.cat((x_tilde, b - a, d - a), dim=-1)


class KeyValueProjection(nn.Module):
    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.kv = nn.Linear(dim, 2 * dim, bias=False)
        self.key_norm = nn.RMSNorm(dim, eps=1e-6)

    def forward(self, tokens: Tensor) -> KV:
        k, v = self.kv(tokens).chunk(2, dim=-1)
        return KV(_split_heads(self.key_norm(k), self.heads), _split_heads(v, self.heads))


class Attention(nn.Module):
    """Q/K RMSNorm attention; optional static prefix shares the same softmax with self key."""

    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.query = nn.Sequential(nn.Linear(dim, dim, bias=False), nn.RMSNorm(dim, eps=1e-6))
        self.out = nn.Linear(dim, dim, bias=False)

    def forward(self, tokens: Tensor, kv: KV, *, prefix: KV | None = None,
                mask: Tensor | None = None) -> Tensor:
        q = _split_heads(self.query(tokens), self.heads)
        k, v = kv
        if prefix is not None:
            k = torch.cat((prefix.key, k), dim=2)
            v = torch.cat((prefix.value, v), dim=2)
        return self.out(_merge_heads(F.scaled_dot_product_attention(q, k, v, attn_mask=mask)))


class SpineContextBlock(nn.Module):
    """Noise-free cross-vertebra interaction over 6 spine tokens [o_1..o_5, o_g]; independent of x_t and t."""

    def __init__(self, dim: int, heads: int, ffn_dim: int, last: bool) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.kv = KeyValueProjection(dim, heads)
        self.last = last
        if not last:
            self.attn = Attention(dim, heads)
            self.ffn_norm = nn.LayerNorm(dim, eps=1e-6)
            self.ffn = GatedFFN(dim, ffn_dim)

    def forward(self, obs: Tensor) -> tuple[Tensor, KV]:
        z = self.norm(obs)
        kv = self.kv(z)
        if not self.last:
            obs = obs + self.attn(z, kv)
            obs = obs + self.ffn(self.ffn_norm(obs))
        return obs, kv


class AnchorReadout(nn.Module):
    """S3 only. Each pose reads its own 32 anchors without a separate pre-op token."""

    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.adaln = AdaLN(dim, dim)
        self.kv = KeyValueProjection(dim, heads)
        self.attn = Attention(dim, heads)

    def forward(self, pose: Tensor, cond: Tensor, anchors: KV) -> Tensor:
        z, gate = self.adaln(pose, cond)
        query = z.flatten(0, 1).unsqueeze(1)
        return gate * self.attn(query, anchors).reshape_as(pose)


class SpineDiTBlock(nn.Module):
    """Shared six modulation vectors. S3 has a separate three-vector local branch."""

    def __init__(self, dim: int, heads: int, ffn_dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        proj = nn.Linear(dim, 6 * dim)
        with torch.no_grad():
            proj.weight.view(2, 3, dim, dim)[:, 2].zero_()
            proj.bias.view(2, 3, dim)[:, 2].zero_()
        self.adaln = nn.Sequential(nn.SiLU(), proj)
        self.pose_kv = KeyValueProjection(dim, heads)
        self.spine_attn = Attention(dim, heads)
        self.local: AnchorReadout | None = None
        self.ffn = GatedFFN(dim, ffn_dim)

    def forward(self, pose: Tensor, cond: Tensor, ctx: LayerContext, mask: Tensor) -> Tensor:
        s1, b1, g1, sf, bf, gf = self.adaln(cond).chunk(6, dim=-1)
        z = (1.0 + s1) * self.norm(pose) + b1
        pose = pose + g1 * self.spine_attn(z, self.pose_kv(z), prefix=ctx.observation, mask=mask)
        if self.local is not None:
            pose = pose + self.local(pose, cond, ctx.anchors)
        zf = (1.0 + sf) * self.norm(pose) + bf
        return pose + gf * self.ffn(zf)


class SpineDiTFlow(nn.Module):
    """Pose velocity field expert supporting S1 (Base), S2 (+CenteredSkip), and S3 (+Gated 32-Anchor)."""

    def __init__(self, d_model: int, depth: int, num_heads: int, ffn_dim: int, *,
                 centered_skip: bool, anchor_memory: bool, delta: float = 0.2) -> None:
        super().__init__()
        if type(centered_skip) is not bool or type(anchor_memory) is not bool:
            raise ValueError('centered_skip and anchor_memory must be booleans')
        if anchor_memory and not centered_skip:
            raise ValueError('S3 anchor memory requires centered_skip')
        if type(delta) not in (int, float) or not math.isfinite(delta) or delta <= 0:
            raise ValueError('delta must be a positive finite number')
        if (any(type(n) is not int or n < 1 for n in (d_model, depth, num_heads, ffn_dim))
                or d_model < 4
                or d_model % 2 or d_model % num_heads):
            raise ValueError('Invalid SpineDiTFlow dimensions')

        self.d_model, self.depth = d_model, depth
        self.centered_skip = centered_skip
        self.anchor_memory = anchor_memory
        self.delta = float(delta)

        self.pre_pose_proj = nn.Linear(9, d_model)
        self.ctx_pre_proj = nn.Linear(9, d_model)
        self.vertebra_embedding = nn.Parameter(torch.empty(5, d_model))
        self.obs_embedding = nn.Parameter(torch.empty(6, d_model))
        for emb in (self.vertebra_embedding, self.obs_embedding):
            nn.init.normal_(emb, std=0.02)

        self.time_embedding = SinusoidalTimeEmbedding(d_model)
        self.time_mlp = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.cond_g_proj = nn.Linear(d_model, d_model, bias=False)
        self.cond_m_proj = nn.Linear(d_model, d_model, bias=False)

        self.context_blocks = nn.ModuleList(
            SpineContextBlock(d_model, num_heads, ffn_dim, last=(i == depth - 1)) for i in range(depth)
        )
        self.pose_blocks = nn.ModuleList(
            SpineDiTBlock(d_model, num_heads, ffn_dim) for _ in range(depth)
        )

        self.final_norm = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        final_proj = nn.Linear(d_model, 2 * d_model, bias=True)
        nn.init.zeros_(final_proj.weight)
        nn.init.zeros_(final_proj.bias)
        self.final_adaln = nn.Sequential(nn.SiLU(), final_proj)
        # Build all shared layers before the variable-width input for paired initialization.
        self.velocity_out = nn.Linear(d_model, 9)

        self.pose_in = nn.Linear(15 if centered_skip else 9, d_model)
        if centered_skip:
            # At t=0 the initial Euler endpoint is q_pre. Gradients reach block gates
            # only once this residual head has moved away from zero.
            nn.init.zeros_(self.velocity_out.weight)
            nn.init.zeros_(self.velocity_out.bias)
            skip_proj = nn.Linear(d_model, 9, bias=True)
            nn.init.zeros_(skip_proj.weight)
            nn.init.constant_(skip_proj.bias, -1.0)
            self.skip_head = nn.Sequential(nn.SiLU(), skip_proj)

        # The repository constructs on CPU. Preserve S2's RNG stream and all
        # shared parameter values when adding S3's initially closed local gates.
        if anchor_memory:
            with torch.random.fork_rng(devices=[]):
                for block in self.pose_blocks:
                    block.local = AnchorReadout(d_model, num_heads)

        mask = torch.ones(5, 11, dtype=torch.bool)
        mask[:, 6:] = torch.eye(5, dtype=torch.bool)  # Strict noSA across noisy pose tokens
        self.register_buffer('attention_mask', mask, persistent=False)

    def prepare_context(self, m: Tensor, g: Tensor, q_pre: Tensor,
                        memory: Tensor | None = None) -> SpineCache:
        if m.ndim != 3 or m.shape[1:] != (5, self.d_model) or g.shape != (len(m), self.d_model):
            raise ValueError('Expected m [B,5,D] and g [B,D]')
        if q_pre.shape != (len(m), 5, 9):
            raise ValueError('Expected q_pre [B,5,9]')
        if self.anchor_memory:
            if memory is None or memory.shape != (len(m), 5, 32, self.d_model):
                raise ValueError('Expected anchor memory [B,5,32,D]')
            flat_anchors = memory.flatten(0, 1)
        elif memory is not None:
            raise ValueError('Anchor memory is disabled for this SpineDiTFlow variant')
        else:
            flat_anchors = None

        phi = decouple_pre(q_pre, self.delta)
        pose_pre_bias = self.pre_pose_proj(phi) + self.vertebra_embedding
        phi_all = torch.cat((phi, phi.mean(dim=1, keepdim=True)), dim=1)
        obs = torch.cat((m, g[:, None]), dim=1) + self.ctx_pre_proj(phi_all) + self.obs_embedding
        static_cond = self.cond_g_proj(g)[:, None] + self.cond_m_proj(m)

        layers = []
        for ctx_blk, pose_blk in zip(self.context_blocks, self.pose_blocks):
            obs, obs_kv = ctx_blk(obs)
            anc_kv = pose_blk.local.kv(flat_anchors) if pose_blk.local is not None else None
            layers.append(LayerContext(obs_kv, anc_kv))
        return SpineCache(pose_pre_bias, static_cond, layers)

    def _step(self, x_t: Tensor, t: Tensor, q_pre: Tensor, cache: SpineCache) -> Tensor:
        batch = len(cache.pose_pre_bias)
        if x_t.shape != (batch, 5, 9) or q_pre.shape != (batch, 5, 9) or t.shape != (batch,):
            raise ValueError('Expected x_t [B,5,9], q_pre [B,5,9] and t [B] matching context batch')

        if self.centered_skip:
            x_tilde = x_t - t[:, None, None].to(x_t.dtype) * q_pre
            pose = self.pose_in(augment_centered(x_tilde)) + cache.pose_pre_bias
        else:
            pose = self.pose_in(x_t) + cache.pose_pre_bias

        cond = self.time_mlp(self.time_embedding(t).to(x_t.dtype))[:, None] + cache.static_cond
        for block, layer_ctx in zip(self.pose_blocks, cache.layers):
            pose = block(pose, cond, layer_ctx, self.attention_mask)

        s_out, b_out = self.final_adaln(cond).chunk(2, dim=-1)
        v = self.velocity_out((1.0 + s_out) * self.final_norm(pose) + b_out)
        if self.centered_skip:
            v = q_pre + self.skip_head(cond) * x_tilde + v
        return v

    def forward(self, x_t: Tensor, t: Tensor, m: Tensor, g: Tensor, q_pre: Tensor,
                memory: Tensor | None = None) -> Tensor:
        return self._step(x_t, t, q_pre, self.prepare_context(m, g, q_pre, memory))

    @torch.no_grad()
    def integrate(self, x0: Tensor, m: Tensor, g: Tensor, q_pre: Tensor,
                  n_steps: int = 10, memory: Tensor | None = None) -> Tensor:
        if type(n_steps) is not int or n_steps < 1:
            raise ValueError('Expected a positive integer step count')
        cache = self.prepare_context(m, g, q_pre, memory)
        pose = x0.clone()
        for step in range(n_steps):
            t = x0.new_full((len(x0),), step / n_steps)
            pose = pose + self._step(pose, t, q_pre, cache) / n_steps
        return pose
