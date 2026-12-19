import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .local_cross_attention import GatedLocalCrossAttention, LocalCrossAttention


class SinusoidalTimeEmbedding(nn.Module):
    """Embed scalar times with fixed sinusoidal frequencies."""

    def __init__(self, dim: int = 128) -> None:
        super().__init__()
        if dim % 2 != 0:
            raise ValueError("dim must be even for sinusoidal embedding")
        half = dim // 2
        freqs = torch.exp(
            -math.log(10000) * torch.arange(half, dtype=torch.float32) / (half - 1)
        )
        self.register_buffer("freqs", freqs)   # [half]

    def forward(self, t: Tensor) -> Tensor:
        t = t.reshape(-1, 1).float()          # [B, 1]
        args = t * self.freqs.unsqueeze(0)    # [B, half]
        return torch.cat([args.sin(), args.cos()], dim=-1)  # [B, dim]


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        normalized = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + self.eps)
        return normalized.to(x.dtype) * self.weight.to(x.dtype)


class AdaLN(nn.Module):
    """Modulate normalized tokens; the residual gate starts at zero."""
    def __init__(self, d_model: int, cond_dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        linear = nn.Linear(cond_dim, 3 * d_model, bias=True)
        # Zero-init gate rows only (rows 2*d_model : 3*d_model)
        with torch.no_grad():
            linear.weight[2 * d_model:].zero_()
            linear.bias[2 * d_model:].zero_()
        self.mlp = nn.Sequential(nn.SiLU(), linear)
        self.d_model = d_model

    def forward(self, x: Tensor, cond: Tensor) -> Tensor:
        """Return x after (1+scale)*norm(x)+shift, gate.  Gate applied by caller."""
        mod = self.mlp(cond)  # [..., 3*d_model]
        scale, shift, gate = mod.split(self.d_model, dim=-1)
        return (1 + scale) * self.norm(x) + shift, gate


class GatedFFN(nn.Module):
    """GEGLU: all three projections have no bias."""

    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.up_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(F.gelu(self.gate_proj(x)) * self.up_proj(x))


def _split_heads(x: Tensor, num_heads: int) -> Tensor:
    batch, length, dim = x.shape
    return x.reshape(batch, length, num_heads, dim // num_heads).transpose(1, 2)


def _merge_heads(x: Tensor) -> Tensor:
    batch, num_heads, length, head_dim = x.shape
    return x.transpose(1, 2).reshape(batch, length, num_heads * head_dim)


class ConditionKV(nn.Module):
    """The last condition layer only supplies normalized keys and values."""

    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.attn_norm = RMSNorm(dim)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)

    def project_kv(self, x: Tensor) -> tuple[Tensor, Tensor]:
        x = self.attn_norm(x)
        return (
            _split_heads(self.k_proj(x), self.num_heads),
            _split_heads(self.v_proj(x), self.num_heads),
        )


class AttentionExpert(ConditionKV):
    """One expert's Q/K/V, output projection, norms, and residual FFN."""

    def __init__(self, dim: int, num_heads: int, ffn_dim: int, cond_dim: int) -> None:
        super().__init__(dim, num_heads)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.ffn_norm = AdaLN(dim, cond_dim)
        self.ffn = GatedFFN(dim, ffn_dim)

    def project_qkv(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        x = self.attn_norm(x)
        return tuple(
            _split_heads(projection(x), self.num_heads)
            for projection in (self.q_proj, self.k_proj, self.v_proj)
        )

    def add_attention(self, x: Tensor, attention_output: Tensor) -> Tensor:
        return x + self.out_proj(_merge_heads(attention_output))

    def add_ffn(self, x: Tensor, cond: Tensor) -> Tensor:
        x_ffn, gate = self.ffn_norm(x, cond)
        return x + gate * self.ffn(x_ffn)


class PoseFlow(nn.Module):
    def __init__(self, d_model, depth, num_heads, ffn_dim, anchor_memory=False, m_proj_mode='full',
                 local_mode='plain'):
        super().__init__()
        if d_model < 1 or depth < 1 or num_heads < 1 or d_model % num_heads:
            raise ValueError('Expected matching pose and cue widths and valid depth/heads')
        self.depth, self.d_model = depth, d_model
        self.type_embedding = nn.Parameter(torch.empty(6, d_model))
        self.vertebra_embedding = nn.Parameter(torch.empty(5, d_model))
        nn.init.normal_(self.type_embedding, std=.02)
        nn.init.normal_(self.vertebra_embedding, std=.02)
        self.pose_in = nn.Linear(9, d_model)
        self.pre_pose_proj = nn.Linear(9, d_model)
        self.time_embedding = SinusoidalTimeEmbedding(d_model)
        self.pose_time_mlp = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.m_proj = nn.Linear(d_model, d_model)
        nn.init.zeros_(self.m_proj.weight)
        nn.init.zeros_(self.m_proj.bias)
        if m_proj_mode not in ('full', 'off', 'mean', 'detach'):
            raise ValueError(f'Unsupported m_proj_mode: {m_proj_mode}')
        self.m_proj_mode = m_proj_mode
        if m_proj_mode == 'off':
            # Keep the original parameter keys and RNG stream, bypass the entire affine map.
            self.m_proj.requires_grad_(False)
        self.condition_blocks = nn.ModuleList([
            *[AttentionExpert(d_model, num_heads, ffn_dim, cond_dim=d_model) for _ in range(depth - 1)],
            ConditionKV(d_model, num_heads)])
        self.pose_blocks = nn.ModuleList([
            AttentionExpert(d_model, num_heads, ffn_dim, cond_dim=3 * d_model)
            for _ in range(depth)])
        self.final_norm = RMSNorm(d_model)
        self.velocity_out = nn.Linear(d_model, 9)
        mask = torch.ones(11, 11, dtype=torch.bool)
        mask[:6, 6:] = False
        mask[6:, 6:] = torch.eye(5, dtype=torch.bool)
        self.register_buffer('attention_mask', mask)
        if local_mode not in ('plain', 'gated') or (local_mode == 'gated' and not anchor_memory):
            raise ValueError('Expected plain local attention or gated attention with anchor memory')
        self.local_mode = local_mode
        self.local_blocks = None
        if anchor_memory:
            # Initialize after D2, preserving the CPU RNG stream for paired experiments.
            with torch.random.fork_rng(devices=[]):
                if local_mode == 'gated':
                    self.local_blocks = nn.ModuleList(
                        GatedLocalCrossAttention(d_model, num_heads, 2 * d_model) for _ in range(depth))
                else:
                    self.local_blocks = nn.ModuleList(
                        LocalCrossAttention(d_model, num_heads) for _ in range(depth))

    def _memory_kv(self, anchors, batch_size):
        if self.local_blocks is None:
            if anchors is not None:
                raise ValueError('Anchor memory is disabled')
            return None
        if anchors is None or anchors.shape != (batch_size, 5, 32, self.d_model):
            raise ValueError('M32 expects anchor memory [B,5,32,d_model]')
        return [block.project_memory(anchors) for block in self.local_blocks]

    def encode_prefix(self, m, g):
        if m.ndim != 3 or m.shape[1:] != (5, self.d_model) or g.shape != (m.shape[0], self.d_model):
            raise ValueError('Expected m [B,5,d_model], g [B,d_model]')
        return torch.cat((m, g[:, None]), dim=1) + self.type_embedding[None]

    def encode_pose(self, x_t, time, m, q_pre):
        if x_t.ndim != 3 or x_t.shape[1:] != (5, 9):
            raise ValueError('Expected pose [B,5,9] and time [B]')
        if m.shape != (x_t.shape[0], 5, self.d_model):
            raise ValueError('Invalid per-vertebra conditioning')
        if q_pre.shape != x_t.shape:
            raise ValueError('Invalid pre pose condition')
        pose = self.pose_time_mlp(torch.cat((self.pose_in(x_t), time), dim=-1))
        pose = pose + self.vertebra_embedding[None]
        # Only the direct pose initialization changes. Prefix and AdaLN keep the original m.
        if self.m_proj_mode != 'off':
            direct = m
            if self.m_proj_mode == 'mean':
                direct = m.mean(dim=1, keepdim=True)  # [B,1,D], broadcast over 5 vertebrae
            elif self.m_proj_mode == 'detach':
                direct = m.detach()
            pose = pose + self.m_proj(direct)
        return pose + self.pre_pose_proj(q_pre)

    def forward(self, x_t, t, m, g, q_pre, memory=None):
        return self._step(x_t, t, m, g, q_pre, self._memory_kv(memory, len(x_t)))

    def _step(self, x_t, t, m, g, q_pre, memory_kv):
        condition = self.encode_prefix(m, g)
        if t.shape != (x_t.shape[0],):
            raise ValueError('Expected one time per batch item')
        time = self.time_embedding(t).to(x_t.dtype)[:, None]
        pose_time = time.expand(-1, 5, -1)
        pose = self.encode_pose(x_t, pose_time, m, q_pre)
        pose_cond = torch.cat((pose_time, m, g[:, None].expand(-1, 5, -1)), dim=-1)
        local_cond = pose_cond[..., :2 * self.d_model] if self.local_mode == 'gated' else None
        for layer, (condition_block, pose_block) in enumerate(zip(self.condition_blocks, self.pose_blocks)):
            pq, pk, pv = pose_block.project_qkv(pose)
            if layer < self.depth - 1:
                cq, ck, cv = condition_block.project_qkv(condition)
                query, mask = torch.cat((cq, pq), dim=2), self.attention_mask
            else:
                ck, cv = condition_block.project_kv(condition)
                query, mask = pq, self.attention_mask[6:]
            attended = F.scaled_dot_product_attention(query, torch.cat((ck, pk), dim=2),
                                                      torch.cat((cv, pv), dim=2), attn_mask=mask)
            # Both experts read this layer's old K/V before either state changes.
            if layer < self.depth - 1:
                condition = condition_block.add_attention(condition, attended[:, :, :6])
                condition = condition_block.add_ffn(condition, time)
                attended = attended[:, :, 6:]
            pose = pose_block.add_attention(pose, attended)
            if memory_kv is not None:
                block = self.local_blocks[layer]
                if local_cond is None:
                    pose = pose + block(pose, memory_kv[layer])
                else:
                    pose = pose + block(pose, memory_kv[layer], local_cond)
            pose = pose_block.add_ffn(pose, pose_cond)
        return self.velocity_out(self.final_norm(pose))

    @torch.no_grad()
    def integrate(self, x0, m, g, q_pre, n_steps=10, memory=None):
        if not isinstance(n_steps, int) or n_steps < 1:
            raise ValueError('n_steps must be a positive integer')
        # Only anchor K/V are static. Condition and pose states depend on flow time.
        memory_kv = self._memory_kv(memory, len(x0))
        pose = x0.clone()
        for step in range(n_steps):
            time = torch.full((pose.shape[0],), step / n_steps, device=pose.device, dtype=pose.dtype)
            pose = pose + self._step(pose, time, m, g, q_pre, memory_kv) / n_steps
        return pose


class CrossAttnDiTBlock(nn.Module):
    """Unified-attention DiT block over static context [m, g] and dynamic pose tokens."""

    def __init__(self, d_model: int, num_heads: int, ffn_dim: int, cond_dim: int | None = None) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.norm = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        linear = nn.Linear(d_model if cond_dim is None else cond_dim, 6 * d_model, bias=True)
        with torch.no_grad():
            for gate_idx in (2, 5):
                start = gate_idx * d_model
                linear.weight[start : start + d_model].zero_()
                linear.bias[start : start + d_model].zero_()
        self.adaln = nn.Sequential(nn.SiLU(), linear)
        self.ctx_kv = ConditionKV(d_model, num_heads)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.ffn = GatedFFN(d_model, ffn_dim)

    def project_context(self, ctx: Tensor) -> tuple[Tensor, Tensor]:
        return self.ctx_kv.project_kv(ctx)

    def forward(self, pose: Tensor, cond: Tensor, ctx_kv: tuple[Tensor, Tensor], mask: Tensor) -> Tensor:
        sa, ba, ga, sf, bf, gf = self.adaln(cond).chunk(6, dim=-1)
        h = (1 + sa) * self.norm(pose) + ba
        q = _split_heads(self.q_proj(h), self.num_heads)
        k = torch.cat((ctx_kv[0], _split_heads(self.k_proj(h), self.num_heads)), dim=2)
        v = torch.cat((ctx_kv[1], _split_heads(self.v_proj(h), self.num_heads)), dim=2)
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        pose = pose + ga * self.out_proj(_merge_heads(attended))
        h = (1 + sf) * self.norm(pose) + bf
        return pose + gf * self.ffn(h)


class CrossAttnPoseFlow(nn.Module):
    """Static-context unified-attention DiT for 5-vertebra pose flow matching."""

    def __init__(
        self,
        d_model: int,
        depth: int,
        num_heads: int,
        ffn_dim: int,
        adaln_cond: str = 'time',
        pose_self_attn: bool = False,
    ) -> None:
        super().__init__()
        if d_model < 1 or depth < 1 or num_heads < 1 or ffn_dim < 1 or d_model % num_heads:
            raise ValueError('Expected matching pose and cue widths and valid depth/heads')
        if adaln_cond not in ('time', 'time_m', 'time_m_g'):
            raise ValueError(f'Unsupported adaln_cond: {adaln_cond}')
        if type(pose_self_attn) is not bool:
            raise ValueError('pose_self_attn must be a boolean')
        self.d_model = d_model
        self.depth = depth
        self.adaln_cond = adaln_cond
        self.pose_self_attn = pose_self_attn
        self.vertebra_embedding = nn.Parameter(torch.empty(5, d_model))
        self.cond_type_embedding = nn.Parameter(torch.empty(6, d_model))
        nn.init.normal_(self.vertebra_embedding, std=0.02)
        nn.init.normal_(self.cond_type_embedding, std=0.02)
        self.pose_in = nn.Sequential(nn.Linear(18, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.time_embedding = SinusoidalTimeEmbedding(d_model)
        self.time_mlp = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        if adaln_cond == 'time_m':
            self.cond_m_proj = nn.Linear(d_model, d_model, bias=False)
        cond_dim = 3 * d_model if adaln_cond == 'time_m_g' else d_model
        self.blocks = nn.ModuleList([
            CrossAttnDiTBlock(d_model, num_heads, ffn_dim, cond_dim)
            for _ in range(depth)
        ])
        self.final_norm = RMSNorm(d_model)
        self.velocity_out = nn.Linear(d_model, 9)
        mask = torch.ones(5, 11, dtype=torch.bool)
        if not pose_self_attn:
            mask[:, 6:] = torch.eye(5, dtype=torch.bool)
        self.register_buffer('attention_mask', mask, persistent=False)

    def prepare_context(self, m: Tensor, g: Tensor) -> tuple[list[tuple[Tensor, Tensor]], Tensor | None]:
        if m.ndim != 3 or m.shape[1:] != (5, self.d_model) or g.shape != (m.shape[0], self.d_model):
            raise ValueError('Expected m [B,5,d_model], g [B,d_model]')
        ctx = torch.cat((m, g[:, None]), dim=1) + self.cond_type_embedding[None]
        kv = [block.project_context(ctx) for block in self.blocks]
        static = self.cond_m_proj(m) if self.adaln_cond == 'time_m' else None
        if self.adaln_cond == 'time_m_g':
            static = torch.cat((m, g[:, None].expand_as(m)), dim=-1)
        return kv, static

    def _step(
        self,
        x_t: Tensor,
        t: Tensor,
        q_pre: Tensor,
        kv: list[tuple[Tensor, Tensor]],
        static: Tensor | None,
    ) -> Tensor:
        if x_t.ndim != 3 or x_t.shape[1:] != (5, 9):
            raise ValueError('Expected pose [B,5,9] and time [B]')
        if q_pre.shape != x_t.shape:
            raise ValueError('Invalid pre pose condition')
        if t.shape != (x_t.shape[0],):
            raise ValueError('Expected one time per batch item')
        pose = self.pose_in(torch.cat((x_t, q_pre), dim=-1)) + self.vertebra_embedding[None]
        cond = self.time_mlp(self.time_embedding(t).to(x_t.dtype))[:, None]
        if self.adaln_cond == 'time_m_g':
            cond = torch.cat((cond.expand(-1, 5, -1), static), dim=-1)
        elif static is not None:
            cond = cond + static
        for block, block_kv in zip(self.blocks, kv):
            pose = block(pose, cond, block_kv, self.attention_mask)
        return self.velocity_out(self.final_norm(pose))

    def forward(self, x_t: Tensor, t: Tensor, m: Tensor, g: Tensor, q_pre: Tensor) -> Tensor:
        kv, static = self.prepare_context(m, g)
        return self._step(x_t, t, q_pre, kv, static)

    @torch.no_grad()
    def integrate(self, x0: Tensor, m: Tensor, g: Tensor, q_pre: Tensor, n_steps: int = 10) -> Tensor:
        if not isinstance(n_steps, int) or n_steps < 1:
            raise ValueError('n_steps must be a positive integer')
        kv, static = self.prepare_context(m, g)
        pose = x0.clone()
        for step in range(n_steps):
            time = torch.full((pose.shape[0],), step / n_steps, device=pose.device, dtype=pose.dtype)
            pose = pose + self._step(pose, time, q_pre, kv, static) / n_steps
        return pose


def build_pose_flow(*, arch: str = 'dual_expert', **kwargs) -> nn.Module:
    if arch == 'spine_dit':
        from .spine_dit import SpineDiTFlow
        return SpineDiTFlow(**kwargs)
    if arch == 'dream_pose':
        from .dream_pose import DreamPoseFlow
        return DreamPoseFlow(**kwargs)
    if arch == 'dual_expert':
        return PoseFlow(**kwargs)
    if arch == 'cross_attn_dit':
        return CrossAttnPoseFlow(**kwargs)
    raise ValueError(f'Unknown pose_model arch: {arch}')
