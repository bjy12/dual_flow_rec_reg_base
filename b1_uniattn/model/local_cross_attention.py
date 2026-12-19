"""Point-level readout of final UniAttention anchors for one PoseFlow layer."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class LocalCrossAttention(nn.Module):
    """One pose query per vertebra, with independent attention over its own 32 points."""

    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.query_norm = nn.RMSNorm(dim, eps=1e-6)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        for projection in (self.q_proj, self.k_proj, self.v_proj):
            nn.init.xavier_uniform_(projection.weight)
        nn.init.zeros_(self.out_proj.weight)

    def _heads(self, x: Tensor) -> Tensor:
        # Merge only batch and vertebra. No keys are shared between vertebrae.
        return x.flatten(0, 1).unflatten(-1, (self.num_heads, -1)).transpose(1, 2)

    def project_memory(self, anchors: Tensor) -> tuple[Tensor, Tensor]:
        # UniAttention already applied out_norm. Keep the training graph intact.
        return self._heads(self.k_proj(anchors)), self._heads(self.v_proj(anchors))

    def forward(self, pose: Tensor, kv: tuple[Tensor, Tensor]) -> Tensor:
        q = self._heads(self.q_proj(self.query_norm(pose)).unsqueeze(2))
        readout = F.scaled_dot_product_attention(q, *kv)
        return self.out_proj(readout.reshape_as(pose))


class GatedLocalCrossAttention(nn.Module):
    """Read one vertebra's anchors with a time- and m-conditioned residual gate."""

    def __init__(self, dim: int, num_heads: int, cond_dim: int):
        super().__init__()
        self.num_heads = num_heads
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        linear = nn.Linear(cond_dim, 3 * dim)
        with torch.no_grad():
            linear.weight[2 * dim:].zero_()
            linear.bias[2 * dim:].zero_()
        self.adaln_mlp = nn.Sequential(nn.SiLU(), linear)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.q_norm = nn.RMSNorm(dim, eps=1e-6)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.k_norm = nn.RMSNorm(dim, eps=1e-6)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        # Only the gate starts at zero. A zero output would block its first gradient.
        for projection in (self.q_proj, self.k_proj, self.v_proj, self.out_proj):
            nn.init.xavier_uniform_(projection.weight)

    def _heads(self, x: Tensor) -> Tensor:
        return x.flatten(0, 1).unflatten(-1, (self.num_heads, -1)).transpose(1, 2)

    def project_memory(self, anchors: Tensor) -> tuple[Tensor, Tensor]:
        return self._heads(self.k_norm(self.k_proj(anchors))), self._heads(self.v_proj(anchors))

    def forward(self, pose: Tensor, kv: tuple[Tensor, Tensor], cond: Tensor) -> Tensor:
        scale, shift, gate = self.adaln_mlp(cond).chunk(3, dim=-1)
        z = (1 + scale) * self.norm(pose) + shift
        q = self._heads(self.q_norm(self.q_proj(z)).unsqueeze(2))
        readout = F.scaled_dot_product_attention(q, *kv)
        return gate * self.out_proj(readout.reshape_as(pose))
