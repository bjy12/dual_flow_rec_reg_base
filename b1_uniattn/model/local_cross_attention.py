"""Point-level readout of final UniAttention anchors for one PoseFlow layer."""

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
