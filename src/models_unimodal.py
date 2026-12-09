import torch
import torch.nn as nn
import torch.nn.functional as F


class TemporalAttentionPool(nn.Module):
    """Learns frame-level importance weights (also feeds Day 6 temporal explainability)."""

    def __init__(self, in_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor):
        # x: (B, T, D)
        scores = self.attn(x).squeeze(-1)        # (B, T)
        weights = F.softmax(scores, dim=-1)      # (B, T)
        pooled = torch.sum(x * weights.unsqueeze(-1), dim=1)  # (B, D)
        return pooled, weights


class UnimodalForensicClassifier(nn.Module):
    """
    Standalone Visual or Audio Forensic Stream with MC-Dropout support
    for Day 4 uncertainty/reliability estimation.
    """

    def __init__(self, in_dim: int, proj_dim: int = 256, dropout: float = 0.3):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_dim, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.pool = TemporalAttentionPool(proj_dim, hidden_dim=128)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(proj_dim, 1),
        )

    def forward(self, x: torch.Tensor):
        # x: (B, T, D)
        h = self.proj(x)
        pooled, frame_weights = self.pool(h)
        logit = self.head(pooled).squeeze(-1)
        return {
            "logit": logit,
            "embedding": pooled,
            "frame_weights": frame_weights,
        }
