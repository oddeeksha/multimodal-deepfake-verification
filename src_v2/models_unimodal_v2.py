"""v2 Unimodal temporal attention head with MC-Dropout uncertainty support."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TemporalAttentionPool(nn.Module):
    """Learns frame-level importance weights over (B, T, D) sequences."""

    def __init__(self, in_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor):
        scores = self.attn(x).squeeze(-1)          # (B, T)
        weights = F.softmax(scores, dim=-1)        # (B, T)
        pooled = torch.sum(x * weights.unsqueeze(-1), dim=1)  # (B, D)
        return pooled, weights


class UnimodalForensicClassifierV2(nn.Module):
    """Standalone stream classifier for Xception (2048-d), EfficientNet-B4 (1792-d), or Wav2Vec2 (768-d)."""

    def __init__(self, in_dim: int, proj_dim: int = 256, dropout: float = 0.3):
        super().__init__()
        self.in_dim = in_dim
        self.proj_dim = proj_dim
        self.dropout_p = dropout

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
        h = self.proj(x)
        pooled, frame_weights = self.pool(h)
        logit = self.head(pooled).squeeze(-1)
        return {
            "logit": logit,
            "embedding": pooled,
            "frame_weights": frame_weights,
        }


def mc_dropout_predict_unimodal(
    model: UnimodalForensicClassifierV2,
    x: torch.Tensor,
    n_samples: int = 20,
):
    """Runs stochastic MC-Dropout forward passes for epistemic uncertainty estimation.

    Returns mean prob, std prob, mean embedding, and mean frame attention weights.
    """
    was_training = model.training
    model.eval()
    # Re-enable only Dropout layers so LayerNorm/BatchNorm stay in eval mode
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()

    probs = []
    embs = []
    fws = []
    with torch.inference_mode():
        for _ in range(n_samples):
            out = model(x)
            probs.append(torch.sigmoid(out["logit"]))
            embs.append(out["embedding"])
            fws.append(out["frame_weights"])

    if not was_training:
        model.eval()
    else:
        model.train()

    probs_t = torch.stack(probs, dim=0)
    return {
        "prob": probs_t.mean(dim=0),
        "std": probs_t.std(dim=0, unbiased=False),
        "embedding": torch.stack(embs, dim=0).mean(dim=0),
        "frame_weights": torch.stack(fws, dim=0).mean(dim=0),
    }

