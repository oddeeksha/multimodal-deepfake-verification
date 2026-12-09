import torch
import torch.nn as nn
import torch.nn.functional as F


class TemporalCrossModalEmotionNet(nn.Module):
    """
    EMO-BOOST style Temporal & Cross-Modal Emotional Consistency Stream.
    - Tracks facial emotion trajectories & frame-to-frame expression velocity (temporal consistency).
    - Aligns facial affect with vocal prosody/emotion across 16 steps (cross-modal consistency).
    - Outputs a 16-step per-frame inconsistency curve for explainability + reliability embedding.
    """

    def __init__(self, vis_emo_dim: int = 768, aud_emo_dim: int = 768, d_model: int = 256, dropout: float = 0.3):
        super().__init__()
        # Visual emotion + temporal delta (velocity) projection
        self.vis_proj = nn.Sequential(
            nn.Linear(vis_emo_dim * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        # Vocal emotion + temporal delta projection
        self.aud_proj = nn.Sequential(
            nn.Linear(aud_emo_dim * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=4,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.vis_temporal_enc = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.aud_temporal_enc = nn.TransformerEncoder(encoder_layer, num_layers=2)

        # Cross-modal discrepancy fusion per time step: [z_v, z_a, |z_v - z_a|, z_v * z_a, cos_sim]
        self.step_fusion = nn.Sequential(
            nn.Linear(d_model * 4 + 1, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.frame_scorer = nn.Linear(d_model, 1)  # 16-step temporal anomaly/inconsistency score
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

    @staticmethod
    def _add_temporal_delta(seq: torch.Tensor) -> torch.Tensor:
        # seq: (B, T, D) -> concatenates [e_t, e_t - e_{t-1}]
        delta = torch.zeros_like(seq)
        delta[:, 1:] = seq[:, 1:] - seq[:, :-1]
        return torch.cat([seq, delta], dim=-1)

    def forward(self, vis_emo: torch.Tensor, aud_emo: torch.Tensor, has_audio: torch.Tensor):
        # vis_emo: (B, 16, D_v), aud_emo: (B, 16, D_a), has_audio: (B,)
        v_in = self._add_temporal_delta(vis_emo)
        z_v = self.vis_temporal_enc(self.vis_proj(v_in))  # (B, 16, d_model)

        a_in = self._add_temporal_delta(aud_emo)
        z_a_raw = self.aud_temporal_enc(self.aud_proj(a_in))  # (B, 16, d_model)

        # Mask audio stream cleanly when has_audio is False (e.g., FF++ c23)
        mask = has_audio.float().view(-1, 1, 1)
        z_a = z_a_raw * mask

        cos_sim = F.cosine_similarity(z_v, z_a_raw, dim=-1, eps=1e-6).unsqueeze(-1) * mask
        diff = torch.abs(z_v - z_a) * mask
        prod = (z_v * z_a) * mask

        step_feat = self.step_fusion(torch.cat([z_v, z_a, diff, prod, cos_sim], dim=-1))  # (B, 16, d_model)

        frame_logits = self.frame_scorer(step_feat).squeeze(-1)  # (B, 16)
        frame_weights = F.softmax(frame_logits, dim=-1)          # (B, 16) attention over time
        pooled = torch.sum(step_feat * frame_weights.unsqueeze(-1), dim=1)  # (B, d_model)

        logit = self.classifier(pooled).squeeze(-1)
        return {
            "logit": logit,
            "embedding": pooled,
            "frame_scores": torch.sigmoid(frame_logits),   # (B, 16) per-frame inconsistency score
            "frame_weights": frame_weights,                # (B, 16) attention weights
            "av_emotion_sim": cos_sim.squeeze(-1),         # (B, 16) frame-by-frame A/V affect alignment
        }
