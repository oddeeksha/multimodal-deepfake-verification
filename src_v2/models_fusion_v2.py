"""4-Stream Reliability-Aware Multi-Signal Fusion Network (v2).

Streams:
  0. DeepfakeBench Xception      (xcp)
  1. DeepfakeBench EfficientNetB4 (eff)
  2. Wav2Vec2 Audio Forensics    (aud) — masked out when has_audio == False
  3. Temporal Cross-Modal Emotion (emo) — informed by A/V sim + JS divergence
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ReliabilityAwareFusionNetV2(nn.Module):
    def __init__(self, emb_dim: int = 256, hidden_dim: int = 192, dropout: float = 0.25):
        super().__init__()
        self.xcp_proj = nn.Sequential(nn.Linear(emb_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.eff_proj = nn.Sequential(nn.Linear(emb_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.aud_proj = nn.Sequential(nn.Linear(emb_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.emo_proj = nn.Sequential(nn.Linear(emb_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())

        # Gate input: 4*hidden_dim + 4 probs + 4 MC-dropout stds + 3 quality flags (has_audio, av_sim, js_mean)
        gate_in_dim = hidden_dim * 4 + 4 + 4 + 3
        self.reliability_gate = nn.Sequential(
            nn.Linear(gate_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 4),  # [xcp, eff, aud, emo]
        )

        # Residual interaction head conditioned on reliability-weighted embeddings + weights + emotion signals
        self.joint_head = nn.Sequential(
            nn.Linear(hidden_dim * 4 + 6, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        xcp_emb: torch.Tensor,
        eff_emb: torch.Tensor,
        aud_emb: torch.Tensor,
        emo_emb: torch.Tensor,
        xcp_prob: torch.Tensor,
        eff_prob: torch.Tensor,
        aud_prob: torch.Tensor,
        emo_prob: torch.Tensor,
        xcp_std: torch.Tensor,
        eff_std: torch.Tensor,
        aud_std: torch.Tensor,
        emo_std: torch.Tensor,
        has_audio: torch.Tensor,
        av_sim: torch.Tensor,
        js_mean: torch.Tensor,
    ):
        ha = has_audio.float().view(-1, 1)  # (B, 1)
        ha_1d = ha.squeeze(-1)

        hx = self.xcp_proj(xcp_emb)
        hf = self.eff_proj(eff_emb)
        ha_emb = self.aud_proj(aud_emb) * ha
        he = self.emo_proj(emo_emb)

        probs = torch.stack([xcp_prob, eff_prob, aud_prob * ha_1d, emo_prob], dim=-1)  # (B, 4)
        stds = torch.stack(
            [
                xcp_std,
                eff_std,
                torch.where(has_audio.bool(), aud_std, torch.ones_like(aud_std)),
                emo_std,
            ],
            dim=-1,
        )
        qual = torch.cat(
            [
                ha,
                (av_sim * ha_1d).unsqueeze(-1),
                (js_mean * ha_1d).unsqueeze(-1),
            ],
            dim=-1,
        )  # (B, 3)

        gate_in = torch.cat([hx, hf, ha_emb, he, probs, stds, qual], dim=-1)
        rel_logits = self.reliability_gate(gate_in)  # (B, 4)

        # Strictly mask out audio reliability on silent clips
        audio_mask = torch.cat(
            [torch.ones_like(ha), torch.ones_like(ha), ha, torch.ones_like(ha)],
            dim=-1,
        )
        rel_logits = rel_logits.masked_fill(audio_mask == 0, -1e9)
        rel_weights = F.softmax(rel_logits, dim=-1)  # [w_xcp, w_eff, w_aud, w_emo]

        eps = 1e-5
        clamped_probs = torch.clamp(probs, eps, 1.0 - eps)
        stream_logits = torch.log(clamped_probs / (1.0 - clamped_probs))
        weighted_logit = torch.sum(rel_weights * stream_logits, dim=-1)

        w_hx = hx * rel_weights[:, 0:1]
        w_hf = hf * rel_weights[:, 1:2]
        w_ha = ha_emb * rel_weights[:, 2:3]
        w_he = he * rel_weights[:, 3:4]
        res_in = torch.cat(
            [
                w_hx,
                w_hf,
                w_ha,
                w_he,
                rel_weights,
                (av_sim * ha_1d).unsqueeze(-1),
                (js_mean * ha_1d).unsqueeze(-1),
            ],
            dim=-1,
        )
        residual_logit = self.joint_head(res_in).squeeze(-1)

        final_logit = weighted_logit + 0.5 * residual_logit
        clip_uncertainty = torch.sum(rel_weights * stds, dim=-1)

        return {
            "logit": final_logit,
            "reliability_weights": rel_weights,   # (B, 4): [w_xcp, w_eff, w_aud, w_emo]
            "clip_uncertainty": clip_uncertainty,   # (B,)
            "stream_probs": probs,                  # (B, 4)
        }

