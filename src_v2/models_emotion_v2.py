"""EMO-BOOST-inspired Temporal & Cross-Modal Emotional Consistency Stream (v2).

NOTE: Official EMO-BOOST / EmoForensics pretrained checkpoints are NOT publicly released.
This is a documented reproduction built on publicly pretrained encoders:
  - Visual FER: trpakov/vit-face-expression (vis_emo_dim=768)
  - Audio SER:  ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition (aud_emo_dim=1024)

Upgrades over v1:
  - Supports asymmetric dimensions (768-d visual, 1024-d audio)
  - Incorporates interpretable emotion-probability mismatch signals (JS divergence + cosine distance)
  - Exposes clip-level aligned (z_v_clip, z_a_clip) projections and an InfoNCE contrastive loss
    trained on authentic (label == 0) audio-visual pairs
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TemporalCrossModalEmotionNetV2(nn.Module):
    def __init__(
        self,
        vis_emo_dim: int = 768,
        aud_emo_dim: int = 1024,
        d_model: int = 256,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.vis_emo_dim = vis_emo_dim
        self.aud_emo_dim = aud_emo_dim
        self.d_model = d_model

        # [e_t, e_t - e_{t-1}] temporal velocity input
        self.vis_proj = nn.Sequential(
            nn.Linear(vis_emo_dim * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.aud_proj = nn.Sequential(
            nn.Linear(aud_emo_dim * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        vis_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=4,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        aud_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=4,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.vis_temporal_enc = nn.TransformerEncoder(vis_layer, num_layers=2)
        self.aud_temporal_enc = nn.TransformerEncoder(aud_layer, num_layers=2)

        # Projection heads for inter-modal InfoNCE contrastive alignment on real clips
        self.vis_contrast_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.aud_contrast_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

        # Per-step fusion: [z_v, z_a, |z_v - z_a|, z_v * z_a, cos_sim, js_div, prob_cos_dist]
        self.step_fusion = nn.Sequential(
            nn.Linear(d_model * 4 + 3, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.frame_scorer = nn.Linear(d_model, 1)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

    @staticmethod
    def _add_temporal_delta(seq: torch.Tensor) -> torch.Tensor:
        delta = torch.zeros_like(seq)
        delta[:, 1:] = seq[:, 1:] - seq[:, :-1]
        return torch.cat([seq, delta], dim=-1)

    def forward(
        self,
        vis_emo: torch.Tensor,
        aud_emo: torch.Tensor,
        has_audio: torch.Tensor,
        js_div: torch.Tensor | None = None,
        prob_cos_dist: torch.Tensor | None = None,
    ):
        b, t, _ = vis_emo.shape
        device = vis_emo.device

        v_in = self._add_temporal_delta(vis_emo)
        z_v = self.vis_temporal_enc(self.vis_proj(v_in))  # (B, T, d_model)

        a_in = self._add_temporal_delta(aud_emo)
        z_a_raw = self.aud_temporal_enc(self.aud_proj(a_in))  # (B, T, d_model)

        mask = has_audio.float().view(-1, 1, 1)
        z_a = z_a_raw * mask

        if js_div is None:
            js_div = torch.zeros((b, t), dtype=vis_emo.dtype, device=device)
        if prob_cos_dist is None:
            prob_cos_dist = torch.zeros((b, t), dtype=vis_emo.dtype, device=device)

        js_col = js_div.unsqueeze(-1) * mask
        cd_col = prob_cos_dist.unsqueeze(-1) * mask

        cos_sim = F.cosine_similarity(z_v, z_a_raw, dim=-1, eps=1e-6).unsqueeze(-1) * mask
        diff = torch.abs(z_v - z_a) * mask
        prod = (z_v * z_a) * mask

        step_in = torch.cat([z_v, z_a, diff, prod, cos_sim, js_col, cd_col], dim=-1)
        step_feat = self.step_fusion(step_in)

        frame_logits = self.frame_scorer(step_feat).squeeze(-1)  # (B, T)
        frame_weights = F.softmax(frame_logits, dim=-1)          # (B, T)
        pooled = torch.sum(step_feat * frame_weights.unsqueeze(-1), dim=1)  # (B, d_model)
        logit = self.classifier(pooled).squeeze(-1)

        # Normalized clip-level projections for inter-modal InfoNCE loss
        z_v_clip = F.normalize(self.vis_contrast_proj(z_v.mean(dim=1)), dim=-1, eps=1e-6)
        z_a_clip = F.normalize(self.aud_contrast_proj(z_a_raw.mean(dim=1)), dim=-1, eps=1e-6)

        return {
            "logit": logit,
            "embedding": pooled,
            "frame_scores": torch.sigmoid(frame_logits),
            "frame_weights": frame_weights,
            "av_emotion_sim": cos_sim.squeeze(-1),
            "js_div": js_col.squeeze(-1),
            "prob_cos_dist": cd_col.squeeze(-1),
            "z_v_clip": z_v_clip,
            "z_a_clip": z_a_clip,
        }


def inter_modal_infonce_loss(
    z_v_clip: torch.Tensor,
    z_a_clip: torch.Tensor,
    labels: torch.Tensor,
    has_audio: torch.Tensor,
    temperature: float = 0.07,
) -> torch.Tensor:
    """Symmetric InfoNCE loss computed strictly on authentic (label==0) audio-visual pairs.

    Pulls same-clip facial & vocal emotion representations together while pushing
    other real clips' vocal/facial emotion states apart. Returns 0 if fewer than 2
    valid real A/V pairs exist in the batch.
    """
    real_av_mask = (labels < 0.5) & has_audio.bool()
    if int(real_av_mask.sum().item()) < 2:
        return z_v_clip.sum() * 0.0

    zv = z_v_clip[real_av_mask]  # (M, D)
    za = z_a_clip[real_av_mask]  # (M, D)
    logits = (zv @ za.T) / temperature
    targets = torch.arange(zv.shape[0], device=zv.device)
    loss_va = F.cross_entropy(logits, targets)
    loss_av = F.cross_entropy(logits.T, targets)
    return 0.5 * (loss_va + loss_av)


def mc_dropout_predict_emotion(
    model: TemporalCrossModalEmotionNetV2,
    vis_emo: torch.Tensor,
    aud_emo: torch.Tensor,
    has_audio: torch.Tensor,
    js_div: torch.Tensor,
    prob_cos_dist: torch.Tensor,
    n_samples: int = 20,
):
    was_training = model.training
    model.eval()
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()

    probs, embs, fscores, av_sims = [], [], [], []
    with torch.inference_mode():
        for _ in range(n_samples):
            out = model(vis_emo, aud_emo, has_audio, js_div=js_div, prob_cos_dist=prob_cos_dist)
            probs.append(torch.sigmoid(out["logit"]))
            embs.append(out["embedding"])
            fscores.append(out["frame_scores"])
            av_sims.append(out["av_emotion_sim"])

    if was_training:
        model.train()
    else:
        model.eval()

    probs_t = torch.stack(probs, dim=0)
    return {
        "prob": probs_t.mean(dim=0),
        "std": probs_t.std(dim=0, unbiased=False),
        "embedding": torch.stack(embs, dim=0).mean(dim=0),
        "frame_scores": torch.stack(fscores, dim=0).mean(dim=0),
        "av_emotion_sim": torch.stack(av_sims, dim=0).mean(dim=0),
    }

