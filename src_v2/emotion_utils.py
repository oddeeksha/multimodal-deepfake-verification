"""Shared emotion label alignment and interpretable cross-modal mismatch metrics.

Models (EMO-BOOST-inspired reproduction; NOT official EMO-BOOST weights):
  - Visual FER: trpakov/vit-face-expression (768-d, 7 FER2013 classes)
  - Audio SER:  ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition (1024-d, 8 RAVDESS classes)
"""

from typing import Dict, List, Tuple

import numpy as np

# Canonical 7-class shared emotion space
SHARED_EMOTIONS: List[str] = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "sad",
    "surprise",
    "neutral",
]

# Verified config.json id2label for trpakov/vit-face-expression
VIT_FER_ID2LABEL: Dict[int, str] = {
    0: "angry",
    1: "disgust",
    2: "fear",
    3: "happy",
    4: "sad",
    5: "surprise",
    6: "neutral",
}

# Verified RAVDESS id2label for ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition
XLSR_SER_ID2LABEL: Dict[int, str] = {
    0: "angry",
    1: "calm",
    2: "disgust",
    3: "fearful",
    4: "happy",
    5: "neutral",
    6: "sad",
    7: "surprised",
}

# Mapping from each model's raw label strings into SHARED_EMOTIONS.
# Note: RAVDESS "calm" is folded into "neutral" (closest shared affect category).
_LABEL_ALIASES: Dict[str, str] = {
    "angry": "angry",
    "anger": "angry",
    "ang": "angry",
    "disgust": "disgust",
    "disgusted": "disgust",
    "dis": "disgust",
    "fear": "fear",
    "fearful": "fear",
    "fea": "fear",
    "happy": "happy",
    "happiness": "happy",
    "hap": "happy",
    "sad": "sad",
    "sadness": "sad",
    "surprise": "surprise",
    "surprised": "surprise",
    "sur": "surprise",
    "neutral": "neutral",
    "neu": "neutral",
    "calm": "neutral",
}


def align_probs_to_shared(
    probs: np.ndarray,
    id2label: Dict[int, str],
    eps: float = 1e-8,
) -> np.ndarray:
    """Projects (..., C_raw) probability vectors onto SHARED_EMOTIONS (..., 7).

    Raises ValueError if an unknown label is encountered so silent misalignment cannot happen.
    """
    probs = np.asarray(probs, dtype=np.float32)
    out_shape = probs.shape[:-1] + (len(SHARED_EMOTIONS),)
    aligned = np.zeros(out_shape, dtype=np.float32)
    target_idx = {name: i for i, name in enumerate(SHARED_EMOTIONS)}

    for raw_idx, raw_label in id2label.items():
        key = str(raw_label).strip().lower()
        if key not in _LABEL_ALIASES:
            raise ValueError(
                f"Unmapped emotion label {raw_label!r} (index {raw_idx}). "
                f"Known aliases: {sorted(_LABEL_ALIASES.keys())}"
            )
        canon = _LABEL_ALIASES[key]
        aligned[..., target_idx[canon]] += probs[..., int(raw_idx)]

    denom = np.sum(aligned, axis=-1, keepdims=True)
    aligned = np.where(denom > eps, aligned / np.maximum(denom, eps), 1.0 / len(SHARED_EMOTIONS))
    return aligned.astype(np.float32)


def jensen_shannon_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Computes normalized Jensen-Shannon divergence in [0, 1] along the last axis.

    Uses base-2 log so identical distributions -> 0.0 and disjoint distributions -> 1.0.
    """
    p = np.clip(np.asarray(p, dtype=np.float64), 0.0, 1.0)
    q = np.clip(np.asarray(q, dtype=np.float64), 0.0, 1.0)
    p = p / np.maximum(p.sum(axis=-1, keepdims=True), eps)
    q = q / np.maximum(q.sum(axis=-1, keepdims=True), eps)
    m = 0.5 * (p + q)

    kl_pm = np.sum(p * np.log2((p + eps) / (m + eps)), axis=-1)
    kl_qm = np.sum(q * np.log2((q + eps) / (m + eps)), axis=-1)
    js = 0.5 * (kl_pm + kl_qm)
    return np.clip(js, 0.0, 1.0).astype(np.float32)


def cosine_distance(p: np.ndarray, q: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Computes cosine distance (1 - cosine_sim) in [0, 1] for non-negative emotion probs."""
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    num = np.sum(p * q, axis=-1)
    denom = np.maximum(np.linalg.norm(p, axis=-1) * np.linalg.norm(q, axis=-1), eps)
    cos_sim = np.clip(num / denom, -1.0, 1.0)
    return np.clip(1.0 - cos_sim, 0.0, 2.0).astype(np.float32)


def compute_cross_modal_emotion_mismatch(
    vis_probs_7: np.ndarray,
    aud_probs_7: np.ndarray,
    has_audio: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    """Returns per-step (js_div, prob_cos_dist) arrays of shape (T,).

    Returns zeros when has_audio is False (silent clips).
    """
    t = vis_probs_7.shape[0]
    if not has_audio:
        return np.zeros((t,), dtype=np.float32), np.zeros((t,), dtype=np.float32)
    js = jensen_shannon_divergence(vis_probs_7, aud_probs_7)
    cd = cosine_distance(vis_probs_7, aud_probs_7)
    return js, cd

