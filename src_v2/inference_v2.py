"""CPU-safe single-video live inference pipeline for app_v2.py.

Design rules:
  - Always loads checkpoints with map_location='cpu'.
  - Strict validation: raises FileNotFoundError listing ALL missing checkpoints—no silent fallbacks.
  - Uses the exact same backbones, preprocessing, and emotion alignment as Colab extraction scripts:
      * DeepfakeBench Xception & EfficientNet-B4 (256x256, mean/std=0.5)
      * facebook/wav2vec2-base (pooled to 16 temporal bins)
      * trpakov/vit-face-expression (768-d) + ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition (1024-d)
"""

import json
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
import torch
import torchvision.transforms.functional as TF

from src_v2.emotion_utils import (
    SHARED_EMOTIONS,
    VIT_FER_ID2LABEL,
    XLSR_SER_ID2LABEL,
    align_probs_to_shared,
    compute_cross_modal_emotion_mismatch,
)
from src_v2.models_deepfakebench import load_deepfakebench_detector, extract_dfb_batch
from src_v2.models_emotion_v2 import TemporalCrossModalEmotionNetV2, mc_dropout_predict_emotion
from src_v2.models_fusion_v2 import ReliabilityAwareFusionNetV2
from src_v2.models_unimodal_v2 import UnimodalForensicClassifierV2, mc_dropout_predict_unimodal

DFB_MEAN = [0.5, 0.5, 0.5]
DFB_STD = [0.5, 0.5, 0.5]

WAV2VEC2_ID = "facebook/wav2vec2-base"
VIT_FER_ID = "trpakov/vit-face-expression"
XLSR_SER_ID = "ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition"

REQUIRED_CHECKPOINT_FILES = [
    "deepfakebench/xception_best.pth",
    "deepfakebench/effnb4_best.pth",
    "xception_head.pt",
    "effnb4_head.pt",
    "wav2vec2_head.pt",
    "emotion_head.pt",
    "fusion_v2.pt",
    "thresholds_v2.json",
]


def check_required_checkpoints(ckpt_dir: Path) -> List[str]:
    missing = []
    for rel in REQUIRED_CHECKPOINT_FILES:
        if not (ckpt_dir / rel).exists():
            missing.append(str(ckpt_dir / rel))
    return missing


def pool_sequence_to_t(seq: torch.Tensor, target_t: int = 16) -> torch.Tensor:
    """Adaptive average pools (L, D) -> (target_t, D)."""
    # (1, D, L) -> (1, D, target_t) -> (target_t, D)
    pooled = torch.nn.functional.adaptive_avg_pool1d(seq.transpose(0, 1).unsqueeze(0), target_t)
    return pooled.squeeze(0).transpose(0, 1)


def sample_16_face_or_frame_crops(video_path: Path, num_frames: int = 16) -> List[Image.Image]:
    """Uniformly samples 16 RGB frames from a video and crops the largest detected face (Haar fallback)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {video_path}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        raise RuntimeError(f"Video appears empty (0 frames): {video_path}")

    indices = np.linspace(0, max(total - 1, 0), num_frames).astype(int)
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    pil_frames: List[Image.Image] = []
    last_good: Optional[Image.Image] = None
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame_bgr = cap.read()
        if not ok or frame_bgr is None:
            if last_good is not None:
                pil_frames.append(last_good.copy())
            continue

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48))
        if len(faces) > 0:
            x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
            pad = int(0.15 * max(w, h))
            x0 = max(x - pad, 0)
            y0 = max(y - pad, 0)
            x1 = min(x + w + pad, frame_bgr.shape[1])
            y1 = min(y + h + pad, frame_bgr.shape[0])
            crop_bgr = frame_bgr[y0:y1, x0:x1]
        else:
            # Center square crop fallback when no frontal face box is detected
            h, w = frame_bgr.shape[:2]
            side = min(h, w)
            y0 = (h - side) // 2
            x0 = (w - side) // 2
            crop_bgr = frame_bgr[y0 : y0 + side, x0 : x0 + side]

        img = Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))
        last_good = img
        pil_frames.append(img)

    cap.release()
    if not pil_frames:
        raise RuntimeError(f"Failed to decode any frames from: {video_path}")
    while len(pil_frames) < num_frames:
        pil_frames.append(pil_frames[-1].copy())
    return pil_frames[:num_frames]


def _load_pcm16_wav_16k(wav_path: Path, target_samples: int = 64000) -> Tuple[torch.Tensor, torch.Tensor]:
    """Reads a 16 kHz mono WAV without torchaudio, returning (wav, attention_mask)."""
    with wave.open(str(wav_path), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sampwidth != 2:
        raise RuntimeError(f"Expected 16-bit PCM WAV, got sample width={sampwidth}")

    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if n_channels > 1:
        audio = audio.reshape(-1, n_channels).mean(axis=1)

    wav = torch.from_numpy(audio)
    n = wav.shape[0]
    if n >= target_samples:
        start = (n - target_samples) // 2
        wav = wav[start : start + target_samples]
        mask = torch.ones(target_samples, dtype=torch.long)
    else:
        pad = target_samples - n
        wav = torch.nn.functional.pad(wav, (0, pad))
        mask = torch.zeros(target_samples, dtype=torch.long)
        mask[:n] = 1
    return wav, mask


def extract_audio_16k_from_video(video_path: Path) -> Tuple[torch.Tensor, torch.Tensor, bool]:
    """Extracts a 16 kHz mono WAV via ffmpeg into a temp dir and cleans up immediately."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is not None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_wav = Path(tmp_dir) / "audio_16k.wav"
            cmd = [
                ffmpeg,
                "-y",
                "-i",
                str(video_path),
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-acodec",
                "pcm_s16le",
                "-f",
                "wav",
                str(tmp_wav),
            ]
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
            if res.returncode == 0 and tmp_wav.exists() and tmp_wav.stat().st_size > 1000:
                wav, mask = _load_pcm16_wav_16k(tmp_wav, target_samples=64000)
                if wav.abs().max().item() > 1e-5:
                    return wav, mask, True

    return torch.zeros(64000, dtype=torch.float32), torch.zeros(64000, dtype=torch.long), False


class LiveDeepfakeVerifierV2:
    """CPU-safe end-to-end verifier loading all v2 checkpoints with strict validation."""

    def __init__(self, ckpt_dir: str = "v2_outputs/checkpoints", dfb_root: Optional[str] = None):
        self.ckpt_dir = Path(ckpt_dir)
        missing = check_required_checkpoints(self.ckpt_dir)
        if missing:
            raise FileNotFoundError(
                f"Missing required v2 checkpoints in `{self.ckpt_dir}`:\n  - "
                + "\n  - ".join(missing)
            )

        with open(self.ckpt_dir / "thresholds_v2.json", "r", encoding="utf-8") as f:
            self.thresholds = json.load(f)

        from transformers import (
            AutoImageProcessor,
            AutoModelForImageClassification,
            AutoModelForAudioClassification,
            Wav2Vec2FeatureExtractor,
            Wav2Vec2Model,
        )

        # 1. Official DeepfakeBench visual backbones (CPU)
        self.xcp_backbone = load_deepfakebench_detector(
            "xception", str(self.ckpt_dir / "deepfakebench/xception_best.pth"), device="cpu", dfb_root=dfb_root
        )
        self.eff_backbone = load_deepfakebench_detector(
            "effnb4", str(self.ckpt_dir / "deepfakebench/effnb4_best.pth"), device="cpu", dfb_root=dfb_root
        )

        # 2. Pretrained Wav2Vec2 audio forensic backbone
        self.w2v_fe = Wav2Vec2FeatureExtractor.from_pretrained(WAV2VEC2_ID)
        self.w2v_model = Wav2Vec2Model.from_pretrained(WAV2VEC2_ID).eval()

        # 3. Pretrained emotion encoders (EMO-BOOST-inspired reproduction)
        self.fer_proc = AutoImageProcessor.from_pretrained(VIT_FER_ID)
        self.fer_model = AutoModelForImageClassification.from_pretrained(VIT_FER_ID).eval()

        self.ser_fe = Wav2Vec2FeatureExtractor.from_pretrained(XLSR_SER_ID)
        ser_model, loading_info = AutoModelForAudioClassification.from_pretrained(
            XLSR_SER_ID,
            id2label=XLSR_SER_ID2LABEL,
            label2id={v: k for k, v in XLSR_SER_ID2LABEL.items()},
            output_loading_info=True,
        )
        if set(loading_info.get("missing_keys", [])) == {
            "projector.weight",
            "projector.bias",
            "classifier.weight",
            "classifier.bias",
        } and set(loading_info.get("unexpected_keys", [])) == {
            "classifier.dense.weight",
            "classifier.dense.bias",
            "classifier.output.weight",
            "classifier.output.bias",
        }:
            import torch.nn as nn
            from huggingface_hub import hf_hub_download
            from safetensors.torch import load_file

            sd = load_file(hf_hub_download(XLSR_SER_ID, "model.safetensors"))
            in_d, mid_d = sd["classifier.dense.weight"].shape[1], sd["classifier.dense.weight"].shape[0]
            out_d = sd["classifier.output.weight"].shape[0]
            ser_model.projector = nn.Linear(in_d, mid_d)
            ser_model.classifier = nn.Linear(mid_d, out_d)
            with torch.no_grad():
                ser_model.projector.weight.copy_(sd["classifier.dense.weight"])
                ser_model.projector.bias.copy_(sd["classifier.dense.bias"])
                ser_model.classifier.weight.copy_(sd["classifier.output.weight"])
                ser_model.classifier.bias.copy_(sd["classifier.output.bias"])
        elif loading_info.get("missing_keys"):
            raise RuntimeError(f"Speech-emotion model loaded incompletely: {loading_info['missing_keys']}")
        self.ser_model = ser_model.eval()

        # 4. Trained v2 downstream heads & 4-stream reliability fusion
        self.xcp_head = UnimodalForensicClassifierV2(in_dim=2048, proj_dim=256)
        self.xcp_head.load_state_dict(torch.load(self.ckpt_dir / "xception_head.pt", map_location="cpu", weights_only=True))
        self.xcp_head.eval()

        self.eff_head = UnimodalForensicClassifierV2(in_dim=1792, proj_dim=256)
        self.eff_head.load_state_dict(torch.load(self.ckpt_dir / "effnb4_head.pt", map_location="cpu", weights_only=True))
        self.eff_head.eval()

        self.aud_head = UnimodalForensicClassifierV2(in_dim=768, proj_dim=256)
        self.aud_head.load_state_dict(torch.load(self.ckpt_dir / "wav2vec2_head.pt", map_location="cpu", weights_only=True))
        self.aud_head.eval()

        self.emo_head = TemporalCrossModalEmotionNetV2(vis_emo_dim=768, aud_emo_dim=1024, d_model=256)
        self.emo_head.load_state_dict(torch.load(self.ckpt_dir / "emotion_head.pt", map_location="cpu", weights_only=True))
        self.emo_head.eval()

        self.fusion = ReliabilityAwareFusionNetV2(emb_dim=256, hidden_dim=192)
        self.fusion.load_state_dict(torch.load(self.ckpt_dir / "fusion_v2.pt", map_location="cpu", weights_only=True))
        self.fusion.eval()

    @torch.inference_mode()
    def predict_video(self, video_path: Path, mc_samples: int = 10, prepared=None) -> Dict[str, object]:
        # `prepared` = (pil_frames, wav, audio_mask, has_audio) already preprocessed by the caller.
        if prepared is not None:
            pil_frames, wav, audio_mask, has_audio = prepared
        else:
            pil_frames = sample_16_face_or_frame_crops(video_path, num_frames=16)
            wav, audio_mask, has_audio = extract_audio_16k_from_video(video_path)

        # Visual tensors at 256x256 with DeepfakeBench normalization
        vis_tensors = []
        for im in pil_frames:
            r = im.resize((256, 256), Image.BILINEAR)
            t = TF.normalize(TF.to_tensor(r), mean=DFB_MEAN, std=DFB_STD)
            vis_tensors.append(t)
        vis_batch = torch.stack(vis_tensors, dim=0)  # (16, 3, 256, 256)

        xcp_emb, _, xcp_frame_prob = extract_dfb_batch(self.xcp_backbone, vis_batch)
        eff_emb, _, eff_frame_prob = extract_dfb_batch(self.eff_backbone, vis_batch)

        # Visual FER (768-d hidden state + 7-class probs)
        fer_in = self.fer_proc(images=pil_frames, return_tensors="pt")
        fer_out = self.fer_model(**fer_in, output_hidden_states=True)
        vis_emo = fer_out.hidden_states[-1][:, 0, :]  # CLS (16, 768)
        vis_probs_raw = torch.softmax(fer_out.logits, dim=-1).cpu().numpy()
        fer_id2label = {int(k): v for k, v in self.fer_model.config.id2label.items()} or VIT_FER_ID2LABEL
        vis_probs_7 = align_probs_to_shared(vis_probs_raw, fer_id2label)

        # Audio Wav2Vec2 + XLSR SER
        if has_audio:
            valid_len = int(audio_mask.sum().item())
            wav_np = wav[: max(valid_len, 1600)].numpy()

            w2v_in = self.w2v_fe(wav_np, sampling_rate=16000, return_tensors="pt", padding=True)
            w2v_h = self.w2v_model(**w2v_in).last_hidden_state.squeeze(0)  # (L, 768)
            aud_emb = pool_sequence_to_t(w2v_h, target_t=16)

            ser_in = self.ser_fe(wav_np, sampling_rate=16000, return_tensors="pt", padding=True)
            ser_out = self.ser_model(**ser_in, output_hidden_states=True)
            ser_h = ser_out.hidden_states[-1].squeeze(0)  # (L, 1024)
            aud_emo = pool_sequence_to_t(ser_h, target_t=16)

            aud_probs_raw = torch.softmax(ser_out.logits, dim=-1).cpu().numpy()  # (1, 8)
            aud_probs_7_clip = align_probs_to_shared(aud_probs_raw, XLSR_SER_ID2LABEL)
            aud_probs_7 = np.repeat(aud_probs_7_clip, repeats=16, axis=0)
        else:
            aud_emb = torch.zeros((16, 768), dtype=torch.float32)
            aud_emo = torch.zeros((16, 1024), dtype=torch.float32)
            aud_probs_7 = np.zeros((16, 7), dtype=np.float32)

        js_div_np, prob_cos_np = compute_cross_modal_emotion_mismatch(vis_probs_7, aud_probs_7, has_audio)
        js_div = torch.from_numpy(js_div_np).unsqueeze(0)
        prob_cos = torch.from_numpy(prob_cos_np).unsqueeze(0)
        ha_t = torch.tensor([has_audio], dtype=torch.bool)

        # MC-Dropout unimodal & emotion inference
        xcp_mc = mc_dropout_predict_unimodal(self.xcp_head, xcp_emb.unsqueeze(0), n_samples=mc_samples)
        eff_mc = mc_dropout_predict_unimodal(self.eff_head, eff_emb.unsqueeze(0), n_samples=mc_samples)
        aud_mc = mc_dropout_predict_unimodal(self.aud_head, aud_emb.unsqueeze(0), n_samples=mc_samples)
        emo_mc = mc_dropout_predict_emotion(
            self.emo_head,
            vis_emo.unsqueeze(0),
            aud_emo.unsqueeze(0),
            ha_t,
            js_div,
            prob_cos,
            n_samples=mc_samples,
        )

        av_sim_scalar = emo_mc["av_emotion_sim"].mean(dim=-1)
        js_mean_scalar = js_div.mean(dim=-1)

        fus_out = self.fusion(
            xcp_emb=xcp_mc["embedding"],
            eff_emb=eff_mc["embedding"],
            aud_emb=aud_mc["embedding"],
            emo_emb=emo_mc["embedding"],
            xcp_prob=xcp_mc["prob"],
            eff_prob=eff_mc["prob"],
            aud_prob=aud_mc["prob"],
            emo_prob=emo_mc["prob"],
            xcp_std=xcp_mc["std"],
            eff_std=eff_mc["std"],
            aud_std=aud_mc["std"],
            emo_std=emo_mc["std"],
            has_audio=ha_t,
            av_sim=av_sim_scalar,
            js_mean=js_mean_scalar,
        )

        y_prob = float(torch.sigmoid(fus_out["logit"]).item())
        thr = float(self.thresholds.get("fusion_v2", 0.5))
        weights = fus_out["reliability_weights"][0].tolist()
        frame_scores = emo_mc["frame_scores"][0].tolist()

        return {
            "verdict": "FAKE" if y_prob >= thr else "AUTHENTIC",
            "threshold": thr,
            "y_prob": y_prob,
            "uncertainty": float(fus_out["clip_uncertainty"].item()),
            "has_audio": has_audio,
            "stream_probs": {
                "xception": float(xcp_mc["prob"].item()),
                "effnb4": float(eff_mc["prob"].item()),
                "wav2vec2": float(aud_mc["prob"].item()) if has_audio else 0.0,
                "emotion": float(emo_mc["prob"].item()),
            },
            "stream_stds": {
                "xception": float(xcp_mc["std"].item()),
                "effnb4": float(eff_mc["std"].item()),
                "wav2vec2": float(aud_mc["std"].item()) if has_audio else 1.0,
                "emotion": float(emo_mc["std"].item()),
            },
            "reliability_weights": {
                "w_xcp": float(weights[0]),
                "w_eff": float(weights[1]),
                "w_aud": float(weights[2]),
                "w_emo": float(weights[3]),
            },
            "av_emotion_sim": float(av_sim_scalar.item()),
            "js_divergence_mean": float(js_mean_scalar.item()),
            "prob_cos_dist_mean": float(prob_cos.mean().item()),
            "peak_anomaly_frame": int(np.argmax(frame_scores)),
            "frame_scores": frame_scores,
            "frame_js_div": js_div_np.tolist(),
            "dfb_frame_probs": {
                "xception": xcp_frame_prob.tolist(),
                "effnb4": eff_frame_prob.tolist(),
            },
            "shared_emotions": SHARED_EMOTIONS,
            "vis_probs_mean": vis_probs_7.mean(axis=0).tolist(),
            "aud_probs_mean": aud_probs_7.mean(axis=0).tolist(),
            "sample_frames": pil_frames,
        }

