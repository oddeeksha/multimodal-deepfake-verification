"""
Single-video inference for the multimodal deepfake verifier.

This module reproduces, for ONE uploaded video, exactly what the training pipeline did:

  scripts/step11_preprocess.py  -> 16 face crops (MediaPipe BlazeFace, 1.3x square margin, 224x224,
                                   saved as JPEG q95) and a 16 kHz mono wav (RMS -23 dBFS + -55 dBFS dither)
  src/dataset.py                -> ImageNet-normalised frames, a 4 s audio window (centre crop / zero pad)
  scripts/day2/day3             -> frozen EfficientNet-B0, Wav2Vec2-base, Swin-Base emotion, speech-emotion
  scripts/day4/day5             -> stream heads, 8x MC-dropout, reliability-aware fusion, tuned threshold

Anything that would make the numbers differ from training is deliberately NOT "improved" here
(for example the 16 frames span the whole clip while the audio is one 4 s window): the heads were
trained on that exact input, so changing it would silently change what the scores mean.

Design notes
- Heavy libraries (torch, timm, transformers, mediapipe, cv2) are imported lazily, so importing this
  module is cheap and the rest of the Streamlit app keeps working if they are missing.
- The four frozen backbones are loaded one at a time and released right after use (low peak memory).
  They are only needed for the audio branch when the video actually has usable audio.
- Backbones are injected (see `PretrainedBackbones`), which is what lets tests run the whole pipeline
  with randomly initialised networks and no downloads.
"""
from __future__ import annotations

import gc
import io
import json
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
FACE_MODEL_PATH = REPO_ROOT / "configs" / "blaze_face_short_range.tflite"
DEFAULT_BUNDLE_DIR = REPO_ROOT / "models"

# ---- constants copied from training (step11_preprocess.py / dataset.py / day5_robustness.py) ----
N_FRAMES = 16
IMG_SIZE = 224
MARGIN = 1.3
SAMPLE_RATE = 16000
AUDIO_SEC = 4.0
TARGET_RMS_DB = -23.0
DITHER_RMS_DB = -55.0
JPEG_QUALITY = 95
MC_PASSES = 8
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# ---- guard rails for arbitrary uploads (not part of training) ----
MAX_DURATION_SEC = 300.0
SILENT_RMS_DB = -60.0          # raw audio quieter than this is treated as "no audio"
BORDERLINE_MARGIN = 0.10       # |p - threshold| below this is flagged as borderline (heuristic, untuned)

BUNDLE_FILES = {
    "vis": "vis_all.pt",
    "aud": "aud_FakeAVCeleb.pt",
    "emo": "emotion_all.pt",
    "fusion": "best_fusion_model.pt",
    "config": "inference_config.json",
}

ProgressFn = Callable[[float, str], None]


class VideoError(Exception):
    """The uploaded file cannot be analysed (unreadable, too long, no video stream ...)."""


class NoFaceError(VideoError):
    """No face was detected in any of the 16 sampled frames."""


class BundleError(Exception):
    """Trained weights are missing or do not match the model definitions."""


# --------------------------------------------------------------------------------------------
# Probing
# --------------------------------------------------------------------------------------------
@dataclass
class VideoInfo:
    duration: float
    fps: float
    width: int
    height: int
    has_audio_stream: bool
    audio_duration: Optional[float]


def _parse_rate(txt: str) -> float:
    try:
        num, den = txt.split("/")
        return float(num) / float(den) if float(den) else 0.0
    except Exception:
        try:
            return float(txt)
        except Exception:
            return 0.0


def probe_video(path: str) -> VideoInfo:
    try:
        res = subprocess.run(
            ["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)],
            capture_output=True, text=True, timeout=60,
        )
    except FileNotFoundError as e:
        raise VideoError("ffprobe/ffmpeg is not installed on this server.") from e
    except subprocess.TimeoutExpired as e:
        raise VideoError("Timed out while reading the video header.") from e
    if res.returncode != 0 or not res.stdout.strip():
        raise VideoError("This file could not be read as a video.")

    meta = json.loads(res.stdout)
    streams = meta.get("streams", [])
    vids = [s for s in streams if s.get("codec_type") == "video" and s.get("disposition", {}).get("attached_pic", 0) != 1]
    auds = [s for s in streams if s.get("codec_type") == "audio"]
    if not vids:
        raise VideoError("No video stream found in this file.")

    def _dur(s) -> float:
        for src in (s, meta.get("format", {})):
            try:
                d = float(src.get("duration"))
                if d > 0:
                    return d
            except (TypeError, ValueError):
                pass
        return 0.0

    v = vids[0]
    fps = _parse_rate(v.get("avg_frame_rate", "0/1")) or _parse_rate(v.get("r_frame_rate", "0/1")) or 25.0
    duration = _dur(v)
    if duration <= 0:
        raise VideoError("Could not determine the length of this video.")
    return VideoInfo(
        duration=duration,
        fps=fps,
        width=int(v.get("width") or 0),
        height=int(v.get("height") or 0),
        has_audio_stream=bool(auds),
        audio_duration=_dur(auds[0]) if auds else None,
    )


# --------------------------------------------------------------------------------------------
# Visual preprocessing (mirrors scripts/step11_preprocess.py)
# --------------------------------------------------------------------------------------------
def _expand_square_crop(img: np.ndarray, bbox, margin: float = MARGIN) -> np.ndarray:
    import cv2
    h, w, _ = img.shape
    cx = bbox.origin_x + bbox.width / 2.0
    cy = bbox.origin_y + bbox.height / 2.0
    side = max(bbox.width, bbox.height) * margin
    x1 = int(max(0, round(cx - side / 2.0)))
    y1 = int(max(0, round(cy - side / 2.0)))
    x2 = int(min(w, round(cx + side / 2.0)))
    y2 = int(min(h, round(cy + side / 2.0)))
    crop = img[y1:y2, x1:x2]
    if crop.size == 0:
        return cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    return cv2.resize(crop, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)


def _center_square_crop(img: np.ndarray) -> np.ndarray:
    import cv2
    h, w, _ = img.shape
    side = min(h, w)
    y1, x1 = (h - side) // 2, (w - side) // 2
    return cv2.resize(img[y1:y1 + side, x1:x1 + side], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)


def _jpeg_roundtrip(rgb: np.ndarray) -> np.ndarray:
    """Training frames were written as JPEG q95 and re-read with PIL; do the same so pixels match."""
    import cv2
    from PIL import Image
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok:
        return rgb
    with Image.open(io.BytesIO(buf.tobytes())) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8).copy()


@dataclass
class FaceExtraction:
    crops: np.ndarray            # (16, 224, 224, 3) uint8 RGB, JPEG-round-tripped like training
    detected_frames: int         # frames where a face was actually detected
    unreadable_frames: int       # frames that could not be decoded (filled from the previous frame)
    multi_face_frames: int       # frames with >1 detection (the first one is used, as in training)


def extract_face_crops(
    path: str,
    eff_dur: float,
    fps_hint: float = 25.0,
    duration_hint: float = 0.0,
    face_model_path: Path = FACE_MODEL_PATH,
    progress: Optional[ProgressFn] = None,
) -> FaceExtraction:
    import cv2
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    if not Path(face_model_path).exists():
        raise VideoError(f"Face detector model not found at {face_model_path}.")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise VideoError("OpenCV could not open this video.")
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or fps_hint or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0 and duration_hint > 0:
            total_frames = int(duration_hint * fps)
        usable_frames = min(total_frames, max(1, int(eff_dur * fps)))

        base_opts = mp_python.BaseOptions(model_asset_path=str(face_model_path))
        opts = vision.FaceDetectorOptions(base_options=base_opts, min_detection_confidence=0.5)

        crops: List[Optional[np.ndarray]] = [None] * N_FRAMES
        detected = unreadable = multi = 0
        last_bbox = None
        with vision.FaceDetector.create_from_options(opts) as detector:
            for i in range(N_FRAMES):
                frame_idx = int(usable_frames * (i + 0.5) / N_FRAMES)
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ok, bgr = cap.read()
                if progress:
                    progress((i + 1) / N_FRAMES, f"Finding faces ({i + 1}/{N_FRAMES})")
                if not ok:
                    unreadable += 1
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                det = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                if det.detections:
                    detected += 1
                    multi += int(len(det.detections) > 1)
                    last_bbox = det.detections[0].bounding_box
                crop = _expand_square_crop(rgb, last_bbox) if last_bbox is not None else _center_square_crop(rgb)
                crops[i] = _jpeg_roundtrip(crop)
    finally:
        cap.release()

    if all(c is None for c in crops):
        raise VideoError("None of the 16 sampled frames could be decoded.")
    # Same fallback as dataset.py: an unreadable frame repeats the previous good one
    # (or the next good one if the very first frames failed).
    first_good = next(c for c in crops if c is not None)
    last_good = first_good
    for i in range(N_FRAMES):
        if crops[i] is None:
            crops[i] = last_good.copy()
        else:
            last_good = crops[i]
    if detected == 0:
        raise NoFaceError("No face was detected in any sampled frame.")
    return FaceExtraction(np.stack(crops).astype(np.uint8), detected, unreadable, multi)


# --------------------------------------------------------------------------------------------
# Audio preprocessing (mirrors extract_normalized_audio in step11 and _load_audio in dataset.py)
# --------------------------------------------------------------------------------------------
@dataclass
class AudioExtraction:
    window: np.ndarray           # (64000,) float32, ready for the Wav2Vec2 models
    raw_rms_db: float            # loudness of the original track, before normalisation
    seconds: float               # usable audio length (before the 4 s window)


def extract_audio(path: str, eff_dur: float, seed: int = 0) -> Optional[AudioExtraction]:
    cmd = [
        "ffmpeg", "-v", "error", "-i", str(path), "-t", f"{eff_dur:.3f}",
        "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "pipe:1",
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, timeout=180)
    except FileNotFoundError as e:
        raise VideoError("ffmpeg is not installed on this server.") from e
    except subprocess.TimeoutExpired as e:
        raise VideoError("Timed out while extracting audio.") from e
    y = np.frombuffer(res.stdout, dtype=np.float32).copy()
    if y.size == 0:
        return None

    cur_rms = float(np.sqrt(np.mean(y ** 2))) + 1e-9
    raw_rms_db = 20.0 * np.log10(cur_rms)
    y = y * (10.0 ** (TARGET_RMS_DB / 20.0) / cur_rms)                       # RMS -> -23 dBFS
    rng = np.random.default_rng(seed)
    y = y + rng.normal(0.0, 10.0 ** (DITHER_RMS_DB / 20.0), size=y.shape).astype(np.float32)   # dither
    y = np.clip(y, -0.99, 0.99)
    y = np.clip(np.round(y * 32767.0), -32768, 32767).astype(np.int16).astype(np.float32) / 32768.0  # PCM_16 round trip

    n_target = int(SAMPLE_RATE * AUDIO_SEC)
    if y.size >= n_target:
        start = (y.size - n_target) // 2                                      # centre window (val/test behaviour)
        window = y[start:start + n_target]
    else:
        window = np.pad(y, (0, n_target - y.size))                            # zero pad at the end
    return AudioExtraction(window.astype(np.float32), float(raw_rms_db), y.size / SAMPLE_RATE)


# --------------------------------------------------------------------------------------------
# Frozen backbones
# --------------------------------------------------------------------------------------------
class PretrainedBackbones:
    """Loads the four frozen feature extractors exactly as day2/day3/day5 do (downloads on first use).

    NOTE: none of these are revision-pinned in the training code either. If a model owner changes a
    repository, features (and therefore scores) can change. Pin `revision=` here once you know which
    commit your checkpoints were trained against.
    """

    def load(self, name: str, device):
        if name == "vis":
            import timm
            m = timm.create_model("efficientnet_b0", pretrained=True, num_classes=0)
        elif name == "vis_emo":
            import timm
            m = timm.create_model("hf-hub:Simon14142/emotion-recognition-4class-swin", pretrained=True, num_classes=0)
        elif name == "aud":
            import torchaudio
            m = torchaudio.pipelines.WAV2VEC2_BASE.get_model()
        elif name == "aud_emo":
            from transformers import AutoModel
            m = AutoModel.from_pretrained("superb/wav2vec2-base-superb-er")
        else:
            raise KeyError(name)
        return m.to(device).eval()


# --------------------------------------------------------------------------------------------
# Result container
# --------------------------------------------------------------------------------------------
@dataclass
class AnalysisResult:
    fake_prob: float
    threshold: float
    verdict: str                          # "FAKE" or "AUTHENTIC" (model output at the tuned threshold)
    borderline: bool
    has_audio: bool
    stream_probs: Dict[str, Optional[float]]     # visual / audio / emotion (MC-dropout means)
    stream_std: Dict[str, Optional[float]]       # MC-dropout standard deviations
    weights: Dict[str, float]                    # visual / audio / emotion reliability weights
    naive_prob: float
    av_emotion_sim: float
    face_crops: np.ndarray                       # (16, 224, 224, 3)
    info: VideoInfo
    faces_detected: int
    warnings: List[str] = field(default_factory=list)
    timings: Dict[str, float] = field(default_factory=dict)


# --------------------------------------------------------------------------------------------
# The verifier
# --------------------------------------------------------------------------------------------
class DeepfakeVerifier:
    def __init__(self, bundle_dir: Path = DEFAULT_BUNDLE_DIR, backbones=None, device: Optional[str] = None):
        import torch
        from src.models_emotion import TemporalCrossModalEmotionNet
        from src.models_fusion import ReliabilityAwareFusionNet
        from src.models_unimodal import UnimodalForensicClassifier

        self.torch = torch
        self.bundle_dir = Path(bundle_dir)
        missing = [f for f in BUNDLE_FILES.values() if not (self.bundle_dir / f).exists()]
        if missing:
            raise BundleError(f"Missing in {self.bundle_dir}: {', '.join(missing)}")

        cfg = json.loads((self.bundle_dir / BUNDLE_FILES["config"]).read_text())
        self.threshold = float(cfg["threshold"])
        self.mc_passes = int(cfg.get("mc_passes", MC_PASSES))
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.backbones = backbones or PretrainedBackbones()
        # Streamlit shares one verifier between all visitors. The MC-dropout step flips the heads between
        # train() and eval() and seeds the global RNG, so two simultaneous analyses would corrupt each
        # other (and double the peak memory). Analyses therefore run one at a time.
        self._lock = threading.Lock()

        def build(model, key):
            try:
                state = torch.load(self.bundle_dir / BUNDLE_FILES[key], map_location="cpu", weights_only=True)
                model.load_state_dict(state)          # strict on purpose: a mismatch must fail loudly
            except Exception as e:
                raise BundleError(f"Could not load '{BUNDLE_FILES[key]}' into the model definition: {e}") from e
            return model.to(self.device).eval()

        self.vis_head = build(UnimodalForensicClassifier(in_dim=1280), "vis")
        self.aud_head = build(UnimodalForensicClassifier(in_dim=768), "aud")
        self.emo_head = build(TemporalCrossModalEmotionNet(vis_emo_dim=1024, aud_emo_dim=768), "emo")
        self.fusion_head = build(ReliabilityAwareFusionNet(emb_dim=256), "fusion")

    # ---- feature extraction, one backbone at a time ----
    def _features(self, name: str, fn):
        torch = self.torch
        model = self.backbones.load(name, self.device)
        try:
            with torch.inference_mode():
                return fn(model).float().cpu()
        finally:
            del model
            gc.collect()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

    def analyze(self, video_path: str, progress: Optional[ProgressFn] = None) -> AnalysisResult:
        with self._lock:
            return self._analyze(video_path, progress)

    def _analyze(self, video_path: str, progress: Optional[ProgressFn] = None) -> AnalysisResult:
        import torch
        import torch.nn.functional as F

        t0 = time.time()
        timings: Dict[str, float] = {}
        warnings: List[str] = []

        def tick(frac: float, msg: str):
            if progress:
                progress(min(max(frac, 0.0), 1.0), msg)

        # ---- 1. probe ----
        tick(0.02, "Reading video")
        info = probe_video(video_path)
        if info.duration > MAX_DURATION_SEC:
            raise VideoError(f"Video is {info.duration:.0f}s long; the limit is {MAX_DURATION_SEC:.0f}s.")
        if info.duration < 1.0:
            warnings.append("Very short clip (under 1 s): the result is unreliable.")
        if min(info.width, info.height) and min(info.width, info.height) < 240:
            warnings.append("Low resolution video: faces will be small and blurry compared with the training data.")

        # ---- 2. audio (decided first because it defines the usable duration, as in training) ----
        audio: Optional[AudioExtraction] = None
        eff_dur = info.duration
        if info.has_audio_stream:
            eff_dur = min(info.duration, info.audio_duration or info.duration)
            tick(0.05, "Extracting audio")
            audio = extract_audio(video_path, eff_dur)
            if audio is None:
                warnings.append("The audio track could not be decoded; analysing the face stream only.")
            elif audio.raw_rms_db < SILENT_RMS_DB:
                warnings.append(
                    "The audio track is silent, so it was ignored. (A silent track looks like cloned audio "
                    "to the audio model.)"
                )
                audio = None
            elif audio.seconds < 2.0:
                warnings.append("Less than 2 s of audio: it was zero-padded to the 4 s window the model expects.")
        has_audio = audio is not None
        if not has_audio and not info.has_audio_stream:
            warnings.append("No audio track: only the visual and emotion streams are used (like FaceForensics++).")

        # ---- 3. faces ----
        timings["probe_audio_s"] = time.time() - t0
        t1 = time.time()
        faces = extract_face_crops(
            video_path, eff_dur, fps_hint=info.fps, duration_hint=info.duration,
            progress=lambda f, m: tick(0.08 + 0.17 * f, m),
        )
        timings["faces_s"] = time.time() - t1
        if faces.detected_frames < N_FRAMES // 2:
            warnings.append(
                f"A face was found in only {faces.detected_frames} of {N_FRAMES} sampled frames; "
                "the other crops reuse the last detected position or the image centre."
            )
        if faces.multi_face_frames:
            warnings.append(
                f"More than one face appeared in {faces.multi_face_frames} sampled frames; only the first "
                "detection is analysed (same as in training)."
            )
        if faces.unreadable_frames:
            warnings.append(f"{faces.unreadable_frames} sampled frames could not be decoded and were repeated.")

        # ---- 4. tensors ----
        frames = (faces.crops.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD     # (16,224,224,3)
        frames_t = torch.from_numpy(frames).permute(0, 3, 1, 2).contiguous().unsqueeze(0)    # (1,16,3,224,224)
        frames_t = frames_t.to(self.device)
        B, T, C, H, W = frames_t.shape
        flat = frames_t.view(B * T, C, H, W)

        # ---- 5. frozen backbones (sequential, released after use) ----
        t2 = time.time()
        tick(0.27, "Visual features (EfficientNet-B0)")
        v_feat = self._features("vis", lambda m: m(flat).view(B, T, -1))
        tick(0.45, "Facial emotion features (Swin)")
        ve_feat = self._features("vis_emo", lambda m: m(flat).view(B, T, -1))
        if has_audio:
            wav = torch.from_numpy(audio.window).unsqueeze(0).to(self.device)               # (1, 64000)

            def _aud(m):
                seq, _ = m(wav)
                return F.adaptive_avg_pool1d(seq.transpose(1, 2), T).transpose(1, 2)

            def _aud_emo(m):
                seq = m(wav).last_hidden_state
                return F.adaptive_avg_pool1d(seq.transpose(1, 2), T).transpose(1, 2)

            tick(0.60, "Audio features (Wav2Vec2)")
            a_feat = self._features("aud", _aud)
            tick(0.75, "Speech emotion features")
            ae_feat = self._features("aud_emo", _aud_emo)
        else:
            # Everything downstream of the audio branch is multiplied by has_audio == 0 in the
            # models, so zero features are exactly equivalent to features of a silent wav.
            a_feat = torch.zeros(B, T, 768)
            ae_feat = torch.zeros(B, T, 768)
        timings["backbones_s"] = time.time() - t2

        # ---- 6. heads, MC dropout, fusion ----
        tick(0.90, "Fusing streams")
        t3 = time.time()
        torch.manual_seed(1234)                       # same upload -> same score
        dev = self.device
        v_feat, a_feat, ve_feat, ae_feat = (x.to(dev) for x in (v_feat, a_feat, ve_feat, ae_feat))
        ha = torch.tensor([has_audio], dtype=torch.bool, device=dev)
        with torch.inference_mode():
            for h in (self.vis_head, self.aud_head, self.emo_head):
                h.eval()
            v_det = self.vis_head(v_feat)
            a_det = self.aud_head(a_feat)
            e_det = self.emo_head(ve_feat, ae_feat, ha)
            av_sim = e_det["av_emotion_sim"].mean(dim=-1)

            for h in (self.vis_head, self.aud_head, self.emo_head):
                h.train()                              # dropout on; every head is LayerNorm-only
            vp_mc, ap_mc, ep_mc = [], [], []
            for _ in range(self.mc_passes):
                vp_mc.append(torch.sigmoid(self.vis_head(v_feat)["logit"]))
                ap_mc.append(torch.sigmoid(self.aud_head(a_feat)["logit"]))
                ep_mc.append(torch.sigmoid(self.emo_head(ve_feat, ae_feat, ha)["logit"]))
            for h in (self.vis_head, self.aud_head, self.emo_head):
                h.eval()
            vp_s, ap_s, ep_s = torch.stack(vp_mc), torch.stack(ap_mc), torch.stack(ep_mc)
            vp, ap, ep = vp_s.mean(0), ap_s.mean(0), ep_s.mean(0)
            vs, as_, es = vp_s.std(0), ap_s.std(0), ep_s.std(0)

            self.fusion_head.eval()
            fus = self.fusion_head(
                v_det["embedding"], a_det["embedding"], e_det["embedding"],
                vp, ap, ep, vs, as_, es, ha, av_sim,
            )
            fake_prob = float(torch.sigmoid(fus["logit"]).item())
            w = fus["reliability_weights"][0].cpu().numpy()
        naive = float(((vp + ap + ep) / 3.0).item()) if has_audio else float(((vp + ep) / 2.0).item())
        timings["heads_s"] = time.time() - t3
        timings["total_s"] = time.time() - t0
        tick(1.0, "Done")

        verdict = "FAKE" if fake_prob >= self.threshold else "AUTHENTIC"
        return AnalysisResult(
            fake_prob=fake_prob,
            threshold=self.threshold,
            verdict=verdict,
            borderline=abs(fake_prob - self.threshold) < BORDERLINE_MARGIN,
            has_audio=has_audio,
            stream_probs={"visual": float(vp.item()), "audio": float(ap.item()) if has_audio else None, "emotion": float(ep.item())},
            stream_std={"visual": float(vs.item()), "audio": float(as_.item()) if has_audio else None, "emotion": float(es.item())},
            weights={"visual": float(w[0]), "audio": float(w[1]), "emotion": float(w[2])},
            naive_prob=naive,
            av_emotion_sim=float(av_sim.item()),
            face_crops=faces.crops,
            info=info,
            faces_detected=faces.detected_frames,
            warnings=warnings,
            timings=timings,
        )
