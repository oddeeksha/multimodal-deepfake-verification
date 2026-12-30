"""Plugs the v2 model (src_v2/) into the existing upload page.

The UI only knows `analyze(path, progress) -> AnalysisResult`; this file provides that for v2.
Importing it is cheap: torch and friends are loaded only when the engine is created.
"""
from __future__ import annotations

import os
import time
import urllib.request
from pathlib import Path
from typing import List, Optional

import numpy as np

from src.inference import (
    MAX_DURATION_SEC, REPO_ROOT, SILENT_RMS_DB, AnalysisResult, VideoError,
    extract_audio, extract_face_crops, probe_video,
)

V2_DIR = REPO_ROOT / "v2_outputs" / "checkpoints"
REPO_FILES = [
    "xception_head.pt", "effnb4_head.pt", "wav2vec2_head.pt",
    "emotion_head.pt", "fusion_v2.pt", "thresholds_v2.json",
]
# Too large to upload through the GitHub website, and public, so fetched on first use.
DFB_RELEASE = "https://github.com/SCLBD/DeepfakeBench/releases/download/v1.0.1/"
DFB_FILES = ["xception_best.pth", "effnb4_best.pth"]


def missing_files(ckpt_dir: Optional[Path] = None) -> List[str]:
    ckpt_dir = Path(ckpt_dir or V2_DIR)
    return [f for f in REPO_FILES if not (ckpt_dir / f).exists()]


def ensure_dfb_weights(ckpt_dir: Path) -> None:
    folder = ckpt_dir / "deepfakebench"
    folder.mkdir(parents=True, exist_ok=True)
    for name in DFB_FILES:
        target = folder / name
        if target.exists():
            continue
        part = target.with_suffix(".part")          # never leave a half-downloaded file under the real name
        urllib.request.urlretrieve(DFB_RELEASE + name, part)
        os.replace(part, target)


class V2Engine:
    def __init__(self, ckpt_dir: Optional[Path] = None):
        import threading

        from src_v2.inference_v2 import LiveDeepfakeVerifierV2

        ckpt_dir = Path(ckpt_dir or V2_DIR)
        ensure_dfb_weights(ckpt_dir)
        self.model = LiveDeepfakeVerifierV2(str(ckpt_dir), dfb_root=str(REPO_ROOT / "DeepfakeBench"))
        self._lock = threading.Lock()              # MC dropout toggles shared layers; one video at a time

    def analyze(self, video_path: str, progress=None) -> AnalysisResult:
        with self._lock:
            return self._analyze(video_path, progress)

    def _analyze(self, video_path: str, progress) -> AnalysisResult:
        import torch
        from PIL import Image

        tick = progress or (lambda f, m: None)
        start = time.time()
        warnings: List[str] = []

        tick(0.02, "Reading video")
        info = probe_video(video_path)
        if info.duration > MAX_DURATION_SEC:
            raise VideoError(f"Video is {info.duration:.0f}s long; the limit is {MAX_DURATION_SEC:.0f}s.")

        # Same preprocessing as the frames/wav files the v2 training dataset reads (scripts/step11).
        eff_dur, audio = info.duration, None
        if info.has_audio_stream:
            eff_dur = min(info.duration, info.audio_duration or info.duration)
            tick(0.05, "Extracting audio")
            audio = extract_audio(video_path, eff_dur)
            if audio is not None and audio.raw_rms_db < SILENT_RMS_DB:
                warnings.append("The audio track is silent, so it was ignored.")
                audio = None
        else:
            warnings.append("No audio track: the audio stream is switched off.")

        faces = extract_face_crops(video_path, eff_dur, fps_hint=info.fps, duration_hint=info.duration,
                                   progress=lambda f, m: tick(0.08 + 0.2 * f, m))
        if faces.detected_frames < 8:
            warnings.append(f"A face was found in only {faces.detected_frames} of 16 sampled frames.")

        wav = torch.zeros(64000, dtype=torch.float32)
        mask = torch.zeros(64000, dtype=torch.long)
        if audio is not None:
            wav = torch.from_numpy(audio.window)
            mask[: min(int(round(audio.seconds * 16000)), 64000)] = 1

        tick(0.35, "Running the v2 models (this is the slow part)")
        torch.manual_seed(1234)                    # same upload -> same score
        out = self.model.predict_video(
            Path(video_path),
            prepared=([Image.fromarray(c) for c in faces.crops], wav, mask, audio is not None),
        )
        tick(1.0, "Done")

        has_audio = out["has_audio"]
        probs, stds, w = out["stream_probs"], out["stream_stds"], out["reliability_weights"]
        stream_probs = {"xception": probs["xception"], "effnb4": probs["effnb4"],
                        "audio": probs["wav2vec2"] if has_audio else None, "emotion": probs["emotion"]}
        stream_std = {"xception": stds["xception"], "effnb4": stds["effnb4"],
                      "audio": stds["wav2vec2"] if has_audio else None, "emotion": stds["emotion"]}
        thresholds = self.model.thresholds
        if "fusion_v2" not in thresholds:
            warnings.append("thresholds_v2.json has no 'fusion_v2' entry, so 50% is being used as the cut-off.")
        return AnalysisResult(
            fake_prob=out["y_prob"],
            threshold=out["threshold"],
            verdict=out["verdict"],
            borderline=abs(out["y_prob"] - out["threshold"]) < 0.10,
            has_audio=has_audio,
            stream_probs=stream_probs,
            stream_std=stream_std,
            weights={"xception": w["w_xcp"], "effnb4": w["w_eff"], "audio": w["w_aud"], "emotion": w["w_emo"]},
            naive_prob=float(np.mean([p for p in stream_probs.values() if p is not None])),
            av_emotion_sim=out["av_emotion_sim"],
            face_crops=faces.crops,
            info=info,
            faces_detected=faces.detected_frames,
            warnings=warnings,
            timings={"total_s": time.time() - start},
        )
