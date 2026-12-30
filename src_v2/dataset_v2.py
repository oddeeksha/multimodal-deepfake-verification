"""v2 multimodal dataset supporting:
  - DeepfakeBench visual normalization (256x256, mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
  - Raw 16 kHz mono waveforms + attention_mask for pretrained Wav2Vec2 (NO Mel-spectrograms)
  - Deterministic train/val/test degradations for robustness stress-testing
"""

import io
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torchaudio
import torchvision.transforms.functional as TF

# Default DeepfakeBench Xception / EfficientNet-B4 normalization
DFB_MEAN = [0.5, 0.5, 0.5]
DFB_STD = [0.5, 0.5, 0.5]

SUPPORTED_DEGRADATIONS = {
    "none",
    "jpeg_low",
    "gaussian_noise",
    "blur_resize",
    "audio_noise",
    "audio_drop",
}


def make_clip_key(row: pd.Series) -> str:
    """Collision-safe unique clip identifier across multiple datasets."""
    if "clip_id" in row and pd.notna(row["clip_id"]) and str(row["clip_id"]).strip() != "":
        raw_id = str(row["clip_id"]).strip()
    else:
        raw_id = Path(str(row["frame_dir"])).name
    ds = str(row.get("dataset", "ds")).strip()
    safe_ds = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in ds)
    safe_id = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in raw_id)
    return f"{safe_ds}__{safe_id}"


def load_metadata_csvs(csv_paths: List[str], split: str | None = None) -> pd.DataFrame:
    dfs = [pd.read_csv(p) for p in csv_paths]
    df = pd.concat(dfs, ignore_index=True)
    if split is not None:
        df = df[df["split"] == split].reset_index(drop=True)
    df["clip_key"] = df.apply(make_clip_key, axis=1)
    return df


def apply_visual_degradation_pil(img: Image.Image, degradation: str) -> Image.Image:
    w, h = img.size
    if degradation == "jpeg_low":
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=25)
        buf.seek(0)
        return Image.open(buf).convert("RGB")
    if degradation == "blur_resize":
        small = img.resize((max(w // 2, 1), max(h // 2, 1)), Image.BILINEAR)
        img = small.resize((w, h), Image.BILINEAR)
        return img.filter(ImageFilter.GaussianBlur(radius=1.2))
    return img


def apply_visual_noise_tensor(tensor: torch.Tensor, rng: np.random.Generator, std: float = 0.08) -> torch.Tensor:
    noise = torch.from_numpy(rng.normal(0.0, std, size=tensor.shape).astype(np.float32))
    return torch.clamp(tensor + noise, 0.0, 1.0)


def load_wav_16k(
    wpath: Path,
    sample_rate: int = 16000,
    target_samples: int = 64000,
    is_train: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Loads mono 16 kHz waveform padded/cropped to target_samples and returns (wav, attention_mask)."""
    wav, sr = torchaudio.load(str(wpath))
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    if sr != sample_rate:
        wav = torchaudio.functional.resample(wav, sr, sample_rate)
    wav = wav.squeeze(0).float()  # (N,)

    n = wav.shape[0]
    if n >= target_samples:
        start = random.randint(0, n - target_samples) if is_train else (n - target_samples) // 2
        wav = wav[start : start + target_samples]
        mask = torch.ones(target_samples, dtype=torch.long)
    else:
        pad = target_samples - n
        wav = torch.nn.functional.pad(wav, (0, pad))
        mask = torch.zeros(target_samples, dtype=torch.long)
        mask[:n] = 1
    return wav, mask


class DeepfakeRawMultimodalDatasetV2(Dataset):
    """Raw frame + 16 kHz waveform Dataset for v2 feature extraction.

    Returns PIL-converted RGB uint8 tensors or normalized tensors (configurable)
    plus raw 16 kHz waveforms and audio attention_mask for Wav2Vec2 / XLSR-SER.
    """

    def __init__(
        self,
        csv_paths: List[str],
        split: str = "train",
        root_dir: str = ".",
        num_frames: int = 16,
        img_size: int = 256,
        mean: List[float] | None = None,
        std: List[float] | None = None,
        normalize_frames: bool = True,
        sample_rate: int = 16000,
        audio_sec: float = 4.0,
        degradation: str = "none",
        seed: int = 42,
    ):
        assert split in {"train", "val", "test", "all"}, f"Invalid split: {split}"
        assert degradation in SUPPORTED_DEGRADATIONS, f"Unsupported degradation: {degradation}"

        self.root_dir = Path(root_dir)
        self.split = split
        self.is_train = split == "train"
        self.num_frames = num_frames
        self.img_size = img_size
        self.mean = mean if mean is not None else list(DFB_MEAN)
        self.std = std if std is not None else list(DFB_STD)
        self.normalize_frames = normalize_frames
        self.sample_rate = sample_rate
        self.target_samples = int(sample_rate * audio_sec)
        self.degradation = degradation
        self.seed = seed

        self.df = load_metadata_csvs(csv_paths, split=None if split == "all" else split)

    def __len__(self) -> int:
        return len(self.df)

    def _load_frames(self, frame_dir: str, idx: int) -> torch.Tensor:
        fdir = self.root_dir / frame_dir
        rng = np.random.default_rng(self.seed + idx)
        frames = []
        last_valid = Image.new("RGB", (self.img_size, self.img_size), (0, 0, 0))

        for i in range(self.num_frames):
            fpath = fdir / f"frame_{i:02d}.jpg"
            try:
                with Image.open(fpath) as im:
                    img = im.convert("RGB")
                last_valid = img
            except Exception:
                img = last_valid.copy()

            if img.size != (self.img_size, self.img_size):
                img = img.resize((self.img_size, self.img_size), Image.BILINEAR)

            if self.degradation in {"jpeg_low", "blur_resize"}:
                img = apply_visual_degradation_pil(img, self.degradation)

            tensor = TF.to_tensor(img)  # (3, H, W) in [0, 1]
            if self.degradation == "gaussian_noise":
                tensor = apply_visual_noise_tensor(tensor, rng, std=0.08)

            if self.normalize_frames:
                tensor = TF.normalize(tensor, mean=self.mean, std=self.std)
            frames.append(tensor)

        return torch.stack(frames, dim=0)  # (T, 3, H, W)

    def _load_audio(self, wav_path: object, has_audio_flag: bool, idx: int) -> Tuple[torch.Tensor, torch.Tensor, bool]:
        if (
            not has_audio_flag
            or pd.isna(wav_path)
            or str(wav_path).strip() == ""
            or self.degradation == "audio_drop"
        ):
            wav = torch.zeros(self.target_samples, dtype=torch.float32)
            mask = torch.zeros(self.target_samples, dtype=torch.long)
            return wav, mask, False

        wpath = self.root_dir / str(wav_path)
        if not wpath.exists():
            wav = torch.zeros(self.target_samples, dtype=torch.float32)
            mask = torch.zeros(self.target_samples, dtype=torch.long)
            return wav, mask, False

        wav, mask = load_wav_16k(
            wpath,
            sample_rate=self.sample_rate,
            target_samples=self.target_samples,
            is_train=False,
        )

        if self.degradation == "audio_noise":
            rng = np.random.default_rng(self.seed + idx)
            noise = torch.from_numpy(rng.normal(0.0, 0.03, size=wav.shape).astype(np.float32))
            wav = torch.clamp(wav + noise, -1.0, 1.0)
        return wav, mask, True

    def __getitem__(self, idx: int) -> Dict[str, object]:
        row = self.df.iloc[idx]
        frames = self._load_frames(str(row["frame_dir"]), idx)
        wav, audio_mask, has_audio = self._load_audio(
            row.get("wav_path", ""), bool(row.get("has_audio", False)), idx
        )
        return {
            "clip_key": str(row["clip_key"]),
            "clip_id": Path(str(row["frame_dir"])).name,
            "dataset": str(row["dataset"]),
            "split": str(row["split"]),
            "category": str(row["category"]),
            "method": str(row["method"]),
            "frames": frames,
            "wav": wav,
            "audio_mask": audio_mask,
            "has_audio": torch.tensor(has_audio, dtype=torch.bool),
            "label": torch.tensor(int(row["label"]), dtype=torch.float32),
        }


class CachedMultimodalFeaturesDatasetV2(Dataset):
    """Loads pre-extracted v2 .npz features from:
      - xception/<clip_key>.npz   (emb: (16, 2048), logit: (16,), prob: (16,))
      - effnb4/<clip_key>.npz     (emb: (16, 1792), logit: (16,), prob: (16,))
      - wav2vec2/<clip_key>.npz   (emb: (16, 768), has_audio: bool)
      - emotion/<clip_key>.npz    (vis_emb: (16, 768), aud_emb: (16, 1024),
                                   vis_probs: (16, 7), aud_probs: (16, 7),
                                   js_div: (16,), prob_cos_dist: (16,), has_audio: bool)
    """

    def __init__(
        self,
        csv_paths: List[str],
        feature_root: str,
        split: str = "train",
        drop_audio: bool = False,
        xcp_subdir: str = "xception",
        eff_subdir: str = "effnb4",
        aud_subdir: str = "wav2vec2",
        emo_subdir: str = "emotion",
    ):
        self.df = load_metadata_csvs(csv_paths, split=split)
        self.feature_root = Path(feature_root)
        self.drop_audio = drop_audio
        self.xcp_dir = self.feature_root / xcp_subdir
        self.eff_dir = self.feature_root / eff_subdir
        self.aud_dir = self.feature_root / aud_subdir
        self.emo_dir = self.feature_root / emo_subdir

        missing = []
        for ck in self.df["clip_key"].tolist():
            for d in (self.xcp_dir, self.eff_dir, self.aud_dir, self.emo_dir):
                if not (d / f"{ck}.npz").exists():
                    missing.append(str(d / f"{ck}.npz"))
                    break
        if missing:
            raise FileNotFoundError(
                f"Missing {len(missing)} cached feature files for split='{split}'. "
                f"Examples: {missing[:5]}"
            )

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        row = self.df.iloc[idx]
        ck = str(row["clip_key"])

        xcp = np.load(self.xcp_dir / f"{ck}.npz")
        eff = np.load(self.eff_dir / f"{ck}.npz")
        aud = np.load(self.aud_dir / f"{ck}.npz")
        emo = np.load(self.emo_dir / f"{ck}.npz")

        has_audio = bool(aud["has_audio"]) and bool(emo["has_audio"]) and (not self.drop_audio)

        aud_emb = aud["emb"].astype(np.float32)
        emo_aud_emb = emo["aud_emb"].astype(np.float32)
        aud_probs = emo["aud_probs"].astype(np.float32)
        js_div = emo["js_div"].astype(np.float32)
        prob_cos_dist = emo["prob_cos_dist"].astype(np.float32)

        if not has_audio:
            aud_emb = np.zeros_like(aud_emb)
            emo_aud_emb = np.zeros_like(emo_aud_emb)
            aud_probs = np.zeros_like(aud_probs)
            js_div = np.zeros_like(js_div)
            prob_cos_dist = np.zeros_like(prob_cos_dist)

        return {
            "clip_key": ck,
            "clip_id": Path(str(row["frame_dir"])).name,
            "dataset": str(row["dataset"]),
            "category": str(row["category"]),
            "method": str(row["method"]),
            "xcp_emb": torch.from_numpy(xcp["emb"].astype(np.float32)),
            "xcp_logit": torch.from_numpy(xcp["logit"].astype(np.float32)),
            "xcp_prob": torch.from_numpy(xcp["prob"].astype(np.float32)),
            "eff_emb": torch.from_numpy(eff["emb"].astype(np.float32)),
            "eff_logit": torch.from_numpy(eff["logit"].astype(np.float32)),
            "eff_prob": torch.from_numpy(eff["prob"].astype(np.float32)),
            "aud_emb": torch.from_numpy(aud_emb),
            "vis_emo": torch.from_numpy(emo["vis_emb"].astype(np.float32)),
            "aud_emo": torch.from_numpy(emo_aud_emb),
            "vis_emo_probs": torch.from_numpy(emo["vis_probs"].astype(np.float32)),
            "aud_emo_probs": torch.from_numpy(aud_probs),
            "js_div": torch.from_numpy(js_div),
            "prob_cos_dist": torch.from_numpy(prob_cos_dist),
            "has_audio": torch.tensor(has_audio, dtype=torch.bool),
            "label": torch.tensor(int(row["label"]), dtype=torch.float32),
        }


def make_balanced_sampler(df: pd.DataFrame) -> WeightedRandomSampler:
    labels = df["label"].astype(int).values
    counts = np.bincount(labels, minlength=2)
    weights = 1.0 / np.maximum(counts, 1)
    sample_weights = weights[labels]
    return WeightedRandomSampler(
        weights=torch.from_numpy(sample_weights).double(),
        num_samples=len(labels),
        replacement=True,
    )


def build_cached_loader(
    csv_paths: List[str],
    feature_root: str,
    split: str,
    batch_size: int = 32,
    num_workers: int = 2,
    balanced_train: bool = True,
    drop_audio: bool = False,
    **subdir_kwargs,
) -> DataLoader:
    ds = CachedMultimodalFeaturesDatasetV2(
        csv_paths=csv_paths,
        feature_root=feature_root,
        split=split,
        drop_audio=drop_audio,
        **subdir_kwargs,
    )
    if split == "train" and balanced_train:
        return DataLoader(
            ds,
            batch_size=batch_size,
            sampler=make_balanced_sampler(ds.df),
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            drop_last=False,
        )
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

