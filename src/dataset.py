import io
import os
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torchaudio
import torchvision.transforms.functional as TF

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class DeepfakeMultimodalDataset(Dataset):
    """
    Shared PyTorch Dataset for FakeAVCeleb and FF++ c23 preprocessed clips.
    Expects 16 frames (frame_00.jpg .. frame_15.jpg) and optional 16kHz mono WAV.
    """

    def __init__(
        self,
        csv_paths: List[str],
        split: str = "train",
        root_dir: str = ".",
        num_frames: int = 16,
        img_size: int = 224,
        sample_rate: int = 16000,
        audio_sec: float = 4.0,
        degradation: str = "none",
        seed: int = 42,
    ):
        assert split in {"train", "val", "test"}, f"Invalid split: {split}"
        assert degradation in {
            "none",
            "jpeg_low",
            "gaussian_noise",
            "blur_resize",
            "audio_noise",
            "audio_drop",
        }, f"Unsupported degradation: {degradation}"

        self.root_dir = Path(root_dir)
        self.split = split
        self.is_train = split == "train"
        self.num_frames = num_frames
        self.img_size = img_size
        self.sample_rate = sample_rate
        self.target_samples = int(sample_rate * audio_sec)
        self.degradation = degradation
        self.seed = seed

        dfs = [pd.read_csv(p) for p in csv_paths]
        df = pd.concat(dfs, ignore_index=True)
        self.df = df[df["split"] == split].reset_index(drop=True)

        self.mel_spec = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=1024,
            hop_length=160,
            n_mels=64,
        )
        self.amp_to_db = torchaudio.transforms.AmplitudeToDB(top_db=80.0)

    def __len__(self) -> int:
        return len(self.df)

    def _apply_visual_degradation(self, img: Image.Image, rng: np.random.Generator) -> Image.Image:
        if self.degradation == "jpeg_low":
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=25)
            buf.seek(0)
            img = Image.open(buf).convert("RGB")
        elif self.degradation == "blur_resize":
            small = img.resize((self.img_size // 2, self.img_size // 2), Image.BILINEAR)
            img = small.resize((self.img_size, self.img_size), Image.BILINEAR)
            img = img.filter(ImageFilter.GaussianBlur(radius=1.2))
        return img

    def _load_frames(self, frame_dir: str, idx: int) -> torch.Tensor:
        fdir = self.root_dir / frame_dir
        rng = np.random.default_rng(self.seed + idx)

        do_flip = self.is_train and (random.random() < 0.5)
        brightness = random.uniform(0.9, 1.1) if self.is_train else 1.0
        contrast = random.uniform(0.9, 1.1) if self.is_train else 1.0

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

            if not self.is_train and self.degradation in {"jpeg_low", "blur_resize"}:
                img = self._apply_visual_degradation(img, rng)

            if do_flip:
                img = TF.hflip(img)
            if self.is_train:
                img = TF.adjust_brightness(img, brightness)
                img = TF.adjust_contrast(img, contrast)

            tensor = TF.to_tensor(img)  # (3, H, W) in [0, 1]

            if not self.is_train and self.degradation == "gaussian_noise":
                noise = torch.from_numpy(
                    rng.normal(0.0, 0.08, size=tensor.shape).astype(np.float32)
                )
                tensor = torch.clamp(tensor + noise, 0.0, 1.0)

            tensor = TF.normalize(tensor, mean=IMAGENET_MEAN, std=IMAGENET_STD)
            frames.append(tensor)

        return torch.stack(frames, dim=0)  # (T, 3, H, W)

    def _load_audio(self, wav_path: object, has_audio_flag: bool, idx: int) -> Tuple[torch.Tensor, torch.Tensor, bool]:
        if (
            not has_audio_flag
            or pd.isna(wav_path)
            or str(wav_path).strip() == ""
            or (not self.is_train and self.degradation == "audio_drop")
        ):
            wav = torch.zeros(self.target_samples, dtype=torch.float32)
            mel = torch.zeros((1, 64, self.target_samples // 160 + 1), dtype=torch.float32)
            return wav, mel, False

        wpath = self.root_dir / str(wav_path)
        wav, sr = torchaudio.load(str(wpath))
        if wav.shape[0] > 1:
            wav = wav.mean(dim=0, keepdim=True)
        if sr != self.sample_rate:
            wav = torchaudio.functional.resample(wav, sr, self.sample_rate)
        wav = wav.squeeze(0)  # (N,)

        n = wav.shape[0]
        if n >= self.target_samples:
            if self.is_train:
                start = random.randint(0, n - self.target_samples)
            else:
                start = (n - self.target_samples) // 2
            wav = wav[start : start + self.target_samples]
        else:
            pad = self.target_samples - n
            wav = torch.nn.functional.pad(wav, (0, pad))

        if not self.is_train and self.degradation == "audio_noise":
            rng = np.random.default_rng(self.seed + idx)
            noise = torch.from_numpy(rng.normal(0.0, 0.03, size=wav.shape).astype(np.float32))
            wav = torch.clamp(wav + noise, -1.0, 1.0)

        mel = self.amp_to_db(self.mel_spec(wav.unsqueeze(0)))  # (1, 64, T_mel)
        mel = (mel - mel.mean()) / (mel.std() + 1e-6)
        return wav, mel, True

    def __getitem__(self, idx: int) -> Dict[str, object]:
        row = self.df.iloc[idx]
        frames = self._load_frames(row["frame_dir"], idx)
        wav, mel, has_audio = self._load_audio(row.get("wav_path", ""), bool(row["has_audio"]), idx)

        video_label = int(row["video_label"]) if not pd.isna(row["video_label"]) else int(row["label"])
        audio_label = int(row["audio_label"]) if not pd.isna(row["audio_label"]) else -1

        return {
            "clip_id": Path(row["frame_dir"]).name,
            "dataset": str(row["dataset"]),
            "category": str(row["category"]),
            "method": str(row["method"]),
            "frames": frames,                                      # (16, 3, 224, 224)
            "wav": wav,                                            # (64000,)
            "mel": mel,                                            # (1, 64, 401)
            "has_audio": torch.tensor(has_audio, dtype=torch.bool),
            "label": torch.tensor(int(row["label"]), dtype=torch.float32),
            "video_label": torch.tensor(video_label, dtype=torch.float32),
            "audio_label": torch.tensor(audio_label, dtype=torch.float32),
        }


def make_balanced_sampler(dataset: DeepfakeMultimodalDataset) -> WeightedRandomSampler:
    """Balances minority Real vs majority Fake clips dynamically per epoch."""
    labels = dataset.df["label"].astype(int).values
    class_counts = np.bincount(labels)
    class_weights = 1.0 / np.maximum(class_counts, 1)
    sample_weights = class_weights[labels]
    return WeightedRandomSampler(
        weights=torch.from_numpy(sample_weights).double(),
        num_samples=len(labels),
        replacement=True,
    )


def compute_pos_weight(dataset: DeepfakeMultimodalDataset) -> torch.Tensor:
    labels = dataset.df["label"].astype(int).values
    n_neg = max(int((labels == 0).sum()), 1)
    n_pos = max(int((labels == 1).sum()), 1)
    return torch.tensor([n_neg / n_pos], dtype=torch.float32)


def build_dataloader(
    csv_paths: List[str],
    split: str,
    batch_size: int = 16,
    num_workers: int = 2,
    balanced_train: bool = True,
    degradation: str = "none",
    root_dir: str = ".",
) -> DataLoader:
    ds = DeepfakeMultimodalDataset(
        csv_paths=csv_paths,
        split=split,
        root_dir=root_dir,
        degradation=degradation,
    )
    if split == "train" and balanced_train:
        sampler = make_balanced_sampler(ds)
        return DataLoader(
            ds,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=True,
        )
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
