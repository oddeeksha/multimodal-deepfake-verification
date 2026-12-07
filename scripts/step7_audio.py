import subprocess
import warnings
warnings.filterwarnings("ignore")

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

def load_audio_ffmpeg(path: str, sr: int = 16000) -> np.ndarray:
    """Extracts mono 16kHz float32 waveform directly from MP4 via ffmpeg."""
    cmd = [
        "ffmpeg", "-v", "error", "-i", path,
        "-vn", "-ac", "1", "-ar", str(sr),
        "-f", "f32le", "pipe:1"
    ]
    res = subprocess.run(cmd, capture_output=True)
    return np.frombuffer(res.stdout, dtype=np.float32)

def extract_audio_features(path: str) -> dict:
    sr = 16000
    y = load_audio_ffmpeg(path, sr=sr)
    if len(y) == 0:
        return {}

    rms_frames = librosa.feature.rms(y=y)[0]
    rms_db = float(20 * np.log10(np.sqrt(np.mean(y ** 2)) + 1e-9))
    silence_frac = float(np.mean(rms_frames < 0.01))
    peak_level = float(np.max(np.abs(y)))
    clipping_frac = float(np.mean(np.abs(y) >= 0.99))

    noise_floor_db = float(20 * np.log10(np.percentile(rms_frames, 10) + 1e-9))
    spec_bw = float(np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr)))
    spec_rolloff = float(np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr, roll_percent=0.85)))

    return {
        "aud_duration_16k": round(len(y) / sr, 3),
        "rms_db": round(rms_db, 2),
        "silence_frac": round(silence_frac, 4),
        "peak_level": round(peak_level, 4),
        "clipping_frac": round(clipping_frac, 6),
        "noise_floor_db": round(noise_floor_db, 2),
        "spectral_bandwidth_hz": round(spec_bw, 1),
        "spectral_rolloff_hz": round(spec_rolloff, 1),
    }

def save_spectrogram_comparison(df: pd.DataFrame):
    real_sub = df[df["category"] == "RealVideo-RealAudio"].sample(n=3, random_state=42)
    fake_sub = df[df["category"] == "RealVideo-FakeAudio"].sample(n=3, random_state=42)

    fig, axes = plt.subplots(2, 3, figsize=(14, 6))
    for idx, (_, r) in enumerate(real_sub.iterrows()):
        y = load_audio_ffmpeg(r["path"], sr=16000)
        S = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=16000), ref=np.max)
        librosa.display.specshow(S, sr=16000, x_axis="time", y_axis="mel", ax=axes[0, idx])
        axes[0, idx].set_title(f"Real Audio ({r['source_id']})", fontsize=9)

    for idx, (_, r) in enumerate(fake_sub.iterrows()):
        y = load_audio_ffmpeg(r["path"], sr=16000)
        S = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=16000), ref=np.max)
        librosa.display.specshow(S, sr=16000, x_axis="time", y_axis="mel", ax=axes[1, idx])
        axes[1, idx].set_title(f"Cloned Audio / RTVC ({r['source_id']})", fontsize=9)

    plt.tight_layout()
    plt.savefig("results/eda/figures/fav_spectrogram_real_vs_cloned.png", dpi=150)
    plt.close()

if __name__ == "__main__":
    fav = pd.read_csv("results/eda/manifest_fakeavceleb_clean.csv")
    print("=" * 60)
    print("STEP 7: FAKEAVCELEB AUDIO SIGNAL AUDIT")
    print("=" * 60)

    sampled = pd.concat(
        [g.sample(n=min(200, len(g)), random_state=42) for _, g in fav.groupby("category")],
        ignore_index=True
    )

    print(f"Extracting acoustic features on {len(sampled)} sampled clips...")
    feats = [extract_audio_features(p) for p in sampled["path"]]
    aud_df = pd.concat([sampled[["path", "category", "method", "audio_label", "source_id"]], pd.DataFrame(feats)], axis=1)
    aud_df.to_csv("results/eda/fav_audio_features_sample.csv", index=False)

    summary = aud_df.groupby(["category", "method", "audio_label"])[
        ["rms_db", "silence_frac", "peak_level", "noise_floor_db", "spectral_bandwidth_hz", "spectral_rolloff_hz"]
    ].mean().round(2).reset_index()
    summary.to_csv("results/eda/fav_audio_summary.csv", index=False)
    print("\n--- Mean Acoustic Properties by Category & Method ---")
    print(summary.to_string(index=False))

    metrics = ["rms_db", "silence_frac", "noise_floor_db", "spectral_bandwidth_hz", "spectral_rolloff_hz"]
    fig, axes = plt.subplots(len(metrics), 1, figsize=(10, 3.0 * len(metrics)))
    for ax, m in zip(axes, metrics):
        sns.boxplot(data=aud_df, x="category", y=m, ax=ax, showfliers=False)
        ax.set_title(f"FakeAVCeleb Audio: {m} by Category")
    plt.tight_layout()
    plt.savefig("results/eda/figures/fav_audio_distributions.png", dpi=150)
    plt.close()

    save_spectrogram_comparison(fav)
    print("\nSaved audio tables to results/eda/ and plots to results/eda/figures/")