import os
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
import numpy as np
import pandas as pd
import soundfile as sf
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict

MODEL_PATH = "configs/blaze_face_short_range.tflite"
OUT_ROOT = Path("processed_data")
N_FRAMES = 16
IMG_SIZE = 224
MARGIN = 1.3
TARGET_SR = 16000
TARGET_RMS_DB = -23.0
DITHER_RMS_DB = -55.0

def expand_square_crop(img: np.ndarray, bbox, margin: float = 1.3) -> np.ndarray:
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

def center_square_crop(img: np.ndarray) -> np.ndarray:
    h, w, _ = img.shape
    side = min(h, w)
    y1 = (h - side) // 2
    x1 = (w - side) // 2
    return cv2.resize(img[y1:y1 + side, x1:x1 + side], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)

def extract_normalized_audio(video_path: str, wav_out: Path, max_dur: float, seed: int):
    cmd = [
        "ffmpeg", "-v", "error", "-i", video_path,
        "-t", f"{max_dur:.3f}",
        "-vn", "-ac", "1", "-ar", str(TARGET_SR),
        "-f", "f32le", "pipe:1"
    ]
    res = subprocess.run(cmd, capture_output=True)
    y = np.frombuffer(res.stdout, dtype=np.float32).copy()
    if len(y) == 0:
        return

    # 1. Normalize RMS loudness to -23 dBFS
    cur_rms = np.sqrt(np.mean(y ** 2)) + 1e-9
    target_rms = 10.0 ** (TARGET_RMS_DB / 20.0)
    y = y * (target_rms / cur_rms)

    # 2. Add subtle background dithering (-55 dBFS) to erase digital-zero RTVC silence shortcut
    rng = np.random.default_rng(seed)
    dither_std = 10.0 ** (DITHER_RMS_DB / 20.0)
    y = y + rng.normal(0.0, dither_std, size=y.shape).astype(np.float32)

    # 3. Soft peak clip to [-0.99, 0.99]
    y = np.clip(y, -0.99, 0.99)
    wav_out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(wav_out), y, TARGET_SR, subtype="PCM_16")

def process_single_clip(row_dict: dict) -> dict:
    idx = row_dict["row_idx"]
    dataset = row_dict["dataset"]
    split = row_dict["split"]
    path = row_dict["path"]
    has_audio = bool(row_dict["has_audio"])

    # Effective synchronized duration
    v_dur = float(row_dict["duration"])
    a_dur = float(row_dict["audio_duration"]) if pd.notna(row_dict["audio_duration"]) else v_dur
    eff_dur = min(v_dur, a_dur) if has_audio else v_dur

    clip_id = f"{idx:05d}_{Path(path).stem}"
    frame_dir = OUT_ROOT / dataset / split / "frames" / clip_id
    wav_path = OUT_ROOT / dataset / split / "audio" / f"{clip_id}.wav"

    # Skip if already processed (allows resuming safely)
    existing_frames = list(frame_dir.glob("*.jpg")) if frame_dir.exists() else []
    if len(existing_frames) < N_FRAMES:
        frame_dir.mkdir(parents=True, exist_ok=True)
        base_opts = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
        opts = vision.FaceDetectorOptions(base_options=base_opts, min_detection_confidence=0.5)

        cap = cv2.VideoCapture(path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        usable_frames = min(total_frames, max(1, int(eff_dur * fps)))

        with vision.FaceDetector.create_from_options(opts) as detector:
            last_bbox = None
            for i in range(N_FRAMES):
                frame_idx = int(usable_frames * (i + 0.5) / N_FRAMES)
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ok, bgr = cap.read()
                if not ok:
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                det = detector.detect(mp_img)
                if det.detections:
                    last_bbox = det.detections[0].bounding_box

                if last_bbox is not None:
                    crop_rgb = expand_square_crop(rgb, last_bbox, margin=MARGIN)
                else:
                    crop_rgb = center_square_crop(rgb)

                out_jpg = frame_dir / f"frame_{i:02d}.jpg"
                cv2.imwrite(str(out_jpg), cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
        cap.release()

    if has_audio and not wav_path.exists():
        extract_normalized_audio(path, wav_path, max_dur=eff_dur, seed=idx)

    row_dict["frame_dir"] = str(frame_dir).replace("\\", "/")
    row_dict["wav_path"] = str(wav_path).replace("\\", "/") if has_audio else ""
    return row_dict

def run_preprocessing(split_csv: str, out_csv: str, workers: int = 8):
    df = pd.read_csv(split_csv, dtype={"source_id": str, "target_id": str})
    df["row_idx"] = np.arange(len(df))
    records = df.to_dict(orient="records")
    print(f"\nPreprocessing {len(records)} clips from {split_csv} with {workers} workers...")

    with ProcessPoolExecutor(max_workers=workers) as ex:
        processed = list(ex.map(process_single_clip, records, chunksize=16))

    out_df = pd.DataFrame(processed).drop(columns=["row_idx"])
    out_df.to_csv(out_csv, index=False)
    print(f"Saved preprocessed manifest -> {out_csv}")
    return out_df

def verify_post_preprocessing_shortcuts(df: pd.DataFrame, target_col: str, name: str):
    sampled = pd.concat(
        [g.sample(n=min(300, len(g)), random_state=42) for _, g in df.groupby(target_col)],
        ignore_index=True
    )
    rows = []
    for _, r in sampled.iterrows():
        imgs = sorted(Path(r["frame_dir"]).glob("*.jpg"))
        if len(imgs) < 2:
            continue
        grays = [cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for p in imgs[:5]]
        rows.append({
            "source_id": str(r["source_id"]),
            "target": int(r[target_col]),
            "mean_luma": np.mean([g.mean() for g in grays]),
            "laplacian_var": np.mean([cv2.Laplacian(g, cv2.CV_64F).var() for g in grays]),
            "frame_diff": np.mean([np.abs(grays[i].astype(float) - grays[i-1].astype(float)).mean() for i in range(1, len(grays))]),
            "crop_bytes": sum(p.stat().st_size for p in imgs[:5]),
        })
    aud_df = pd.DataFrame(rows)
    feats = ["mean_luma", "laplacian_var", "frame_diff", "crop_bytes"]
    preds = cross_val_predict(
        GradientBoostingClassifier(random_state=42),
        aud_df[feats], aud_df["target"],
        groups=aud_df["source_id"], cv=GroupKFold(5), method="predict_proba"
    )[:, 1]
    print(f"[Post-Preprocess Audit] {name} ({target_col}) Shortcut AUC = {roc_auc_score(aud_df['target'], preds):.4f}")

if __name__ == "__main__":
    fav_proc = run_preprocessing("configs/fakeavceleb_splits.csv", "configs/fakeavceleb_processed.csv", workers=8)
    ff_proc = run_preprocessing("configs/ffpp_splits.csv", "configs/ffpp_processed.csv", workers=8)

    verify_post_preprocessing_shortcuts(fav_proc, "video_label", "FakeAVCeleb")
    verify_post_preprocessing_shortcuts(ff_proc, "label", "FF++_c23")