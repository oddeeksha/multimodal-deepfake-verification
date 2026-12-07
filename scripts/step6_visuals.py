import urllib.request
from pathlib import Path
import cv2
import matplotlib.pyplot as plt
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
import numpy as np
import pandas as pd

MODEL_PATH = Path("configs/blaze_face_short_range.tflite")
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite"

def ensure_model():
    if not MODEL_PATH.exists():
        print("Downloading BlazeFace detector model (~230 KB)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

def extract_frames(path: str, n: int = 4) -> list:
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out = []
    if total <= 0:
        cap.release()
        return out
    for i in range(n):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(total * (i + 0.5) / n))
        ok, frame = cap.read()
        if ok:
            out.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    return out

def save_visual_grids(df: pd.DataFrame, group_col: str, prefix: str, n_videos: int = 8, n_frames: int = 4):
    for grp in sorted(df[group_col].unique()):
        sub = df[df[group_col] == grp].sample(n=min(n_videos, len(df[df[group_col] == grp])), random_state=42)
        fig, axes = plt.subplots(len(sub), n_frames, figsize=(3 * n_frames, 2.6 * len(sub)))
        if len(sub) == 1:
            axes = np.expand_dims(axes, axis=0)
        for row_idx, (_, r) in enumerate(sub.iterrows()):
            frames = extract_frames(r["path"], n=n_frames)
            for col_idx in range(n_frames):
                ax = axes[row_idx, col_idx]
                if col_idx < len(frames):
                    ax.imshow(frames[col_idx])
                ax.axis("off")
                if col_idx == 0:
                    ax.set_title(f"{r['source_id']} ({r['width']}x{r['height']})", fontsize=8, loc="left")
        plt.suptitle(f"{prefix} — {grp}", fontsize=12)
        plt.tight_layout()
        safe_grp = str(grp).replace("/", "_").replace(" ", "_")
        plt.savefig(f"results/eda/figures/{prefix}_grid_{safe_grp}.png", dpi=130)
        plt.close()

def run_face_detection_audit(df: pd.DataFrame, group_col: str, dataset_name: str, n_videos: int = 200) -> pd.DataFrame:
    ensure_model()
    base_options = mp_python.BaseOptions(model_asset_path=str(MODEL_PATH))
    options = vision.FaceDetectorOptions(base_options=base_options, min_detection_confidence=0.5)
    records = []

    with vision.FaceDetector.create_from_options(options) as detector:
        for grp in sorted(df[group_col].unique()):
            sub = df[df[group_col] == grp]
            sampled = sub.sample(n=min(n_videos, len(sub)), random_state=42)
            total_frames = 0
            detected_frames = 0
            area_ratios = []

            for path in sampled["path"]:
                for rgb in extract_frames(path, n=5):
                    total_frames += 1
                    h, w, _ = rgb.shape
                    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                    res = detector.detect(mp_img)
                    if res.detections:
                        detected_frames += 1
                        bbox = res.detections[0].bounding_box
                        area = max(0, bbox.width) * max(0, bbox.height) / max(w * h, 1)
                        area_ratios.append(area)

            records.append({
                "dataset": dataset_name,
                "group": grp,
                "videos_sampled": len(sampled),
                "frames_checked": total_frames,
                "detection_rate_pct": round(detected_frames / max(total_frames, 1) * 100, 2),
                "mean_face_area_pct": round(float(np.mean(area_ratios)) * 100, 2) if area_ratios else 0.0,
                "median_face_area_pct": round(float(np.median(area_ratios)) * 100, 2) if area_ratios else 0.0,
            })

    out_df = pd.DataFrame(records)
    print(f"\n[{dataset_name}] MediaPipe Face Detection Audit:")
    print(out_df.to_string(index=False))
    return out_df

if __name__ == "__main__":
    fav = pd.read_csv("results/eda/manifest_fakeavceleb_clean.csv")
    ff = pd.read_csv("results/eda/manifest_ffpp_clean.csv")

    print("=" * 60)
    print("STEP 6: VISUAL GRIDS & FACE DETECTION BIAS AUDIT")
    print("=" * 60)

    fav_fd = run_face_detection_audit(fav, group_col="category", dataset_name="FakeAVCeleb", n_videos=200)
    ff_fd = run_face_detection_audit(ff, group_col="method", dataset_name="FF++_c23", n_videos=200)

    pd.concat([fav_fd, ff_fd], ignore_index=True).to_csv("results/eda/face_detection_audit.csv", index=False)
    print("\nSaved face detection audit -> results/eda/face_detection_audit.csv")