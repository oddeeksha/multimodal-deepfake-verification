import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

def inspect_video_stream(path: str) -> dict:
    """Runs full ffmpeg null decode + OpenCV frame count check."""
    p = Path(path)
    if not p.exists():
        return {"path": path, "exists": False, "decode_err": "missing_file", "actual_frames": 0}

    cmd = ["ffmpeg", "-v", "error", "-i", path, "-f", "null", "-"]
    res = subprocess.run(cmd, capture_output=True, text=True)
    err_lines = [line.strip() for line in res.stderr.splitlines() if line.strip()]
    decode_err = err_lines[0] if err_lines else ""

    cap = cv2.VideoCapture(path)
    actual_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.isOpened() else 0
    cap.release()

    return {
        "path": path,
        "exists": True,
        "decode_err": decode_err,
        "actual_frames": actual_frames,
    }

def process_manifest(csv_path: str, out_clean_path: str, out_err_txt: str, workers: int = 8) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    paths = df["path"].tolist()
    print(f"\nChecking {len(paths)} videos from {csv_path} with {workers} workers...")

    with ProcessPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(inspect_video_stream, paths))

    res_df = pd.DataFrame(results)
    df = df.merge(res_df, on="path", how="left")

    err_rows = df[df["decode_err"] != ""]
    with open(out_err_txt, "w", encoding="utf-8") as f:
        for _, r in err_rows.iterrows():
            f.write(f"{r['path']}: {r['decode_err']}\n")

    df["is_missing"] = ~df["exists"]
    df["is_corrupt"] = df["decode_err"] != ""
    df["is_tiny"] = df["file_size"] < 10_240
    df["expected_frames"] = df["duration"] * df["fps"]
    df["frame_drift"] = np.abs(df["actual_frames"] - df["expected_frames"])
    df["is_truncated"] = df["frame_drift"] > 2.0

    df["av_gap_sec"] = np.where(
        df["has_audio"] == True,
        np.abs(df["duration"] - df["audio_duration"].fillna(0.0)),
        np.nan
    )

    bad_mask = df["is_missing"] | df["is_corrupt"] | df["is_tiny"] | df["is_truncated"]
    anomalies = df[bad_mask | (df["av_gap_sec"] > 0.25)].copy()
    anomalies.to_csv(out_clean_path.replace("_clean.csv", "_anomalies.csv"), index=False)

    clean_df = df[~bad_mask].copy()
    clean_df.to_csv(out_clean_path, index=False)

    print(f"  Missing: {df['is_missing'].sum()} | Decode errors: {df['is_corrupt'].sum()} | "
          f"Tiny (<10KB): {df['is_tiny'].sum()} | Truncated (>2 frames drift): {df['is_truncated'].sum()}")
    if df["has_audio"].any():
        gap_gt_250ms = (df["av_gap_sec"] > 0.25).sum()
        print(f"  Audio-Video duration gap > 0.25s: {gap_gt_250ms} clips "
              f"(max gap: {df['av_gap_sec'].max():.3f}s)")
    print(f"  Saved {len(clean_df)} clean rows -> {out_clean_path}")
    return clean_df

if __name__ == "__main__":
    process_manifest(
        "results/eda/manifest_fakeavceleb.csv",
        "results/eda/manifest_fakeavceleb_clean.csv",
        "results/eda/decode_errors_fakeavceleb.txt",
        workers=8
    )
    process_manifest(
        "results/eda/manifest_ffpp.csv",
        "results/eda/manifest_ffpp_clean.csv",
        "results/eda/decode_errors_ffpp.txt",
        workers=8
    )