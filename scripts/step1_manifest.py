import json
import re
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import pandas as pd

SCHEMA_COLS = [
    "dataset", "path", "label", "video_label", "audio_label", "category",
    "method", "source_id", "target_id", "race", "gender", "width", "height",
    "fps", "duration", "video_codec", "video_bitrate", "file_size",
    "has_audio", "audio_codec", "sample_rate", "channels", "audio_duration"
]

def probe_media(filepath: str) -> dict:
    p = Path(filepath)
    base = {"path": filepath, "file_size": p.stat().st_size if p.exists() else 0}
    cmd = [
        "ffprobe", "-v", "quiet", "-print_format", "json",
        "-show_format", "-show_streams", filepath
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        meta = json.loads(res.stdout)
    except Exception:
        return base

    v_stream = next((s for s in meta.get("streams", []) if s["codec_type"] == "video"), {})
    a_stream = next((s for s in meta.get("streams", []) if s["codec_type"] == "audio"), {})
    fmt = meta.get("format", {})

    fps_raw = v_stream.get("r_frame_rate", "0/1")
    num, den = map(float, fps_raw.split("/")) if "/" in fps_raw else (float(fps_raw), 1.0)
    fps = round(num / den, 4) if den else 0.0

    base.update({
        "width": int(v_stream.get("width", 0)),
        "height": int(v_stream.get("height", 0)),
        "fps": fps,
        "duration": float(v_stream.get("duration") or fmt.get("duration") or 0.0),
        "video_codec": v_stream.get("codec_name"),
        "video_bitrate": int(v_stream.get("bit_rate") or fmt.get("bit_rate") or 0),
        "has_audio": bool(a_stream),
        "audio_codec": a_stream.get("codec_name"),
        "sample_rate": int(a_stream.get("sample_rate", 0)) if a_stream else None,
        "channels": int(a_stream.get("channels", 0)) if a_stream else None,
        "audio_duration": float(a_stream.get("duration", 0.0)) if a_stream else None,
    })
    return base

def enrich_with_ffprobe(df: pd.DataFrame, workers: int = 8) -> pd.DataFrame:
    paths = df["path"].tolist()
    print(f"Probing {len(paths)} files with {workers} workers...")
    with ProcessPoolExecutor(max_workers=workers) as ex:
        probed = list(ex.map(probe_media, paths))
    meta_df = pd.DataFrame(probed)
    merged = df.merge(meta_df, on="path", how="left")
    for col in SCHEMA_COLS:
        if col not in merged.columns:
            merged[col] = None
    return merged[SCHEMA_COLS]

def build_fakeavceleb() -> pd.DataFrame:
    root = Path("data/FakeAVCeleb_v1.2")
    raw = pd.read_csv(root / "meta_data.csv")
    # Handle the trailing unnamed directory column
    dir_col = raw.columns[-1]
    rel_dir = raw[dir_col].astype(str).str.replace(r"^FakeAVCeleb/", "", regex=True)
    raw["full_path"] = [str(root / d / f).replace("\\", "/") for d, f in zip(rel_dir, raw["path"])]

    before = len(raw)
    raw = raw.drop_duplicates(subset=["full_path"]).copy()
    print(f"FakeAVCeleb: {before} rows -> {len(raw)} after removing {before - len(raw)} duplicate paths.")

    cat = raw["type"].astype(str)
    df = pd.DataFrame({
        "dataset": "FakeAVCeleb",
        "path": raw["full_path"],
        "label": (cat != "RealVideo-RealAudio").astype(int),
        "video_label": cat.str.startswith("FakeVideo").astype(int),
        "audio_label": cat.str.endswith("FakeAudio").astype(int),
        "category": cat,
        "method": raw["method"],
        "source_id": raw["source"],
        "target_id": raw["target1"].replace("-", None),
        "race": raw["race"],
        "gender": raw["gender"],
    })
    return enrich_with_ffprobe(df)

def build_ffpp() -> pd.DataFrame:
    root = Path("data/FaceForensics++_C23")
    # Standard 4 manipulation methods + original (excludes DeepFakeDetection & FaceShifter)
    keep_folders = {"original", "Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"}
    rows = []
    for folder in sorted(keep_folders):
        for p in sorted((root / folder).glob("*.mp4")):
            is_real = (folder == "original")
            ids = re.findall(r"\d{3}", p.stem)
            rows.append({
                "dataset": "FF++_c23",
                "path": str(p).replace("\\", "/"),
                "label": 0 if is_real else 1,
                "video_label": 0 if is_real else 1,
                "audio_label": None,
                "category": "real" if is_real else "fake",
                "method": folder,
                "source_id": ids[0] if len(ids) > 0 else None,
                "target_id": ids[1] if len(ids) > 1 else None,
                "race": None,
                "gender": None,
            })
    df = pd.DataFrame(rows)
    print(f"FF++ c23: collected {len(df)} videos across {sorted(keep_folders)}.")
    return enrich_with_ffprobe(df)

if __name__ == "__main__":
    fav = build_fakeavceleb()
    fav.to_csv("results/eda/manifest_fakeavceleb.csv", index=False)

    ff = build_ffpp()
    ff.to_csv("results/eda/manifest_ffpp.csv", index=False)
    print("Saved manifests to results/eda/")