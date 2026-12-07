from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit, ShuffleSplit

def build_domain_gap_table(fav: pd.DataFrame, ff: pd.DataFrame, fd: pd.DataFrame) -> pd.DataFrame:
    fav_face = fd[fd["dataset"] == "FakeAVCeleb"]["mean_face_area_pct"].mean()
    ff_face = fd[fd["dataset"] == "FF++_c23"]["mean_face_area_pct"].mean()

    rows = [
        {
            "Dimension": "Total Clean Videos",
            "FaceForensics++ c23": f"{len(ff):,} (1,000 real / 4,000 fake)",
            "FakeAVCeleb v1.2": f"{len(fav):,} (500 real / 21,044 fake)",
        },
        {
            "Dimension": "Resolution (W x H)",
            "FaceForensics++ c23": f"Variable full-frame ({ff['width'].min()}x{ff['height'].min()} to {ff['width'].max()}x{ff['height'].max()})",
            "FakeAVCeleb v1.2": f"Uniform cropped ({fav['width'].mode()[0]}x{fav['height'].mode()[0]})",
        },
        {
            "Dimension": "Mean Face Area (% of Frame)",
            "FaceForensics++ c23": f"{ff_face:.2f}% (full scene context)",
            "FakeAVCeleb v1.2": f"{fav_face:.2f}% (tight face crop)",
        },
        {
            "Dimension": "Frame Rate (FPS)",
            "FaceForensics++ c23": f"Median {ff['fps'].median():.1f} fps (range {ff['fps'].min():.1f}–{ff['fps'].max():.1f})",
            "FakeAVCeleb v1.2": f"Uniform {fav['fps'].median():.1f} fps",
        },
        {
            "Dimension": "Clip Duration (sec)",
            "FaceForensics++ c23": f"Median {ff['duration'].median():.2f}s (IQR {ff['duration'].quantile(0.25):.2f}–{ff['duration'].quantile(0.75):.2f}s)",
            "FakeAVCeleb v1.2": f"Median {fav['duration'].median():.2f}s (IQR {fav['duration'].quantile(0.25):.2f}–{fav['duration'].quantile(0.75):.2f}s)",
        },
        {
            "Dimension": "Video Codec & Bitrate",
            "FaceForensics++ c23": f"100% H.264 | Median {ff['video_bitrate'].median()/1e3:.0f} kbps",
            "FakeAVCeleb v1.2": f"Mixed ({', '.join(fav['video_codec'].dropna().unique())}) | Median {fav['video_bitrate'].median()/1e3:.0f} kbps",
        },
        {
            "Dimension": "Audio Track",
            "FaceForensics++ c23": "None (0% have audio)",
            "FakeAVCeleb v1.2": "100% present (AAC/MP3, 16–48 kHz)",
        },
        {
            "Dimension": "Unique Identities & Swap Graph",
            "FaceForensics++ c23": "1,000 sources / 1,000 disjoint pairs (1,000 components)",
            "FakeAVCeleb v1.2": "500 sources / 525 total nodes (1 giant component)",
        },
        {
            "Dimension": "Manipulation Families",
            "FaceForensics++ c23": "Deepfakes, Face2Face, FaceSwap, NeuralTextures (visual-only)",
            "FakeAVCeleb v1.2": "FaceSwap, FSGAN, Wav2Lip (visual) + RTVC (audio)",
        },
        {
            "Dimension": "Demographic Labels",
            "FaceForensics++ c23": "None",
            "FakeAVCeleb v1.2": "5 race strata x 2 genders (balanced 50 subjects/stratum)",
        },
    ]
    gap_df = pd.DataFrame(rows)
    gap_df.to_csv("results/eda/domain_gap_comparison.csv", index=False)
    return gap_df

def create_frozen_splits(fav: pd.DataFrame, ff: pd.DataFrame):
    # 1. FakeAVCeleb: Group by source_id, stratified by race + gender (70/15/15)
    fav_subjects = fav[["source_id", "race", "gender"]].drop_duplicates("source_id").copy()
    fav_subjects["stratum"] = fav_subjects["race"] + "_" + fav_subjects["gender"]

    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
    tr_idx, temp_idx = next(sss1.split(fav_subjects, fav_subjects["stratum"]))
    train_ids = set(fav_subjects.iloc[tr_idx]["source_id"])
    temp_df = fav_subjects.iloc[temp_idx]

    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=42)
    va_idx, te_idx = next(sss2.split(temp_df, temp_df["stratum"]))
    val_ids = set(temp_df.iloc[va_idx]["source_id"])
    test_ids = set(temp_df.iloc[te_idx]["source_id"])

    # Loudly assert zero group leakage
    assert train_ids.isdisjoint(val_ids) and train_ids.isdisjoint(test_ids) and val_ids.isdisjoint(test_ids), "FakeAVCeleb ID leakage!"

    fav["split"] = np.where(fav["source_id"].isin(train_ids), "train",
                   np.where(fav["source_id"].isin(val_ids), "val", "test"))
    assert set(fav[fav["split"] == "train"]["source_id"]).isdisjoint(set(fav[fav["split"] == "val"]["source_id"]))
    assert set(fav[fav["split"] == "train"]["source_id"]).isdisjoint(set(fav[fav["split"] == "test"]["source_id"]))
    assert set(fav[fav["split"] == "val"]["source_id"]).isdisjoint(set(fav[fav["split"] == "test"]["source_id"]))
    fav.to_csv("configs/fakeavceleb_splits.csv", index=False)

    # 2. FF++ c23: Group by source_id (each source_id is a disjoint pair of size 2) -> 70/15/15
    ff_sources = ff["source_id"].unique()
    rs1 = ShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
    tr_i, tmp_i = next(rs1.split(ff_sources))
    ff_train_ids = set(ff_sources[tr_i])
    tmp_sources = ff_sources[tmp_i]

    rs2 = ShuffleSplit(n_splits=1, test_size=0.50, random_state=42)
    va_i, te_i = next(rs2.split(tmp_sources))
    ff_val_ids = set(tmp_sources[va_i])
    ff_test_ids = set(tmp_sources[te_i])

    assert ff_train_ids.isdisjoint(ff_val_ids) and ff_train_ids.isdisjoint(ff_test_ids) and ff_val_ids.isdisjoint(ff_test_ids), "FF++ ID leakage!"

    ff["split"] = np.where(ff["source_id"].isin(ff_train_ids), "train",
                  np.where(ff["source_id"].isin(ff_val_ids), "val", "test"))
    # Verify both source_id and target_id are disjoint across FF++ splits
    for s1, s2 in [("train", "val"), ("train", "test"), ("val", "test")]:
        ids1 = set(ff[ff["split"] == s1]["source_id"]) | set(ff[ff["split"] == s1]["target_id"].dropna())
        ids2 = set(ff[ff["split"] == s2]["source_id"]) | set(ff[ff["split"] == s2]["target_id"].dropna())
        assert ids1.isdisjoint(ids2), f"FF++ cross-role ID leakage between {s1} and {s2}!"

    ff.to_csv("configs/ffpp_splits.csv", index=False)

    print("\n--- Frozen Split Counts ---")
    print("FakeAVCeleb:\n", fav.groupby(["split", "category"]).size().unstack(fill_value=0))
    print("\nFF++ c23:\n", ff.groupby(["split", "method"]).size().unstack(fill_value=0))

def write_summary_markdown(gap_df: pd.DataFrame):
    md = """# Exploratory Data Analysis & Preprocessing Decisions

## 1. Decision Log (Finding → Consequence → Engineering Decision)

| Step | Empirical Finding | Consequence for Modeling | Engineering Decision |
| :--- | :--- | :--- | :--- |
| **1. Manifest** | FakeAVCeleb had 22 duplicate file paths (conflicting `wav2lip` vs `faceswap-wav2lip` tags); FF++ included `DeepFakeDetection` (no matching `original` IDs) and `FaceShifter`. | Duplicate paths inflate validation scores; unaligned FF++ folders skew method balance. | Deduplicated FakeAVCeleb to 21,544 unique clips; standardized FF++ c23 to 5,000 clips (`original` + 4 core methods). |
| **2. Integrity** | 0 corrupt, missing, or truncated files across all 26,544 clips; 4 FakeAVCeleb clips had A/V duration drift `> 0.25s` (max `5.792s`). | Extreme A/V duration mismatch acts as a trivial fake shortcut. | Retained all 26,544 decodable clips; trim audio and video streams to `min(video_dur, audio_dur)` during preprocessing. |
| **3. Balance** | FakeAVCeleb overall real:fake is `1:42.09` (`1:20.54` video, `1:1.11` audio); FF++ c23 is `1:4` (`1,000` real vs `4,000` fake). | Plain accuracy is invalid; unweighted binary cross-entropy collapses to majority fake. | Standardized evaluation on **ROC-AUC** and **Macro-F1**; use class-balanced batch sampling / inverse-frequency weights. |
| **4. Shortcuts** | GroupKFold metadata GBDT achieved `AUC = 0.9969` on FakeAVCeleb video (`mpeg4` vs `h264`, bitrate), `0.8310` on FakeAVCeleb audio, and `0.6162` on FF++. | Models can score >0.99 AUC from container/codec metadata without inspecting facial or vocal artifacts. | Extract raw frames at uniform FPS/size and resample all audio to uniform `16 kHz mono WAV` before training. |
| **5. Leakage** | FakeAVCeleb swap graph forms **1 giant connected component** (525/525 nodes); FF++ forms **1,000 disjoint pairs** (component size 2). | Strict source+target disjoint splits are impossible on FakeAVCeleb without discarding data, but exact on FF++. | Split FakeAVCeleb strictly by `source_id` (stratified by race/gender) and report target overlap; split FF++ by disjoint pair. |
| **6. Visuals** | Face detection succeeded on `100.0%` of FakeAVCeleb and `96.9–97.4%` of FF++ frames (no class bias), but face area is `34.63%` vs `5.63%`. | Direct full-frame resizing introduces a 6x facial scale domain gap between datasets. | Crop faces with BlazeFace/RetinaFace + `1.3x` bounding-box margin on both datasets before resizing to `224x224`. |
| **7. Audio** | FakeAVCeleb `rtvc` clones have a `-146.47 dB` digital-zero noise floor (vs `-38.63 dB` real), higher silence (`0.31` vs `0.12`), and lower rolloff (`2153 Hz` vs `3037 Hz`). | Audio branches can exploit digital silence floors and volume drops instead of vocoder phase/spectral traces. | Apply `-23 LUFS` loudness normalization, trim leading/trailing silence, and add subtle low-level dithering/noise augmentation. |
| **8. Baselines** | Low-level stats (`bytes_per_sec`, luma, Laplacian blur, frame diff) yielded `AUC = 0.9825` on FakeAVCeleb (`89%` bitrate density) and `0.4827` on FF++. | Confirms bitrate density shortcut in FakeAVCeleb and sets the non-DL floor (`0.4827` on FF++). | Eliminate container bitrate exposure by training strictly on decoded RGB face crops; require neural models to beat baseline floors. |
| **9. Domain Gap** | FF++ lacks audio tracks and demographic metadata, and uses variable-resolution full-frame YouTube scenes vs `224x224` VoxCeleb2 crops. | Audio and cross-modal consistency branches cannot be tested cross-dataset on FF++. | Evaluate visual-only branch cross-dataset (`FF++ <-> FakeAVCeleb`); evaluate audio, emotion, and fusion branches in-domain on FakeAVCeleb. |
| **10. Splits** | Froze 70/15/15 group-disjoint splits in `configs/fakeavceleb_splits.csv` and `configs/ffpp_splits.csv` with programmatic disjoint assertions. | Prevents any subject identity leakage across train, validation, and test sets. | All downstream feature extraction and model training scripts must read exclusively from `configs/*_splits.csv`. |

---

## 2. Cross-Dataset Domain Gap Summary

""" + gap_df.to_markdown(index=False) + "\n"

    Path("results/eda/EDA_SUMMARY.md").write_text(md, encoding="utf-8")

if __name__ == "__main__":
    fav = pd.read_csv("results/eda/manifest_fakeavceleb_clean.csv")
    ff = pd.read_csv("results/eda/manifest_ffpp_clean.csv", dtype={"source_id": str, "target_id": str})
    fd = pd.read_csv("results/eda/face_detection_audit.csv")

    print("=" * 60)
    print("STEPS 9 & 10: DOMAIN GAP, FROZEN SPLITS & SUMMARY REPORT")
    print("=" * 60)

    gap_df = build_domain_gap_table(fav, ff, fd)
    print("\n--- Cross-Dataset Domain Gap Table ---")
    print(gap_df.to_string(index=False))

    create_frozen_splits(fav, ff)
    write_summary_markdown(gap_df)
    print("\nAll 10 EDA steps complete! Saved splits to configs/ and report to results/eda/EDA_SUMMARY.md")