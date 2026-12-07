# Exploratory Data Analysis & Preprocessing Decisions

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

| Dimension                      | FaceForensics++ c23                                          | FakeAVCeleb v1.2                                         |
|:-------------------------------|:-------------------------------------------------------------|:---------------------------------------------------------|
| Total Clean Videos             | 5,000 (1,000 real / 4,000 fake)                              | 21,544 (500 real / 21,044 fake)                          |
| Resolution (W x H)             | Variable full-frame (256x480 to 1920x1080)                   | Uniform cropped (224x224)                                |
| Mean Face Area (% of Frame)    | 5.63% (full scene context)                                   | 34.63% (tight face crop)                                 |
| Frame Rate (FPS)               | Median 25.0 fps (range 15.0–60.0)                            | Uniform 25.0 fps                                         |
| Clip Duration (sec)            | Median 15.32s (IQR 12.48–20.08s)                             | Median 4.68s (IQR 4.08–5.88s)                            |
| Video Codec & Bitrate          | 100% H.264 | Median 646 kbps                                 | Mixed (h264, mpeg4) | Median 344 kbps                    |
| Audio Track                    | None (0% have audio)                                         | 100% present (AAC/MP3, 16–48 kHz)                        |
| Unique Identities & Swap Graph | 1,000 sources / 1,000 disjoint pairs (1,000 components)      | 500 sources / 525 total nodes (1 giant component)        |
| Manipulation Families          | Deepfakes, Face2Face, FaceSwap, NeuralTextures (visual-only) | FaceSwap, FSGAN, Wav2Lip (visual) + RTVC (audio)         |
| Demographic Labels             | None                                                         | 5 race strata x 2 genders (balanced 50 subjects/stratum) |
