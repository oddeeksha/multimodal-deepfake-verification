# models/ — trained weights used by the "Upload & Analyse a Video" page

Created by `scripts/export_inference_bundle.py` (run it where your training outputs live, then commit this folder).

| File | What it is | Source in the training outputs |
|---|---|---|
| `vis_all.pt` | visual stream head | `baselines/vis_all/best_model.pt` |
| `aud_FakeAVCeleb.pt` | audio stream head | `baselines/aud_FakeAVCeleb/best_model.pt` |
| `emotion_all.pt` | emotion stream head | `emotion/emotion_all/best_model.pt` |
| `best_fusion_model.pt` | reliability-aware fusion network | `fusion/best_fusion_model.pt` |
| `inference_config.json` | decision threshold (tuned on validation) and MC-dropout passes | `fusion/fusion_all/metrics_val.csv` |

These are only the small trained heads (a few MB each). The four frozen feature extractors
(EfficientNet-B0, Wav2Vec2-base, the Swin emotion model, the speech-emotion Wav2Vec2) are downloaded
from their public hosts the first time the page is used.

`.gitignore` ignores `*.pt` everywhere else in the repo; `models/*.pt` is explicitly allowed.
