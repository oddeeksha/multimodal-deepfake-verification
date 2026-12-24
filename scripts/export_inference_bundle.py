"""
Collect the four trained checkpoints + the validation-tuned threshold into one small folder
(`models/`) that the web app can load. Run this once, wherever your training outputs live
(Colab / Google Drive), then commit the resulting `models/` folder.

If you trained with the default Google Drive folders (the ones day4/day5 use), no arguments are needed:

    python scripts/export_inference_bundle.py

Otherwise point it at your folders:

    python scripts/export_inference_bundle.py --base_dir <.../baselines> --emo_dir <.../emotion> \
        --fusion_dir <.../fusion> --out models

What it copies (same layout as scripts/day5_robustness.py):
    {base_dir}/vis_all/best_model.pt            -> models/vis_all.pt
    {base_dir}/aud_FakeAVCeleb/best_model.pt    -> models/aud_FakeAVCeleb.pt
    {emo_dir}/emotion_all/best_model.pt         -> models/emotion_all.pt
    {fusion_dir}/best_fusion_model.pt           -> models/best_fusion_model.pt
    {fusion_dir}/fusion_all/metrics_val.csv     -> threshold written to models/inference_config.json

Every file is loaded (strict) into the real model class before anything is written, so a mismatch
between a checkpoint and the model definition is caught here and not on the live site.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.inference import BUNDLE_FILES, MC_PASSES  # noqa: E402
from src.models_emotion import TemporalCrossModalEmotionNet  # noqa: E402
from src.models_fusion import ReliabilityAwareFusionNet  # noqa: E402
from src.models_unimodal import UnimodalForensicClassifier  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    root = "/content/drive/MyDrive/deepfake_capstone/results"      # same defaults as day4 / day5
    ap.add_argument("--base_dir", default=f"{root}/baselines")
    ap.add_argument("--emo_dir", default=f"{root}/emotion")
    ap.add_argument("--fusion_dir", default=f"{root}/fusion")
    ap.add_argument("--out", default="models")
    ap.add_argument("--threshold", type=float, default=None,
                    help="Override; by default it is read from fusion_all/metrics_val.csv")
    args = ap.parse_args()

    base, emo, fus = Path(args.base_dir), Path(args.emo_dir), Path(args.fusion_dir)
    sources = {
        "vis": (base / "vis_all" / "best_model.pt", lambda: UnimodalForensicClassifier(in_dim=1280)),
        "aud": (base / "aud_FakeAVCeleb" / "best_model.pt", lambda: UnimodalForensicClassifier(in_dim=768)),
        "emo": (emo / "emotion_all" / "best_model.pt",
                lambda: TemporalCrossModalEmotionNet(vis_emo_dim=1024, aud_emo_dim=768)),
        "fusion": (fus / "best_fusion_model.pt", lambda: ReliabilityAwareFusionNet(emb_dim=256)),
    }

    missing = [str(p) for p, _ in sources.values() if not p.exists()]
    if missing:
        sys.exit("Missing checkpoint(s):\n  " + "\n  ".join(missing))

    for key, (path, make) in sources.items():
        state = torch.load(path, map_location="cpu", weights_only=True)
        make().load_state_dict(state)            # strict
        print(f"  ok  {key:6s} {path}")

    if args.threshold is not None:
        thr = args.threshold
    else:
        val_csv = fus / "fusion_all" / "metrics_val.csv"
        if not val_csv.exists():
            sys.exit(f"{val_csv} not found; pass --threshold explicitly.")
        thr = float(pd.read_csv(val_csv)["threshold"].iloc[0])
    if not (0.0 < thr < 1.0):
        sys.exit(f"Threshold {thr} is not in (0, 1).")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for key, (path, _) in sources.items():
        dst = out / BUNDLE_FILES[key]
        shutil.copyfile(path, dst)
        mb = dst.stat().st_size / 1e6
        print(f"  wrote {dst}  ({mb:.1f} MB)" + ("   <-- GitHub rejects files over 100 MB" if mb > 95 else ""))

    cfg = {"threshold": thr, "mc_passes": MC_PASSES, "n_frames": 16, "audio_sec": 4.0}
    (out / BUNDLE_FILES["config"]).write_text(json.dumps(cfg, indent=2))
    print(f"  wrote {out / BUNDLE_FILES['config']}  (threshold = {thr:.4f})")
    print("\nDone. Commit the `models/` folder.")


if __name__ == "__main__":
    main()
