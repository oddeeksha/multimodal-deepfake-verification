import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import timm
import torchaudio
from transformers import AutoModel
from tqdm import tqdm

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.dataset import DeepfakeMultimodalDataset
from src.metrics import evaluate_predictions
from src.models_unimodal import UnimodalForensicClassifier
from src.models_emotion import TemporalCrossModalEmotionNet
from src.models_fusion import ReliabilityAwareFusionNet


@torch.no_grad()
def evaluate_degradation_condition(
    degradation: str,
    root_dir: str,
    base_dir: str,
    emo_dir: str,
    fusion_dir: str,
    batch_size: int = 32,
    mc_passes: int = 8,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Feature extractors
    vis_backbone = timm.create_model("efficientnet_b0", pretrained=True, num_classes=0).to(device).eval()
    aud_backbone = torchaudio.pipelines.WAV2VEC2_BASE.get_model().to(device).eval()
    vis_emo_model = timm.create_model(
        "hf-hub:Simon14142/emotion-recognition-4class-swin", pretrained=True, num_classes=0
    ).to(device).eval()
    aud_emo_model = AutoModel.from_pretrained("superb/wav2vec2-base-superb-er").to(device).eval()

    # Trained stream & fusion heads
    vis_head = UnimodalForensicClassifier(in_dim=1280).to(device)
    vis_head.load_state_dict(torch.load(f"{base_dir}/vis_all/best_model.pt", map_location=device))

    aud_head = UnimodalForensicClassifier(in_dim=768).to(device)
    aud_head.load_state_dict(torch.load(f"{base_dir}/aud_FakeAVCeleb/best_model.pt", map_location=device))

    emo_head = TemporalCrossModalEmotionNet(vis_emo_dim=1024, aud_emo_dim=768).to(device)
    emo_head.load_state_dict(torch.load(f"{emo_dir}/emotion_all/best_model.pt", map_location=device))

    fusion_head = ReliabilityAwareFusionNet(emb_dim=256).to(device)
    fusion_head.load_state_dict(torch.load(f"{fusion_dir}/best_fusion_model.pt", map_location=device))
    fusion_head.eval()

    # Use validation-calibrated threshold from clean fusion run
    clean_val = pd.read_csv(f"{fusion_dir}/fusion_all/metrics_val.csv")
    thresh = float(clean_val["threshold"].iloc[0])

    csvs = [f"{root_dir}/configs/fakeavceleb_processed.csv", f"{root_dir}/configs/ffpp_processed.csv"]
    ds = DeepfakeMultimodalDataset(csv_paths=csvs, split="test", root_dir=root_dir, degradation=degradation)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    records = []
    for batch in tqdm(loader, desc=f"Stress-testing [{degradation}]"):
        frames = batch["frames"].to(device, non_blocking=True)
        wav = batch["wav"].to(device, non_blocking=True)
        ha = batch["has_audio"].to(device, non_blocking=True)
        B, T, C, H, W = frames.shape

        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            v_feat = vis_backbone(frames.view(B * T, C, H, W)).view(B, T, -1).float()
            a_seq, _ = aud_backbone(wav)
            a_feat = F.adaptive_avg_pool1d(a_seq.transpose(1, 2), T).transpose(1, 2).float()

            ve_feat = vis_emo_model(frames.view(B * T, C, H, W)).view(B, T, -1).float()
            ae_out = aud_emo_model(wav).last_hidden_state
            ae_feat = F.adaptive_avg_pool1d(ae_out.transpose(1, 2), T).transpose(1, 2).float()

        # Deterministic embeddings
        vis_head.eval()
        aud_head.eval()
        emo_head.eval()
        v_det = vis_head(v_feat)
        a_det = aud_head(a_feat)
        e_det = emo_head(ve_feat, ae_feat, ha)
        av_sim = e_det["av_emotion_sim"].mean(dim=-1)

        # MC-Dropout passes for uncertainty-aware reliability gating
        vis_head.train()
        aud_head.train()
        emo_head.train()
        vp_mc, ap_mc, ep_mc = [], [], []
        for _ in range(mc_passes):
            vp_mc.append(torch.sigmoid(vis_head(v_feat)["logit"]))
            ap_mc.append(torch.sigmoid(aud_head(a_feat)["logit"]))
            ep_mc.append(torch.sigmoid(emo_head(ve_feat, ae_feat, ha)["logit"]))

        vp_s, ap_s, ep_s = torch.stack(vp_mc), torch.stack(ap_mc), torch.stack(ep_mc)
        vp, ap, ep = vp_s.mean(0), ap_s.mean(0), ep_s.mean(0)
        vs, as_, es = vp_s.std(0), ap_s.std(0), ep_s.std(0)

        fus = fusion_head(
            v_det["embedding"], a_det["embedding"], e_det["embedding"],
            vp, ap, ep, vs, as_, es, ha, av_sim
        )
        f_prob = torch.sigmoid(fus["logit"]).cpu().numpy()
        rw = fus["reliability_weights"].cpu().numpy()

        for i in range(B):
            has_a = bool(ha[i].item())
            naive_p = float((vp[i] + ap[i] + ep[i]) / 3.0) if has_a else float((vp[i] + ep[i]) / 2.0)
            records.append({
                "clip_id": batch["clip_id"][i],
                "dataset": batch["dataset"][i],
                "category": batch["category"][i],
                "method": batch["method"][i],
                "has_audio": has_a,
                "y_true": int(batch["label"][i].item()),
                "vis_prob": float(vp[i].item()),
                "emo_prob": float(ep[i].item()),
                "naive_prob": naive_p,
                "y_prob": float(f_prob[i]),
                "w_vis": float(rw[i, 0]),
                "w_aud": float(rw[i, 1]),
                "w_emo": float(rw[i, 2]),
            })

    df = pd.DataFrame(records)
    vis_m = evaluate_predictions(df.assign(y_prob=df["vis_prob"]), threshold=0.5)
    emo_m = evaluate_predictions(df.assign(y_prob=df["emo_prob"]), threshold=0.5)
    naive_m = evaluate_predictions(df.assign(y_prob=df["naive_prob"]), threshold=0.5)
    fus_m = evaluate_predictions(df, threshold=thresh)

    row = {
        "degradation": degradation,
        "vis_auc": vis_m["roc_auc"],
        "emo_auc": emo_m["roc_auc"],
        "naive_auc": naive_m["roc_auc"],
        "reliability_fusion_auc": fus_m["roc_auc"],
        "reliability_fusion_f1": fus_m["macro_f1"],
        "mean_w_vis": round(float(df["w_vis"].mean()), 4),
        "mean_w_aud": round(float(df["w_aud"].mean()), 4),
        "mean_w_emo": round(float(df["w_emo"].mean()), 4),
    }
    print(f"[{degradation:14s}] Vis={row['vis_auc']} | Emo={row['emo_auc']} | Naive={row['naive_auc']} | RelFusion={row['reliability_fusion_auc']} (F1={row['reliability_fusion_f1']}) | W=({row['mean_w_vis']:.2f},{row['mean_w_aud']:.2f},{row['mean_w_emo']:.2f})")
    return row, df


@torch.no_grad()
def evaluate_cross_dataset(feat_dir: str, base_dir: str, emo_dir: str):
    """Cross-dataset generalization: FakeAVCeleb-trained models -> FF++ c23 test & vice versa."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    b_test = torch.load(f"{feat_dir}/baseline_feats_test.pt", map_location="cpu", weights_only=False)
    e_test = torch.load(f"{feat_dir}/emotion_feats_test.pt", map_location="cpu", weights_only=False)

    results = []
    for train_ds, eval_ds in [("FakeAVCeleb", "FF++_c23"), ("FF++_c23", "FakeAVCeleb")]:
        idx = [i for i, d in enumerate(b_test["dataset"]) if d == eval_ds]
        vx = b_test["vis"][idx].float().to(device)
        ve = e_test["vis_emo"][idx].float().to(device)
        ae = e_test["aud_emo"][idx].float().to(device)
        # Mask audio during cross-dataset evaluation so audio availability matches FF++ c23
        ha = torch.zeros(len(idx), dtype=torch.bool, device=device)

        vis_m = UnimodalForensicClassifier(in_dim=1280).to(device).eval()
        vis_m.load_state_dict(torch.load(f"{base_dir}/vis_{train_ds}/best_model.pt", map_location=device))

        emo_m = TemporalCrossModalEmotionNet(vis_emo_dim=1024, aud_emo_dim=768).to(device).eval()
        emo_m.load_state_dict(torch.load(f"{emo_dir}/emotion_{train_ds}/best_model.pt", map_location=device))

        vp = torch.sigmoid(vis_m(vx)["logit"]).cpu().numpy()
        ep = torch.sigmoid(emo_m(ve, ae, ha)["logit"]).cpu().numpy()
        bp = 0.5 * (vp + ep)

        base_df = pd.DataFrame({
            "clip_id": [b_test["clip_id"][i] for i in idx],
            "dataset": eval_ds,
            "category": [b_test["category"][i] for i in idx],
            "method": [b_test["method"][i] for i in idx],
            "y_true": b_test["label"][idx].numpy().astype(int),
        })
        v_auc = evaluate_predictions(base_df.assign(y_prob=vp))["roc_auc"]
        e_auc = evaluate_predictions(base_df.assign(y_prob=ep))["roc_auc"]
        b_auc = evaluate_predictions(base_df.assign(y_prob=bp))["roc_auc"]
        print(f"[CROSS-DATASET {train_ds} -> {eval_ds}] Visual AUC={v_auc} | Emotion AUC={e_auc} | Combined AUC={b_auc}")
        results.append({
            "train_dataset": train_ds,
            "test_dataset": eval_ds,
            "visual_auc": v_auc,
            "emotion_auc": e_auc,
            "combined_auc": b_auc,
        })
    return pd.DataFrame(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root_dir", default="/content")
    parser.add_argument("--feat_dir", default="/content/drive/MyDrive/deepfake_capstone/features")
    parser.add_argument("--base_dir", default="/content/drive/MyDrive/deepfake_capstone/results/baselines")
    parser.add_argument("--emo_dir", default="/content/drive/MyDrive/deepfake_capstone/results/emotion")
    parser.add_argument("--fusion_dir", default="/content/drive/MyDrive/deepfake_capstone/results/fusion")
    parser.add_argument("--out_dir", default="/content/drive/MyDrive/deepfake_capstone/results/robustness")
    args = parser.parse_args()

    out_path = Path(args.out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # 1. Cross-dataset generalization (uses cached features -> 5 seconds)
    cross_df = evaluate_cross_dataset(args.feat_dir, args.base_dir, args.emo_dir)
    cross_df.to_csv(out_path / "cross_dataset_generalization.csv", index=False)

    # 2. Controlled degradation stress-tests on the test split
    deg_rows = []
    for deg in ["none", "jpeg_low", "gaussian_noise", "blur_resize", "audio_noise", "audio_drop"]:
        row, df_preds = evaluate_degradation_condition(
            deg, args.root_dir, args.base_dir, args.emo_dir, args.fusion_dir
        )
        deg_rows.append(row)
        df_preds.to_csv(out_path / f"test_preds_{deg}.csv", index=False)

    pd.DataFrame(deg_rows).to_csv(out_path / "degradation_stress_test.csv", index=False)
    print(f"\nSaved all Day 5 robustness results -> {out_path}")
