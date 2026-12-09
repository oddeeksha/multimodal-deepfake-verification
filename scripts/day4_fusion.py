import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.metrics import roc_auc_score

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.metrics import evaluate_predictions, save_predictions_and_report
from src.models_unimodal import UnimodalForensicClassifier
from src.models_emotion import TemporalCrossModalEmotionNet
from src.models_fusion import ReliabilityAwareFusionNet


@torch.no_grad()
def compute_mc_stream_outputs(feat_dir: str, base_dir: str, emo_dir: str, split: str, mc_passes: int = 8):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    b_data = torch.load(f"{feat_dir}/baseline_feats_{split}.pt", map_location="cpu", weights_only=False)
    e_data = torch.load(f"{feat_dir}/emotion_feats_{split}.pt", map_location="cpu", weights_only=False)

    vis_model = UnimodalForensicClassifier(in_dim=b_data["vis"].shape[-1]).to(device)
    vis_model.load_state_dict(torch.load(f"{base_dir}/vis_all/best_model.pt", map_location=device))

    aud_model = UnimodalForensicClassifier(in_dim=b_data["aud"].shape[-1]).to(device)
    aud_model.load_state_dict(torch.load(f"{base_dir}/aud_FakeAVCeleb/best_model.pt", map_location=device))

    emo_model = TemporalCrossModalEmotionNet(
        vis_emo_dim=e_data["vis_emo"].shape[-1],
        aud_emo_dim=e_data["aud_emo"].shape[-1],
    ).to(device)
    emo_model.load_state_dict(torch.load(f"{emo_dir}/emotion_all/best_model.pt", map_location=device))

    N = len(b_data["label"])
    bs = 128

    vis_emb_all, aud_emb_all, emo_emb_all = [], [], []
    vis_p_all, aud_p_all, emo_p_all = [], [], []
    vis_s_all, aud_s_all, emo_s_all = [], [], []
    av_sim_all, peak_frame_all = [], []

    for start in range(0, N, bs):
        end = min(start + bs, N)
        vx = b_data["vis"][start:end].float().to(device)
        ax = b_data["aud"][start:end].float().to(device)
        ve = e_data["vis_emo"][start:end].float().to(device)
        ae = e_data["aud_emo"][start:end].float().to(device)
        ha = b_data["has_audio"][start:end].to(device)

        # Deterministic embeddings + temporal explainability curves
        vis_model.eval()
        aud_model.eval()
        emo_model.eval()
        v_det = vis_model(vx)
        a_det = aud_model(ax)
        e_det = emo_model(ve, ae, ha)

        vis_emb_all.append(v_det["embedding"].cpu())
        aud_emb_all.append(a_det["embedding"].cpu())
        emo_emb_all.append(e_det["embedding"].cpu())
        av_sim_all.append(e_det["av_emotion_sim"].mean(dim=-1).cpu())
        peak_frame_all.append(e_det["frame_scores"].argmax(dim=-1).cpu())

        # Stochastic MC-Dropout passes for epistemic uncertainty estimation
        vis_model.train()
        aud_model.train()
        emo_model.train()
        vp_mc, ap_mc, ep_mc = [], [], []
        for _ in range(mc_passes):
            vp_mc.append(torch.sigmoid(vis_model(vx)["logit"]))
            ap_mc.append(torch.sigmoid(aud_model(ax)["logit"]))
            ep_mc.append(torch.sigmoid(emo_model(ve, ae, ha)["logit"]))

        vp_stack = torch.stack(vp_mc, dim=0)
        ap_stack = torch.stack(ap_mc, dim=0)
        ep_stack = torch.stack(ep_mc, dim=0)

        vis_p_all.append(vp_stack.mean(dim=0).cpu())
        aud_p_all.append(ap_stack.mean(dim=0).cpu())
        emo_p_all.append(ep_stack.mean(dim=0).cpu())

        vis_s_all.append(vp_stack.std(dim=0).cpu())
        aud_s_all.append(ap_stack.std(dim=0).cpu())
        emo_s_all.append(ep_stack.std(dim=0).cpu())

    return {
        "vis_emb": torch.cat(vis_emb_all, dim=0),
        "aud_emb": torch.cat(aud_emb_all, dim=0),
        "emo_emb": torch.cat(emo_emb_all, dim=0),
        "vis_prob": torch.cat(vis_p_all, dim=0),
        "aud_prob": torch.cat(aud_p_all, dim=0),
        "emo_prob": torch.cat(emo_p_all, dim=0),
        "vis_std": torch.cat(vis_s_all, dim=0),
        "aud_std": torch.cat(aud_s_all, dim=0),
        "emo_std": torch.cat(emo_s_all, dim=0),
        "has_audio": b_data["has_audio"],
        "av_sim": torch.cat(av_sim_all, dim=0),
        "peak_frame": torch.cat(peak_frame_all, dim=0),
        "label": b_data["label"].float(),
        "clip_id": b_data["clip_id"],
        "dataset": b_data["dataset"],
        "category": b_data["category"],
        "method": b_data["method"],
    }


class FusionDataset(Dataset):
    def __init__(self, cache: dict, dataset_filter: str = "all", is_train: bool = False):
        mask = torch.ones(len(cache["label"]), dtype=torch.bool)
        if dataset_filter != "all":
            mask &= torch.tensor([d == dataset_filter for d in cache["dataset"]], dtype=torch.bool)
        self.idx = torch.where(mask)[0]
        self.cache = cache
        self.is_train = is_train

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        j = self.idx[i].item()
        ve = self.cache["vis_emb"][j].clone()
        ae = self.cache["aud_emb"][j].clone()
        ee = self.cache["emo_emb"][j].clone()
        vp = self.cache["vis_prob"][j].clone()
        ap = self.cache["aud_prob"][j].clone()
        ep = self.cache["emo_prob"][j].clone()
        vs = self.cache["vis_std"][j].clone()
        as_ = self.cache["aud_std"][j].clone()
        es = self.cache["emo_std"][j].clone()
        ha = self.cache["has_audio"][j].clone()
        sim = self.cache["av_sim"][j].clone()

        # Simulate modality dropout & sensor degradation during training so reliability gate generalizes
        if self.is_train:
            r = torch.rand(1).item()
            if r < 0.25 and ha.item():
                # Simulate missing/corrupted audio channel
                ha = torch.tensor(False)
                ae.zero_()
                ap = torch.tensor(0.5)
                as_ = torch.tensor(0.5)
                sim = torch.tensor(0.0)
            elif r < 0.50:
                # Simulate degraded visual channel (high uncertainty)
                ve = ve + torch.randn_like(ve) * 0.25
                vp = torch.clamp(vp + torch.randn(1).item() * 0.15, 0.01, 0.99)
                vs = torch.clamp(vs + 0.15, 0.0, 0.5)

        return ve, ae, ee, vp, ap, ep, vs, as_, es, ha, sim, self.cache["label"][j], j


def train_and_evaluate_fusion(feat_dir: str, base_dir: str, emo_dir: str, out_dir: str, epochs: int = 25):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    print("Computing MC-Dropout stream outputs & uncertainties...")
    train_cache = compute_mc_stream_outputs(feat_dir, base_dir, emo_dir, "train")
    val_cache = compute_mc_stream_outputs(feat_dir, base_dir, emo_dir, "val")
    test_cache = compute_mc_stream_outputs(feat_dir, base_dir, emo_dir, "test")

    train_ds = FusionDataset(train_cache, dataset_filter="all", is_train=True)
    y_np = train_cache["label"][train_ds.idx].numpy().astype(int)
    counts = np.bincount(y_np)
    weights = (1.0 / np.maximum(counts, 1))[y_np]
    sampler = WeightedRandomSampler(torch.from_numpy(weights).double(), len(y_np), replacement=True)
    train_loader = DataLoader(train_ds, batch_size=64, sampler=sampler)

    model = ReliabilityAwareFusionNet(emb_dim=256).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()

    val_ds_all = FusionDataset(val_cache, dataset_filter="all", is_train=False)
    val_loader_all = DataLoader(val_ds_all, batch_size=256, shuffle=False)

    best_auc, best_state = -1.0, None
    for epoch in range(1, epochs + 1):
        model.train()
        for batch in train_loader:
            ve, ae, ee, vp, ap, ep, vs, as_, es, ha, sim, y, _ = [b.to(device) for b in batch]
            optimizer.zero_grad()
            out = model(ve, ae, ee, vp, ap, ep, vs, as_, es, ha, sim)
            loss = criterion(out["logit"], y)
            loss.backward()
            optimizer.step()

        model.eval()
        v_probs, v_targets = [], []
        with torch.no_grad():
            for batch in val_loader_all:
                ve, ae, ee, vp, ap, ep, vs, as_, es, ha, sim, y, _ = [b.to(device) for b in batch]
                probs = torch.sigmoid(model(ve, ae, ee, vp, ap, ep, vs, as_, es, ha, sim)["logit"]).cpu().numpy()
                v_probs.append(probs)
                v_targets.append(y.cpu().numpy())
        v_auc = roc_auc_score(np.concatenate(v_targets), np.concatenate(v_probs))
        if v_auc > best_auc:
            best_auc = v_auc
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}

    torch.save(best_state, out_path / "best_fusion_model.pt")
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()

    comparison_rows = []
    for ds_filter in ["all", "FakeAVCeleb", "FF++_c23"]:
        run_dir = out_path / f"fusion_{ds_filter}"
        run_dir.mkdir(parents=True, exist_ok=True)

        def eval_split(cache_obj, split_name, thresh=None):
            ds_sub = FusionDataset(cache_obj, dataset_filter=ds_filter, is_train=False)
            loader_sub = DataLoader(ds_sub, batch_size=256, shuffle=False)
            records = []
            with torch.no_grad():
                for batch in loader_sub:
                    ve, ae, ee, vp, ap, ep, vs, as_, es, ha, sim, y, orig_idx = [b.to(device) for b in batch]
                    out = model(ve, ae, ee, vp, ap, ep, vs, as_, es, ha, sim)
                    probs = torch.sigmoid(out["logit"]).cpu().numpy()
                    rw = out["reliability_weights"].cpu().numpy()
                    unc = out["clip_uncertainty"].cpu().numpy()

                    for k, j in enumerate(orig_idx.cpu().tolist()):
                        # Naive equal-weight average baseline for comparison
                        if cache_obj["has_audio"][j].item():
                            naive_p = float((cache_obj["vis_prob"][j] + cache_obj["aud_prob"][j] + cache_obj["emo_prob"][j]) / 3.0)
                        else:
                            naive_p = float((cache_obj["vis_prob"][j] + cache_obj["emo_prob"][j]) / 2.0)

                        records.append({
                            "clip_id": cache_obj["clip_id"][j],
                            "dataset": cache_obj["dataset"][j],
                            "category": cache_obj["category"][j],
                            "method": cache_obj["method"][j],
                            "has_audio": bool(cache_obj["has_audio"][j].item()),
                            "y_true": int(cache_obj["label"][j].item()),
                            "y_prob": float(probs[k]),
                            "naive_avg_prob": naive_p,
                            "vis_prob": round(float(cache_obj["vis_prob"][j]), 4),
                            "aud_prob": round(float(cache_obj["aud_prob"][j]), 4),
                            "emo_prob": round(float(cache_obj["emo_prob"][j]), 4),
                            "w_vis": round(float(rw[k, 0]), 4),
                            "w_aud": round(float(rw[k, 1]), 4),
                            "w_emo": round(float(rw[k, 2]), 4),
                            "uncertainty": round(float(unc[k]), 4),
                            "av_emotion_sim": round(float(cache_obj["av_sim"][j]), 4),
                            "peak_anomaly_frame": int(cache_obj["peak_frame"][j]),
                        })
            summary = save_predictions_and_report(records, str(run_dir), split_name, threshold=thresh)
            df_rec = pd.DataFrame(records)
            naive_eval = evaluate_predictions(df_rec.assign(y_prob=df_rec["naive_avg_prob"]), threshold=None)
            return summary, naive_eval, df_rec

        val_sum, _, _ = eval_split(val_cache, "val", thresh=None)
        test_sum, naive_test, df_test = eval_split(test_cache, "test", thresh=val_sum["threshold"])

        print(
            f"[FUSION | {ds_filter}] "
            f"Naive Avg AUC={naive_test['roc_auc']} | "
            f"Reliability Fusion AUC={test_sum['roc_auc']} | "
            f"Test Macro-F1={test_sum['macro_f1']} | "
            f"Mean Weights (V/A/E)=({df_test['w_vis'].mean():.2f}, {df_test['w_aud'].mean():.2f}, {df_test['w_emo'].mean():.2f})"
        )
        comparison_rows.append({
            "dataset": ds_filter,
            "naive_avg_auc": naive_test["roc_auc"],
            "reliability_fusion_auc": test_sum["roc_auc"],
            "reliability_fusion_f1": test_sum["macro_f1"],
            "mean_w_vis": round(float(df_test["w_vis"].mean()), 4),
            "mean_w_aud": round(float(df_test["w_aud"].mean()), 4),
            "mean_w_emo": round(float(df_test["w_emo"].mean()), 4),
        })

    pd.DataFrame(comparison_rows).to_csv(out_path / "fusion_comparison_summary.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--feat_dir", default="/content/drive/MyDrive/deepfake_capstone/features")
    parser.add_argument("--base_dir", default="/content/drive/MyDrive/deepfake_capstone/results/baselines")
    parser.add_argument("--emo_dir", default="/content/drive/MyDrive/deepfake_capstone/results/emotion")
    parser.add_argument("--out_dir", default="/content/drive/MyDrive/deepfake_capstone/results/fusion")
    args = parser.parse_args()
    train_and_evaluate_fusion(args.feat_dir, args.base_dir, args.emo_dir, args.out_dir)
