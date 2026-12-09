import argparse
from pathlib import Path
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import timm
from transformers import AutoModel
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.dataset import DeepfakeMultimodalDataset
from src.metrics import find_best_threshold, save_predictions_and_report
from src.models_emotion import TemporalCrossModalEmotionNet


@torch.no_grad()
def extract_emotion_features(root_dir: str, out_dir: str, batch_size: int = 32):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Pretrained facial emotion Swin backbone + pretrained speech emotion Wav2Vec2 backbone
    vis_emo_model = timm.create_model(
        "hf-hub:Simon14142/emotion-recognition-4class-swin", pretrained=True, num_classes=0
    ).to(device).eval()
    aud_emo_model = AutoModel.from_pretrained("superb/wav2vec2-base-superb-er").to(device).eval()

    csvs = [f"{root_dir}/configs/fakeavceleb_processed.csv", f"{root_dir}/configs/ffpp_processed.csv"]

    for split in ["train", "val", "test"]:
        feat_file = out_path / f"emotion_feats_{split}.pt"
        if feat_file.exists():
            print(f"[{split}] Cached emotion features already exist at {feat_file}, skipping.")
            continue

        ds = DeepfakeMultimodalDataset(csv_paths=csvs, split=split, root_dir=root_dir, degradation="none")
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

        v_emo_list, a_emo_list, has_aud_list = [], [], []
        labels, clip_ids, datasets, categories, methods = [], [], [], [], []

        for batch in tqdm(loader, desc=f"Extracting emotion ({split})"):
            frames = batch["frames"].to(device, non_blocking=True)  # (B, 16, 3, 224, 224)
            B, T, C, H, W = frames.shape
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                v_feat = vis_emo_model(frames.view(B * T, C, H, W)).view(B, T, -1)  # (B, 16, 768)

                wav = batch["wav"].to(device, non_blocking=True)
                a_out = aud_emo_model(wav).last_hidden_state  # (B, T_a, 768)
                a_feat = F.adaptive_avg_pool1d(a_out.transpose(1, 2), T).transpose(1, 2)  # (B, 16, 768)

            v_emo_list.append(v_feat.half().cpu())
            a_emo_list.append(a_feat.half().cpu())
            has_aud_list.append(batch["has_audio"].cpu())
            labels.append(batch["label"].cpu())
            clip_ids.extend(batch["clip_id"])
            datasets.extend(batch["dataset"])
            categories.extend(batch["category"])
            methods.extend(batch["method"])

        payload = {
            "vis_emo": torch.cat(v_emo_list, dim=0),
            "aud_emo": torch.cat(a_emo_list, dim=0),
            "has_audio": torch.cat(has_aud_list, dim=0),
            "label": torch.cat(labels, dim=0),
            "clip_id": clip_ids,
            "dataset": datasets,
            "category": categories,
            "method": methods,
        }
        torch.save(payload, feat_file)
        print(f"[{split}] Saved {len(clip_ids)} emotion feature sequences -> {feat_file}")


class CachedEmotionDataset(Dataset):
    def __init__(self, pt_path: str, dataset_filter: str = "all"):
        data = torch.load(pt_path, map_location="cpu", weights_only=False)
        mask = torch.ones(len(data["label"]), dtype=torch.bool)
        if dataset_filter != "all":
            mask &= torch.tensor([d == dataset_filter for d in data["dataset"]], dtype=torch.bool)

        idx = torch.where(mask)[0]
        self.vis_emo = data["vis_emo"][idx].float()
        self.aud_emo = data["aud_emo"][idx].float()
        self.has_audio = data["has_audio"][idx]
        self.y = data["label"][idx].float()
        self.meta = [
            {
                "clip_id": data["clip_id"][i],
                "dataset": data["dataset"][i],
                "category": data["category"][i],
                "method": data["method"][i],
            }
            for i in idx.tolist()
        ]

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.vis_emo[i], self.aud_emo[i], self.has_audio[i], self.y[i], i


def train_emotion_model(feat_dir: str, out_dir: str, dataset_filter: str = "all", epochs: int = 20, lr: float = 2e-4):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ds = CachedEmotionDataset(f"{feat_dir}/emotion_feats_train.pt", dataset_filter)
    val_ds = CachedEmotionDataset(f"{feat_dir}/emotion_feats_val.pt", dataset_filter)
    test_ds = CachedEmotionDataset(f"{feat_dir}/emotion_feats_test.pt", dataset_filter)

    y_np = train_ds.y.numpy().astype(int)
    counts = np.bincount(y_np)
    weights = (1.0 / np.maximum(counts, 1))[y_np]
    sampler = WeightedRandomSampler(torch.from_numpy(weights).double(), len(y_np), replacement=True)

    train_loader = DataLoader(train_ds, batch_size=64, sampler=sampler)
    val_loader = DataLoader(val_ds, batch_size=128, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=128, shuffle=False)

    model = TemporalCrossModalEmotionNet(
        vis_emo_dim=train_ds.vis_emo.shape[-1],
        aud_emo_dim=train_ds.aud_emo.shape[-1],
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()

    run_dir = Path(out_dir) / f"emotion_{dataset_filter}"
    run_dir.mkdir(parents=True, exist_ok=True)
    best_auc, best_state = -1.0, None

    for epoch in range(1, epochs + 1):
        model.train()
        for ve, ae, ha, y, _ in train_loader:
            ve, ae, ha, y = ve.to(device), ae.to(device), ha.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(ve, ae, ha)
            loss = criterion(out["logit"], y)
            loss.backward()
            optimizer.step()

        model.eval()
        val_probs, val_targets = [], []
        with torch.no_grad():
            for ve, ae, ha, y, _ in val_loader:
                probs = torch.sigmoid(model(ve.to(device), ae.to(device), ha.to(device))["logit"]).cpu().numpy()
                val_probs.append(probs)
                val_targets.append(y.numpy())
        val_auc = roc_auc_score(np.concatenate(val_targets), np.concatenate(val_probs))
        if val_auc > best_auc:
            best_auc = val_auc
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}

    torch.save(best_state, run_dir / "best_model.pt")
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()

    def run_eval(ds_obj, loader, split_name, thresh=None):
        records = []
        with torch.no_grad():
            for ve, ae, ha, y, idxs in loader:
                out = model(ve.to(device), ae.to(device), ha.to(device))
                probs = torch.sigmoid(out["logit"]).cpu().numpy()
                sim_mean = out["av_emotion_sim"].mean(dim=-1).cpu().numpy()
                peak_frame = out["frame_scores"].argmax(dim=-1).cpu().numpy()
                for idx_i, yt, yp, sm, pf in zip(idxs.tolist(), y.numpy(), probs, sim_mean, peak_frame):
                    rec = dict(ds_obj.meta[idx_i])
                    rec["y_true"] = int(yt)
                    rec["y_prob"] = float(yp)
                    rec["av_emotion_sim"] = round(float(sm), 4)
                    rec["peak_anomaly_frame"] = int(pf)
                    records.append(rec)
        return save_predictions_and_report(records, str(run_dir), split_name, threshold=thresh)

    val_summary = run_eval(val_ds, val_loader, "val", thresh=None)
    test_summary = run_eval(test_ds, test_loader, "test", thresh=val_summary["threshold"])
    print(f"[EMOTION | {dataset_filter}] Val AUC={val_summary['roc_auc']} | Test AUC={test_summary['roc_auc']} | Test Macro-F1={test_summary['macro_f1']}")
    return test_summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root_dir", default="/content")
    parser.add_argument("--feat_dir", default="/content/drive/MyDrive/deepfake_capstone/features")
    parser.add_argument("--out_dir", default="/content/drive/MyDrive/deepfake_capstone/results/emotion")
    args = parser.parse_args()

    extract_emotion_features(args.root_dir, args.feat_dir)
    train_emotion_model(args.feat_dir, args.out_dir, dataset_filter="all")
    train_emotion_model(args.feat_dir, args.out_dir, dataset_filter="FakeAVCeleb")
    train_emotion_model(args.feat_dir, args.out_dir, dataset_filter="FF++_c23")
