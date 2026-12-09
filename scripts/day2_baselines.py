import argparse
import os
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import timm
import torchaudio
from tqdm import tqdm

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.dataset import DeepfakeMultimodalDataset
from src.metrics import find_best_threshold, save_predictions_and_report
from src.models_unimodal import UnimodalForensicClassifier


@torch.no_grad()
def extract_all_features(root_dir: str, out_dir: str, batch_size: int = 32):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    vis_backbone = timm.create_model("efficientnet_b0", pretrained=True, num_classes=0).to(device).eval()
    aud_bundle = torchaudio.pipelines.WAV2VEC2_BASE
    aud_backbone = aud_bundle.get_model().to(device).eval()

    csvs = [f"{root_dir}/configs/fakeavceleb_processed.csv", f"{root_dir}/configs/ffpp_processed.csv"]

    for split in ["train", "val", "test"]:
        feat_file = out_path / f"baseline_feats_{split}.pt"
        if feat_file.exists():
            print(f"[{split}] Cached features already exist at {feat_file}, skipping extraction.")
            continue

        ds = DeepfakeMultimodalDataset(csv_paths=csvs, split=split, root_dir=root_dir, degradation="none")
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

        vis_list, aud_list, has_aud_list = [], [], []
        labels, v_labels, a_labels = [], [], []
        clip_ids, datasets, categories, methods = [], [], [], []

        for batch in tqdm(loader, desc=f"Extracting {split}"):
            frames = batch["frames"].to(device, non_blocking=True)  # (B, 16, 3, 224, 224)
            B, T, C, H, W = frames.shape
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                v_feat = vis_backbone(frames.view(B * T, C, H, W)).view(B, T, -1)  # (B, 16, 1280)

                wav = batch["wav"].to(device, non_blocking=True)  # (B, 64000)
                a_seq, _ = aud_backbone(wav)                      # (B, T_a, 768)
                # Align audio frames cleanly to 16 video time steps
                a_feat = F.adaptive_avg_pool1d(a_seq.transpose(1, 2), T).transpose(1, 2)  # (B, 16, 768)

            vis_list.append(v_feat.half().cpu())
            aud_list.append(a_feat.half().cpu())
            has_aud_list.append(batch["has_audio"].cpu())
            labels.append(batch["label"].cpu())
            v_labels.append(batch["video_label"].cpu())
            a_labels.append(batch["audio_label"].cpu())
            clip_ids.extend(batch["clip_id"])
            datasets.extend(batch["dataset"])
            categories.extend(batch["category"])
            methods.extend(batch["method"])

        payload = {
            "vis": torch.cat(vis_list, dim=0),
            "aud": torch.cat(aud_list, dim=0),
            "has_audio": torch.cat(has_aud_list, dim=0),
            "label": torch.cat(labels, dim=0),
            "video_label": torch.cat(v_labels, dim=0),
            "audio_label": torch.cat(a_labels, dim=0),
            "clip_id": clip_ids,
            "dataset": datasets,
            "category": categories,
            "method": methods,
        }
        torch.save(payload, feat_file)
        print(f"[{split}] Saved {len(clip_ids)} clips -> {feat_file}")


class CachedFeatureDataset(Dataset):
    def __init__(self, pt_path: str, modality: str = "vis", dataset_filter: str = "all"):
        data = torch.load(pt_path, map_location="cpu", weights_only=False)
        mask = torch.ones(len(data["label"]), dtype=torch.bool)
        if modality == "aud":
            mask &= data["has_audio"]
        if dataset_filter != "all":
            ds_mask = torch.tensor([d == dataset_filter for d in data["dataset"]], dtype=torch.bool)
            mask &= ds_mask

        idx = torch.where(mask)[0]
        self.x = data[modality][idx].float()
        # Use modality-specific target if available (e.g., audio_label for audio stream on FakeAVCeleb)
        if modality == "aud":
            y_raw = data["audio_label"][idx]
            self.y = torch.where(y_raw >= 0, y_raw, data["label"][idx]).float()
        elif modality == "vis":
            y_raw = data["video_label"][idx]
            self.y = torch.where(y_raw >= 0, y_raw, data["label"][idx]).float()
        else:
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
        return self.x[i], self.y[i], i


def train_unimodal(feat_dir: str, out_dir: str, modality: str, dataset_filter: str = "all", epochs: int = 15, lr: float = 3e-4):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ds = CachedFeatureDataset(f"{feat_dir}/baseline_feats_train.pt", modality, dataset_filter)
    val_ds = CachedFeatureDataset(f"{feat_dir}/baseline_feats_val.pt", modality, dataset_filter)
    test_ds = CachedFeatureDataset(f"{feat_dir}/baseline_feats_test.pt", modality, dataset_filter)

    y_np = train_ds.y.numpy().astype(int)
    counts = np.bincount(y_np)
    weights = (1.0 / np.maximum(counts, 1))[y_np]
    sampler = WeightedRandomSampler(torch.from_numpy(weights).double(), len(y_np), replacement=True)

    train_loader = DataLoader(train_ds, batch_size=64, sampler=sampler)
    val_loader = DataLoader(val_ds, batch_size=128, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=128, shuffle=False)

    in_dim = train_ds.x.shape[-1]
    model = UnimodalForensicClassifier(in_dim=in_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()

    run_dir = Path(out_dir) / f"{modality}_{dataset_filter}"
    run_dir.mkdir(parents=True, exist_ok=True)
    best_auc, best_state = -1.0, None

    for epoch in range(1, epochs + 1):
        model.train()
        for x, y, _ in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out["logit"], y)
            loss.backward()
            optimizer.step()

        model.eval()
        val_probs, val_targets = [], []
        with torch.no_grad():
            for x, y, _ in val_loader:
                probs = torch.sigmoid(model(x.to(device))["logit"]).cpu().numpy()
                val_probs.append(probs)
                val_targets.append(y.numpy())
        val_probs = np.concatenate(val_probs)
        val_targets = np.concatenate(val_targets)
        _, val_f1 = find_best_threshold(val_targets, val_probs)
        from sklearn.metrics import roc_auc_score
        val_auc = roc_auc_score(val_targets, val_probs)

        if val_auc > best_auc:
            best_auc = val_auc
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}

    torch.save(best_state, run_dir / "best_model.pt")
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()

    def run_eval(ds_obj, loader, split_name, thresh=None):
        records = []
        with torch.no_grad():
            for x, y, idxs in loader:
                out = model(x.to(device))
                probs = torch.sigmoid(out["logit"]).cpu().numpy()
                for idx_i, yt, yp in zip(idxs.tolist(), y.numpy(), probs):
                    rec = dict(ds_obj.meta[idx_i])
                    rec["y_true"] = int(yt)
                    rec["y_prob"] = float(yp)
                    records.append(rec)
        return save_predictions_and_report(records, str(run_dir), split_name, threshold=thresh)

    val_summary = run_eval(val_ds, val_loader, "val", thresh=None)
    test_summary = run_eval(test_ds, test_loader, "test", thresh=val_summary["threshold"])
    print(f"[{modality.upper()} | {dataset_filter}] Val AUC={val_summary['roc_auc']} | Test AUC={test_summary['roc_auc']} | Test Macro-F1={test_summary['macro_f1']}")
    return test_summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root_dir", default="/content")
    parser.add_argument("--feat_dir", default="/content/drive/MyDrive/deepfake_capstone/features")
    parser.add_argument("--out_dir", default="/content/drive/MyDrive/deepfake_capstone/results/baselines")
    args = parser.parse_args()

    extract_all_features(args.root_dir, args.feat_dir)
    # 1. Visual Forensic Baseline (Combined + Per-Dataset)
    train_unimodal(args.feat_dir, args.out_dir, modality="vis", dataset_filter="all")
    train_unimodal(args.feat_dir, args.out_dir, modality="vis", dataset_filter="FakeAVCeleb")
    train_unimodal(args.feat_dir, args.out_dir, modality="vis", dataset_filter="FF++_c23")
    # 2. Audio Forensic Baseline (FakeAVCeleb)
    train_unimodal(args.feat_dir, args.out_dir, modality="aud", dataset_filter="FakeAVCeleb")
