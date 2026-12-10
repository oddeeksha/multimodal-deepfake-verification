import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.models_emotion import TemporalCrossModalEmotionNet


@torch.no_grad()
def generate_explainability_and_figures(
    feat_dir: str,
    emo_dir: str,
    fusion_dir: str,
    rob_dir: str,
    out_dir: str,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # 1. Load test predictions & cached emotion features for 16-frame temporal curves
    fus_df = pd.read_csv(f"{fusion_dir}/fusion_all/predictions_test.csv")
    e_test = torch.load(f"{feat_dir}/emotion_feats_test.pt", map_location="cpu", weights_only=False)

    emo_model = TemporalCrossModalEmotionNet(
        vis_emo_dim=e_test["vis_emo"].shape[-1],
        aud_emo_dim=e_test["aud_emo"].shape[-1],
    ).to(device).eval()
    emo_model.load_state_dict(torch.load(f"{emo_dir}/emotion_all/best_model.pt", map_location=device))

    # Map clip_id -> index in e_test
    id_to_idx = {cid: i for i, cid in enumerate(e_test["clip_id"])}

    # 2. Pick 4 representative FakeAVCeleb test examples (confident correct predictions per category)
    categories = [
        ("FakeVideo-FakeAudio", 1, "Both Face & Voice Forged"),
        ("FakeVideo-RealAudio", 1, "Face Forged / Voice Authentic"),
        ("RealVideo-FakeAudio", 1, "Face Authentic / Voice Forged"),
        ("RealVideo-RealAudio", 0, "Authentic Video & Audio"),
    ]

    fig, axes = plt.subplots(4, 2, figsize=(13, 13), gridspec_kw={"width_ratios": [2.4, 1.0]})
    steps = np.arange(16)

    case_rows = []
    for row_idx, (cat, target_y, subtitle) in enumerate(categories):
        sub = fus_df[(fus_df["dataset"] == "FakeAVCeleb") & (fus_df["category"] == cat)].copy()
        if target_y == 1:
            sub = sub.sort_values("y_prob", ascending=False)
        else:
            sub = sub.sort_values("y_prob", ascending=True)
        rec = sub.iloc[0]
        idx = id_to_idx[rec["clip_id"]]

        ve = e_test["vis_emo"][idx : idx + 1].float().to(device)
        ae = e_test["aud_emo"][idx : idx + 1].float().to(device)
        ha = e_test["has_audio"][idx : idx + 1].to(device)
        out = emo_model(ve, ae, ha)

        frame_scores = out["frame_scores"][0].cpu().numpy()
        av_sim = out["av_emotion_sim"][0].cpu().numpy()
        peak_t = int(np.argmax(frame_scores))

        # Left subplot: 16-frame temporal anomaly + cross-modal emotion alignment
        ax_l = axes[row_idx, 0]
        ax_l.plot(steps, frame_scores, marker="o", linewidth=2.2, color="#d9534f", label="Frame Forgery/Anomaly Score")
        ax_l.plot(steps, (av_sim + 1.0) / 2.0, marker="s", linestyle="--", linewidth=1.8, color="#2b7bba", label="A/V Emotion Alignment (scaled)")
        ax_l.axvline(peak_t, color="#d9534f", alpha=0.25, linewidth=8)
        ax_l.set_ylim(-0.05, 1.08)
        ax_l.set_xticks(steps)
        ax_l.set_ylabel("Score")
        ax_l.grid(True, alpha=0.25)
        ax_l.set_title(
            f"{cat} ({subtitle})\nClip: {rec['clip_id'][:24]} | Pred P(Fake)={rec['y_prob']:.3f} | Peak Frame=t{peak_t}",
            loc="left",
            fontsize=9.5,
            fontweight="bold",
        )
        if row_idx == 0:
            ax_l.legend(loc="lower right", fontsize=8.5)
        if row_idx == 3:
            ax_l.set_xlabel("Temporal Frame Index (t = 0 .. 15)")

        # Right subplot: Dynamic Reliability Weights [w_vis, w_aud, w_emo]
        ax_r = axes[row_idx, 1]
        weights = [rec["w_vis"], rec["w_aud"], rec["w_emo"]]
        labels_w = ["Visual", "Audio", "Emotion"]
        colors_w = ["#4c72b0", "#55a868", "#c44e52"]
        bars = ax_r.barh(labels_w, weights, color=colors_w, height=0.55)
        ax_r.set_xlim(0, 1.0)
        ax_r.grid(True, axis="x", alpha=0.25)
        ax_r.set_title(f"Reliability Weights (Unc={rec['uncertainty']:.3f})", fontsize=9.5)
        for b, w in zip(bars, weights):
            ax_r.text(min(w + 0.03, 0.82), b.get_y() + b.get_height() / 2, f"{w:.2f}", va="center", fontsize=9)

        case_rows.append({
            "category": cat,
            "clip_id": rec["clip_id"],
            "y_true": target_y,
            "fusion_prob": round(float(rec["y_prob"]), 4),
            "vis_prob": rec["vis_prob"],
            "aud_prob": rec["aud_prob"],
            "emo_prob": rec["emo_prob"],
            "w_vis": rec["w_vis"],
            "w_aud": rec["w_aud"],
            "w_emo": rec["w_emo"],
            "peak_anomaly_frame": peak_t,
            "mean_av_emotion_sim": round(float(av_sim.mean()), 4),
        })

    plt.tight_layout()
    fig1_path = out_path / "fig_explainability_cases.png"
    plt.savefig(fig1_path, dpi=180)
    plt.close(fig)
    pd.DataFrame(case_rows).to_csv(out_path / "explainability_case_studies.csv", index=False)

    # 3. Figure 2: Degradation Stress-Test AUC & Dynamic Weight Adaptation
    rob_df = pd.read_csv(f"{rob_dir}/degradation_stress_test.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    x = np.arange(len(rob_df))
    w = 0.2
    ax1.bar(x - 1.5 * w, rob_df["vis_auc"], width=w, label="Visual Only", color="#7f8c8d")
    ax1.bar(x - 0.5 * w, rob_df["emo_auc"], width=w, label="Emotion Stream", color="#2980b9")
    ax1.bar(x + 0.5 * w, rob_df["naive_auc"], width=w, label="Naive Equal Avg", color="#e67e22")
    ax1.bar(x + 1.5 * w, rob_df["reliability_fusion_auc"], width=w, label="Reliability Fusion (Ours)", color="#27ae60")
    ax1.set_xticks(x)
    ax1.set_xticklabels(rob_df["degradation"], rotation=20, ha="right")
    ax1.set_ylim(0.65, 1.0)
    ax1.set_ylabel("Test ROC-AUC")
    ax1.set_title("Robustness Under Real-World Degradations")
    ax1.grid(True, axis="y", alpha=0.25)
    ax1.legend(fontsize=8.5)

    ax2.bar(x, rob_df["mean_w_vis"], label="w_vis (Visual)", color="#4c72b0")
    ax2.bar(x, rob_df["mean_w_aud"], bottom=rob_df["mean_w_vis"], label="w_aud (Audio)", color="#55a868")
    ax2.bar(
        x,
        rob_df["mean_w_emo"],
        bottom=rob_df["mean_w_vis"] + rob_df["mean_w_aud"],
        label="w_emo (Emotion)",
        color="#c44e52",
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(rob_df["degradation"], rotation=20, ha="right")
    ax2.set_ylim(0, 1.05)
    ax2.set_ylabel("Mean Reliability Weight")
    ax2.set_title("Dynamic Modality Re-Weighting Across Corruptions")
    ax2.grid(True, axis="y", alpha=0.25)
    ax2.legend(fontsize=8.5)

    plt.tight_layout()
    fig2_path = out_path / "fig_robustness_and_weights.png"
    plt.savefig(fig2_path, dpi=180)
    plt.close(fig)

    # 4. Write Master Capstone Results Markdown Report
    fus_comp = pd.read_csv(f"{fusion_dir}/fusion_comparison_summary.csv")
    cross_df = pd.read_csv(f"{rob_dir}/cross_dataset_generalization.csv")

    report_lines = [
        "# Reliability-Aware Multi-Signal Deepfake Verification — Experimental Results\n",
        "## 1. Multi-Signal Fusion vs. Unimodal & Naive Baselines\n",
        fus_comp.to_markdown(index=False),
        "\n\n## 2. Degradation & Corruption Stress-Test (Test Split)\n",
        rob_df.to_markdown(index=False),
        "\n\n## 3. Cross-Dataset Generalization\n",
        cross_df.to_markdown(index=False),
        "\n\n## 4. Representative Clip Explainability Case Studies\n",
        pd.DataFrame(case_rows).to_markdown(index=False),
        "\n",
    ]
    report_file = out_path / "CAPSTONE_RESULTS_REPORT.md"
    report_file.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"Saved figures & master report -> {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--feat_dir", default="/content/drive/MyDrive/deepfake_capstone/features")
    parser.add_argument("--emo_dir", default="/content/drive/MyDrive/deepfake_capstone/results/emotion")
    parser.add_argument("--fusion_dir", default="/content/drive/MyDrive/deepfake_capstone/results/fusion")
    parser.add_argument("--rob_dir", default="/content/drive/MyDrive/deepfake_capstone/results/robustness")
    parser.add_argument("--out_dir", default="/content/drive/MyDrive/deepfake_capstone/results/final_report")
    args = parser.parse_args()
    generate_explainability_and_figures(args.feat_dir, args.emo_dir, args.fusion_dir, args.rob_dir, args.out_dir)
