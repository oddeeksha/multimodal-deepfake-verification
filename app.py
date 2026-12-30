import json
import re
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

st.set_page_config(
    page_title="Reliability-Aware Multimodal Deepfake Verification",
    page_icon="🛡️",
    layout="wide",
)

st.title("🛡️ Reliability-Aware Multi-Signal Deepfake Verification")
st.caption(
    "Capstone Verification Dashboard — Visual Forensics (EfficientNet-B0) • "
    "Audio Forensics (Wav2Vec2) • Temporal & Cross-Modal Emotional Consistency (EMO-BOOST)"
)

REPORT_DIR = Path("results/final_report")
PREDS_CSV = REPORT_DIR / "test_predictions_with_explainability.csv"

def add_percentages(markdown_text: str) -> str:
    """Show 0.9314 as '0.9314 (93.1%)' in the report's AUC, F1, weight and probability columns."""
    wanted = re.compile(r"auc|f1|^mean_w|^w_|prob")
    out, header = [], None
    for line in markdown_text.splitlines():
        if not line.startswith("|"):
            header = None
        else:
            cells = line.strip().strip("|").split("|")
            if header is None:                       # first row of a table = column names
                header = [c.strip() for c in cells]
            elif not set(line) <= set("|:- "):       # skip the |---|---| divider
                for i, (name, cell) in enumerate(zip(header, cells)):
                    if wanted.search(name):
                        try:
                            cells[i] = f" {cell.strip()} ({float(cell):.1%}) "
                        except ValueError:
                            pass
                line = "|" + "|".join(cells) + "|"
        out.append(line)
    return "\n".join(out)


def show_plain_numbers():
    """How often the model is right, counted separately for real and fake test videos."""
    config = Path("models/inference_config.json")
    threshold = json.loads(config.read_text())["threshold"] if config.exists() else 0.775
    preds = pd.read_csv(PREDS_CSV)
    groups = [("All test videos", preds)] + list(preds.groupby("dataset"))

    def share(hits):
        return f"{int(hits.sum()):,} of {len(hits):,} ({hits.mean():.1%})"

    rows = []
    for name, g in groups:
        says_fake = g["y_prob"] >= threshold
        real_ok = ~says_fake[g["y_true"] == 0]
        fake_ok = says_fake[g["y_true"] == 1]
        rows.append({
            "Test set": name,
            "Real videos correctly called real": share(real_ok),
            "Fake videos correctly called fake": share(fake_ok),
            "Balanced accuracy": f"{(real_ok.mean() + fake_ok.mean()) / 2:.1%}",
        })
    st.markdown("#### How often the model is right")
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption(
        f"Counted at the decision threshold of {threshold:.1%}. The test set has far more fake videos than real "
        "ones, so real and fake are scored separately. Balanced accuracy gives both equal weight."
    )


from src import upload_ui

UPLOAD_MODE = "Upload & Analyse a Video"
modes = ["Test-Set Clip Explorer (Cached Models)", "Benchmark & Robustness Summary"]
# Lead with the upload page once the trained weights are deployed; otherwise keep it last.
modes = [UPLOAD_MODE] + modes if upload_ui.is_ready() else modes + [UPLOAD_MODE]

st.sidebar.header("Verification Mode")
mode = st.sidebar.radio("Select Inspection Mode", modes)

if upload_ui.active_engine() == "v2" and mode != UPLOAD_MODE:
    st.info("The saved results on this page were produced by model v1, not v2.")

if mode == UPLOAD_MODE:
    upload_ui.render()

elif mode == "Benchmark & Robustness Summary":
    st.subheader("📊 Master Experimental Summary")
    report_md = REPORT_DIR / "CAPSTONE_RESULTS_REPORT.md"
    if PREDS_CSV.exists():
        show_plain_numbers()

    if report_md.exists():
        st.caption(
            "Scores below are shown as raw value (percentage). AUC measures how well the model ranks fakes above "
            "real clips. It is not the percentage of videos it gets right."
        )
        st.markdown(add_percentages(report_md.read_text(encoding="utf-8")))
    else:
        st.info("Copy `results/final_report/` from Google Drive into `results/final_report/` to render tables.")

    col1, col2 = st.columns(2)
    if (REPORT_DIR / "fig_robustness_and_weights.png").exists():
        col1.image(str(REPORT_DIR / "fig_robustness_and_weights.png"), caption="Degradation Stress-Test & Dynamic Weight Adaptation")
    if (REPORT_DIR / "fig_explainability_cases.png").exists():
        col2.image(str(REPORT_DIR / "fig_explainability_cases.png"), caption="Temporal & Cross-Modal Explainability Case Studies")

else:
    if not PREDS_CSV.exists():
        st.warning(
            f"Prediction file not found at `{PREDS_CSV}`. "
            "Copy `predictions_test.csv` from `deepfake_capstone/results/fusion/fusion_all/` into `results/final_report/test_predictions_with_explainability.csv`."
        )
        st.stop()

    df = pd.read_csv(PREDS_CSV)
    c1, c2, c3 = st.sidebar.columns(3)
    ds_sel = st.sidebar.selectbox("Dataset", ["All"] + sorted(df["dataset"].unique().tolist()))
    sub = df if ds_sel == "All" else df[df["dataset"] == ds_sel]

    cat_sel = st.sidebar.selectbox("Forgery Category", ["All"] + sorted(sub["category"].unique().tolist()))
    if cat_sel != "All":
        sub = sub[sub["category"] == cat_sel]

    if sub.empty:
        st.info("No clips match the selected filters.")
        st.stop()

    clip_choice = st.sidebar.selectbox("Select Test Clip", sub["clip_id"].head(200).tolist())
    row = sub[sub["clip_id"] == clip_choice].iloc[0]

    # Top KPI row
    k1, k2, k3, k4 = st.columns(4)
    verdict = "FAKE" if row["y_prob"] >= 0.5 else "AUTHENTIC"
    k1.metric("System Verdict", verdict, f"P(Fake) = {row['y_prob']:.3f}")
    k2.metric("Ground Truth", "FAKE" if row["y_true"] == 1 else "AUTHENTIC", row["category"])
    k3.metric("Epistemic Uncertainty", f"{row['uncertainty']:.4f}", "MC-Dropout σ")
    k4.metric("Peak Anomaly Frame", f"Frame t{int(row['peak_anomaly_frame'])}", f"A/V Sim = {row['av_emotion_sim']:.2f}")

    st.divider()
    left, right = st.columns([1.2, 1.0])

    with left:
        st.subheader("⚖️ Dynamic Modality Reliability Weights")
        fig_w = go.Figure(
            go.Bar(
                x=[row["w_vis"], row["w_aud"], row["w_emo"]],
                y=["Visual Stream", "Audio Stream", "Emotion Consistency"],
                orientation="h",
                marker_color=["#4c72b0", "#55a868", "#c44e52"],
                text=[f"{row['w_vis']:.2f}", f"{row['w_aud']:.2f}", f"{row['w_emo']:.2f}"],
                textposition="auto",
            )
        )
        fig_w.update_layout(xaxis=dict(range=[0, 1], title="Learned Reliability Weight"), height=300, margin=dict(l=10, r=10, t=20, b=20))
        st.plotly_chart(fig_w, use_container_width=True)

    with right:
        st.subheader("🔍 Individual Stream Fake Probabilities")
        fig_p = go.Figure(
            go.Bar(
                x=["Visual", "Audio", "Emotion", "Reliability Fusion"],
                y=[row["vis_prob"], row["aud_prob"] if row["has_audio"] else 0.0, row["emo_prob"], row["y_prob"]],
                marker_color=["#7f8c8d", "#27ae60", "#2980b9", "#8e44ad"],
                text=[
                    f"{row['vis_prob']:.2f}",
                    f"{row['aud_prob']:.2f}" if row["has_audio"] else "N/A (Silent)",
                    f"{row['emo_prob']:.2f}",
                    f"{row['y_prob']:.2f}",
                ],
                textposition="auto",
            )
        )
        fig_p.update_layout(yaxis=dict(range=[0, 1.08], title="P(Fake)"), height=300, margin=dict(l=10, r=10, t=20, b=20))
        st.plotly_chart(fig_p, use_container_width=True)
