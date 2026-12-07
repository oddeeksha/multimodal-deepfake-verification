import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict

NUM_FEATS = ["width", "height", "fps", "duration", "video_bitrate", "file_size", "sample_rate", "channels"]
CAT_FEATS = ["video_codec", "audio_codec"]

def plot_metadata_distributions(df: pd.DataFrame, group_col: str, prefix: str, has_audio: bool):
    num_cols = NUM_FEATS if has_audio else [c for c in NUM_FEATS if c not in ("sample_rate", "channels")]
    cat_cols = CAT_FEATS if has_audio else ["video_codec"]

    # 1. Numeric distributions (box/hist plots per category/method)
    fig, axes = plt.subplots(len(num_cols), 1, figsize=(10, 3.2 * len(num_cols)))
    if len(num_cols) == 1:
        axes = [axes]
    for ax, col in zip(axes, num_cols):
        sns.boxplot(data=df, x=group_col, y=col, ax=ax, showfliers=False)
        ax.set_title(f"{prefix}: {col} by {group_col}")
        ax.tick_params(axis="x", rotation=20)
    plt.tight_layout()
    plt.savefig(f"results/eda/figures/{prefix}_numeric_metadata.png", dpi=150)
    plt.close()

    # 2. Categorical crosstabs saved to CSV
    for col in cat_cols:
        ct = pd.crosstab(df[group_col], df[col].fillna("none"), margins=True)
        ct.to_csv(f"results/eda/{prefix}_crosstab_{col}.csv")

def run_gbdt_shortcut_test(df: pd.DataFrame, target_col: str, has_audio: bool) -> float:
    num_cols = NUM_FEATS if has_audio else [c for c in NUM_FEATS if c not in ("sample_rate", "channels")]
    cat_cols = CAT_FEATS if has_audio else ["video_codec"]

    valid = df.dropna(subset=[target_col, "source_id"]).copy()
    X = pd.get_dummies(valid[num_cols + cat_cols], columns=cat_cols, dummy_na=True)
    y = valid[target_col].astype(int)
    groups = valid["source_id"].astype(str)

    clf = GradientBoostingClassifier(random_state=42)
    preds = cross_val_predict(clf, X, y, groups=groups, cv=GroupKFold(5), method="predict_proba")[:, 1]
    auc = roc_auc_score(y, preds)

    # Top feature importances on full fit for diagnosis
    clf.fit(X, y)
    imp = pd.Series(clf.feature_importances_, index=X.columns).sort_values(ascending=False).head(5)
    print(f"  Target [{target_col}] -> GroupKFold Metadata AUC = {auc:.4f}")
    print(f"    Top leaking features: {dict(imp.round(3))}")
    return round(auc, 4)

if __name__ == "__main__":
    fav = pd.read_csv("results/eda/manifest_fakeavceleb_clean.csv")
    ff = pd.read_csv("results/eda/manifest_ffpp_clean.csv")

    print("=" * 60)
    print("STEP 4: METADATA SHORTCUT AUDIT")
    print("=" * 60)

    print("\n[FakeAVCeleb]")
    plot_metadata_distributions(fav, group_col="category", prefix="fav", has_audio=True)
    fav_auc_all = run_gbdt_shortcut_test(fav, "label", has_audio=True)
    fav_auc_vid = run_gbdt_shortcut_test(fav, "video_label", has_audio=True)
    fav_auc_aud = run_gbdt_shortcut_test(fav, "audio_label", has_audio=True)

    print("\n[FaceForensics++ c23]")
    plot_metadata_distributions(ff, group_col="method", prefix="ffpp", has_audio=False)
    ff_auc_all = run_gbdt_shortcut_test(ff, "label", has_audio=False)

    summary = pd.DataFrame([
        {"dataset": "FakeAVCeleb", "target": "label (overall)", "metadata_auc": fav_auc_all},
        {"dataset": "FakeAVCeleb", "target": "video_label", "metadata_auc": fav_auc_vid},
        {"dataset": "FakeAVCeleb", "target": "audio_label", "metadata_auc": fav_auc_aud},
        {"dataset": "FF++_c23", "target": "label (overall)", "metadata_auc": ff_auc_all},
    ])
    summary.to_csv("results/eda/shortcut_metadata_auc.csv", index=False)
    print("\nSaved plots to results/eda/figures/ and summary to results/eda/shortcut_metadata_auc.csv")