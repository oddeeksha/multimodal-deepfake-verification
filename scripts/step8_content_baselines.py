from concurrent.futures import ProcessPoolExecutor
import cv2
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict

def extract_video_stats(row_tuple) -> dict:
    path, file_size, duration = row_tuple
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    grays = []
    if total > 0:
        for i in range(5):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(total * (i + 0.5) / 5))
            ok, frame = cap.read()
            if ok:
                grays.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    cap.release()

    if len(grays) < 2:
        return {"path": path, "mean_luma": np.nan, "laplacian_var": np.nan, "frame_diff": np.nan, "bytes_per_sec": np.nan}

    lumas = [g.mean() for g in grays]
    blurs = [cv2.Laplacian(g, cv2.CV_64F).var() for g in grays]
    diffs = [np.abs(grays[i].astype(float) - grays[i - 1].astype(float)).mean() for i in range(1, len(grays))]

    return {
        "path": path,
        "mean_luma": float(np.mean(lumas)),
        "laplacian_var": float(np.mean(blurs)),
        "frame_diff": float(np.mean(diffs)),
        "bytes_per_sec": float(file_size) / max(float(duration), 0.1),
    }

def evaluate_baseline(df: pd.DataFrame, target_col: str, name: str, workers: int = 8) -> dict:
    # Sample up to 300 per class so runtime stays ~1 minute while preserving group structure
    sampled = pd.concat(
        [g.sample(n=min(400, len(g)), random_state=42) for _, g in df.groupby(target_col)],
        ignore_index=True
    )
    tasks = list(zip(sampled["path"], sampled["file_size"], sampled["duration"]))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        stats = list(ex.map(extract_video_stats, tasks))

    stat_df = pd.DataFrame(stats)
    merged = sampled.merge(stat_df, on="path", how="inner").dropna(subset=["mean_luma", "laplacian_var", "frame_diff", "bytes_per_sec", "source_id"])

    feats = ["mean_luma", "laplacian_var", "frame_diff", "bytes_per_sec"]
    X = merged[feats]
    y = merged[target_col].astype(int)
    groups = merged["source_id"].astype(str)

    clf = GradientBoostingClassifier(random_state=42)
    preds = cross_val_predict(clf, X, y, groups=groups, cv=GroupKFold(5), method="predict_proba")[:, 1]
    auc = roc_auc_score(y, preds)

    clf.fit(X, y)
    imp = pd.Series(clf.feature_importances_, index=feats).sort_values(ascending=False)
    print(f"[{name}] Target [{target_col}] -> Content Baseline AUC = {auc:.4f}")
    print(f"  Feature importances: {dict(imp.round(3))}")
    return {"dataset": name, "target": target_col, "n_sampled": len(merged), "content_baseline_auc": round(auc, 4)}

if __name__ == "__main__":
    fav = pd.read_csv("results/eda/manifest_fakeavceleb_clean.csv")
    ff = pd.read_csv("results/eda/manifest_ffpp_clean.csv", dtype={"source_id": str})

    print("=" * 60)
    print("STEP 8: CHEAP CONTENT-LEVEL BASELINES (GROUP-AWARE)")
    print("=" * 60)

    res = [
        evaluate_baseline(fav, "video_label", "FakeAVCeleb"),
        evaluate_baseline(ff, "label", "FF++_c23"),
    ]
    out = pd.DataFrame(res)
    out.to_csv("results/eda/content_baseline_auc.csv", index=False)
    print("\nSaved Step 8 baseline floor -> results/eda/content_baseline_auc.csv")