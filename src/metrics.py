from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def find_best_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> Tuple[float, float]:
    """Finds probability threshold on validation split maximizing Macro-F1."""
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.05, 0.95, 181):
        preds = (y_prob >= t).astype(int)
        score = f1_score(y_true, preds, average="macro", zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_t = float(t)
    return best_t, float(best_f1)


def evaluate_predictions(
    df_preds: pd.DataFrame,
    threshold: Optional[float] = None,
) -> Dict[str, object]:
    """
    Expects DataFrame with columns:
      clip_id, dataset, category, method, y_true, y_prob
    """
    y_true = df_preds["y_true"].astype(int).values
    y_prob = df_preds["y_prob"].astype(float).values

    if threshold is None:
        threshold, _ = find_best_threshold(y_true, y_prob)

    y_pred = (y_prob >= threshold).astype(int)

    metrics: Dict[str, object] = {
        "threshold": round(float(threshold), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "balanced_acc": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "fake_precision": round(float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "fake_recall": round(float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "real_recall": round(float(recall_score(y_true, y_pred, pos_label=0, zero_division=0)), 4),
        "n_samples": int(len(y_true)),
    }

    per_category = {}
    for cat, grp in df_preds.groupby("category"):
        gt = grp["y_true"].astype(int).values
        gp = (grp["y_prob"].astype(float).values >= threshold).astype(int)
        per_category[str(cat)] = {
            "count": int(len(gt)),
            "correct_rate": round(float((gt == gp).mean()), 4),
            "mean_prob": round(float(grp["y_prob"].mean()), 4),
        }
    metrics["per_category"] = per_category
    return metrics


def save_predictions_and_report(
    records: List[Dict[str, object]],
    out_dir: str,
    split_name: str,
    threshold: Optional[float] = None,
) -> Dict[str, object]:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(records)
    df.to_csv(out_path / f"predictions_{split_name}.csv", index=False)

    summary = evaluate_predictions(df, threshold=threshold)
    pd.DataFrame([ {k: v for k, v in summary.items() if k != "per_category"} ]).to_csv(
        out_path / f"metrics_{split_name}.csv", index=False
    )
    pd.DataFrame.from_dict(summary["per_category"], orient="index").to_csv(
        out_path / f"category_breakdown_{split_name}.csv"
    )
    return summary
