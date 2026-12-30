"""v2 evaluation metrics including Expected Calibration Error (ECE)."""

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
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.05, 0.95, 181):
        preds = (y_prob >= t).astype(int)
        score = f1_score(y_true, preds, average="macro", zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_t = float(t)
    return best_t, float(best_f1)


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        count = int(mask.sum())
        if count > 0:
            acc = float((y_true[mask] == (y_prob[mask] >= 0.5).astype(int)).mean())
            conf = float(np.where(y_prob[mask] >= 0.5, y_prob[mask], 1.0 - y_prob[mask]).mean())
            ece += (count / n) * abs(acc - conf)
    return float(ece)


def evaluate_predictions_v2(
    df_preds: pd.DataFrame,
    threshold: Optional[float] = None,
) -> Dict[str, object]:
    y_true = df_preds["y_true"].astype(int).values
    y_prob = df_preds["y_prob"].astype(float).values

    if threshold is None:
        threshold, _ = find_best_threshold(y_true, y_prob)

    y_pred = (y_prob >= threshold).astype(int)
    both_classes = len(np.unique(y_true)) == 2

    metrics: Dict[str, object] = {
        "threshold": round(float(threshold), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4) if both_classes else float("nan"),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4) if both_classes else float("nan"),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "balanced_acc": round(float(balanced_accuracy_score(y_true, y_pred)), 4) if both_classes else float("nan"),
        "fake_precision": round(float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "fake_recall": round(float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "real_recall": round(float(recall_score(y_true, y_pred, pos_label=0, zero_division=0)), 4),
        "ece": round(expected_calibration_error(y_true, y_prob), 4),
        "n_samples": int(len(y_true)),
    }

    per_category = {}
    if "category" in df_preds.columns:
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


def save_predictions_and_report_v2(
    records: List[Dict[str, object]],
    out_dir: str,
    split_name: str,
    threshold: Optional[float] = None,
) -> Dict[str, object]:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(records)
    df.to_csv(out_path / f"predictions_{split_name}.csv", index=False)

    summary = evaluate_predictions_v2(df, threshold=threshold)
    pd.DataFrame([{k: v for k, v in summary.items() if k != "per_category"}]).to_csv(
        out_path / f"metrics_{split_name}.csv", index=False
    )
    if summary["per_category"]:
        pd.DataFrame.from_dict(summary["per_category"], orient="index").to_csv(
            out_path / f"category_breakdown_{split_name}.csv"
        )
    return summary

