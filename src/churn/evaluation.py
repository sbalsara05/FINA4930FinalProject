"""Model evaluation: out-of-fold predictions, metrics, confidence intervals, lift."""
from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

from . import config


def _fit_fold(pipeline, X, y, train_idx, test_idx):
    model = clone(pipeline).fit(X.iloc[train_idx], y.iloc[train_idx])
    return test_idx, model.predict_proba(X.iloc[test_idx])[:, 1]


def cross_validate_oof(
    pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    seed: int = config.RANDOM_STATE + 1,
    n_jobs: int = -1,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Out-of-fold churn probabilities plus per-fold PR-AUC / ROC-AUC.

    A different seed from the tuning folds is used by default so the reported
    CV score is not the same split the hyper-parameters were selected on.
    """
    cv = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=seed)
    results = Parallel(n_jobs=n_jobs)(
        delayed(_fit_fold)(pipeline, X, y, tr, te) for tr, te in cv.split(X, y)
    )
    oof = np.zeros(len(y))
    rows = []
    for fold, (te, p) in enumerate(results):
        oof[te] = p
        rows.append(
            {
                "fold": fold,
                "pr_auc": average_precision_score(y.iloc[te], p),
                "roc_auc": roc_auc_score(y.iloc[te], p),
            }
        )
    return oof, pd.DataFrame(rows)


def best_f1_threshold(y_true, proba) -> float:
    """Probability cut-off that maximizes F1 (chosen on training OOF scores only)."""
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    return float(thresholds[np.argmax(f1[:-1])])


def top_fraction_capture(y_true, proba, fraction: float) -> float:
    """Share of all churners found in the top ``fraction`` of scored customers."""
    y_true = np.asarray(y_true)
    k = int(np.ceil(fraction * len(y_true)))
    top = np.argsort(-np.asarray(proba), kind="stable")[:k]
    return float(y_true[top].sum() / y_true.sum())


def classification_metrics(y_true, proba, threshold: float) -> dict:
    y_true = np.asarray(y_true)
    pred = (np.asarray(proba) >= threshold).astype(int)
    top10 = top_fraction_capture(y_true, proba, 0.10)
    return {
        "pr_auc": average_precision_score(y_true, proba),
        "roc_auc": roc_auc_score(y_true, proba),
        "brier": brier_score_loss(y_true, proba),
        "log_loss": log_loss(y_true, np.clip(proba, 1e-6, 1 - 1e-6)),
        "threshold": threshold,
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred),
        "f1": f1_score(y_true, pred),
        "flagged_share": pred.mean(),
        "capture_top10": top10,
        "capture_top20": top_fraction_capture(y_true, proba, 0.20),
        "lift_top10": top10 / 0.10,
    }


def bootstrap_ci(y_true, proba, metric=average_precision_score, n_boot: int = 1000,
                 seed: int = config.RANDOM_STATE, alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap confidence interval for a ranking metric on the test set."""
    rng = np.random.default_rng(seed)
    y_true, proba = np.asarray(y_true), np.asarray(proba)
    stats = []
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if y_true[idx].min() == y_true[idx].max():
            continue
        stats.append(metric(y_true[idx], proba[idx]))
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def gains_table(y_true, proba, n_bins: int = 10) -> pd.DataFrame:
    """Decile table: churn rate, lift and cumulative churners captured per score decile."""
    df = pd.DataFrame({"y": np.asarray(y_true), "p": np.asarray(proba)})
    df = df.sort_values("p", ascending=False, kind="stable").reset_index(drop=True)
    df["decile"] = (np.arange(len(df)) * n_bins // len(df)) + 1
    g = df.groupby("decile").agg(
        customers=("y", "size"),
        churners=("y", "sum"),
        min_score=("p", "min"),
        max_score=("p", "max"),
    )
    g["churn_rate"] = g["churners"] / g["customers"]
    g["lift"] = g["churn_rate"] / df["y"].mean()
    g["cum_capture"] = g["churners"].cumsum() / df["y"].sum()
    return g.reset_index()
