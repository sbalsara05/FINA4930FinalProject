"""Fair-lending checks for the retention model.

Three questions a model-risk or compliance reviewer asks:

1. Proxy strength: can the model's inputs reconstruct a protected attribute?
   Measured as the ROC-AUC of a classifier trained to predict the attribute
   from the inputs (0.5 means the inputs carry no information about it).
2. Less discriminatory alternative: how much accuracy does each exclusion cost?
   ``feature_set_tradeoff`` removes column groups one step at a time and reports
   churn PR-AUC next to proxy strength.
3. Outcomes by group: given the scores, are churners in every group flagged and
   offered help at similar rates, and is the score calibrated within each group?

Protected attributes are used here only to measure outcomes, never as inputs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
from sklearn.metrics import roc_auc_score

from . import config, evaluation

AGE_BINS = [0, 39, 49, 59, 200]
AGE_LABELS = ["Under 40", "40-49", "50-59", "60+"]
GROUP_ORDER = {
    "Gender": ["Female", "Male"],
    "Age band": AGE_LABELS,
    "Marital status": ["Married", "Single", "Divorced", "Unknown"],
}


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion (stable for small groups)."""
    if n == 0:
        return (np.nan, np.nan)
    phat = successes / n
    denom = 1 + z**2 / n
    centre = (phat + z**2 / (2 * n)) / denom
    half = z * np.sqrt(phat * (1 - phat) / n + z**2 / (4 * n**2)) / denom
    return (centre - half, centre + half)


def _fisher(a: pd.Series, b: pd.Series) -> float:
    """Two-sided Fisher exact p-value for the rate of True in ``a`` versus ``b``."""
    if len(a) == 0 or len(b) == 0:
        return np.nan
    table = [[int(a.sum()), int((~a).sum())], [int(b.sum()), int((~b).sum())]]
    return float(fisher_exact(table)[1])


def audit_groups(attrs: pd.DataFrame) -> pd.DataFrame:
    """Protected-group labels used for the outcome audit."""
    return pd.DataFrame(
        {
            "Gender": attrs["Gender"].map({"F": "Female", "M": "Male"}),
            "Age band": pd.cut(attrs["Customer_Age"], AGE_BINS, labels=AGE_LABELS).astype(str),
            "Marital status": attrs["Marital_Status"],
        },
        index=attrs.index,
    )


def proxy_targets(attrs: pd.DataFrame) -> dict[str, pd.Series]:
    """Binary versions of the protected attributes for the proxy test."""
    return {
        "Female": (attrs["Gender"] == "F").astype(int),
        "Age 50+": (attrs["Customer_Age"] >= 50).astype(int),
        "Married": (attrs["Marital_Status"] == "Married").astype(int),
    }


def proxy_strength(pipeline, X: pd.DataFrame, targets: dict[str, pd.Series]) -> dict[str, float]:
    """Out-of-fold ROC-AUC of ``pipeline`` predicting each protected attribute from ``X``."""
    out = {}
    for name, t in targets.items():
        oof, _ = evaluation.cross_validate_oof(pipeline, X, t.loc[X.index])
        out[name] = float(roc_auc_score(t.loc[X.index], oof))
    return out


def exclusion_steps() -> list[tuple[str, list[str]]]:
    """Cumulative feature sets: everything, then each exclusion group removed in turn."""
    demographic = ["Customer_Age", "Gender", "Dependent_count", "Education_Level",
                   "Marital_Status", "Income_Category"]
    steps = [
        ("All 18 columns", list(config.CANDIDATE_FEATURES)),
        ("Drop 6 demographic fields", demographic),
        ("... and credit limit, utilization", ["Credit_Limit", "Avg_Utilization_Ratio"]),
        ("... and tenure = final model", ["Months_on_book"]),
    ]
    sets, cols = [], []
    for name, change in steps:
        cols = change if not sets else [c for c in cols if c not in change]
        sets.append((name, cols))
    assert set(sets[-1][1]) == set(config.RAW_FEATURES), "last step must equal the model's inputs"
    return sets


def feature_set_tradeoff(
    make_pipeline,
    X_all_train: pd.DataFrame,
    y_train: pd.Series,
    X_all: pd.DataFrame,
    targets: dict[str, pd.Series],
) -> pd.DataFrame:
    """Churn PR-AUC (training CV) and proxy strength (whole book) per feature set.

    ``make_pipeline(cols)`` returns an unfitted pipeline for those raw columns.
    The test set is not used: churn accuracy is cross-validated on training data
    and the proxy test never looks at churn.
    """
    rows = []
    for name, cols in exclusion_steps():
        pipe = make_pipeline(cols)
        _, folds = evaluation.cross_validate_oof(pipe, X_all_train[cols], y_train)
        proxies = proxy_strength(pipe, X_all[cols], targets)
        rows.append(
            {
                "feature_set": name,
                "n_raw_features": len(cols),
                "cv_pr_auc_mean": folds["pr_auc"].mean(),
                "cv_pr_auc_std": folds["pr_auc"].std(ddof=1),
                **{f"proxy_auc_{k}": v for k, v in proxies.items()},
            }
        )
    return pd.DataFrame(rows)


def group_outcomes(
    groups: pd.DataFrame,
    y: pd.Series,
    proba: pd.Series,
    threshold: float,
    offered: pd.Series,
) -> pd.DataFrame:
    """Per-group outcome metrics for every column of ``groups``.

    ``recall`` (share of the group's churners the model flags) is the
    equal-opportunity measure; ``offer_rate_ratio`` is the adverse impact ratio
    of receiving a retention offer relative to the best-treated group (the
    four-fifths rule flags values below 0.8). The ``*_p_value`` columns are
    two-sided Fisher exact tests of the group against everyone else, so a
    ratio below 0.8 can be read next to whether the gap is distinguishable
    from noise.
    """
    df = pd.DataFrame({"y": y, "p": proba, "offered": offered.astype(bool)}).join(groups)
    df["flag"] = df["p"] >= threshold
    rows = []
    for attr in groups.columns:
        order = [g for g in GROUP_ORDER.get(attr, sorted(df[attr].unique())) if g in set(df[attr])]
        for g in order:
            d = df[df[attr] == g]
            churn, stay = d[d.y == 1], d[d.y == 0]
            rest = df[df[attr] != g]
            rest_churn = rest[rest.y == 1]
            rec_lo, rec_hi = wilson_interval(int(churn.flag.sum()), len(churn))
            off_lo, off_hi = wilson_interval(int(d.offered.sum()), len(d))
            rows.append(
                {
                    "attribute": attr,
                    "group": g,
                    "customers": len(d),
                    "churners": int(d.y.sum()),
                    "actual_churn_rate": d.y.mean(),
                    "mean_predicted_churn": d.p.mean(),
                    "flag_rate": d.flag.mean(),
                    "recall": churn.flag.mean() if len(churn) else np.nan,
                    "recall_ci_low": rec_lo,
                    "recall_ci_high": rec_hi,
                    "precision": d.loc[d.flag, "y"].mean() if d.flag.any() else np.nan,
                    "false_positive_rate": stay.flag.mean() if len(stay) else np.nan,
                    "offer_rate": d.offered.mean(),
                    "offer_rate_ci_low": off_lo,
                    "offer_rate_ci_high": off_hi,
                    "churner_offer_rate": churn.offered.mean() if len(churn) else np.nan,
                    "recall_p_value": _fisher(churn.flag, rest_churn.flag),
                    "offer_rate_p_value": _fisher(d.offered, rest.offered),
                    "churner_offer_rate_p_value": _fisher(churn.offered, rest_churn.offered),
                }
            )
    out = pd.DataFrame(rows)
    for col, ratio in [("recall", "recall_ratio"), ("offer_rate", "offer_rate_ratio"),
                       ("churner_offer_rate", "churner_offer_rate_ratio")]:
        out[ratio] = out[col] / out.groupby("attribute")[col].transform("max")
    return out


def audit_headline(audit: pd.DataFrame, overall_recall: float, gap: float = 0.05) -> str:
    """Chart title: names any group whose recall trails the overall rate by more than ``gap``."""
    low = audit[audit["recall"] < overall_recall - gap]
    if low.empty:
        return "Churners in every group are flagged at similar rates"
    names = ", ".join(f"{g} ({r:.0%})" for g, r in zip(low["group"], low["recall"]))
    return f"Churners are flagged at similar rates across groups; {names} trails the {overall_recall:.0%} average"
