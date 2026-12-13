"""SHAP explanations: global drivers and per-customer reason codes.

Reason codes matter for the business: a retention agent calling a customer
needs to know *why* the model flagged them ("transactions down 45% vs Q1,
3 inactive months"), and model-risk reviewers need to see the model relies on
sensible behaviour rather than artefacts.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

with warnings.catch_warnings():  # shap pulls in tqdm, which warns when ipywidgets is absent
    warnings.simplefilter("ignore")
    import shap

from . import config
from .features import add_engineered_features, original_feature_of

MONEY = {"Credit_Limit", "Total_Trans_Amt", "Total_Revolving_Bal", "Avg_Trans_Value"}
RATIOS = {"Total_Amt_Chng_Q4_Q1", "Total_Ct_Chng_Q4_Q1", "Avg_Utilization_Ratio", "Trans_Ct_per_Product"}


def supports_shap(pipeline) -> bool:
    clf = pipeline.named_steps["clf"]
    return hasattr(clf, "feature_importances_") or isinstance(clf, LogisticRegression)


def shap_by_feature(pipeline, X: pd.DataFrame, background: pd.DataFrame | None = None) -> pd.DataFrame:
    """SHAP values (log-odds scale) with one-hot columns summed back to their source feature."""
    pre = pipeline[:-1]
    clf = pipeline.named_steps["clf"]
    Xt = pre.transform(X)
    names = list(pre.get_feature_names_out())

    with warnings.catch_warnings():  # notice about LightGBM output format; handled below
        warnings.simplefilter("ignore", UserWarning)
        if hasattr(clf, "feature_importances_"):
            values = shap.TreeExplainer(clf).shap_values(Xt)
        elif isinstance(clf, LogisticRegression):
            bg = pre.transform(background if background is not None else X)
            values = shap.LinearExplainer(clf, bg).shap_values(Xt)
        else:
            raise NotImplementedError(f"No fast SHAP explainer for {type(clf).__name__}")

    values = np.asarray(values)
    if values.ndim == 3:  # (n, features, classes) for some sklearn trees
        values = values[:, :, 1]
    sv = pd.DataFrame(values, columns=names, index=X.index)
    return sv.T.groupby([original_feature_of(c) for c in names]).sum().T


def global_importance(shap_df: pd.DataFrame) -> pd.DataFrame:
    imp = shap_df.abs().mean().sort_values(ascending=False)
    return pd.DataFrame(
        {
            "feature": imp.index,
            "label": [config.FEATURE_LABELS.get(f, f) for f in imp.index],
            "mean_abs_shap": imp.values,
        }
    )


def _fmt(feature: str, value) -> str:
    if isinstance(value, str):
        return value
    if feature in MONEY:
        return f"${value:,.0f}"
    if feature in RATIOS:
        return f"{value:.2f}"
    if feature == "Zero_Revolving_Bal":
        return "yes" if value else "no"
    return f"{value:,.0f}"


def reason_codes(shap_df: pd.DataFrame, X: pd.DataFrame, top_k: int = 3) -> pd.Series:
    """Top-k features pushing each customer's churn risk *up*, as readable text."""
    Xf = add_engineered_features(X)
    out = {}
    for idx, row in shap_df.iterrows():
        pos = row[row > 0].sort_values(ascending=False).head(top_k)
        out[idx] = "; ".join(
            f"{config.FEATURE_LABELS.get(f, f)} = {_fmt(f, Xf.at[idx, f])}" for f in pos.index
        )
    return pd.Series(out, name="top_risk_drivers")
