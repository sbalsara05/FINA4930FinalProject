"""Feature engineering and preprocessing.

Everything here is wrapped in scikit-learn transformers so that the exact same
steps run during cross-validation, on the hold-out test set and when scoring new
customers: no hand-applied preprocessing that could leak or drift.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, PowerTransformer

from . import config


def add_engineered_features(X: pd.DataFrame) -> pd.DataFrame:
    """Add ratio/flag features whose inputs are present in ``X``."""
    X = X.copy()
    cols = set(X.columns)
    if {"Total_Trans_Amt", "Total_Trans_Ct"} <= cols:
        X["Avg_Trans_Value"] = X["Total_Trans_Amt"] / X["Total_Trans_Ct"].clip(lower=1)
    if "Total_Revolving_Bal" in cols:
        X["Zero_Revolving_Bal"] = (X["Total_Revolving_Bal"] == 0).astype(int)
    if {"Total_Trans_Ct", "Total_Relationship_Count"} <= cols:
        X["Trans_Ct_per_Product"] = X["Total_Trans_Ct"] / X["Total_Relationship_Count"].clip(lower=1)
    return X


def engineered_columns_for(raw_cols: list[str]) -> list[str]:
    """Names of engineered features that can be built from ``raw_cols``."""
    probe = pd.DataFrame(np.ones((1, len(raw_cols))), columns=raw_cols)
    return [c for c in add_engineered_features(probe).columns if c not in raw_cols]


def _engineered_feature_names(transformer, input_features) -> list[str]:
    cols = list(input_features)
    return cols + engineered_columns_for(cols)


def build_preprocessor(
    raw_cols: list[str] | None = None,
    scale_numeric: bool = False,
    engineer: bool = True,
) -> list[tuple[str, object]]:
    """Return pipeline steps: optional feature engineering + column encoding.

    ``scale_numeric=True`` applies a Yeo-Johnson power transform + standardization
    to numeric columns, which logistic regression and SVMs need (spend and credit
    limit are heavily right-skewed). Tree ensembles get the raw values.
    """
    raw_cols = list(raw_cols or config.RAW_FEATURES)
    cat_cols = [c for c in raw_cols if c in config.CATEGORICAL_COLS]
    num_cols = [c for c in raw_cols if c not in config.CATEGORICAL_COLS]
    if engineer:
        num_cols += engineered_columns_for(raw_cols)

    numeric = PowerTransformer(method="yeo-johnson", standardize=True) if scale_numeric else "passthrough"
    encoder = ColumnTransformer(
        transformers=[
            ("num", numeric, num_cols),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                cat_cols,
            ),
        ],
        verbose_feature_names_out=False,
    )
    steps: list[tuple[str, object]] = []
    if engineer:
        steps.append(
            (
                "engineer",
                FunctionTransformer(
                    add_engineered_features,
                    validate=False,
                    feature_names_out=_engineered_feature_names,
                ),
            )
        )
    steps.append(("encode", encoder))
    return steps


def original_feature_of(encoded_name: str) -> str:
    """Map a one-hot column such as 'Income_Category_$60K - $80K' back to its source."""
    for cat in config.CATEGORICAL_COLS:
        if encoded_name.startswith(cat + "_"):
            return cat
    return encoded_name
