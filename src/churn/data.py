"""Loading, validating and splitting the BankChurners dataset."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config


def load_raw(path: str | Path = config.DATA_PATH) -> pd.DataFrame:
    """Read the CSV exactly as downloaded from Kaggle."""
    return pd.read_csv(path)


def clean(df: pd.DataFrame, require_target: bool = True) -> pd.DataFrame:
    """Drop leakage/redundant columns, build the 0/1 target and check the schema.

    ``require_target=False`` lets the same function prepare new, unlabeled
    customers for scoring.
    """
    df = df.copy()
    leak_cols = [c for c in df.columns if c.startswith(config.LEAKAGE_PREFIX)]
    df = df.drop(columns=leak_cols)

    if {"Credit_Limit", "Total_Revolving_Bal", "Avg_Open_To_Buy"} <= set(df.columns):
        gap = (df["Credit_Limit"] - df["Total_Revolving_Bal"] - df["Avg_Open_To_Buy"]).abs()
        if gap.max() > 1e-6:
            raise ValueError("Avg_Open_To_Buy is no longer Credit_Limit - Total_Revolving_Bal")
    df = df.drop(columns=[c for c in config.REDUNDANT_COLS if c in df.columns])

    missing = [c for c in config.RAW_FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Missing expected feature columns: {missing}")
    if df[config.RAW_FEATURES].isna().any().any():
        raise ValueError("Unexpected missing values in feature columns")

    if config.RAW_TARGET_COL in df.columns:
        df[config.TARGET_COL] = (df[config.RAW_TARGET_COL] == config.CHURN_LABEL).astype(int)
        df = df.drop(columns=[config.RAW_TARGET_COL])
    elif require_target:
        raise ValueError(f"Column {config.RAW_TARGET_COL!r} is required")

    if config.ID_COL in df.columns:
        if not df[config.ID_COL].is_unique:
            raise ValueError("CLIENTNUM is not unique")
        df = df.set_index(config.ID_COL)
    return df


def load_dataset(path: str | Path = config.DATA_PATH) -> tuple[pd.DataFrame, pd.Series]:
    """Return the model's input features X (indexed by CLIENTNUM) and target y.

    X holds only ``config.RAW_FEATURES``: protected attributes and their proxies
    are not in it, so no model can be trained on them by accident.
    """
    df = clean(load_raw(path))
    return df[config.RAW_FEATURES], df[config.TARGET_COL]


def load_audit_attributes(path: str | Path = config.DATA_PATH) -> pd.DataFrame:
    """The columns excluded from the model, for fairness auditing only."""
    df = clean(load_raw(path))
    return df[list(config.EXCLUDED_FEATURES)]


def split(
    X: pd.DataFrame, y: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Stratified hold-out split; the test set is touched only for final evaluation."""
    return train_test_split(
        X,
        y,
        test_size=config.TEST_SIZE,
        stratify=y,
        random_state=config.RANDOM_STATE,
    )


def churn_rate_by(df: pd.DataFrame, col: str, y: pd.Series, bins=None) -> pd.DataFrame:
    """Churn rate and customer count per value (or bin) of ``col``."""
    key = pd.cut(df[col], bins=bins) if bins is not None else df[col]
    out = (
        pd.DataFrame({"key": key, "churned": y.values})
        .groupby("key", observed=True)["churned"]
        .agg(customers="size", churn_rate="mean")
        .reset_index()
        .rename(columns={"key": col})
    )
    out["churn_rate"] = out["churn_rate"].astype(float)
    return out


def summarize(X: pd.DataFrame, y: pd.Series) -> dict:
    return {
        "customers": int(len(X)),
        "churners": int(y.sum()),
        "churn_rate": float(np.round(y.mean(), 4)),
        "features": int(X.shape[1]),
    }
