"""Candidate models and their hyper-parameter search spaces.

Models are listed from simplest to most complex. That order matters: the
champion is the *simplest* model whose cross-validated PR-AUC is within one
standard error of the best (see ``select_champion``), a standard
model-risk-management choice that favours explainability when the accuracy
difference is just noise.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from lightgbm import LGBMClassifier
from scipy.stats import loguniform, randint, uniform
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from xgboost import XGBClassifier

from . import config
from .features import build_preprocessor


@dataclass
class ModelSpec:
    name: str
    label: str
    estimator: object
    scale_numeric: bool
    param_space: dict = field(default_factory=dict)
    n_iter: int = 30
    # Wrap the tuned classifier in Platt scaling so it outputs probabilities
    # (needed for the SVM, whose raw output is a distance to the margin).
    calibrate: bool = False
    is_tree: bool = False

    def pipeline(self, raw_cols: list[str] | None = None) -> Pipeline:
        steps = build_preprocessor(raw_cols, scale_numeric=self.scale_numeric)
        return Pipeline(steps + [("clf", clone(self.estimator))])


def _prefixed(space: dict) -> dict:
    return {f"clf__{k}": v for k, v in space.items()}


def calibrated(pipeline: Pipeline) -> Pipeline:
    """Same pipeline with its classifier wrapped in sigmoid (Platt) calibration."""
    clf = pipeline.named_steps["clf"]
    wrapper = CalibratedClassifierCV(clone(clf), method="sigmoid", ensemble=False, cv=config.CV_FOLDS)
    return clone(pipeline).set_params(clf=wrapper)


def model_specs(seed: int = config.RANDOM_STATE) -> list[ModelSpec]:
    """Return the candidate models, simplest first."""
    return [
        ModelSpec(
            name="logistic_regression",
            label="Logistic regression",
            estimator=LogisticRegression(max_iter=5000, random_state=seed),
            scale_numeric=True,
            param_space=_prefixed(
                {
                    "alpha": loguniform(1e-4, 10),
                    "l1_ratio": [0.0, 0.5, 1.0],
                    "class_weight": [None, "balanced"],
                }
            ),
            n_iter=30,
        ),
        ModelSpec(
            name="svm_rbf",
            label="SVM (RBF kernel)",
            estimator=SVC(kernel="rbf", random_state=seed),
            scale_numeric=True,
            param_space=_prefixed(
                {
                    "C": loguniform(0.1, 100),
                    "gamma": loguniform(1e-3, 0.3),
                    "class_weight": [None, "balanced"],
                }
            ),
            n_iter=25,
            calibrate=True,
        ),
        ModelSpec(
            name="random_forest",
            label="Random forest",
            estimator=RandomForestClassifier(n_estimators=300, n_jobs=1, random_state=seed),
            scale_numeric=False,
            param_space=_prefixed(
                {
                    "max_depth": [None, 8, 12, 16, 24],
                    "min_samples_leaf": [1, 2, 4, 8],
                    "max_features": ["sqrt", 0.3, 0.5, 0.7],
                    "class_weight": [None, "balanced_subsample"],
                }
            ),
            n_iter=20,
            is_tree=True,
        ),
        ModelSpec(
            name="lightgbm",
            label="LightGBM",
            estimator=LGBMClassifier(
                n_estimators=500,
                subsample_freq=1,
                n_jobs=1,
                random_state=seed,
                verbose=-1,
            ),
            scale_numeric=False,
            param_space=_prefixed(
                {
                    "n_estimators": randint(200, 1200),
                    "learning_rate": loguniform(0.01, 0.2),
                    "num_leaves": randint(8, 64),
                    "min_child_samples": randint(5, 60),
                    "subsample": uniform(0.6, 0.4),
                    "colsample_bytree": uniform(0.5, 0.5),
                    "reg_lambda": loguniform(1e-3, 10),
                }
            ),
            n_iter=40,
            is_tree=True,
        ),
        ModelSpec(
            name="xgboost",
            label="XGBoost",
            estimator=XGBClassifier(
                n_estimators=500,
                tree_method="hist",
                eval_metric="logloss",
                n_jobs=1,
                random_state=seed,
            ),
            scale_numeric=False,
            param_space=_prefixed(
                {
                    "n_estimators": randint(200, 1200),
                    "learning_rate": loguniform(0.01, 0.2),
                    "max_depth": randint(3, 9),
                    "min_child_weight": loguniform(0.5, 10),
                    "subsample": uniform(0.6, 0.4),
                    "colsample_bytree": uniform(0.5, 0.5),
                    "reg_lambda": loguniform(1e-2, 10),
                    "gamma": uniform(0, 1),
                }
            ),
            n_iter=40,
            is_tree=True,
        ),
    ]


def build_stacking(tuned: dict[str, Pipeline], seed: int = config.RANDOM_STATE) -> Pipeline:
    """Stack the tuned base models with a logistic-regression meta-learner.

    Each base model keeps its own preprocessing, so the stack takes raw columns.
    Pass the *uncalibrated* tuned pipelines: the SVM then contributes its
    decision function, which the meta-learner rescales itself.
    """
    base = [(name, clone(pipe)) for name, pipe in tuned.items()]
    stack = StackingClassifier(
        estimators=base,
        final_estimator=LogisticRegression(max_iter=5000, random_state=seed),
        cv=config.CV_FOLDS,
        stack_method="auto",
        n_jobs=-1,
    )
    return Pipeline([("clf", stack)])


def select_champion(cv_table, order: list[str]) -> str:
    """One-standard-error rule over models listed simplest-first.

    ``cv_table`` has columns ``model``, ``cv_pr_auc_mean`` and ``cv_pr_auc_std``.
    """
    t = cv_table.set_index("model")
    best = t["cv_pr_auc_mean"].idxmax()
    se = t.loc[best, "cv_pr_auc_std"] / np.sqrt(config.CV_FOLDS)
    bar = t.loc[best, "cv_pr_auc_mean"] - se
    for name in order:
        if name in t.index and t.loc[name, "cv_pr_auc_mean"] >= bar:
            return name
    return best
