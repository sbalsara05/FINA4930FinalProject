import numpy as np
import pandas as pd
import pytest

from churn import config, data, economics, features
from churn.models import model_specs, select_champion


@pytest.fixture(scope="module")
def dataset():
    return data.load_dataset()


def test_leakage_and_redundant_columns_removed(dataset):
    X, y = dataset
    assert not any(c.startswith(config.LEAKAGE_PREFIX) for c in X.columns)
    assert "Avg_Open_To_Buy" not in X.columns
    assert config.RAW_TARGET_COL not in X.columns
    assert list(X.columns) == config.RAW_FEATURES


def test_target_definition(dataset):
    X, y = dataset
    assert len(X) == 10_127
    assert y.sum() == 1_627  # "Attrited Customer" rows
    assert set(y.unique()) == {0, 1}


def test_split_is_stratified_and_disjoint(dataset):
    X, y = dataset
    X_tr, X_te, y_tr, y_te = data.split(X, y)
    assert set(X_tr.index).isdisjoint(X_te.index)
    assert abs(y_tr.mean() - y_te.mean()) < 0.005


def test_engineered_features_are_finite(dataset):
    X, _ = dataset
    Xf = features.add_engineered_features(X)
    for c in config.ENGINEERED_FEATURES:
        assert c in Xf.columns
        assert np.isfinite(Xf[c]).all()


def test_clean_scores_unlabeled_rows():
    raw = data.load_raw().head(5).drop(columns=[config.RAW_TARGET_COL])
    out = data.clean(raw, require_target=False)
    assert config.TARGET_COL not in out.columns
    assert len(out) == 5


def test_pipelines_fit_and_predict_probabilities(dataset):
    X, y = dataset
    Xs, ys = X.iloc[:600], y.iloc[:600]
    for spec in model_specs():
        if spec.name == "svm_rbf":
            continue  # no predict_proba until calibrated
        p = spec.pipeline().fit(Xs, ys).predict_proba(Xs.iloc[:10])[:, 1]
        assert ((p >= 0) & (p <= 1)).all()


def test_breakeven_probability_gives_zero_expected_value():
    a = config.DEFAULT_ASSUMPTIONS
    clv = np.array([300.0, 800.0, 2000.0])
    p = economics.breakeven_probability(clv, a)
    assert np.allclose(economics.expected_offer_value(p, clv, a), 0, atol=1e-9)
    assert (np.diff(p) < 0).all()  # more valuable customers justify offers at lower risk


def test_campaign_value_matches_per_customer_sum():
    a = config.DEFAULT_ASSUMPTIONS
    y = np.array([1, 0, 1, 0])
    clv = np.array([500.0, 500.0, 100.0, 900.0])
    mask = np.array([True, True, False, True])
    res = economics.campaign_value(y, mask, clv, a)
    expected = economics.realized_offer_value(y, clv, a)[mask].sum()
    assert res["net_value"] == pytest.approx(expected)
    assert res["customers_targeted"] == 3


def test_customer_value_is_non_negative(dataset):
    X, _ = dataset
    v = economics.customer_value(X)
    assert (v["clv"] >= 0).all()
    assert v["annual_revenue"].mean() > 0


def test_one_standard_error_rule_prefers_simpler_model():
    t = pd.DataFrame(
        {
            "model": ["simple", "complex"],
            "cv_pr_auc_mean": [0.950, 0.952],
            "cv_pr_auc_std": [0.01, 0.01],
        }
    )
    assert select_champion(t, ["simple", "complex"]) == "simple"
    t.loc[0, "cv_pr_auc_mean"] = 0.90
    assert select_champion(t, ["simple", "complex"]) == "complex"
