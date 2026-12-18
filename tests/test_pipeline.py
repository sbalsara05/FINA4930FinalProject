import numpy as np
import pandas as pd
import pytest

from churn import config, data, economics, fairness, features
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


def test_model_inputs_exclude_protected_attributes_and_proxies(dataset):
    X, _ = dataset
    assert set(config.PROTECTED_ATTRIBUTES) <= set(config.EXCLUDED_FEATURES)
    assert not set(config.RAW_FEATURES) & set(config.EXCLUDED_FEATURES)
    assert not set(X.columns) & set(config.EXCLUDED_FEATURES)
    assert set(config.RAW_FEATURES) | set(config.EXCLUDED_FEATURES) == set(config.CANDIDATE_FEATURES)


def test_fitted_model_ignores_excluded_columns(dataset):
    """Even if a caller passes the excluded columns, the pipeline drops them."""
    X, y = dataset
    attrs = data.load_audit_attributes()
    X_extra = X.join(attrs).iloc[:800]
    spec = next(s for s in model_specs() if s.name == "lightgbm")
    model = spec.pipeline().fit(X_extra, y.iloc[:800])
    used = set(model[:-1].get_feature_names_out())
    assert not {features.original_feature_of(f) for f in used} & set(config.EXCLUDED_FEATURES)
    scrambled = X_extra.copy()
    rng = np.random.default_rng(0)
    for c in config.EXCLUDED_FEATURES:
        scrambled[c] = rng.permutation(scrambled[c].to_numpy())
    assert np.array_equal(model.predict_proba(X_extra)[:, 1], model.predict_proba(scrambled)[:, 1])


def test_group_outcomes_recall_and_ratios():
    groups = pd.DataFrame({"Gender": ["Female"] * 4 + ["Male"] * 4})
    y = pd.Series([1, 1, 0, 0, 1, 1, 0, 0])
    p = pd.Series([0.9, 0.8, 0.1, 0.2, 0.9, 0.1, 0.1, 0.1])
    offered = p > 0.5
    out = fairness.group_outcomes(groups, y, p, 0.5, offered).set_index("group")
    assert out.loc["Female", "recall"] == 1.0
    assert out.loc["Male", "recall"] == 0.5
    assert out.loc["Male", "recall_ratio"] == 0.5
    assert out.loc["Male", "offer_rate_ratio"] == 0.5
    assert 0 < out.loc["Male", "recall_p_value"] <= 1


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


def test_champion_is_best_cross_validated_model():
    t = pd.DataFrame(
        {
            "model": ["simple", "complex"],
            "cv_pr_auc_mean": [0.950, 0.952],
            "cv_pr_auc_std": [0.01, 0.01],
        }
    )
    assert select_champion(t, ["simple", "complex"]) == "complex"
    t.loc[0, "cv_pr_auc_mean"] = 0.952  # exact tie goes to the simpler model
    assert select_champion(t, ["simple", "complex"]) == "simple"
