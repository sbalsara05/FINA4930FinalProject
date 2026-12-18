"""End-to-end pipeline: EDA -> tuning -> model selection -> evaluation -> explainability
-> fair-lending audit -> retention economics -> scored customer list -> saved model.

The model sees only card-usage and relationship features (config.RAW_FEATURES).
Protected attributes (age, sex, marital status) and their proxies are loaded
separately and used only to audit outcomes by group.

Writes result tables to reports/, charts to graphs/ and the model to models/.

Usage:
    python scripts/train.py            # full run (~10-20 min on 4 cores)
    python scripts/train.py --quick    # smoke test with tiny search budgets
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score  # noqa: E402
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402

from churn import config, data, economics, evaluation, explain, fairness, plots  # noqa: E402
from churn.features import add_engineered_features  # noqa: E402
from churn.models import ModelSpec, build_stacking, calibrated, model_specs, select_champion  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

COMPLEXITY_ORDER = ["logistic_regression", "svm_rbf", "random_forest", "lightgbm", "xgboost", "stacking"]
T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def tune(spec: ModelSpec, X, y, n_iter: int) -> tuple[Pipeline, Pipeline, dict, float]:
    """Randomized search; returns (final model, raw tuned pipeline, best params, best CV PR-AUC)."""
    cv = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    search = RandomizedSearchCV(
        spec.pipeline(),
        spec.param_space,
        n_iter=n_iter,
        scoring={"pr_auc": "average_precision", "roc_auc": "roc_auc"},
        refit="pr_auc",
        cv=cv,
        n_jobs=-1,
        random_state=config.RANDOM_STATE,
    )
    search.fit(X, y)
    raw = search.best_estimator_
    final = calibrated(raw).fit(X, y) if spec.calibrate else raw
    params = {k.replace("clf__", ""): (v.item() if hasattr(v, "item") else v) for k, v in search.best_params_.items()}
    return final, raw, params, float(search.best_score_)


def main(quick: bool = False) -> None:
    plots.apply_style()
    for d in (config.MODELS_DIR, config.REPORTS_DIR, config.FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)
    fig = config.FIGURES_DIR
    A = config.DEFAULT_ASSUMPTIONS

    # ------------------------------------------------------------------ data + EDA
    X, y = data.load_dataset()
    attrs = data.load_audit_attributes()  # audit only: never passed to a model
    log(f"Loaded {data.summarize(X, y)}; model inputs: {', '.join(config.RAW_FEATURES)}")
    log(f"Excluded from the model: {', '.join(config.EXCLUDED_FEATURES)}")
    plots.churn_rate_panels(X, y, fig / "01_churn_rate_by_behavior.png")
    plots.transaction_scatter(X, y, fig / "02_transactions_vs_spend.png")
    X_train, X_test, y_train, y_test = data.split(X, y)
    log(f"Train {len(X_train):,} / test {len(X_test):,} (churn {y_train.mean():.3f} / {y_test.mean():.3f})")

    # ------------------------------------------------------------------ tuning
    specs = model_specs()
    tuned: dict[str, Pipeline] = {}
    raw_tuned: dict[str, Pipeline] = {}
    best_params: dict[str, dict] = {}
    for spec in specs:
        n_iter = 3 if quick else spec.n_iter
        log(f"Tuning {spec.label} ({n_iter} candidates x {config.CV_FOLDS} folds)")
        tuned[spec.name], raw_tuned[spec.name], best_params[spec.name], score = tune(spec, X_train, y_train, n_iter)
        log(f"  best CV PR-AUC {score:.4f}  params {best_params[spec.name]}")

    log("Fitting stacked ensemble of the tuned models")
    stack = build_stacking(raw_tuned).fit(X_train, y_train)
    all_models = {**tuned, "stacking": stack}
    labels = {s.name: s.label for s in specs} | {"stacking": "Stacked ensemble"}

    # ------------------------------------------------------------------ evaluation
    rows, test_proba, oof_store = [], {}, {}
    for name, model in all_models.items():
        log(f"Evaluating {labels[name]}")
        oof, folds = evaluation.cross_validate_oof(model, X_train, y_train)
        thr = evaluation.best_f1_threshold(y_train, oof)
        p_test = model.predict_proba(X_test)[:, 1]
        m = evaluation.classification_metrics(y_test, p_test, thr)
        ap_lo, ap_hi = evaluation.bootstrap_ci(y_test, p_test, average_precision_score)
        auc_lo, auc_hi = evaluation.bootstrap_ci(y_test, p_test, roc_auc_score)
        test_proba[name], oof_store[name] = p_test, oof
        rows.append(
            {
                "model": name,
                "label": labels[name],
                "cv_pr_auc_mean": folds["pr_auc"].mean(),
                "cv_pr_auc_std": folds["pr_auc"].std(ddof=1),
                "cv_roc_auc_mean": folds["roc_auc"].mean(),
                "cv_roc_auc_std": folds["roc_auc"].std(ddof=1),
                **{f"test_{k}": v for k, v in m.items()},
                "test_pr_auc_ci_low": ap_lo,
                "test_pr_auc_ci_high": ap_hi,
                "test_roc_auc_ci_low": auc_lo,
                "test_roc_auc_ci_high": auc_hi,
            }
        )
    comparison = pd.DataFrame(rows)
    champion = select_champion(comparison, COMPLEXITY_ORDER)
    comparison["champion"] = comparison["model"] == champion
    comparison.round(4).to_csv(config.REPORTS_DIR / "model_comparison.csv", index=False)
    log(f"Champion (highest cross-validated PR-AUC): {labels[champion]}")
    print(comparison[["label", "cv_pr_auc_mean", "cv_pr_auc_std", "test_pr_auc", "test_roc_auc",
                      "test_f1", "test_recall", "test_precision", "test_brier"]].round(3).to_string(index=False))

    champ_model = all_models[champion]
    p_champ = test_proba[champion]
    thr = float(comparison.loc[comparison.model == champion, "test_threshold"].iloc[0])

    plots.model_comparison(comparison, champion, fig / "03_model_comparison.png")
    plots.pr_roc_curves(y_test, {labels[champion]: p_champ, "Logistic regression (baseline)":
                                 test_proba["logistic_regression"]}, fig / "04_pr_roc_curves.png")
    plots.gains_chart(y_test, p_champ, fig / "05_cumulative_gains.png")
    plots.confusion_chart(y_test, p_champ, thr, fig / "07_confusion_matrix.png")
    preds = pd.DataFrame({"churned": y_test} | {f"p_{k}": v.round(5) for k, v in test_proba.items()}, index=X_test.index)
    preds.to_csv(config.REPORTS_DIR / "test_predictions.csv")
    gains = evaluation.gains_table(y_test, p_champ)
    gains.round(4).to_csv(config.REPORTS_DIR / "gains_table_test.csv", index=False)

    # ------------------------------------------------------------------ explainability
    explainer_name = champion if explain.supports_shap(champ_model) else max(
        ["random_forest", "lightgbm", "xgboost"],
        key=lambda n: comparison.set_index("model").loc[n, "cv_pr_auc_mean"],
    )
    log(f"SHAP explanations from {labels[explainer_name]}")
    shap_test = explain.shap_by_feature(all_models[explainer_name], X_test)
    importance = explain.global_importance(shap_test)
    importance.round(4).to_csv(config.REPORTS_DIR / "feature_importance_shap.csv", index=False)
    plots.importance_chart(importance, fig / "08_shap_importance.png")
    behaviour = [f for f in importance["feature"] if f not in config.CATEGORICAL_COLS][:6]
    plots.dependence_panels(shap_test, add_engineered_features(X_test), behaviour, fig / "09_shap_dependence.png")

    lr = tuned["logistic_regression"]
    coefs = pd.DataFrame({"feature": lr.named_steps["encode"].get_feature_names_out(), "coef": lr.named_steps["clf"].coef_.ravel()})
    coefs["label"] = [config.FEATURE_LABELS.get(f, f.replace("_", " ")) for f in coefs["feature"]]
    coefs["odds_ratio_per_sd"] = np.exp(coefs["coef"])
    coefs.round(4).to_csv(config.REPORTS_DIR / "logistic_coefficients.csv", index=False)
    plots.coefficient_chart(coefs, fig / "10_logistic_coefficients.png")

    # ------------------------------------------------------------------ ablation
    # Same tuned tree model as the explanations (the champion when it is a single tree model).
    log(f"Ablation: which feature groups carry the signal? ({labels[explainer_name]})")
    abl_spec = next(s for s in specs if s.name == explainer_name)
    abl_params = {f"clf__{k}": v for k, v in best_params[explainer_name].items()}
    abl_rows, cols = [], []
    for group, gcols in config.FEATURE_GROUPS.items():
        cols = cols + gcols
        pipe = abl_spec.pipeline(cols).set_params(**abl_params)
        oof_abl, folds = evaluation.cross_validate_oof(pipe, X_train[cols], y_train)
        name = group if len(abl_rows) == 0 else f"+ {group}"
        flag = oof_abl >= thr
        abl_rows.append({"feature_set": name, "n_raw_features": len(cols),
                         "cv_pr_auc_mean": folds["pr_auc"].mean(), "cv_pr_auc_std": folds["pr_auc"].std(ddof=1),
                         "cv_roc_auc_mean": folds["roc_auc"].mean(),
                         "oof_precision_at_cutoff": precision_score(y_train, flag, zero_division=0),
                         "oof_recall_at_cutoff": recall_score(y_train, flag, zero_division=0)})
    ablation = pd.DataFrame(abl_rows)
    ablation.round(4).to_csv(config.REPORTS_DIR / "feature_group_ablation.csv", index=False)
    plots.ablation_chart(ablation, fig / "11_feature_group_ablation.png")

    # ------------------------------------------------------------------ fair lending: proxies
    log("Fair lending: accuracy cost of excluding protected attributes and proxies")
    X_all = X.join(attrs)[config.CANDIDATE_FEATURES]
    tradeoff = fairness.feature_set_tradeoff(
        lambda c: abl_spec.pipeline(c).set_params(**abl_params),
        X_all.loc[X_train.index], y_train, X_all, fairness.proxy_targets(attrs),
    )
    tradeoff.round(4).to_csv(config.REPORTS_DIR / "fairness_feature_tradeoff.csv", index=False)
    plots.fairness_tradeoff_chart(tradeoff, fig / "15_fairness_feature_tradeoff.png")
    print(tradeoff.round(3).to_string(index=False))

    # ------------------------------------------------------------------ economics (test set)
    log("Retention economics on the hold-out test set")
    val_test = economics.customer_value(X_test, A)
    clv = val_test["clv"].to_numpy()
    ev = economics.expected_offer_value(p_champ, clv, A)
    yt = y_test.to_numpy()
    n_test = len(yt)
    k10, k20 = int(np.ceil(0.1 * n_test)), int(np.ceil(0.2 * n_test))
    rank = np.argsort(-p_champ, kind="stable")
    top10 = np.zeros(n_test, bool); top10[rank[:k10]] = True
    top20 = np.zeros(n_test, bool); top20[rank[:k20]] = True
    strategies = {
        "No campaign": (np.zeros(n_test, bool), False),
        "Offer to everyone": (np.ones(n_test, bool), False),
        "Rule: inactive 3+ months": (X_test["Months_Inactive_12_mon"].to_numpy() >= 3, False),
        "Rule: transactions down 40%+": (X_test["Total_Ct_Chng_Q4_Q1"].to_numpy() < 0.6, False),
        "Model: top 10% risk": (top10, True),
        "Model: top 20% risk": (top20, True),
        "Model: everyone flagged (F1 cut-off)": (p_champ >= thr, True),
        "Model: expected value > 0": (ev > 0, True),
        "Perfect foresight (upper bound)": (economics.realized_offer_value(yt, clv, A) > 0, False),
    }
    strat_rows = []
    for sname, (mask, is_model) in strategies.items():
        strat_rows.append({"strategy": sname, "is_model": is_model, **economics.campaign_value(yt, mask, clv, A)})
    strat = pd.DataFrame(strat_rows)
    scale = 10_000 / n_test
    strat["net_value_per_10k_customers"] = strat["net_value"] * scale
    strat.round(4).to_csv(config.REPORTS_DIR / "retention_strategy_comparison.csv", index=False)
    print(strat[["strategy", "customers_targeted", "churner_coverage", "precision", "net_value",
                 "net_value_per_10k_customers"]].round(3).to_string(index=False))

    curve = economics.profit_curve(yt, ev, clv, A)
    everyone = strat.loc[strat.strategy == "Offer to everyone", "net_value"].iloc[0]
    random_curve = pd.DataFrame({"share_targeted": [0, 1], "net_value": [0, everyone]})
    markers = strat[strat.strategy.isin(["Rule: inactive 3+ months", "Rule: transactions down 40%+",
                                         "Model: expected value > 0", "Offer to everyone"])]
    plots.profit_chart(curve, random_curve, markers, fig / "12_profit_curve.png")

    grid = economics.sensitivity_grid(yt, p_champ, X_test, base=A)
    grid["net_value_per_10k_customers"] = grid["net_value"] * scale
    grid.round(2).to_csv(config.REPORTS_DIR / "sensitivity_grid.csv", index=False)
    plots.sensitivity_heatmap(grid, fig / "13_sensitivity_heatmap.png", scale=scale,
                              scale_label=" (per 10,000 customers)")

    # ------------------------------------------------------------------ score the whole book out-of-fold
    log("Scoring every customer out-of-fold (each score from a model that never saw that customer)")
    cv = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE + 2)
    oof_all = pd.Series(np.nan, index=X.index)
    reasons = pd.Series("", index=X.index, dtype=object)
    for tr, te in cv.split(X, y):
        mdl = clone(champ_model).fit(X.iloc[tr], y.iloc[tr])
        oof_all.iloc[te] = mdl.predict_proba(X.iloc[te])[:, 1]
        exp_mdl = mdl if explainer_name == champion else clone(all_models[explainer_name]).fit(X.iloc[tr], y.iloc[tr])
        sv = explain.shap_by_feature(exp_mdl, X.iloc[te], background=X.iloc[tr])
        reasons.iloc[te] = explain.reason_codes(sv, X.iloc[te]).reindex(X.index[te]).values
    book_val = economics.customer_value(X, A)
    scored = pd.concat([X, book_val.round(2)], axis=1)
    scored["churned"] = y
    scored["churn_probability"] = oof_all.round(4)
    scored["risk_decile"] = pd.qcut(oof_all.rank(method="first", ascending=False), 10, labels=range(1, 11)).astype(int)
    scored["expected_offer_value"] = economics.expected_offer_value(oof_all, scored["clv"], A).round(2)
    scored["breakeven_probability"] = np.round(economics.breakeven_probability(scored["clv"], A), 4)
    scored["action"] = economics.assign_action(oof_all, scored["expected_offer_value"], thr)
    # Reason codes only make sense for customers the playbook acts on.
    scored["top_risk_drivers"] = reasons.where(scored["action"] != "No action", "")
    scored.to_csv(config.REPORTS_DIR / "scored_customers.csv")
    log(f"Book OOF PR-AUC {average_precision_score(y, oof_all):.4f}, ROC-AUC {roc_auc_score(y, oof_all):.4f}")
    plots.calibration_chart(y, oof_all, fig / "06_calibration.png")

    # ------------------------------------------------------------------ fair lending: outcomes
    log("Fair lending: outcomes by protected group (out-of-fold scores, all customers)")
    audit = fairness.group_outcomes(fairness.audit_groups(attrs), y, oof_all, thr,
                                    scored["action"] == "Retention offer")
    audit.round(4).to_csv(config.REPORTS_DIR / "fairness_group_audit.csv", index=False)
    overall_recall = float((oof_all[y == 1] >= thr).mean())
    plots.group_audit_chart(audit, overall_recall, fig / "16_fairness_group_audit.png",
                            fairness.audit_headline(audit, overall_recall))
    print(audit[["attribute", "group", "customers", "churners", "actual_churn_rate", "mean_predicted_churn",
                 "recall", "precision", "offer_rate", "offer_rate_ratio", "churner_offer_rate"]]
          .round(3).to_string(index=False))

    existing = scored[scored["churned"] == 0]
    target_list = existing[existing["action"] == "Retention offer"].sort_values("expected_offer_value", ascending=False)
    keep = ["churn_probability", "risk_decile", "clv", "annual_revenue", "expected_offer_value", "action",
            "top_risk_drivers", "Card_Category", "Total_Trans_Ct", "Total_Ct_Chng_Q4_Q1",
            "Months_Inactive_12_mon", "Contacts_Count_12_mon", "Total_Revolving_Bal", "Total_Relationship_Count"]
    target_list[keep].to_csv(config.REPORTS_DIR / "retention_target_list.csv")
    be_x = np.linspace(max(1.0, scored["clv"].quantile(0.02)), scored["clv"].max(), 200)
    plots.risk_value_map(existing, fig / "14_risk_value_map_existing.png",
                         breakeven=(be_x, economics.breakeven_probability(be_x, A)))
    action_summary = (scored.groupby(["action", "churned"]).size().unstack(fill_value=0)
                      .rename(columns={0: "existing", 1: "already_churned"}))
    action_summary.to_csv(config.REPORTS_DIR / "action_summary.csv")
    print(action_summary)

    # ------------------------------------------------------------------ deployment model
    log("Refitting champion on all 10,127 customers for deployment")
    deploy = clone(champ_model).fit(X, y)
    joblib.dump(deploy, config.MODELS_DIR / "churn_model.joblib", compress=3)
    champ_row = comparison.set_index("model").loc[champion]
    ev_row = strat.set_index("strategy").loc["Model: expected value > 0"]
    meta = {
        "champion": champion,
        "champion_label": labels[champion],
        "explainer_model": explainer_name,
        "best_params": best_params.get(champion, "stack of tuned models"),
        "decision_threshold_f1": thr,
        "features": config.RAW_FEATURES,
        "excluded_features": config.EXCLUDED_FEATURES,
        "fairness_audit": {
            "min_recall_ratio": float(audit["recall_ratio"].min()),
            "min_offer_rate_ratio": float(audit["offer_rate_ratio"].min()),
            "min_churner_offer_rate_ratio": float(audit["churner_offer_rate_ratio"].min()),
        },
        "trained_on_rows": int(len(X)),
        "assumptions": A.to_dict(),
        "test_metrics": {k.replace("test_", ""): float(v) for k, v in champ_row.items() if str(k).startswith("test_")},
        "cv_pr_auc": [float(champ_row["cv_pr_auc_mean"]), float(champ_row["cv_pr_auc_std"])],
        "book_oof_pr_auc": float(average_precision_score(y, oof_all)),
        "book_oof_roc_auc": float(roc_auc_score(y, oof_all)),
        "retention_campaign_test": {k: (float(v) if isinstance(v, (int, float, np.number)) else v)
                                    for k, v in ev_row.items()},
        "all_best_params": best_params,
        "library_versions": {"python": sys.version.split()[0], "scikit-learn": sklearn.__version__,
                             "pandas": pd.__version__, "numpy": np.__version__},
        "quick_mode": quick,
    }
    (config.MODELS_DIR / "model_metadata.json").write_text(json.dumps(meta, indent=2, default=str))
    log("Done.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="tiny search budgets for a fast smoke test")
    main(quick=ap.parse_args().quick)
