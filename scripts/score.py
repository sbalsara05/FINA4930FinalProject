"""Score new cardholders with the saved model and produce a retention action list.

Input: a CSV with the model's input columns (config.RAW_FEATURES; Attrition_Flag
optional). Age, gender, marital status and the other excluded columns are not
needed, and are ignored if present.
Output: one row per customer with churn probability, lifetime value, expected
value of a retention offer, recommended action and the top risk drivers.

Usage:
    python scripts/score.py path/to/customers.csv --out reports/new_scores.csv

Note: scoring customers the model was trained on (e.g. the original Kaggle file)
gives in-sample probabilities pulled toward each customer's known outcome. For
honest scores on the training book use reports/scored_customers.csv, which
train.py builds out-of-fold.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import joblib  # noqa: E402
import pandas as pd  # noqa: E402

from churn import config, data, economics, explain  # noqa: E402


def score(df: pd.DataFrame, model, meta: dict) -> pd.DataFrame:
    a = replace(config.DEFAULT_ASSUMPTIONS, **{k: v for k, v in meta["assumptions"].items() if k != "annuity_factor"})
    clean = data.clean(df, require_target=False)
    X = clean[config.RAW_FEATURES]
    proba = model.predict_proba(X)[:, 1]
    value = economics.customer_value(X, a)
    out = pd.DataFrame(index=X.index)
    out["churn_probability"] = proba.round(4)
    out["clv"] = value["clv"].round(2)
    out["annual_revenue"] = value["annual_revenue"].round(2)
    out["expected_offer_value"] = economics.expected_offer_value(proba, value["clv"], a).round(2)
    out["action"] = economics.assign_action(proba, out["expected_offer_value"], meta["decision_threshold_f1"])
    if explain.supports_shap(model):
        flagged = out["action"] != "No action"
        out["top_risk_drivers"] = ""
        if flagged.any():
            Xf = X.loc[flagged]
            out.loc[flagged, "top_risk_drivers"] = explain.reason_codes(explain.shap_by_feature(model, Xf), Xf)
    return out.sort_values("expected_offer_value", ascending=False)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", type=Path, help="customers to score")
    ap.add_argument("--out", type=Path, default=config.REPORTS_DIR / "new_customer_scores.csv")
    ap.add_argument("--model", type=Path, default=config.MODELS_DIR / "churn_model.joblib")
    args = ap.parse_args()

    model = joblib.load(args.model)
    meta = json.loads((args.model.parent / "model_metadata.json").read_text())
    scored = score(pd.read_csv(args.csv), model, meta)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    scored.to_csv(args.out)
    counts = scored["action"].value_counts().to_dict()
    print(f"Scored {len(scored):,} customers with {meta['champion_label']} -> {args.out}")
    print(f"Actions: {counts}")
    print(f"Expected value of recommended offers: ${scored.loc[scored.action == 'Retention offer', 'expected_offer_value'].sum():,.0f}")


if __name__ == "__main__":
    main()
