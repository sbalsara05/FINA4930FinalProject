"""Turning churn probabilities into a retention-spend decision.

For a customer with churn probability p and lifetime value V, sending a
retention offer is worth (in expectation):

    EV = p * save_rate * (V - incentive)          # churners we keep, net of the incentive
         - (1 - p) * uptake * incentive           # loyal customers who take a gift they didn't need
         - contact_cost                           # cost of reaching anyone

The bank should send offers only where EV > 0, highest EV first. On labeled
hold-out data we replace p with the true outcome y to get the *realized* value
of a targeting strategy (still in expectation over whether the offer works).
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from .config import DEFAULT_ASSUMPTIONS, BusinessAssumptions


def customer_value(X: pd.DataFrame, a: BusinessAssumptions = DEFAULT_ASSUMPTIONS) -> pd.DataFrame:
    """Annual revenue, annual profit and discounted lifetime value per customer.

    Revenue = net interchange on 12-month spend + net interest on the revolving
    balance. Annual fees are ignored (not in the data), so value is conservative.
    """
    interchange = a.net_interchange_rate * X["Total_Trans_Amt"]
    interest = a.net_interest_margin * X["Total_Revolving_Bal"]
    revenue = interchange + interest
    profit = (revenue - a.annual_servicing_cost).clip(lower=0)
    return pd.DataFrame(
        {
            "interchange_revenue": interchange,
            "interest_revenue": interest,
            "annual_revenue": revenue,
            "annual_profit": profit,
            "clv": profit * a.annuity_factor,
        },
        index=X.index,
    )


def expected_offer_value(proba, clv, a: BusinessAssumptions = DEFAULT_ASSUMPTIONS) -> np.ndarray:
    p, v = np.asarray(proba, dtype=float), np.asarray(clv, dtype=float)
    return (
        p * a.save_rate * (v - a.incentive_cost)
        - (1 - p) * a.non_churner_uptake * a.incentive_cost
        - a.contact_cost
    )


def realized_offer_value(y_true, clv, a: BusinessAssumptions = DEFAULT_ASSUMPTIONS) -> np.ndarray:
    """Per-customer value of contacting them, given whether they actually churned."""
    return expected_offer_value(np.asarray(y_true, dtype=float), clv, a)


def breakeven_probability(clv, a: BusinessAssumptions = DEFAULT_ASSUMPTIONS) -> np.ndarray:
    """Churn probability above which an offer pays for itself, for a given CLV."""
    v = np.asarray(clv, dtype=float)
    d, u, s, f = a.incentive_cost, a.non_churner_uptake, a.save_rate, a.contact_cost
    gain = s * (v - d) + u * d
    with np.errstate(divide="ignore", invalid="ignore"):
        p = (u * d + f) / gain
    return np.where(gain > 0, np.clip(p, 0, np.inf), np.inf)


def campaign_value(y_true, target_mask, clv, a: BusinessAssumptions = DEFAULT_ASSUMPTIONS) -> dict:
    target_mask = np.asarray(target_mask, dtype=bool)
    y_true = np.asarray(y_true)
    realized = realized_offer_value(y_true, clv, a)
    n_t = int(target_mask.sum())
    return {
        "customers_targeted": n_t,
        "share_targeted": n_t / len(y_true),
        "churners_reached": int(y_true[target_mask].sum()),
        "churner_coverage": float(y_true[target_mask].sum() / max(y_true.sum(), 1)),
        "precision": float(y_true[target_mask].mean()) if n_t else 0.0,
        "spend": float(
            n_t * a.contact_cost
            + a.incentive_cost
            * (a.save_rate * y_true[target_mask].sum() + a.non_churner_uptake * (1 - y_true[target_mask]).sum())
        ),
        "net_value": float(realized[target_mask].sum()),
    }


def profit_curve(y_true, ranking_score, clv, a: BusinessAssumptions = DEFAULT_ASSUMPTIONS) -> pd.DataFrame:
    """Cumulative realized value when contacting customers in order of ``ranking_score``."""
    order = np.argsort(-np.asarray(ranking_score), kind="stable")
    realized = realized_offer_value(y_true, clv, a)[order]
    n = len(order)
    return pd.DataFrame(
        {
            "share_targeted": np.arange(1, n + 1) / n,
            "net_value": np.cumsum(realized),
        }
    )


def sensitivity_grid(
    y_true,
    proba,
    X: pd.DataFrame,
    save_rates=(0.10, 0.20, 0.30, 0.40, 0.50),
    incentive_costs=(25, 50, 75, 100, 150),
    base: BusinessAssumptions = DEFAULT_ASSUMPTIONS,
) -> pd.DataFrame:
    """Net value of model-driven targeting (EV > 0) as the two softest assumptions move.

    Targeting is re-derived under each scenario: the policy adapts to the
    economics, so the value can never go below zero (worst case: contact nobody).
    """
    rows = []
    for s in save_rates:
        for d in incentive_costs:
            a = replace(base, save_rate=s, incentive_cost=d)
            clv = customer_value(X, a)["clv"].to_numpy()
            ev = expected_offer_value(proba, clv, a)
            res = campaign_value(y_true, ev > 0, clv, a)
            rows.append({"save_rate": s, "incentive_cost": d, **res})
    return pd.DataFrame(rows)


def assign_action(proba, ev, watch_threshold: float) -> np.ndarray:
    """Three-tier playbook for the retention team."""
    proba, ev = np.asarray(proba), np.asarray(ev)
    return np.select(
        [ev > 0, proba >= watch_threshold],
        ["Retention offer", "Low-cost nudge"],
        default="No action",
    )
