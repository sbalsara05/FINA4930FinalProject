"""Static charts for the report and the presentation deck.

One consistent look: system sans, hairline solid grid, thin marks, blue for
retained / model, orange for churned / comparison, gray for de-emphasis, a
dashed secondary-ink line for every reference value.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.ticker import FuncFormatter, PercentFormatter  # noqa: E402
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve  # noqa: E402

from . import config  # noqa: E402

BLUE = "#257de0"
ORANGE = "#f47230"
RED = "#ec4647"
MUTED = "#c2c2c2"
INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SEQ_BLUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
SEQ_CMAP = LinearSegmentedColormap.from_list("seq_blue", SEQ_BLUE)

def _money_label(v: float, compact: bool) -> str:
    sign = "-" if v < 0 else ""
    v = abs(v)
    if not compact:
        return f"{sign}${v:,.0f}"
    k = v / 1000
    return f"{sign}${k:,.0f}K" if float(k).is_integer() else f"{sign}${k:,.1f}K"


def money_axis(ax, which: str = "y") -> None:
    """Dollar ticks: in full below $10,000, compact ($25K) on an axis that reaches it."""
    lo, hi = ax.get_ylim() if which == "y" else ax.get_xlim()
    compact = max(abs(lo), abs(hi)) >= 10_000
    fmt = FuncFormatter(lambda v, _: _money_label(v, compact))
    (ax.yaxis if which == "y" else ax.xaxis).set_major_formatter(fmt)


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.titlecolor": INK,
            "axes.labelcolor": INK2,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "grid.linestyle": "-",
            "xtick.color": INK2,
            "ytick.color": INK2,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "legend.frameon": False,
            "legend.fontsize": 9,
            "lines.linewidth": 2,
            "lines.solid_capstyle": "round",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
            "savefig.facecolor": "white",
        }
    )


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def _ref_line(ax, y, label, horizontal=True):
    if horizontal:
        ax.axhline(y, color=INK2, lw=1.5, ls=(0, (6, 4)), zorder=3)
        ax.annotate(label, xy=(1, y), xycoords=("axes fraction", "data"), xytext=(0, 4),
                    textcoords="offset points", ha="right", va="bottom", fontsize=8, color=INK2)
    else:
        ax.axvline(y, color=INK2, lw=1.5, ls=(0, (6, 4)), zorder=3)
        ax.annotate(label, xy=(y, 1), xycoords=("data", "axes fraction"), xytext=(4, -2),
                    textcoords="offset points", ha="left", va="top", fontsize=8, color=INK2)


# --------------------------------------------------------------------------- EDA

def churn_rate_panels(X: pd.DataFrame, y: pd.Series, path: Path) -> Path:
    """Small multiples: churn rate by the behaviours the VP asked about."""
    from .data import churn_rate_by

    base = y.mean()
    panels = [
        ("Months_Inactive_12_mon", None, "Inactive months in last 12"),
        ("Contacts_Count_12_mon", None, "Contacts with the bank in last 12 months"),
        ("Total_Relationship_Count", None, "Products held with the bank"),
        ("Total_Trans_Ct", [0, 40, 60, 80, 100, 140], "Transactions in last 12 months"),
        ("Total_Ct_Chng_Q4_Q1", [0, 0.4, 0.55, 0.7, 0.85, 1.0, 4.0], "Transaction count, Q4 vs Q1 (ratio)"),
        ("Total_Revolving_Bal", [-1, 0, 500, 1000, 1500, 2000, 2600], "Revolving balance ($)"),
    ]
    labels_override = {
        "Total_Trans_Ct": ["<40", "40-59", "60-79", "80-99", "100+"],
        "Total_Ct_Chng_Q4_Q1": ["<0.40", "0.40-0.54", "0.55-0.69", "0.70-0.84", "0.85-0.99", "1.0+"],
        "Total_Revolving_Bal": ["$0", "1-500", "501-1K", "1K-1.5K", "1.5K-2K", "2K+"],
    }
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.2))
    for ax, (col, bins, title) in zip(axes.flat, panels):
        t = churn_rate_by(X, col, y, bins=bins)
        names = labels_override.get(col, [str(v) for v in t[col]])
        ticks = [f"{n}\nn={c:,}" for n, c in zip(names, t["customers"])]
        xs = np.arange(len(t))
        ax.bar(xs, t["churn_rate"], width=0.6, color=BLUE, zorder=2)
        for x, r in zip(xs, t["churn_rate"]):
            ax.text(x, r + 0.015, f"{r:.0%}", ha="center", va="bottom", fontsize=8, color=INK)
        ax.set_xticks(xs, ticks, fontsize=7.5)
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.set_ylim(0, min(1.12, max(t["churn_rate"].max() * 1.25, base * 2)))
        ax.grid(axis="x", visible=False)
        ax.set_title(title)
        ax.axhline(base, color=INK2, lw=1.5, ls=(0, (6, 4)), zorder=3)
    fig.suptitle("Churn rate rises with inactivity, service contacts and falling card usage",
                 x=0.01, y=0.995, ha="left", fontsize=13, fontweight="bold", color=INK)
    fig.text(0.01, 0.945, f"Share of customers who closed their account, by group. Dashed line = average across "
             f"all {len(y):,} customers ({base:.0%}). n = customers in group.", ha="left", fontsize=9.5, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return _save(fig, path)


def transaction_scatter(X: pd.DataFrame, y: pd.Series, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 5.2))
    for flag, color, label in [(0, BLUE, "Existing customer"), (1, ORANGE, "Closed account (churned)")]:
        m = y.values == flag
        ax.scatter(X.loc[m, "Total_Trans_Ct"], X.loc[m, "Total_Trans_Amt"], s=9, alpha=0.45,
                   color=color, edgecolors="white", linewidths=0.3, label=label, zorder=2)
    money_axis(ax, "y")
    ax.set_xlabel("Transactions in last 12 months")
    ax.set_ylabel("Spend in last 12 months")
    ax.set_title("Churners cluster at low transaction counts and low spend")
    ax.legend(loc="upper left", markerscale=2)
    return _save(fig, path)


# ----------------------------------------------------------------- model results

def model_comparison(table: pd.DataFrame, champion: str, path: Path) -> Path:
    """Dot plot of cross-validated (with ±1 sd) and test PR-AUC per model."""
    t = table.sort_values("cv_pr_auc_mean")
    ys = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(8, 0.55 * len(t) + 1.6))
    ax.errorbar(t["cv_pr_auc_mean"], ys + 0.12, xerr=t["cv_pr_auc_std"], fmt="o", color=BLUE,
                ms=7, mec="white", mew=1.5, elinewidth=2, capsize=0, label="Cross-validated (train, ±1 sd)", zorder=3)
    ax.plot(t["test_pr_auc"], ys - 0.12, "D", color=ORANGE, ms=7, mec="white", mew=1.5,
            label="Hold-out test set", zorder=3)
    labels = [f"{l}  (champion)" if m == champion else l for m, l in zip(t["model"], t["label"])]
    ax.set_yticks(ys, labels)
    for tick, m in zip(ax.get_yticklabels(), t["model"]):
        if m == champion:
            tick.set_fontweight("bold")
            tick.set_color(INK)
    lo = min(t["cv_pr_auc_mean"].min(), t["test_pr_auc"].min())
    ax.set_xlim(max(0, lo - 0.05), 1.0)
    ax.set_xlabel("PR-AUC (average precision); higher is better, random = 0.16")
    ax.grid(axis="y", visible=False)
    ax.set_title("Model comparison: tree ensembles clearly beat linear models and SVM")
    ax.legend(loc="lower right")
    return _save(fig, path)


def pr_roc_curves(y_true, curves: dict[str, np.ndarray], path: Path) -> Path:
    """``curves`` maps label -> probabilities; first entry is drawn in blue, second in orange."""
    colors = [BLUE, ORANGE]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.6))
    for (label, p), c in zip(curves.items(), colors):
        prec, rec, _ = precision_recall_curve(y_true, p)
        a1.plot(rec, prec, color=c, label=label)
        fpr, tpr, _ = roc_curve(y_true, p)
        a2.plot(fpr, tpr, color=c, label=label)
    base = np.mean(y_true)
    _ref_line(a1, base, f"Random ({base:.0%} churn rate)")
    a2.plot([0, 1], [0, 1], color=INK2, lw=1.5, ls=(0, (6, 4)))
    a2.text(0.62, 0.55, "Random", color=INK2, fontsize=8, rotation=0)
    a1.set(xlabel="Recall (share of churners caught)", ylabel="Precision (share of flags that churn)",
           xlim=(0, 1), ylim=(0, 1.02))
    a1.set_title("Precision-recall, hold-out test set")
    a2.set(xlabel="False positive rate", ylabel="True positive rate", xlim=(0, 1), ylim=(0, 1.02))
    a2.set_title("ROC, hold-out test set")
    a1.legend(loc="lower left")
    a2.legend(loc="lower right")
    fig.tight_layout()
    return _save(fig, path)


def gains_chart(y_true, proba, path: Path) -> Path:
    order = np.argsort(-np.asarray(proba), kind="stable")
    ys = np.asarray(y_true)[order]
    x = np.arange(1, len(ys) + 1) / len(ys)
    cap = np.cumsum(ys) / ys.sum()
    fig, ax = plt.subplots(figsize=(7, 4.8))
    ax.plot(x, cap, color=BLUE, label="Contact in model-score order")
    ax.plot([0, 1], [0, 1], color=INK2, lw=1.5, ls=(0, (6, 4)), label="Contact at random")
    ax.plot([0, ys.mean(), 1], [0, 1, 1], color=MUTED, lw=1.5, label="Perfect model")
    for frac in (0.10, 0.20):
        i = int(np.ceil(frac * len(ys))) - 1
        ax.plot(x[i], cap[i], "o", color=BLUE, ms=8, mec="white", mew=2, zorder=4)
        ax.annotate(f"Top {frac:.0%} of customers\ncontains {cap[i]:.0%} of churners", (x[i], cap[i]),
                    xytext=(14, -26), textcoords="offset points", fontsize=8.5, color=INK)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set(xlabel="Share of customers contacted", ylabel="Share of all churners reached", xlim=(0, 1), ylim=(0, 1.02))
    ax.set_title("Cumulative gains on the hold-out test set")
    ax.legend(loc="lower right")
    return _save(fig, path)


def calibration_chart(y_true, proba, path: Path, n_bins: int = 10,
                      label: str = "Champion model (out-of-fold, all customers)") -> Path:
    """Reliability diagram with fixed-width bins (quantile bins collapse when most scores are ~0)."""
    y_true, proba = np.asarray(y_true), np.asarray(proba)
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(proba, edges[1:-1]), 0, n_bins - 1)
    rows = [(proba[idx == b].mean(), y_true[idx == b].mean(), (idx == b).sum()) for b in range(n_bins) if (idx == b).any()]
    mean_pred, frac_pos, counts = map(np.array, zip(*rows))
    fig, ax = plt.subplots(figsize=(5.8, 5.2))
    ax.plot([0, 1], [0, 1], color=INK2, lw=1.5, ls=(0, (6, 4)), label="Perfectly calibrated")
    ax.plot(mean_pred, frac_pos, "-o", color=BLUE, ms=7, mec="white", mew=2, label=label)
    for x, yv, n in zip(mean_pred, frac_pos, counts):
        if x < 0.05:
            continue  # the crowded lowest bin is described in the note instead
        ax.annotate(f"n={n:,}", (x, yv), xytext=(8, -4), textcoords="offset points", fontsize=7.5, color=INK2)
    ax.text(0.98, 0.03, f"{counts[0]:,} of {counts.sum():,} customers score below 10%\n"
            f"(observed churn {frac_pos[0]:.1%}). n = customers per bin.",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color=INK2)
    ax.set(xlabel="Predicted churn probability (10 equal-width bins)", ylabel="Observed churn rate", xlim=(0, 1), ylim=(0, 1.02))
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_title("Calibration: predicted risk matches observed churn")
    ax.legend(loc="upper left")
    return _save(fig, path)


def confusion_chart(y_true, proba, threshold: float, path: Path) -> Path:
    cm = confusion_matrix(y_true, (np.asarray(proba) >= threshold).astype(int))
    fig, ax = plt.subplots(figsize=(5, 4.2))
    ax.imshow(cm, cmap=SEQ_CMAP, vmin=0, vmax=cm.max() * 1.15)
    ax.grid(False)
    names = ["Stays", "Churns"]
    for i in range(2):
        for j in range(2):
            v = cm[i, j]
            ax.text(j, i, f"{v:,}\n({v / cm[i].sum():.0%} of row)", ha="center", va="center", fontsize=10,
                    color="white" if v > cm.max() * 0.5 else INK)
    ax.set_xticks([0, 1], [f"Predicted {n.lower()}" for n in names])
    ax.set_yticks([0, 1], [f"Actually {n.lower()}" for n in names])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(f"Confusion matrix at threshold {threshold:.2f}")
    return _save(fig, path)


# ---------------------------------------------------------------- explainability

def importance_chart(imp: pd.DataFrame, path: Path, top_n: int = 12) -> Path:
    t = imp.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.38 * len(t) + 1.4))
    ax.barh(t["label"], t["mean_abs_shap"], height=0.6, color=BLUE, zorder=2)
    for yv, v in enumerate(t["mean_abs_shap"]):
        ax.text(v, yv, f" {v:.2f}", va="center", fontsize=8, color=INK)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Mean |SHAP value| (impact on churn log-odds)")
    ax.set_title("What drives the churn score: transaction behaviour dominates")
    return _save(fig, path)


def dependence_panels(shap_df: pd.DataFrame, Xf: pd.DataFrame, features: list[str], path: Path) -> Path:
    n = len(features)
    cols = 3
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(13, 3.7 * rows))
    for ax, f in zip(np.atleast_1d(axes).flat, features):
        ax.scatter(Xf[f], shap_df[f], s=7, alpha=0.35, color=BLUE, edgecolors="none", zorder=2)
        ax.axhline(0, color=INK2, lw=1.5, ls=(0, (6, 4)))
        ax.set_title(config.FEATURE_LABELS.get(f, f))
        ax.set_ylabel("Effect on churn log-odds")
        if f in {"Total_Trans_Amt", "Total_Revolving_Bal", "Credit_Limit"}:
            money_axis(ax, "x")
    for ax in np.atleast_1d(axes).flat[n:]:
        ax.set_visible(False)
    fig.suptitle("How each behaviour moves churn risk (above the dashed line = raises risk)",
                 x=0.01, ha="left", fontsize=13, fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return _save(fig, path)


def coefficient_chart(coefs: pd.DataFrame, path: Path, top_n: int = 14) -> Path:
    """Standardized logistic-regression coefficients (interpretable benchmark)."""
    t = coefs.reindex(coefs["coef"].abs().sort_values(ascending=False).index).head(top_n).iloc[::-1]
    colors = [RED if c > 0 else BLUE for c in t["coef"]]
    fig, ax = plt.subplots(figsize=(8, 0.38 * len(t) + 1.6))
    ax.barh(t["label"], t["coef"], height=0.6, color=colors, zorder=2)
    ax.axvline(0, color=AXIS, lw=1)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Coefficient on standardized feature (log-odds per 1 sd)")
    ax.set_title("Logistic regression: red raises churn risk, blue lowers it")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=RED, label="Raises churn risk"), Patch(color=BLUE, label="Lowers churn risk")],
              loc="lower right")
    return _save(fig, path)


def ablation_chart(abl: pd.DataFrame, path: Path) -> Path:
    t = abl.iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.barh(t["feature_set"], t["cv_pr_auc_mean"], xerr=t["cv_pr_auc_std"], height=0.55, color=BLUE,
            error_kw={"ecolor": INK2, "elinewidth": 1.2}, zorder=2)
    for yv, (v, sd) in enumerate(zip(t["cv_pr_auc_mean"], t["cv_pr_auc_std"])):
        ax.text(v + sd + 0.015, yv, f"{v:.2f}", va="center", fontsize=9, color=INK)
    ax.set_xlim(0, 1.1)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Cross-validated PR-AUC (random = 0.16)")
    ax.set_title("Spending and transaction behaviour carry almost all the signal")
    return _save(fig, path)


# ------------------------------------------------------------------- economics

def profit_chart(curve: pd.DataFrame, random_curve: pd.DataFrame, strategies: pd.DataFrame, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(curve["share_targeted"], curve["net_value"], color=BLUE, label="Contact in order of expected value (model)")
    ax.plot(random_curve["share_targeted"], random_curve["net_value"], color=MUTED, label="Contact at random")
    ax.axhline(0, color=AXIS, lw=1)
    for _, r in strategies.iterrows():
        marker, color = ("o", BLUE) if r["is_model"] else ("D", ORANGE)
        ax.plot(r["share_targeted"], r["net_value"], marker, color=color, ms=8, mec="white", mew=2, zorder=4)
        right = r["share_targeted"] > 0.8
        ax.annotate(r["strategy"], (r["share_targeted"], r["net_value"]), xytext=(-10 if right else 8, 6),
                    textcoords="offset points", ha="right" if right else "left", fontsize=8.5, color=INK)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set(xlabel="Share of customers contacted", ylabel="Net campaign value (hold-out test set)", xlim=(0, 1.0))
    money_axis(ax, "y")
    ax.set_title("Retention campaign value: target the few, not the many")
    ax.legend(loc="lower left")
    return _save(fig, path)


def sensitivity_heatmap(grid: pd.DataFrame, path: Path, scale: float = 1.0, scale_label: str = "") -> Path:
    pv = grid.pivot(index="save_rate", columns="incentive_cost", values="net_value") * scale
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.imshow(pv.values, cmap=SEQ_CMAP, aspect="auto", origin="lower", vmin=0)
    ax.grid(False)
    vmax = pv.values.max()
    for i in range(pv.shape[0]):
        for j in range(pv.shape[1]):
            v = pv.values[i, j]
            ax.text(j, i, f"${v / 1000:,.0f}K", ha="center", va="center", fontsize=9,
                    color="white" if v > vmax * 0.55 else INK)
    ax.set_xticks(range(pv.shape[1]), [f"${c:,.0f}" for c in pv.columns])
    ax.set_yticks(range(pv.shape[0]), [f"{s:.0%}" for s in pv.index])
    ax.set_xlabel("Incentive cost per accepted offer")
    ax.set_ylabel("Offer save rate")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(f"Net campaign value under different assumptions{scale_label}")
    return _save(fig, path)


def risk_value_map(scored: pd.DataFrame, path: Path, breakeven: tuple[np.ndarray, np.ndarray] | None = None) -> Path:
    fig, ax = plt.subplots(figsize=(9, 5.4))
    styles = [("No action", MUTED, 6), ("Low-cost nudge", ORANGE, 12), ("Retention offer", BLUE, 12)]
    for action, color, size in styles:
        m = scored["action"] == action
        ax.scatter(scored.loc[m, "clv"], scored.loc[m, "churn_probability"], s=size, alpha=0.6, color=color,
                   edgecolors="white", linewidths=0.3, label=f"{action} ({m.sum():,})", zorder=2)
    if breakeven is not None:
        ax.plot(breakeven[0], breakeven[1], color=INK2, lw=1.5, ls=(0, (6, 4)), zorder=3)
        ax.annotate("Break-even line: an offer pays for itself above it", (breakeven[0][-1], breakeven[1][-1]),
                    xytext=(0, -16), textcoords="offset points", ha="right", fontsize=8.5, color=INK2)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set(xlabel="Customer lifetime value (3-year, discounted)", ylabel="Predicted churn probability", ylim=(0, 1.02))
    money_axis(ax, "x")
    ax.set_title("Who gets a retention offer: high risk AND enough value to justify the spend")
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], loc="upper right", markerscale=1.8)
    return _save(fig, path)


# ------------------------------------------------------------------ fair lending

def fairness_tradeoff_chart(t: pd.DataFrame, path: Path) -> Path:
    """Small multiples: churn accuracy vs how well the inputs reconstruct each protected attribute."""
    proxy_cols = [c for c in t.columns if c.startswith("proxy_auc_")]
    ys = np.arange(len(t))[::-1]
    fig, axes = plt.subplots(1, 1 + len(proxy_cols), figsize=(13.5, 0.62 * len(t) + 2.0), sharey=True,
                             gridspec_kw={"width_ratios": [1.25] + [1] * len(proxy_cols)})
    ax = axes[0]
    ax.errorbar(t["cv_pr_auc_mean"], ys, xerr=t["cv_pr_auc_std"], fmt="o", color=BLUE, ms=8,
                mec="white", mew=1.5, elinewidth=2, capsize=0, zorder=3)
    for yv, v in zip(ys, t["cv_pr_auc_mean"]):
        ax.annotate(f"{v:.3f}", (v, yv), xytext=(0, 9), textcoords="offset points", ha="center",
                    fontsize=8.5, color=INK)
    ax.set_xlim(0.90, 1.0)
    ax.set_title("Churn accuracy (PR-AUC)")
    ax.set_xlabel("Cross-validated, training set")
    ax.set_yticks(ys, t["feature_set"])
    ax.get_yticklabels()[-1].set_fontweight("bold")
    for ax, col in zip(axes[1:], proxy_cols):
        ax.plot(t[col], ys, "o", color=BLUE, ms=8, mec="white", mew=1.5, zorder=3)
        for yv, v in zip(ys, t[col]):
            ax.annotate(f"{v:.2f}", (v, yv), xytext=(0, 9), textcoords="offset points", ha="center",
                        fontsize=8.5, color=INK)
        ax.axvline(0.5, color=INK2, lw=1.5, ls=(0, (6, 4)), zorder=2)
        ax.annotate("coin flip", xy=(0.5, 0), xycoords=("data", "axes fraction"), xytext=(4, 3),
                    textcoords="offset points", ha="left", va="bottom", fontsize=8, color=INK2)
        ax.set_xlim(0.45, 1.05)
        ax.set_title(f"Inputs reveal: {col.replace('proxy_auc_', '')}")
        ax.set_xlabel("ROC-AUC (0.5 = no information)")
    for ax in axes:
        ax.grid(axis="y", visible=False)
        ax.set_ylim(ys.min() - 0.6, ys.max() + 0.6)
    fig.suptitle("Removing protected attributes and their proxies costs little accuracy",
                 x=0.01, ha="left", fontsize=13, fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return _save(fig, path)


def group_audit_chart(audit: pd.DataFrame, overall_recall: float, path: Path, title: str) -> Path:
    """Share of each group's churners the model flags (equal opportunity), one panel per attribute."""
    attrs = list(dict.fromkeys(audit["attribute"]))
    sizes = [int((audit["attribute"] == a).sum()) for a in attrs]
    fig, axes = plt.subplots(len(attrs), 1, figsize=(9, 0.48 * sum(sizes) + 1.15 * len(attrs) + 0.6),
                             sharex=True, gridspec_kw={"height_ratios": sizes})
    for i, (ax, a) in enumerate(zip(np.atleast_1d(axes), attrs)):
        d = audit[audit["attribute"] == a].iloc[::-1]
        ys = np.arange(len(d))
        err = np.vstack([d["recall"] - d["recall_ci_low"], d["recall_ci_high"] - d["recall"]])
        ax.barh(ys, d["recall"], height=0.6, color=BLUE, xerr=err,
                error_kw={"ecolor": INK2, "elinewidth": 1.2}, zorder=2)
        for yv, (r, lo, hi) in enumerate(zip(d["recall"], d["recall_ci_low"], d["recall_ci_high"])):
            ax.annotate(f"{r:.0%}  ({lo:.0%}-{hi:.0%})", xy=(1, yv), xycoords=("axes fraction", "data"),
                        xytext=(8, 0), textcoords="offset points", va="center", fontsize=8.5, color=INK)
        ax.set_yticks(ys, [f"{g}  ({n:,} churners)" for g, n in zip(d["group"], d["churners"])], fontsize=8.5)
        ax.axvline(overall_recall, color=INK2, lw=1.5, ls=(0, (6, 4)), zorder=3)
        if i == 0:
            ax.annotate(f"All customers {overall_recall:.0%}", xy=(overall_recall, 1),
                        xycoords=("data", "axes fraction"), xytext=(-4, 3), textcoords="offset points",
                        ha="right", va="bottom", fontsize=8, color=INK2)
            ax.annotate("Flagged  (95% CI)", xy=(1, 1), xycoords="axes fraction", xytext=(8, 3),
                        textcoords="offset points", ha="left", va="bottom", fontsize=8, color=INK2)
        ax.set_xlim(0, 1.0)
        ax.set_ylim(-0.6, len(d) - 0.4)
        ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.grid(axis="y", visible=False)
        ax.set_title(a, pad=4 if i else 16)
    np.atleast_1d(axes)[-1].set_xlabel("Share of each group's churners the model flags (whisker = 95% CI)")
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return _save(fig, path)
