"""Project-wide paths, column groups and business assumptions.

Every number a stakeholder might challenge (interchange rate, offer cost, save
rate, ...) lives in ``BusinessAssumptions`` so it can be changed in one place
and the whole analysis re-run.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "BankChurners.csv"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = PROJECT_ROOT / "graphs"

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

ID_COL = "CLIENTNUM"
RAW_TARGET_COL = "Attrition_Flag"
TARGET_COL = "churned"
CHURN_LABEL = "Attrited Customer"

# The last two columns of the Kaggle file are the outputs of someone else's
# Naive Bayes classifier that was trained *on the target*. Keeping them would be
# target leakage, so they are always dropped.
LEAKAGE_PREFIX = "Naive_Bayes_Classifier"

# Avg_Open_To_Buy == Credit_Limit - Total_Revolving_Bal exactly (verified in
# data.py), so it adds no information and makes linear models unstable.
REDUNDANT_COLS = ["Avg_Open_To_Buy"]

CATEGORICAL_COLS = [
    "Gender",
    "Education_Level",
    "Marital_Status",
    "Income_Category",
    "Card_Category",
]

# ---------------------------------------------------------------- fair lending
# Retention offers (fee waivers, statement credits, APR cuts) are terms of credit,
# so ECOA / Regulation B applies: a lender may not treat customers differently on
# a prohibited basis in "any aspect of a credit transaction". The file records
# three prohibited bases directly; they are never model inputs.
PROTECTED_ATTRIBUTES: dict[str, str] = {
    "Customer_Age": "age",
    "Gender": "sex",
    "Marital_Status": "marital status",
}

# Every column the model may NOT see, and why. They stay in the data only so
# fairness.py can audit outcomes by group (that is allowed and expected; using
# them to decide who gets an offer is not). The last three are proxies: they
# predict a protected attribute far better than chance, and dropping them costs
# under one point of PR-AUC (a "less discriminatory alternative"), see
# reports/fairness_feature_tradeoff.csv.
EXCLUDED_FEATURES: dict[str, str] = {
    "Customer_Age": "Prohibited basis under ECOA (age)",
    "Gender": "Prohibited basis under ECOA (sex)",
    "Marital_Status": "Prohibited basis under ECOA (marital status)",
    "Dependent_count": "Family status; Reg B bars assumptions about children, proxy for sex and marital status",
    "Education_Level": "Not a business-relationship signal; regulators treat it as a proxy for race and national origin",
    "Income_Category": "Gender proxy in this file: no woman is recorded above $60K",
    "Credit_Limit": "Gender and income proxy (women's median limit is about a third of men's)",
    "Avg_Utilization_Ratio": "Revolving balance / credit limit, so it rebuilds the credit-limit proxy",
    "Months_on_book": "Age proxy (correlation 0.79 with customer age)",
}

# All feature columns in the Kaggle file, in file order (model inputs + excluded).
CANDIDATE_FEATURES: list[str] = [
    "Customer_Age", "Gender", "Dependent_count", "Education_Level", "Marital_Status",
    "Income_Category", "Card_Category", "Months_on_book", "Total_Relationship_Count",
    "Months_Inactive_12_mon", "Contacts_Count_12_mon", "Credit_Limit", "Total_Revolving_Bal",
    "Total_Amt_Chng_Q4_Q1", "Total_Trans_Amt", "Total_Trans_Ct", "Total_Ct_Chng_Q4_Q1",
    "Avg_Utilization_Ratio",
]

# Model inputs, grouped for the "which signals matter?" ablation study. Only how
# the customer uses the card and their relationship with the bank: nothing about
# who they are.
FEATURE_GROUPS: dict[str, list[str]] = {
    "Account profile": [
        "Card_Category",
        "Total_Relationship_Count",
    ],
    "Engagement": [
        "Months_Inactive_12_mon",
        "Contacts_Count_12_mon",
    ],
    "Spending & balances": [
        "Total_Trans_Amt",
        "Total_Trans_Ct",
        "Total_Amt_Chng_Q4_Q1",
        "Total_Ct_Chng_Q4_Q1",
        "Total_Revolving_Bal",
    ],
}

# The model's raw inputs (the name is kept for the rest of the code base).
RAW_FEATURES: list[str] = [c for cols in FEATURE_GROUPS.values() for c in cols]
assert not set(RAW_FEATURES) & set(EXCLUDED_FEATURES), "an excluded column is a model input"
assert set(PROTECTED_ATTRIBUTES) <= set(EXCLUDED_FEATURES)

# Features derived in features.py (inputs must all be in RAW_FEATURES).
ENGINEERED_FEATURES = [
    "Avg_Trans_Value",        # Total_Trans_Amt / Total_Trans_Ct
    "Zero_Revolving_Bal",     # 1 if the customer carries no revolving balance
    "Trans_Ct_per_Product",   # card activity relative to depth of relationship
]

# Human-readable names used in charts and in customer reason codes.
FEATURE_LABELS = {
    "Customer_Age": "Customer age",
    "Gender": "Gender",
    "Dependent_count": "Dependents",
    "Education_Level": "Education",
    "Marital_Status": "Marital status",
    "Income_Category": "Income band",
    "Card_Category": "Card tier",
    "Months_on_book": "Tenure (months)",
    "Total_Relationship_Count": "Products held with bank",
    "Credit_Limit": "Credit limit",
    "Months_Inactive_12_mon": "Inactive months (last 12)",
    "Contacts_Count_12_mon": "Contacts with bank (last 12m)",
    "Total_Trans_Amt": "Spend, last 12m ($)",
    "Total_Trans_Ct": "Transactions, last 12m",
    "Total_Amt_Chng_Q4_Q1": "Spend change Q4 vs Q1",
    "Total_Ct_Chng_Q4_Q1": "Transaction count change Q4 vs Q1",
    "Total_Revolving_Bal": "Revolving balance ($)",
    "Avg_Utilization_Ratio": "Credit utilization",
    "Avg_Trans_Value": "Average ticket size ($)",
    "Zero_Revolving_Bal": "Carries no revolving balance",
    "Trans_Ct_per_Product": "Transactions per product held",
}


@dataclass(frozen=True)
class BusinessAssumptions:
    """Unit economics used to turn churn probabilities into dollars.

    Defaults are deliberately round, conservative, US-card-industry ballpark
    figures. They are assumptions, not facts from the dataset: the sensitivity
    analysis in ``economics.sensitivity_grid`` shows how conclusions move as
    they change.
    """

    # Revenue side (per customer, per year)
    net_interchange_rate: float = 0.015   # ~2% interchange less rewards/network costs
    net_interest_margin: float = 0.12     # ~21% APR less cost of funds and credit losses
    annual_servicing_cost: float = 25.0   # statements, servicing, fraud ops
    # Lifetime value
    horizon_years: int = 3
    discount_rate: float = 0.10
    # Retention campaign
    incentive_cost: float = 50.0          # e.g. statement credit / fee waiver, paid if accepted
    contact_cost: float = 5.0             # outreach cost per customer contacted
    save_rate: float = 0.30               # share of would-be churners an offer retains
    non_churner_uptake: float = 1.0       # share of loyal customers who also take the incentive

    @property
    def annuity_factor(self) -> float:
        r, n = self.discount_rate, self.horizon_years
        return sum(1 / (1 + r) ** t for t in range(1, n + 1))

    def to_dict(self) -> dict:
        d = asdict(self)
        d["annuity_factor"] = round(self.annuity_factor, 4)
        return d


DEFAULT_ASSUMPTIONS = BusinessAssumptions()
