# Credit Card Churn: Predict, Explain, Retain

**FINA 4930 Final Project.** A machine-learning system that tells a bank's card division **which cardholders are about to close their accounts, why, and which of them are worth spending a retention offer on.**

**Full write-up:** [`FINA4930_Credit_Card_Churn_Report.docx`](FINA4930_Credit_Card_Churn_Report.docx), a 28-page Word report covering the business problem, data, methodology, results, fair lending, retention economics, recommendations, limitations, a glossary and likely judge questions. All charts are in [`graphs/`](graphs/).

| | |
|---|---|
| **Team** | Class Project Group 4: Anushka Kalidindi, Keya Bhatnagar, Samuel Grand, Sohum Balsara |
| **Stakeholder** | VP of Customer Retention, card division |
| **Data** | [Credit Card Customers ("BankChurners"), Kaggle](https://www.kaggle.com/datasets/sakshigoyal7/credit-card-customers): 10,127 cardholders, 16.1% closed their account |
| **Champion model** | LightGBM (gradient-boosted trees), selected from 6 tuned candidates |
| **Hold-out accuracy** | PR-AUC **0.951** (95% CI 0.931-0.967), ROC-AUC **0.990**, precision **88%** / recall **88%**, accuracy **96.2%** (vs 84% for "nobody churns") |
| **Fair lending** | The model never sees age, gender, marital status or six columns that act as proxies for them; outcomes are audited by group ([section 3](#3-fair-lending-keeping-discrimination-out-of-the-model)) |
| **Business result** | Model-targeted offers: **+$85K per 10,000 cardholders** per campaign (95% CI +$68K to +$102K) vs. **-$365K** for a blanket offer (stated assumptions) |

---

## 1. The business problem

Winning a new cardholder costs far more than keeping one. Every account that closes takes its **interchange revenue** (fees on purchases) and **interest revenue** (on revolving balances) with it. This is a *revenue-retention* problem, distinct from credit risk: the bank is not losing principal, it is losing a profitable relationship.

The VP of Retention asked three questions:

1. **Which cardholders are about to close their accounts?**
2. **What behaviours signal it?** (falling transaction counts, rising inactivity, ...)
3. **Which at-risk customers are worth spending retention offers on?**

## 2. Answers in one page

**Q1: Who will churn?** A LightGBM model ranks customers by churn probability. On 2,026 customers it never saw, the **top 10% of scores contain 61% of all churners** (97.5% of that decile actually churned, 6.1x lift), and the **top 20% contain 94%**. Its probabilities are well calibrated, so they can be used directly in dollar calculations.

**Q2: What signals it?** How customers *use the card*:

| Signal | Churn rate |
|---|---|
| Fewer than 60 transactions in 12 months | 32-37% (vs 2-6% at 60-99) |
| Transaction count in Q4 < 40% of Q1 | 60% |
| 6 contacts with the bank in 12 months | 100% (54 customers); 5 contacts: 34% |
| Holds only 1-2 bank products | 26-28% (vs 11-12% at 4+) |
| Carries **no** revolving balance | 36% |
| 4 inactive months in last 12 | 30% (vs 4% at 1 month) |
| *Portfolio average* | *16%* |

A feature-group ablation makes the point sharply. Card tier and products held alone reach a PR-AUC of only 0.23 (random = 0.16). Adding engagement (inactivity, contacts) reaches 0.45, and adding **spending and balance behaviour lifts it to 0.96**. The good news for the bank: behaviour is observable every month and can trigger action.

**Q3: Who is worth an offer?** Not everyone at risk. An offer only pays when

```
EV = p x save_rate x (CLV - incentive)   -   (1 - p) x incentive   -   contact_cost  >  0
     (churners we keep)                     (loyal customers who take a       (outreach)
                                             gift they didn't need)
```

On the hold-out set this rule contacts **9.5% of customers**, 84% of whom really were about to churn. It captures **80% of the value achievable with perfect foresight**, and a bootstrap of the test set puts its value at +$68K to +$102K per 10,000 customers (95% CI). Blanket offers and simple rules ("inactive 3+ months") **lose money**, because most recipients were never going to leave.

| Strategy (hold-out test set, 2,026 customers) | Contacted | Churners reached | Net value | Per 10K customers |
|---|---:|---:|---:|---:|
| Offer to everyone | 100% | 100% | -$74,000 | -$365,000 |
| Rule: inactive 3+ months | 45% | 57% | -$28,200 | -$139,100 |
| Rule: transactions down 40%+ (Q4 vs Q1) | 27% | 59% | -$10,900 | -$54,000 |
| Model: top 20% risk | 20% | 94% | +$12,300 | +$60,800 |
| **Model: expected value > 0 (recommended)** | **9.5%** | **50%** | **+$17,100** | **+$84,600** |
| Perfect foresight (upper bound) | 9% | 58% | +$21,500 | +$105,900 |

The EV rule deliberately skips low-value churners: a customer who generates $20 a year is not worth a $50 incentive. The model-driven policy stays profitable under every combination of save rate (10-50%) and incentive cost ($25-$150) tested: **+$14K to +$171K per 10,000 customers**, contacting only 4-12% of them (`graphs/13_sensitivity_heatmap.png`). It re-optimises who to contact as the economics change, so it can never do worse than doing nothing, whereas blanket offers lose money in every scenario.

## 3. Fair lending: keeping discrimination out of the model

Retention offers (fee waivers, statement credits, APR cuts) change the terms of a customer's credit, so the **Equal Credit Opportunity Act and Regulation B** apply: the bank may not treat customers differently on a prohibited basis, which includes **age, sex and marital status**. All three are in this dataset.

**What changed.** The first version of the model used all 18 columns, including age, gender and marital status. They added little (CV PR-AUC 0.973 vs 0.967 without them), yet age was the 11th most important input and showed up in a customer's reason code. That is disparate treatment, so the model was rebuilt on **9 behaviour and relationship columns only**. Nine columns are excluded, each with its reason in `src/churn/config.py` (`EXCLUDED_FEATURES`):

| Excluded | Why |
|---|---|
| Customer_Age, Gender, Marital_Status | Prohibited bases under ECOA |
| Dependent_count | Family status; proxy for sex and marital status |
| Education_Level | Treated by regulators as a proxy for race and national origin |
| Income_Category | Gender proxy in this file: no woman is recorded above $60K |
| Credit_Limit, Avg_Utilization_Ratio | Gender and income proxies (women's median limit is about a third of men's) |
| Months_on_book | Age proxy (correlation 0.79 with age) |

**Proxy test and less discriminatory alternative** (`graphs/15_fairness_feature_tradeoff.png`). A model trained to predict each protected attribute from the inputs measures how much the inputs reveal (ROC-AUC, 0.5 = nothing):

| Feature set | Churn PR-AUC (CV) | Reveals female | Reveals age 50+ | Reveals married |
|---|---:|---:|---:|---:|
| All 18 columns | 0.973 | 1.00 | 1.00 | 1.00 |
| Drop 6 demographic fields | 0.967 | 0.78 | 0.88 | 0.63 |
| ... and credit limit, utilization | 0.965 | 0.66 | 0.88 | 0.63 |
| **... and tenure = final model** | **0.961** | **0.66** | **0.59** | **0.61** |

Excluding all nine cost about one point of PR-AUC and about $6K per 10,000 cardholders (+$90.4K → +$84.6K).

**Outcome audit** (`graphs/16_fairness_group_audit.png`, `reports/fairness_group_audit.csv`), on out-of-fold scores for all 10,127 customers:
* **Calibration holds in every group** (predicted vs actual churn within 2 points).
* **Gender and marital status:** churners are flagged 88-93% of the time in every group; every offer-rate ratio is 0.85 or higher (four-fifths rule: 0.8).
* **Customers 60+ are the group to watch:** churners flagged 83% vs 90% overall, offer-rate ratio 0.68. The group is small (71 churners) and neither gap is significant at 5% (Fisher p = 0.06 and 0.07), and part of it reflects their lower churn rate (13.4% vs 16.1%). Monitor and have compliance review it.
* **Paid offers follow lifetime value:** women who churn get the paid offer less often than men who churn (44% vs 52%) even though the model flags them more often (92% vs 89%), because they bring less revenue (median $55 vs $105 a year). Every flagged customer still gets at least the low-cost nudge. Whether value-based allocation is acceptable is flagged for compliance.

**Guardrails:** unit tests fail if an excluded column becomes a model input, and prove the fitted model ignores those columns even when passed. Never fix a gap with group-specific thresholds; that would itself be disparate treatment.

## 4. Approach

```
raw CSV ─► clean (drop leakage + redundant cols) ─► 80/20 stratified split
        ─► Pipeline[ feature engineering ─► encode/scale ─► classifier ]
        ─► RandomizedSearchCV (5-fold, PR-AUC) for each of 6 models
        ─► champion by one-standard-error rule ─► hold-out evaluation (once)
        ─► SHAP explanations + ablation ─► fair-lending audit ─► retention economics ─► scored customer list
        ─► refit on all data ─► models/churn_model.joblib
```

**Data hygiene**
* **Leakage removed.** The last two Kaggle columns (`Naive_Bayes_Classifier_...`) are outputs of a model trained *on the target*; keeping them would fake near-perfect accuracy.
* **Redundancy removed.** `Avg_Open_To_Buy` equals `Credit_Limit - Total_Revolving_Bal` exactly (checked in code).
* **Protected attributes and proxies excluded** from the model's inputs (section 3); they are loaded separately, only for the audit.
* All preprocessing lives inside scikit-learn `Pipeline`s, so cross-validation folds never see each other's statistics, and scoring new customers runs exactly the same steps.

**Engineered features:** average ticket size (spend ÷ transactions), zero-revolving-balance flag, transactions per product held.

**Models compared** (each tuned by randomized search, 5-fold stratified CV, optimising PR-AUC):

| Model | CV PR-AUC (mean ± sd) | Test PR-AUC | Test ROC-AUC | Test F1 | Brier |
|---|---|---|---|---|---|
| Logistic regression (elastic net) | 0.823 ± 0.018 | 0.793 | 0.934 | 0.702 | 0.065 |
| SVM, RBF kernel (Platt-calibrated) | 0.909 ± 0.012 | 0.896 | 0.971 | 0.819 | 0.042 |
| Random forest | 0.941 ± 0.015 | 0.934 | 0.986 | 0.869 | 0.035 |
| **LightGBM (champion)** | **0.960 ± 0.007** | **0.951** | **0.990** | **0.880** | **0.028** |
| XGBoost | 0.961 ± 0.008 | 0.951 | 0.990 | 0.882 | 0.028 |
| Stacked ensemble (all 5 + logistic meta-learner) | 0.959 ± 0.006 | 0.945 | 0.986 | 0.888 | 0.029 |

**Why PR-AUC?** With only 16% churners, accuracy is misleading (predicting "nobody churns" scores 84%). PR-AUC measures how cleanly the model finds churners without flooding the retention team with false alarms. Random guessing scores 0.16.

**Why LightGBM?** We apply the **one-standard-error rule**: take the simplest model whose CV score is within one standard error of the best. LightGBM, XGBoost and the stack are statistically tied (XGBoost leads by 0.001); LightGBM is within one standard error, simpler than the stack and fastest to score. The linear model and SVM are clearly worse because churn here is driven by thresholds and interactions (e.g. low transaction counts matter most when the count is also *falling* and the customer holds few products), which trees capture natively. The F1-optimal threshold (0.39) is chosen on training folds only, never on the test set.

**Explainability.** SHAP values give global drivers (`graphs/08_shap_importance.png`), the shape of each effect (`graphs/09_shap_dependence.png`) and **per-customer reason codes** that a retention agent can read before calling, e.g. *"Transactions, last 12m = 41; Spend, last 12m ($) = $2,051; Spend change Q4 vs Q1 = 0.43"*. A logistic regression provides an interpretable benchmark (`graphs/10_logistic_coefficients.png`).

## 5. Key charts

All 16 charts are in [`graphs/`](graphs/).

| | |
|---|---|
| ![Churn by behaviour](graphs/01_churn_rate_by_behavior.png) | ![Model comparison](graphs/03_model_comparison.png) |
| ![Cumulative gains](graphs/05_cumulative_gains.png) | ![SHAP importance](graphs/08_shap_importance.png) |
| ![Ablation](graphs/11_feature_group_ablation.png) | ![Profit curve](graphs/12_profit_curve.png) |
| ![Sensitivity](graphs/13_sensitivity_heatmap.png) | ![Risk vs value](graphs/14_risk_value_map_existing.png) |
| ![Fair-lending trade-off](graphs/15_fairness_feature_tradeoff.png) | ![Fair-lending audit](graphs/16_fairness_group_audit.png) |

## 6. Retention economics: assumptions

Customer lifetime value (CLV) = 3-year discounted profit, built only from columns in the data:

| Assumption | Value | Rationale |
|---|---|---|
| Net interchange rate on spend | 1.5% | ~2% interchange less rewards / network costs |
| Net interest margin on revolving balance | 12% | ~21% APR less cost of funds and credit losses |
| Servicing cost | $25 / year | statements, servicing, fraud ops |
| Horizon / discount rate | 3 years / 10% | annuity factor 2.49 |
| Incentive cost (paid if accepted) | $50 | fee waiver / statement credit |
| Contact cost | $5 | outreach per customer |
| Save rate | 30% | share of would-be churners an offer retains |
| Loyal-customer uptake | 100% | conservative: every non-churner contacted takes the gift |

These are industry ballparks, **not** facts in the dataset, and all of them live in one place (`src/churn/config.py → BusinessAssumptions`) so the bank's real figures can be dropped in. Annual fees are excluded (not in the data), which makes CLV conservative. Mean CLV is about $450 per customer.

## 7. Repository layout

```
FINA4930_Credit_Card_Churn_Report.docx   full written report (Word)
data/raw/BankChurners.csv          original Kaggle file
src/churn/
  config.py                        paths, model inputs, excluded columns (with reasons), business assumptions
  data.py                          load, clean (leakage/redundancy), split; audit-only attributes
  features.py                      engineered features + preprocessing pipelines
  models.py                        6 candidate models, search spaces, 1-SE champion rule
  evaluation.py                    out-of-fold CV, metrics, bootstrap CIs, gains table
  economics.py                     CLV, expected value of an offer, campaign value, sensitivity
  explain.py                       SHAP drivers and per-customer reason codes
  fairness.py                      proxy test, accuracy-vs-proxy trade-off, outcomes by protected group
  plots.py                         all charts
scripts/
  train.py                         end-to-end pipeline (writes reports/, graphs/ and models/)
  score.py                         score a new customer file -> action list
notebooks/churn_analysis.ipynb     narrative walkthrough (executed; reads reports/ and graphs/)
models/                            churn_model.joblib + model_metadata.json
reports/                           CSV result tables
graphs/                            all 16 charts (PNG)
tests/                             unit tests (leakage, excluded protected attributes, fairness metrics, economics, champion rule)
```

**Key outputs in `reports/`**
* `model_comparison.csv`: every model's CV and test metrics, with bootstrap CIs
* `retention_strategy_comparison.csv`: dollar value of each targeting strategy
* `scored_customers.csv`: all 10,127 customers scored **out-of-fold** (each score from a model that never saw that customer), with CLV, expected offer value, action and top risk drivers
* `retention_target_list.csv`: existing customers recommended for an offer, ranked by expected value
* `fairness_feature_tradeoff.csv`, `fairness_group_audit.csv`: proxy test and outcomes by gender, age band and marital status
* `sensitivity_grid.csv`, `feature_importance_shap.csv`, `feature_group_ablation.csv`, `gains_table_test.csv`, `logistic_coefficients.csv`, `test_predictions.csv`

## 8. How to run

```bash
pip install -r requirements.txt
```

```bash
python scripts/train.py            # full pipeline, ~4 min on 4 cores
```

```bash
python scripts/train.py --quick    # smoke test with tiny search budgets
```

```bash
python scripts/score.py path/to/new_customers.csv --out reports/new_customer_scores.csv
```

```bash
python -m pytest
```

Open `notebooks/churn_analysis.ipynb` for the narrative walkthrough. Requires Python 3.10+ and scikit-learn 1.10+ (results were produced with the versions pinned in `requirements.txt`).

## 9. Limitations and next steps

* **Feature timing.** The dataset is one snapshot; 12-month transaction totals may partly overlap the period in which churners were already winding down, which flatters any model on this data. In production, compute features at a cut-off date and measure churn over the *following* window (e.g. next 3 months). The Q4-vs-Q1 change ratios and inactivity counts are the most genuinely "early-warning" signals.
* **CLV is measured on trailing behaviour.** For at-risk customers this already reflects some decline, so their value (and the case for saving them) is understated.
* **Prediction is not persuasion.** The model finds who will leave, not who will *respond* to an offer. Next step: an A/B test inside the target list to measure the real save rate, then an **uplift model** that targets persuadable customers.
* **Coordinate with credit risk.** 26 of the 141 targets carry the largest revolving balance in the data ($2,517), some close to their credit limit. Retention offers should exclude accounts flagged by credit-risk teams.
* **Fair-lending monitoring.** Removing protected attributes and the strongest proxies does not guarantee fair outcomes forever: re-run the group audit on every scoring run, have compliance review the 60+ results and the value-based offer rule, and follow SR 11-7 for documentation and validation.
* **Monitoring.** Track PR-AUC, calibration and population stability monthly; retrain when drift appears.

## Data

Source: [Kaggle, "Credit Card customers" by Sakshi Goyal](https://www.kaggle.com/datasets/sakshigoyal7/credit-card-customers). Used for academic purposes.
