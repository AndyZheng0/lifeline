# Lifeline — Synthetic B2B SaaS churn dataset

## Overview
10,000 unique fictitious customer companies, 23 columns, one snapshot per company. All three CSVs share the same schema and contain nonoverlapping accounts. Snapshot date: 2025-12-31; prediction window: 2026-01-01 through 2026-03-31 inclusive. Every account is subscribed at the snapshot and has at least six months of history. Churn means complete subscription termination during the following 90 days, not a downgrade. Billing frequency is not a contractual minimum term; early termination is possible. This is simulated data, not actual business customer records.

| File | Rows | Churned | Retained | Churn % |
|---|---:|---:|---:|---:|
| lifeline_train.csv | 7000 | 2242 | 4758 | 32.03 |
| lifeline_validation.csv | 1500 | 481 | 1019 | 32.07 |
| lifeline_test.csv | 1500 | 480 | 1020 | 32.00 |
| Total | 10000 | 3203 | 6797 | 32.03 |

## Data dictionary
| Column | Type | Definition |
|---|---|---|
| customer_id | string | Unique, randomly assigned synthetic business identifier; exclude from model. |
| industry | category | Technology, Healthcare, Finance, Retail, Manufacturing, Professional Services, Education, Logistics, Hospitality, Other. |
| company_size | integer | Total employees (not licensed seats). |
| subscription_start_date | date | Initial subscription date (YYYY-MM-DD); derive tenure relative to snapshot. |
| plan_type | category | Basic, Professional, Enterprise. |
| monthly_plan_cost | decimal | Monthly-equivalent recurring subscription revenue in USD, regardless of invoice frequency. |
| billing_cycle | category | Monthly, Quarterly, Annually. |
| avg_monthly_usage_hours | decimal | Average monthly aggregate person-hours across the account in the trailing 90 days. |
| monthly_active_users | integer | Unique active employees in the trailing 30 days. |
| usage_change_90d_pct | decimal | 100 × (trailing 90-day monthly-average usage / preceding 90-day monthly-average usage − 1). Negative means decline. |
| days_since_last_activity | integer | Number of days since last meaningful product activity; capped at 180. |
| core_feature_adoption_pct | decimal | Percent of core product features used in the trailing 90 days. |
| support_tickets_90d | integer | Support tickets opened in the trailing 90 days. |
| unresolved_tickets | integer | Number of those tickets still unresolved at snapshot. |
| avg_resolution_hours | decimal | Mean hours to resolve closed tickets opened in trailing 90 days; blank if none closed. |
| satisfactory_resolution_pct | decimal | Percent of customer-rated closed tickets judged satisfactory; blank when no rated tickets. |
| late_payments_6mo | integer | Count of invoices issued during Jul–Dec 2025 that were late by the snapshot. |
| recent_price_increase_pct | decimal | Percentage subscription price increase in the trailing six months; 0 means none. |
| billing_disputes_6mo | integer | Count of invoices issued during Jul–Dec 2025 with billing disputes by the snapshot. |
| actual_subscription_end_date | date | Observed termination date within outcome window; blank if retained. **Exclude from model: future information.** |
| churn_reason | category | Simulated cancellation reason recorded after termination, sometimes unknown; blank for retained accounts. **Exclude from model: future information.** |
| snapshot_date | date | As-of date for all predictors; constant in this dataset. Use to derive tenure, not directly as feature. |
| churned_next_90d | binary | Prediction target: 1 = terminated during next 90 days, 0 = did not. |

## Modeling and generation notes
- Generation uses a fixed random seed (4217), latent account circumstances, plan/size-dependent usage and prices, stochastic support/billing measurements, nonlinear interactions, and Bernoulli-sampled churn outcomes. The target rate was calibrated to 32% in expectation rather than hard-coded per account.
- Account records are randomized and split with scikit-learn stratification on the target. No duplicate or overlapping account identifiers.
- Use training data only to fit transformations (imputation, scaling, encoding). Use validation for selection and threshold tuning. Keep test for final evaluation.
- Missing support measures are structural: no closed ticket or no customer rating. Preserve the distinction from zero and use imputation with missingness indicators if needed. Do not drop these customer accounts solely because these values are absent.
- Exclude customer_id, actual_subscription_end_date, churn_reason, snapshot_date (after deriving tenure) and churned_next_90d from X. The target is churned_next_90d. Convert subscription_start_date to tenure before fitting.
- A preliminary logistic regression trained on the 7,000 training rows with numeric median imputation/missingness indicators, scaling, and categorical one-hot encoding achieved ROC AUC 0.8297 and average precision 0.7081 on the 1,500 validation rows. No model was scored on the test set.
- This is a controlled synthetic benchmark. Relationships and churn labels arise from simulation assumptions; predictive results do not demonstrate real-world performance or the causal effect of retention actions. Single-date data also cannot validate temporal generalization; a real deployment needs authentic longitudinal data.
- Reproduce with `python generate_dataset.py` (requires numpy, pandas, scipy, scikit-learn). Exact reproduction may depend on dependency versions. Generation code is provided for transparency, not intended as an input to the classifier.
