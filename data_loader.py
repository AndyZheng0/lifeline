"""Load the original three splits; never train or score inside this app."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
SPLITS = {'Train': 'lifeline_train.csv', 'Validation': 'lifeline_validation.csv', 'Test': 'lifeline_test.csv'}
TARGET = 'churned_next_90d'
FEATURES = ['industry','company_size','subscription_start_date','plan_type','monthly_plan_cost','billing_cycle','avg_monthly_usage_hours','monthly_active_users','usage_change_90d_pct','days_since_last_activity','core_feature_adoption_pct','support_tickets_90d','unresolved_tickets','avg_resolution_hours','satisfactory_resolution_pct','late_payments_6mo','recent_price_increase_pct','billing_disputes_6mo']
OUTCOMES = ['actual_subscription_end_date','churn_reason',TARGET]
REQUIRED = ['customer_id', *FEATURES, 'snapshot_date', *OUTCOMES]

def load_data(directory=ROOT/'data'):
    parts=[]
    for split,filename in SPLITS.items():
        d=pd.read_csv(Path(directory)/filename, dtype={'customer_id':str})
        if set(REQUIRED)-set(d.columns): raise ValueError(f'{filename}: missing {set(REQUIRED)-set(d.columns)}')
        if not d[TARGET].isin([0,1]).all(): raise ValueError(f'{filename}: invalid target')
        d=d[REQUIRED].assign(dataset_split=split)
        parts.append(d)
    df=pd.concat(parts,ignore_index=True)
    if df.customer_id.isna().any() or not df.customer_id.is_unique: raise ValueError('Duplicate or missing customer IDs')
    if df.snapshot_date.nunique()!=1 or df.snapshot_date.isna().any(): raise ValueError('Expected one shared snapshot')
    if df.monthly_plan_cost.isna().any() or (df.monthly_plan_cost<0).any(): raise ValueError('Invalid monthly costs')
    return df

def model_input(df):
    """Match training/evaluation: original feature names, order, dates and missingness.

    IDs are retained only as join keys; the adapter omits them from model state.
    An allowlist excludes outcomes, split metadata and all derived UI columns.
    """
    missing = set(['customer_id', *FEATURES]) - set(df.columns)
    if missing:
        raise ValueError(f'Missing model input columns: {sorted(missing)}')
    if df.customer_id.isna().any() or not df.customer_id.is_unique:
        raise ValueError('Model input requires unique, non-missing customer IDs')
    return df[['customer_id', *FEATURES]].copy()
