"""Dashboard contracts: live churn predictions; other integrations disabled."""
import pandas as pd
import model_api

# [ML-01] — LIVE DECISION API
# customer_data: pre-outcome features and customer_id join key (not a predictor).
# Return DataFrame: customer_id, churn_probability (0..1), exactly one per input.
# Raise actionable errors on failure. Risk categories are computed by the UI.
def get_churn_predictions(customer_data: pd.DataFrame, progress=None):
    return model_api.get_churn_predictions(customer_data, progress=progress)

# TODO [XAI-02] — EXPLAINABILITY API
# Return DataFrame: customer_id, feature, contribution (signed log-odds relative
# to model reference); multiple rows per customer. Positive = higher model risk.
# Never send observed churn labels or cancellation reasons.
def get_churn_explanations(customer_data: pd.DataFrame, predictions: pd.DataFrame):
    return None

# TODO [AI-03] — GENERATIVE AI AGENT API
# customer_data: filtered safe pre-outcome rows; explanations: corresponding rows
# (or None). Return list of dicts: title, description, rationale. Do not promise
# causal impact or initiate external CRM actions. Return None if disconnected.
def generate_retention_actions(customer_data: pd.DataFrame, explanations):
    return None


def validate_predictions(raw, result):
    if result is None: return None
    if not isinstance(result,pd.DataFrame) or not {'customer_id','churn_probability'}<=set(result.columns):
        raise ValueError('Expected prediction table with customer_id and churn_probability')
    p=result[['customer_id','churn_probability']].copy()
    if p.customer_id.isna().any() or not p.customer_id.is_unique or set(p.customer_id)!=set(raw.customer_id):
        raise ValueError('Predictions must match each requested customer exactly once')
    p.churn_probability=pd.to_numeric(p.churn_probability,errors='raise')
    if not p.churn_probability.between(0,1).all(): raise ValueError('Probabilities must be between 0 and 1')
    return p


def validate_explanations(raw, result):
    if result is None: return None
    cols=['customer_id','feature','contribution']
    if not isinstance(result,pd.DataFrame) or not set(cols)<=set(result.columns): raise ValueError('Invalid explanation table')
    r=result[cols].copy()
    if not set(r.customer_id)<=set(raw.customer_id) or r.duplicated(['customer_id','feature']).any(): raise ValueError('Invalid explanation IDs or duplicate features')
    r.contribution=pd.to_numeric(r.contribution,errors='raise')
    import numpy as np
    if not np.isfinite(r.contribution).all(): raise ValueError('Non-finite explanation values')
    if not set(r.feature)<=set(raw.columns)-{'customer_id'}: raise ValueError('Explanation contains unknown or outcome features')
    return r


def load_saved_predictions(raw, path):
    """Load actual model_eval.py output only when its inputs match current data."""
    from data_loader import FEATURES
    saved = pd.read_csv(path, dtype={'customer_id': str})
    required = {'customer_id', 'ChurnProbability', *FEATURES}
    if not required <= set(saved.columns):
        raise ValueError('Saved evaluation file is missing prediction or feature columns')
    if saved.empty or saved.customer_id.isna().any() or not saved.customer_id.is_unique:
        raise ValueError('Saved predictions must contain unique customer IDs')
    if not set(saved.customer_id) <= set(raw.customer_id):
        raise ValueError('Saved predictions contain unknown customer IDs')
    current = raw.set_index('customer_id').loc[saved.customer_id, FEATURES].reset_index()
    # Compare values, allowing harmless CSV numeric dtype differences, but no
    # changed inputs or missingness. Never load outdated scores for changed rows.
    pd.testing.assert_frame_equal(
        saved[['customer_id', *FEATURES]].reset_index(drop=True), current,
        check_dtype=False, check_exact=True,
    )
    result = validate_predictions(current, saved.rename(columns={'ChurnProbability': 'churn_probability'}))
    return result.assign(prediction_source='Saved model_eval.py output')
