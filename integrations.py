"""Dashboard integrations for churn scores and account suggestions."""
import json
import os
from urllib.parse import urlsplit

import httpx2
import pandas as pd
from dotenv import dotenv_values

import model_api
from data_loader import ROOT, model_input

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

class SuggestionError(RuntimeError):
    """An assistant configuration or request error safe to show in the app."""


def suggestion_settings():
    config = {**dotenv_values(ROOT / '.env'), **os.environ}
    url, model, key = (
        (config.get(name) or '').strip()
        for name in ('UNSLOTH_CHAT_URL', 'UNSLOTH_CHAT_MODEL', 'UNSLOTH_CHAT_API_KEY')
    )
    if not all((url, model, key)):
        raise SuggestionError('Set the Unsloth chat URL, model ID, and API key to enable suggestions.')
    try:
        parts = urlsplit(url)
        if (parts.scheme not in ('http', 'https') or not parts.hostname
                or parts.username or parts.password or parts.query or parts.fragment):
            raise ValueError
        endpoint = url.rstrip('/').removesuffix('/v1/chat/completions').removesuffix('/v1')
        return endpoint + '/v1/chat/completions', model, key
    except ValueError:
        raise SuggestionError('Check the Unsloth chat URL in Model + Settings.') from None


def generate_retention_actions(customer_data: pd.DataFrame, *, probability=None):
    """Request next steps for one account using snapshot measurements only."""
    if len(customer_data) != 1:
        raise ValueError('Select exactly one account for suggestions.')
    url, model, key = suggestion_settings()
    features = model_input(customer_data).drop(columns='customer_id').iloc[0]
    context = {'account_measurements': features.where(features.notna(), None).to_dict()}
    if probability is not None:
        context['existing_90_day_churn_score'] = probability
    instructions = (
        'Suggest two or three practical next steps for the account manager. Write one '
        'short sentence per step in a numbered plain-text list. Include a concrete '
        'first step and cite a relevant measurement using its exact value. These '
        'measurements describe one company account in aggregate. Direct outreach '
        'to the account contact. Individual usage, revenue, preferences, and reasons '
        'for changes are unknown and should be investigated. Treat missing values '
        'as unknown. Do not calculate a churn score, infer a cause, or say an action '
        'has already been taken.'
    )
    try:
        response = httpx2.post(
            url,
            headers={'Authorization': f'Bearer {key}'},
            json={
                'model': model,
                'stream': False,
                'max_tokens': 512,
                'temperature': 0.2,
                'chat_template_kwargs': {'enable_thinking': False},
                'messages': [
                    {'role': 'system', 'content': instructions},
                    {'role': 'user', 'content': json.dumps(context, allow_nan=False)},
                ],
            },
            timeout=60,
            follow_redirects=False,
            trust_env=False,
        )
        response.raise_for_status()
    except httpx2.HTTPStatusError as exc:
        status = exc.response.status_code
        if status in (401, 403):
            raise SuggestionError('Unsloth rejected the chat API key or its permissions.') from None
        raise SuggestionError(f'Unsloth chat returned HTTP {status}. Check the chat URL and model ID.') from None
    except (httpx2.RequestError, httpx2.InvalidURL):
        raise SuggestionError('Could not reach Unsloth chat. Check the server and its connection.') from None

    try:
        content = response.json()['choices'][0]['message']['content'].strip()
        if content.startswith('<think>'):
            content = content.partition('</think>')[2].strip()
        if content:
            return content
    except (KeyError, IndexError, TypeError, ValueError, AttributeError):
        pass
    raise SuggestionError('Unsloth returned no suggestions. Check that the selected model can generate text.')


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
