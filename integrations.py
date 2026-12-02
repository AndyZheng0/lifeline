"""Dashboard integrations for churn scores and account suggestions."""
import json
import os
from urllib.parse import urlsplit

import httpx2
import pandas as pd
from dotenv import dotenv_values

import model_api
from analytics import RETENTION_ACTIONS, SIGNALS, retention_candidates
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
    features = model_input(customer_data).drop(columns='customer_id').iloc[0]
    candidates = retention_candidates(customer_data)
    context = {
        'account_measurements': features.dropna().to_dict(),
    }
    if probability is not None:
        context['existing_90_day_churn_score'] = probability
    return rank_retention_actions(
        context, candidates,
        'Prioritize an active issue that has a clear owner and can be acted on now.',
    )


def generate_segment_retention_actions(name, definition, accounts):
    """Rank follow-ups using aggregate measurements from the selected segment."""
    if accounts.empty:
        raise ValueError('Select a segment with at least one account.')

    signals = dict(SIGNALS)
    counts = {}
    candidates = {}
    for _, signal, _, _, action in RETENTION_ACTIONS:
        matched = int(signals[signal](accounts).fillna(False).sum())
        if matched:
            counts[signal] = matched
            candidates[signal] = f'{matched:,} of {len(accounts):,} accounts flagged for {signal.lower()}. {action}'

    context = {
        'segment': name,
        'segment_definition': definition,
        'account_count': len(accounts),
        'accounts_by_observed_signal': counts,
    }
    if 'churn_probability' in accounts:
        scores = accounts.churn_probability.dropna()
        if not scores.empty:
            context['scored_account_count'] = len(scores)
            context['mean_90_day_churn_score_for_scored_accounts'] = float(scores.mean())

    return rank_retention_actions(
        context, candidates,
        'Prioritize practical actions for this segment using the measured signals and how many accounts they affect. '
        'Signal groups can overlap and the churn score, when present, is for scored accounts only.',
        max_tokens=512,
    )


def rank_retention_actions(context, candidates, priority, *, max_tokens=128):
    if not candidates:
        return [], False

    url, model, key = suggestion_settings()
    count = min(3, len(candidates))
    instructions = (
        f'Rank the {count} most useful supplied next steps. {priority} '
        f'Return exactly {count} distinct option IDs from available_next_steps in order. '
        'Return a JSON array of option ID strings only. Do not copy descriptions. '
        'The dashboard will display the provided wording for each option.'
    )
    try:
        response = httpx2.post(
            url,
            headers={'Authorization': f'Bearer {key}'},
            json={
                'model': model,
                'stream': False,
                'max_tokens': max_tokens,
                'temperature': 0.2,
                'chat_template_kwargs': {'enable_thinking': False},
                'messages': [
                    {'role': 'system', 'content': instructions},
                    {'role': 'user', 'content': json.dumps({**context, 'available_next_steps': candidates}, allow_nan=False)},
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

    # Render vetted wording even when the model returns an invalid ranking.
    picked = []
    try:
        content = response.json()['choices'][0]['message']['content'].strip()
        if content.startswith('<think>'):
            content = content.partition('</think>')[2].strip()
        if content.startswith(chr(96) * 3) and content.endswith(chr(96) * 3):
            content = content.partition('\n')[2][:-3].strip()
        picked = json.loads(content)
        if isinstance(picked, list):
            picked = [option.get('option_id') if isinstance(option, dict) else option for option in picked]
    except (KeyError, IndexError, TypeError, ValueError, AttributeError):
        pass
    ranked = (isinstance(picked, list) and len(picked) == count
              and all(isinstance(topic, str) and topic in candidates for topic in picked)
              and len(set(picked)) == count)
    chosen = picked if ranked else list(candidates)[:count]
    return [candidates[topic] for topic in chosen], ranked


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
