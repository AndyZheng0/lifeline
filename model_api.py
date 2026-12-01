"""Churn-only adapter for the locally hosted Unsloth Decision API."""
import math
import os
from pathlib import Path
from time import sleep

import pandas as pd
from dotenv import dotenv_values
from typesafe_sdk import Choice, RetryPolicy, TypeSafeClient
from typesafe_sdk import TypeSafeAPIConnectionError, TypeSafeAPIError, TypeSafeAPIResponseValidationError

from data_loader import model_input

ROOT = Path(__file__).resolve().parent


class PredictionError(RuntimeError):
    """A safe, actionable message that can be displayed by Streamlit."""


def api_settings():
    # Resolve .env relative to the repository, not the terminal working directory.
    config = {**dotenv_values(ROOT / '.env'), **os.environ}
    base_url = (config.get('UNSLOTH_BASE_URL') or 'http://127.0.0.1:8888').strip().rstrip('/')
    if base_url.endswith('/v1/systemone'):
        base_url = base_url[:-len('/v1/systemone')]
    elif base_url.endswith('/v1'):
        base_url = base_url[:-len('/v1')]
    api_key = config.get('UNSLOTH_API_KEY') or config.get('unsloth_key')
    if not api_key or not api_key.strip():
        raise PredictionError('Set unsloth_key (or UNSLOTH_API_KEY) in the project .env file, then retry.')
    try:
        timeout = float(config.get('UNSLOTH_TIMEOUT_SECONDS') or '120')
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError
    except ValueError:
        raise PredictionError('UNSLOTH_TIMEOUT_SECONDS must be a positive number.') from None
    return base_url, api_key.strip(), timeout


def get_churn_predictions(customer_data: pd.DataFrame, progress=None):
    """Return customer_id + P(churn=1), preserving the trained feature format.

    progress(completed, total, record) runs after each validated prediction.
    Errors are raised, never replaced with labels, random scores, or None.
    """
    safe = model_input(customer_data)
    predictions = []
    if safe.empty:
        return pd.DataFrame(columns=['customer_id', 'churn_probability'])
    base_url, api_key, timeout = api_settings()
    questions = {'churn': Choice(
        instructions='Will this customer churn within the next 90 days?',
        criteria={
            '0': 'Customer will not churn within the next 90 days',
            '1': 'Customer will churn within the next 90 days',
        },
    )}
    try:
        # Handle checkpoint warm-up here. Other failures leave completed rows available to resume.
        with TypeSafeClient(base_url=base_url, api_key=api_key, timeout=timeout,
                            retry=RetryPolicy(max_retries=0)) as client:
            for _, row in safe.iterrows():
                state = '\n'.join(
                    f"{key}: {value if pd.notna(value) else 'Unknown'}"
                    for key, value in row.drop('customer_id').items()
                )
                try:
                    response = client.system_one(state=state, questions=questions)
                except TypeSafeAPIError as exc:
                    detail = exc.body.get('detail') if isinstance(exc.body, dict) else None
                    if (exc.status != 503 or not isinstance(detail, dict)
                            or detail.get('error_type') != 'model_loading'):
                        raise
                    sleep(5)  # Unsloth's Retry-After interval while loading a checkpoint.
                    response = client.system_one(state=state, questions=questions)
                try:
                    probability = float(response.choices['churn'].probabilities['1'])
                    if not math.isfinite(probability) or not 0 <= probability <= 1:
                        raise ValueError
                except (AttributeError, KeyError, TypeError, ValueError):
                    raise PredictionError(
                        'Invalid Decision API response: expected choices.churn.probabilities["1"] '
                        'to be a finite probability between 0 and 1.'
                    ) from None
                record = {'customer_id': row['customer_id'], 'churn_probability': probability}
                predictions.append(record)
                if progress is not None:
                    progress(len(predictions), len(safe), record)
    except TypeSafeAPIConnectionError:
        raise PredictionError(
            f'Cannot reach the Decision API at {base_url}, or the request timed out. '
            'Run python start_model.py, wait for the model to load, then retry. '
            'For slow inference, increase UNSLOTH_TIMEOUT_SECONDS in .env.'
        ) from None
    except TypeSafeAPIResponseValidationError:
        raise PredictionError('The Decision API returned an invalid response schema. Check the model server terminal.') from None
    except TypeSafeAPIError as exc:
        status = getattr(exc, 'status', None)
        hint = ('Check the API key in .env.' if status in (401, 403) else
                'Check the model server terminal and confirm the Decision model is loaded.')
        raise PredictionError(f'Decision API request failed (HTTP {status or "error"}). {hint}') from None
    return pd.DataFrame(predictions, columns=['customer_id', 'churn_probability'])


# Deliberately disabled for this presentation.
def get_churn_explanations(customer_data, predictions):
    return None


def generate_retention_actions(customer_data, explanations):
    return None


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Smoke-test the actual local Decision API.')
    parser.add_argument('--rows', type=int, default=3)
    args = parser.parse_args()
    if args.rows < 1:
        parser.error('--rows must be positive')
    from integrations import validate_predictions
    sample = pd.read_csv(ROOT / 'data/lifeline_test.csv', dtype={'customer_id': str}).head(args.rows)
    try:
        result = validate_predictions(sample, get_churn_predictions(sample))
    except Exception as exc:
        parser.exit(1, f'{exc}\n')
    print(result.to_string(index=False))
