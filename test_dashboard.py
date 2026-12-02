"""Offline contract/UI regression tests; no model calls, training or fake app data.

Run: python -m unittest -v test_dashboard
HTTP response fixtures exist only in this test module.
"""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import httpx2
import pandas as pd
from streamlit.testing.v1 import AppTest
from typesafe_sdk import TypeSafeClient

from data_loader import load_data, model_input, FEATURES, OUTCOMES, TARGET, ROOT
from analytics import enrich, segments, signal_summary
from integrations import (get_churn_predictions, get_churn_explanations, SuggestionError,
                          generate_retention_actions, validate_predictions,
                          load_saved_predictions)
from model_api import PredictionError


def response(probability=.72):
    return {'model': 'test-fixture-only', 'usage': {}, 'answers': {'churn': {
        'type': 'choice', 'choice': '1', 'confidence': probability,
        'probabilities': {'0': 1-probability, '1': probability},
    }}}


class DashboardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = load_data()

    def setUp(self):
        self.env = patch.dict(os.environ, {'UNSLOTH_API_KEY': 'test-only',
            'UNSLOTH_BASE_URL': 'http://127.0.0.1:8888', 'UNSLOTH_TIMEOUT_SECONDS': '2'})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.requests = []

    def client_patch(self, handler=None):
        def handle(request):
            self.requests.append(request)
            return handler(request) if handler else httpx2.Response(200, json=response())
        def factory(**kwargs):
            return TypeSafeClient(**kwargs, transport=httpx2.MockTransport(handle))
        return patch('model_api.TypeSafeClient', side_effect=factory)

    def app(self):
        app = AppTest.from_file(str(ROOT/'app.py'), default_timeout=30).run()
        self.assertFalse(app.exception)
        return app

    def button(self, app, label):
        return next(b for b in app.button if b.label == label)

    def assert_clean(self, app):
        self.assertFalse(app.exception, [e.message for e in app.exception])

    def test_original_data_and_unscored_calculations(self):
        self.assertEqual(self.raw.dataset_split.value_counts().to_dict(),
                         {'Train': 7000, 'Validation': 1500, 'Test': 1500})
        self.assertEqual(self.raw[TARGET].sum(), 3203)
        d = enrich(self.raw)
        self.assertNotIn('churn_probability', d)
        self.assertAlmostEqual(d.observed_churn_mrr.sum(),
                               self.raw.loc[self.raw[TARGET]==1, 'monthly_plan_cost'].sum())
        self.assertTrue(d.signal_count.between(0,9).all())
        self.assertEqual(len(segments(d)), 6)
        self.assertEqual(signal_summary(d.iloc[:0]).Accounts.sum(), 0)

    def test_exact_training_payload_and_endpoint(self):
        with (ROOT/'data/lifeline_validation_decision.jsonl').open() as f:
            example = json.loads(f.readline())
        row = self.raw[self.raw.dataset_split=='Validation'].head(1)
        with self.client_patch():
            result = get_churn_predictions(row.assign(unwanted='exclude me'))
        request = self.requests[0]
        body = json.loads(request.content)
        self.assertEqual(str(request.url), 'http://127.0.0.1:8888/v1/systemone')
        self.assertEqual(request.method, 'POST')
        self.assertEqual(body['state'], example['state'])
        self.assertEqual(body['questions'], example['questions'])
        self.assertEqual(result.churn_probability.tolist(), [.72])
        self.assertEqual(result.customer_id.tolist(), row.customer_id.tolist())
        self.assertFalse(set(OUTCOMES+['snapshot_date','dataset_split','tenure_days']) & set(model_input(row)))
        self.assertIn('subscription_start_date', model_input(row))

    def test_missing_values_and_no_extra_inputs(self):
        row = self.raw[self.raw.satisfactory_resolution_pct.isna()].head(1)
        with self.client_patch(): get_churn_predictions(row)
        state = json.loads(self.requests[0].content)['state']
        self.assertIn('satisfactory_resolution_pct: Unknown', state)
        self.assertNotIn('customer_id:', state)
        self.assertNotIn('churned_next_90d:', state)

    def test_schema_and_partial_merge(self):
        raw = self.raw.head(3)
        p = pd.DataFrame({'customer_id': raw.customer_id.iloc[:2], 'churn_probability': [.2,.7]})
        validate_predictions(raw.head(2), p)
        d = enrich(raw,p)
        self.assertEqual(len(d),3)
        self.assertEqual(d.risk_tier.iloc[:2].tolist(),['Low','High'])
        self.assertTrue(pd.isna(d.churn_probability.iloc[2]))
        self.assertTrue(pd.isna(d.risk_tier.iloc[2]))
        self.assertAlmostEqual(d.expected_mrr_exposure.sum(), (raw.monthly_plan_cost.iloc[:2]*p.churn_probability).sum())
        for values in [[float('nan'),.2],[float('inf'),.2],[-.1,.2],[1.1,.2]]:
            with self.subTest(values=values), self.assertRaises(ValueError):
                validate_predictions(raw.head(2),p.assign(churn_probability=values))
        with self.assertRaises(ValueError): validate_predictions(raw,p)
        with self.assertRaises(ValueError): validate_predictions(raw.head(2),pd.concat([p.iloc[:1]]*2))

    def test_invalid_api_probability(self):
        for value in [-.1,1.1]:
            with self.subTest(value=value), self.client_patch(lambda r: httpx2.Response(200,json=response(value))):
                with self.assertRaises(PredictionError): get_churn_predictions(self.raw.head(1))
        body=response();body['answers']['churn']['probabilities']={'0':1}
        with self.client_patch(lambda r:httpx2.Response(200,json=body)):
            with self.assertRaises(PredictionError): get_churn_predictions(self.raw.head(1))

    def test_connection_and_auth_errors_are_actionable(self):
        def unavailable(request): raise httpx2.ConnectError('test offline',request=request)
        with self.client_patch(unavailable):
            with self.assertRaisesRegex(PredictionError,'start_model.py'):
                get_churn_predictions(self.raw.head(1))
        with self.client_patch(lambda r:httpx2.Response(401,json={'detail':'Unauthorized'})):
            with self.assertRaisesRegex(PredictionError,'API key'):
                get_churn_predictions(self.raw.head(1))

    def test_decision_model_warmup_retries_once(self):
        def loading_then_ready(_request):
            if len(self.requests) == 1:
                return httpx2.Response(503, json={'detail': {'error_type': 'model_loading'}})
            return httpx2.Response(200, json=response())

        with self.client_patch(loading_then_ready), patch('model_api.sleep') as sleep:
            result = get_churn_predictions(self.raw.head(1))

        self.assertEqual(result.churn_probability.tolist(), [.72])
        self.assertEqual(len(self.requests), 2)
        self.assertEqual(self.requests[0].content, self.requests[1].content)
        sleep.assert_called_once_with(5)

    def test_saved_predictions_match_current_inputs(self):
        saved=load_saved_predictions(self.raw,ROOT/'data/lifeline_predictions.csv')
        self.assertEqual(len(saved),1500)
        self.assertTrue(saved.prediction_source.eq('Saved model_eval.py output').all())
        self.assertEqual(set(saved.customer_id),set(self.raw.loc[self.raw.dataset_split=='Test','customer_id']))
        changed=self.raw.copy()
        changed.loc[changed.customer_id==saved.customer_id.iloc[0],'company_size']+=1
        with self.assertRaises(AssertionError):
            load_saved_predictions(changed,ROOT/'data/lifeline_predictions.csv')

    def test_disabled_explainability(self):
        self.assertIsNone(get_churn_explanations(self.raw,None))

    def test_account_suggestions_from_unsloth(self):
        config = {
            'UNSLOTH_CHAT_URL': 'http://127.0.0.1:9999/v1',
            'UNSLOTH_CHAT_MODEL': 'fixture-chat-model',
            'UNSLOTH_CHAT_API_KEY': 'test-key',
        }
        with patch.dict(os.environ, config):
            app = self.app()
            customer = 'B2B_06631'
            app.text_input(key='global_search').set_value(customer).run()
            next(s for s in app.selectbox if s.label == 'Open customer profile').select(customer).run()
            ranked_ids = '[{"option_id":"usage"},{"option_id":"check_in"}]'
            with patch('integrations.httpx2.post') as post:
                post.return_value.json.return_value = {'choices': [{'message': {'content': ranked_ids}}]}
                self.button(app, 'Get suggestions').click().run()
                self.assert_clean(app)
                self.assertTrue(any('Usage fell 11.7% over 90 days.' in text.value for text in app.markdown))
                self.assertIn('AI-prioritized suggestions for manual review', [c.value for c in app.caption])
                args, kwargs = post.call_args
                self.assertEqual(args[0], 'http://127.0.0.1:9999/v1/chat/completions')
                self.assertEqual(kwargs['headers']['Authorization'], 'Bearer test-key')
                self.assertEqual(kwargs['json']['model'], 'fixture-chat-model')
                context = json.loads(kwargs['json']['messages'][1]['content'])
                row = self.raw.loc[self.raw.customer_id.eq(customer), FEATURES].iloc[0]
                self.assertEqual(context['account_measurements'], row.dropna().to_dict())
                self.assertEqual(set(context['available_next_steps']), {'usage', 'check_in'})
                self.assertEqual(context['existing_90_day_churn_score'],
                                 app.session_state['predictions'].set_index('customer_id').loc[customer, 'churn_probability'])
                app.run()
                post.assert_called_once()
                self.assertTrue(any('Usage fell 11.7% over 90 days.' in text.value for text in app.markdown))
            with patch('integrations.httpx2.post', side_effect=httpx2.ConnectError('offline')):
                with self.assertRaisesRegex(SuggestionError, 'Could not reach Unsloth'):
                    generate_retention_actions(self.raw.head(1))

    def test_suggestions_cover_open_tickets_and_usage_even_with_invalid_ranking(self):
        config = {'UNSLOTH_CHAT_URL': 'http://127.0.0.1:9999',
                  'UNSLOTH_CHAT_MODEL': 'fixture-chat-model',
                  'UNSLOTH_CHAT_API_KEY': 'test-key'}
        row = self.raw.loc[self.raw.customer_id.eq('B2B_07792')]
        with patch.dict(os.environ, config), patch('integrations.httpx2.post') as post:
            post.return_value.json.return_value = {'choices': [{'message': {'content': '["support", "support"]'}}]}
            steps, ranked = generate_retention_actions(row)

        self.assertFalse(ranked)
        self.assertEqual(len(steps), 2)
        self.assertIn('2 support tickets are open.', steps[0])
        self.assertIn('Usage fell 38.3% over 90 days.', steps[1])
        context = json.loads(post.call_args.kwargs['json']['messages'][1]['content'])
        self.assertNotIn('existing_90_day_churn_score', context)
        self.assertNotIn('customer_id', context['account_measurements'])

    def test_action_center_prioritizes_filtered_segment_actions_through_chat(self):
        config = {'UNSLOTH_CHAT_URL': 'http://127.0.0.1:9999',
                  'UNSLOTH_CHAT_MODEL': 'fixture-chat-model',
                  'UNSLOTH_CHAT_API_KEY': 'test-key'}

        def rank_options(url, **request):
            self.assertEqual(url, 'http://127.0.0.1:9999/v1/chat/completions')
            self.assertEqual(request['json']['model'], 'fixture-chat-model')
            context = json.loads(request['json']['messages'][1]['content'])
            candidates = context['available_next_steps']
            order = list(reversed(candidates))[:3]
            content = json.dumps([{'option_id': option} for option in order])
            return httpx2.Response(200, json={'choices': [{'message': {'content': content}}]},
                                   request=httpx2.Request('POST', url))

        with patch.dict(os.environ, config), patch('integrations.httpx2.post', side_effect=rank_options) as post:
            app = self.app()
            post.assert_not_called()
            self.button(app, 'Get segment suggestions').click().run()
            self.assert_clean(app)
            context = json.loads(post.call_args.kwargs['json']['messages'][1]['content'])
            selected = next(segment for segment in segments(self.raw)
                            if segment['name'] == context['segment'])['data']
            self.assertEqual(context['account_count'], len(selected))
            count = int(selected.unresolved_tickets.ge(2).sum())
            self.assertEqual(context['accounts_by_observed_signal']['Unresolved tickets'], count)
            self.assertNotIn('customer_id', context)
            self.assertNotIn(TARGET, context)

            expected = list(reversed(context['available_next_steps'].values()))[:3]
            rendered = '\n'.join(f'{index}. {step}' for index, step in enumerate(expected, 1))
            self.assertIn(rendered, [item.value for item in app.markdown])
            self.assertIn('Qwen-prioritized actions for manual review', [c.value for c in app.caption])
            app.run()
            post.assert_called_once()
            app.text_input(key='global_search').set_value(selected.customer_id.iloc[0]).run()
            self.assert_clean(app)
            self.assertNotIn(rendered, [item.value for item in app.markdown])
            self.button(app, 'Get segment suggestions').click().run()
            context = json.loads(post.call_args.kwargs['json']['messages'][1]['content'])
            self.assertEqual(context['account_count'], 1)
            self.assertEqual(post.call_count, 2)

    def test_ui_saved_predictions_and_live_resume(self):
        app=self.app()
        self.assertEqual(len(app.session_state['predictions']),1500)
        table=app.dataframe[0].value
        self.assertEqual(table['Churn probability'].notna().sum(),1500)
        self.assertEqual(len(table),10000)
        self.assertIn('Prediction source',table)
        self.assertFalse(any('recommendation' in b.label.lower() for b in app.button))
        # A 2-account batch makes two actual SDK calls over an offline transport.
        app.number_input(key='prediction_batch_size').set_value(2).run()
        with self.client_patch():
            self.button(app,'Request model predictions').click().run()
            self.assert_clean(app)
            p=app.session_state['predictions']
            self.assertEqual(len(p),1502)
            live=p[p.prediction_source=='Live Decision API']
            self.assertEqual(live.churn_probability.tolist(),[.72,.72])
            displayed=app.dataframe[0].value.set_index('Customer ID')
            self.assertEqual(displayed.loc[live.customer_id,'Churn probability'].tolist(),[.72,.72])
            app.slider(key='threshold').set_value(.6).run()
            self.assertEqual(len(self.requests),2)  # UI changes do not rescore.
            self.button(app,'Request model predictions').click().run()
            self.assert_clean(app)
            self.assertEqual(len(app.session_state['predictions']),1504)
            self.assertEqual(len(self.requests),4)
        self.button(app,'Clear model outputs').click().run()
        app.run()
        self.assert_clean(app)
        self.assertNotIn('Churn probability',app.dataframe[0].value)

    def test_ui_error_retains_completed_predictions_and_retry_resumes(self):
        app=self.app()
        app.number_input(key='prediction_batch_size').set_value(2).run()
        def handler(request):
            if len(self.requests)==2: return httpx2.Response(503,json={'detail':'test failure'})
            return httpx2.Response(200,json=response())
        with self.client_patch(handler):
            self.button(app,'Request model predictions').click().run()
        self.assert_clean(app)
        self.assertEqual(len(app.session_state['predictions']),1501)
        self.assertTrue(any('503' in e.value for e in app.error))
        first_state=json.loads(self.requests[0].content)['state']
        with self.client_patch():
            self.button(app,'Request model predictions').click().run()
        self.assert_clean(app)
        self.assertEqual(len(app.session_state['predictions']),1503)
        self.assertNotEqual(first_state,json.loads(self.requests[2].content)['state'])

    def test_ui_refresh_selected_saved_account_and_profile(self):
        app=self.app()
        customer=self.raw.loc[self.raw.dataset_split=='Test','customer_id'].iloc[0]
        app.text_input(key='global_search').set_value(customer).run()
        self.assertTrue(self.button(app,'Request model predictions').disabled)
        app.checkbox(key='refresh_predictions').check().run()
        with self.client_patch(): self.button(app,'Request model predictions').click().run()
        self.assert_clean(app)
        p=app.session_state['predictions'].set_index('customer_id')
        self.assertEqual(len(p),1500)
        self.assertEqual(p.loc[customer,'churn_probability'],.72)
        self.assertEqual(p.loc[customer,'prediction_source'],'Live Decision API')
        profile=next(s for s in app.selectbox if s.label=='Open customer profile')
        profile.select(customer).run()
        self.assert_clean(app)
        self.assertTrue(any('Live Decision API' in c.value for c in app.caption))


if __name__=='__main__':
    unittest.main()
