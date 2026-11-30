"""LifeLine | Action Center. Run: streamlit run app.py"""
from datetime import datetime
import pandas as pd
import streamlit as st
from data_loader import load_data, model_input, ROOT, SPLITS
from analytics import enrich
from integrations import get_churn_predictions,validate_predictions,load_saved_predictions
from model_api import PredictionError
from theme import apply,space
from components import metric_cards,carousel,insights,account_table,action_tracker
from pages import customer_segments,predictive_insights,accounts,model_settings

st.set_page_config(page_title='LifeLine | Retention Intelligence',page_icon='💜',layout='wide',initial_sidebar_state='expanded')
apply();st.logo(str(ROOT/'logo.svg'),size='large')

@st.cache_data(show_spinner=False)
def cached_data(file_versions): return load_data()
try:
    versions=tuple((ROOT/'data'/name).stat().st_mtime_ns for name in SPLITS.values())
    versions += tuple((ROOT/name).stat().st_mtime_ns for name in ['model_api.py','data_loader.py'])
    versions += ((ROOT/'.env').stat().st_mtime_ns if (ROOT/'.env').exists() else 0,)
    saved_path=ROOT/'data'/'lifeline_predictions.csv'
    versions += (saved_path.stat().st_mtime_ns if saved_path.exists() else 0,)
    raw=cached_data(versions)
except Exception as exc:
    st.error(f'Unable to load LifeLine data: {exc}');st.stop()

with st.sidebar:
    st.caption('Predict. Understand. Retain.')
    st.caption('B2B retention intelligence')

# Define callbacks now; navigation runs after shared data and filters are prepared.
def home():
    st.title('Action Center');st.caption('Focus on the customers and actions that matter most.')
    st.html(f'<div class="ll-banner"><span style="color:#43CFA0">● &nbsp; All three data splits loaded</span><span style="color:#C6B3FF">◆ &nbsp; ML predictions: {str(len(p)) + " accounts scored" if scored else "not requested"}</span><span>Snapshot · 31 Dec 2025</span></div>')
    a,b=st.columns([3,1],vertical_alignment='center')
    with a: st.caption('Analysis period: 31 Dec 2025 snapshot → Jan 1–Mar 31, 2026 outcome window. No historical time series available.')
    with b: st.download_button('Export selection',filtered.to_csv(index=False),'lifeline_selection.csv','text/csv',use_container_width=True)
    metric_cards(filtered,base,threshold);space();carousel(filtered,base,explanations);space();insights(filtered,explanations,'home');space()
    with st.container(border=True): account_table(filtered,explanations,'home_accounts')
    space();action_tracker('home_tracker')

def segments_page(): customer_segments.render(filtered,base,explanations)
def insights_page(): predictive_insights.render(filtered,base,explanations)
def accounts_page(): accounts.render(filtered,base,explanations)
def settings_page(): model_settings.render(base,scored,explanations,medium,threshold,status)

nav=st.navigation([st.Page(home,title='Action Center',icon=':material/home:',default=True),st.Page(segments_page,title='Customer Segments',icon=':material/groups:'),st.Page(insights_page,title='Predictive Insights',icon=':material/monitoring:'),st.Page(accounts_page,title='Accounts',icon=':material/person_search:'),st.Page(settings_page,title='Model + Settings',icon=':material/settings:')])

# Expire outputs before choosing which accounts still need predictions.
if st.session_state.get('prediction_versions') != versions:
    for key in ['predictions','explanations','prediction_time','model_status']:
        st.session_state.pop(key, None)
    st.session_state['prediction_versions']=versions
    if saved_path.exists():
        try:
            st.session_state['predictions']=load_saved_predictions(raw,saved_path)
        except Exception:
            st.session_state['model_status']='Saved evaluation predictions could not be validated against current data. Request live predictions instead.'

# Requests are explicit; ordinary navigation and filtering reuse session outputs.
with st.sidebar:
    st.divider();st.markdown('**Portfolio filters**')
    search=st.text_input('Search by customer ID',placeholder='e.g. B2B_00828',key='global_search')
    industry=st.multiselect('Industry',sorted(raw.industry.unique()),key='global_industry')
    plan=st.multiselect('Subscription plan',sorted(raw.plan_type.unique()),key='global_plan')
    with st.expander('More filters'):
        billing=st.multiselect('Billing cycle',sorted(raw.billing_cycle.unique()),key='global_billing')
        cohort=st.multiselect('Dataset split',list(SPLITS),help='Leave blank to include all three.',key='global_split')
        size=st.slider('Company size (employees)',int(raw.company_size.min()),int(raw.company_size.max()),(int(raw.company_size.min()),int(raw.company_size.max())),key='global_size')
        revenue=st.slider('Monthly plan cost ($)',0,int(raw.monthly_plan_cost.max())+1,(0,int(raw.monthly_plan_cost.max())+1),key='global_revenue')
        usage=st.slider('90-day usage change (%)',int(raw.usage_change_90d_pct.min()),int(raw.usage_change_90d_pct.max())+1,(int(raw.usage_change_90d_pct.min()),int(raw.usage_change_90d_pct.max())+1),key='global_usage')
    # Apply portfolio filters before requesting predictions, so a demo can score
    # one searched account or a small cohort without waiting for all 10,000.
    selected=raw.copy()
    for field,values in [('industry',industry),('plan_type',plan),('billing_cycle',billing),('dataset_split',cohort)]:
        if values: selected=selected[selected[field].isin(values)]
    for field,span in [('company_size',size),('monthly_plan_cost',revenue),('usage_change_90d_pct',usage)]:
        selected=selected[selected[field].between(*span)]
    if search.strip(): selected=selected[selected.customer_id.str.contains(search.strip(),case=False,regex=False)]
    with st.expander('Model predictions',expanded=True):
        threshold=st.slider('High-risk threshold',.10,.95,.50,.05,key='threshold')
        medium=st.slider('Medium-risk threshold',.05,round(threshold-.05,2),min(.25,round(threshold-.05,2)),.05,key=f'medium_{threshold}') if threshold>.10 else .05
        st.caption('Thresholds apply only to model probabilities. Explainability and recommendations are disabled.')
        batch_size=st.number_input('Accounts per request',min_value=1,max_value=len(raw),value=25,step=1,key='prediction_batch_size')
        existing=st.session_state.get('predictions')
        completed_ids=set(existing.customer_id) if existing is not None else set()
        refresh=st.checkbox('Refresh already scored accounts',value=False,key='refresh_predictions')
        pending=(selected if refresh else selected[~selected.customer_id.isin(completed_ids)]).head(int(batch_size))
        st.caption(f'{len(selected):,} accounts match filters · {len(pending):,} will be scored. Existing scores are reused unless refresh is selected.')
        if st.button('Request model predictions',use_container_width=True,disabled=pending.empty):
            records=[]
            progress=st.progress(0.0,text=f'Requesting {len(pending):,} predictions…')
            def on_prediction(done,total,record):
                records.append(record)
                progress.progress(done/total,text=f'{done:,}/{total:,} predictions received')
            try:
                x=model_input(pending)
                result=validate_predictions(x,get_churn_predictions(x,progress=on_prediction))
                if result is None: raise PredictionError('The Decision API returned no predictions.')
                records=result.to_dict('records')
                st.session_state['model_status']=''
            except PredictionError as exc:
                st.session_state['model_status']=str(exc)
            except Exception as exc:
                st.session_state['model_status']=f'Prediction request failed ({type(exc).__name__}). Check the model server terminal and input schema.'
            finally:
                # Retain successful rows even if a later request fails; next click resumes.
                if records:
                    fresh=pd.DataFrame(records)
                    validate_predictions(pending[pending.customer_id.isin(fresh.customer_id)],fresh)
                    fresh=fresh.assign(prediction_source='Live Decision API')
                    st.session_state['predictions']=pd.concat([existing,fresh],ignore_index=True).drop_duplicates('customer_id',keep='last') if existing is not None else fresh
                    st.session_state['prediction_versions']=versions
                    st.session_state['prediction_time']=datetime.now().astimezone().strftime('%Y-%m-%d %H:%M:%S %Z')
                st.session_state['explanations']=None
                progress.empty()
            if records: st.success(f'{len(records):,} model predictions received.')
        if st.button('Clear model outputs',use_container_width=True):
            for k in ['predictions','explanations','model_status','prediction_time']: st.session_state.pop(k,None)
        current_predictions=st.session_state.get('predictions')
        if current_predictions is not None:
            saved_count=int(current_predictions.prediction_source.eq('Saved model_eval.py output').sum())
            live_count=len(current_predictions)-saved_count
            st.caption(f'{saved_count:,} saved evaluation scores · {live_count:,} live API scores this session')
        if st.session_state.get('prediction_time'):
            st.caption('Last predictions: '+st.session_state['prediction_time'])
    st.caption('Synthetic dataset · Snapshot 31 Dec 2025')

p=st.session_state.get('predictions');explanations=None;status=st.session_state.get('model_status','');scored=p is not None and not p.empty
@st.cache_data(show_spinner=False)
def enriched(data,predictions,high,mid): return enrich(data,predictions,high,mid)
base=enriched(raw,p,threshold,medium)
filtered=base[base.customer_id.isin(selected.customer_id)].copy()
with st.sidebar:
    st.caption(f'{len(filtered):,} of {len(base):,} accounts selected')
    if status: st.error(status)
if filtered.empty and nav.title!='Model + Settings':
    st.title(nav.title);st.info('No accounts match your filters. Adjust the sidebar filters or clear the search.');st.stop()
if scored:
    count=int(filtered.churn_probability.notna().sum())
    st.info(f'Model predictions available for {count:,} of {len(filtered):,} selected accounts. '
            'Sources are labeled as saved evaluation or live API output. Prediction metrics cover scored accounts only; unscored accounts remain pending. '
            'Use Request model predictions to score the next batch.')
nav.run()
