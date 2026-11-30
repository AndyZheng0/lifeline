import pandas as pd
import streamlit as st
from data_loader import ROOT,TARGET,FEATURES,SPLITS
from components import LABELS
from theme import kpis,space

def render(base,scored,explanations,medium,threshold,status):
    st.title('Model + Settings');st.caption('Data readiness, prediction definitions and integration status.')
    kpis([('▤','Data loaded',f'{len(base):,}','Train + validation + test'),('◇','ML model','Predictions received' if scored else 'Not requested','Local Qwen3.5-2B Decision model'),('✦','Explainability','Disabled','Churn predictions only')])
    if status: st.warning(status)
    with st.container(border=True):
        st.subheader('Dataset overview');st.write('**Snapshot:** '+str(base.snapshot_date.iloc[0])+' · **Horizon:** next 90 days (Jan 1–Mar 31, 2026)')
        g=base.groupby('dataset_split')[TARGET].agg(Accounts='size',Churned='sum').reindex(SPLITS);g['Observed churn (%)']=100*g.Churned/g.Accounts
        st.dataframe(g,use_container_width=True,column_config={'Observed churn (%)':st.column_config.NumberColumn(format='%.2f%%')})
        st.caption('Synthetic accounts. All splits are visible for historical analysis; do not tune on test outcomes. Data are refreshed when the app starts or the source files change.')
        st.download_button('Data dictionary', (ROOT/'data'/'DATA_DICTIONARY.md').read_text(),'DATA_DICTIONARY.md','text/markdown')
    space()
    with st.container(border=True):
        st.subheader('Model integration');st.write('Model evaluation: **not supplied**. ROC AUC, precision, recall, F1 and calibration results will be populated only from validated model evaluation artifacts.')
        st.write(f'Proposed thresholds: Low < {medium:.0%}; Medium {medium:.0%}–below {threshold:.0%}; High ≥ {threshold:.0%}. These are adjustable demonstration thresholds, not validated operating points.')
        st.caption('Risk tiers apply only after real probabilities are returned. No current risk tier is inferred from observed outcomes.')
        st.code('integrations.py\n  [ML-01] get_churn_predictions()\n  [XAI-02] get_churn_explanations()\n  [AI-03] generate_retention_actions()\ncomponents.py\n  [CRM-04] action_tracker()',language='text')
        st.write('The predictive and explanation functions receive pre-outcome data only. API credentials should be stored server-side in the project .env file or environment variables. Set unsloth_key or UNSLOTH_API_KEY in the project .env file.')
    with st.expander('Feature definitions and missing data'):
        f=pd.DataFrame({'Field':FEATURES,'Label':[LABELS.get(c,c) for c in FEATURES],'Missing values':[int(base[c].isna().sum()) for c in FEATURES]});st.dataframe(f,hide_index=True,use_container_width=True)
        st.caption('Support resolution and satisfaction may be unavailable when no tickets were resolved or rated. Preserve missingness; do not interpret missing as zero. Subscription start is preserved exactly as in the trained model and evaluation script.')
    with st.expander('Limitations and leakage safeguards'):
        st.write('This is a single historical synthetic snapshot, not a live operational portfolio. Churn outcomes, actual cancellation dates and recorded reasons are excluded from API feature inputs. Customer IDs are join keys only; dataset splits are metadata. No fictional month-to-month trends, model metrics, SHAP values or future predictions are created. Observed signals are not proven causes; explainability and retention recommendations are disabled.')
