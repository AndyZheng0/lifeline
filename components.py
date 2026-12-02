from hashlib import sha256

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from analytics import segments, signal_summary, money
from data_loader import TARGET
from integrations import (SuggestionError, generate_retention_actions,
                          generate_segment_retention_actions, suggestion_settings)
from theme import VIOLET, RED, AMBER, GREEN, CYAN, MUTED, chart, kpis, space

LABELS={'industry':'Industry','plan_type':'Plan','billing_cycle':'Billing cycle','company_size':'Employees','monthly_plan_cost':'Monthly revenue','usage_change_90d_pct':'Usage change (90d)','support_tickets_90d':'Support tickets (90d)','unresolved_tickets':'Open tickets','customer_id':'Customer ID','dataset_split':'Dataset split','churn_probability':'Churn probability','expected_mrr_exposure':'Expected MRR exposure','risk_tier':'Risk level','prediction_source':'Prediction source','observed_signals':'Observed signals','manual_action':'Suggested manual action','avg_monthly_usage_hours':'Monthly usage hours','monthly_active_users':'Active users','days_since_last_activity':'Days since last activity','core_feature_adoption_pct':'Core feature adoption','avg_resolution_hours':'Resolution hours','satisfactory_resolution_pct':'Satisfactory resolutions','late_payments_6mo':'Late payments (6mo)','recent_price_increase_pct':'Price increase (6mo)','billing_disputes_6mo':'Billing disputes (6mo)','subscription_start_date':'Subscription start','tenure_days':'Tenure days'}

def pp(a,b): return f'{(a-b)*100:+.1f} pp vs full portfolio ({b:.1%})'
def metric_cards(d,base,threshold):
    scored='churn_probability' in d and d.churn_probability.notna().any()
    if scored:
        high=(d.churn_probability.dropna()>=threshold); b=(base.churn_probability.dropna()>=threshold)
        risk_note=pp(high.mean(),b.mean()); risk=f'{high.sum():,}'
        exposure=money(d.expected_mrr_exposure.sum()); revenue_note='Probability × monthly revenue; 90-day cancellation horizon'
        churn=f'{d.churn_probability.mean():.1%}'; churn_note=pp(d.churn_probability.mean(),base.churn_probability.mean())
    else:
        risk='Pending'; risk_note='Awaiting ML · no risk tiers assigned'
        exposure='Pending'; revenue_note=f'Observed churn-associated MRR: {money(d.observed_churn_mrr.sum())}'
        churn=f'{d[TARGET].mean():.1%}'; churn_note=pp(d[TARGET].mean(),base[TARGET].mean())
    kpis([('♟','Total customer accounts',f'{len(d):,}',f'{len(d)/len(base):.1%} of all {len(base):,} accounts'),('◇','Accounts at risk',risk,risk_note),('$','Expected revenue at risk',exposure,revenue_note),('↗','Predicted 90-day churn' if scored else 'Observed 90-day churn',churn,churn_note)])
    st.caption(f'Prediction baseline uses scored accounts across the portfolio; observed baseline uses all {len(base):,} accounts. MRR = monthly recurring revenue; exposure is a monthly revenue amount, not total loss over 90 days.')

def account_suggestions(account, key):
    try:
        url, model, _ = suggestion_settings()
    except SuggestionError:
        st.caption('Connect Unsloth chat in Model + Settings to get suggestions.')
        return

    row = account.iloc[0]
    score = row.get('churn_probability')
    probability = float(score) if pd.notna(score) else None
    cache_key = (row.customer_id, probability, url, model)
    suggestions = st.session_state.setdefault('account_suggestions', {})
    if st.button('Get suggestions' if cache_key not in suggestions else 'Get new suggestions',
                 key=f'{key}_suggestions'):
        try:
            with st.spinner('Getting retention suggestions…'):
                suggestions[cache_key] = generate_retention_actions(account, probability=probability)
        except SuggestionError as exc:
            st.warning(str(exc))

    if cache_key in suggestions:
        steps, ranked = suggestions[cache_key]
        st.markdown('\n'.join(f'{index}. {step}' for index, step in enumerate(steps, 1)))
        st.caption('AI-prioritized suggestions for manual review' if ranked
                   else 'Suggestions from account measurements for manual review')


def segment_card(s,base,explanations,key):
    d=s['data']; scored='churn_probability' in d and d.churn_probability.notna().any()
    if d.empty: st.info('No accounts match this segment and the current filters.'); return
    left,right=st.columns([1,1.15],gap='large')
    with left:
        st.subheader(s['name'], anchor=False); st.caption(s['definition'])
        st.write(f"**{len(d):,} accounts** · {len(d)/len(base):.1%} of full portfolio")
        rate=d.churn_probability.mean() if scored else d[TARGET].mean()
        label='Mean predicted risk' if scored else 'Observed churn'
        a,b=st.columns([1,1.2])
        with a:
            fig=go.Figure(go.Pie(values=[rate,1-rate],labels=[label,'Other'],hole=.76,sort=False,marker=dict(colors=[VIOLET,'#303B5B']),textinfo='none',showlegend=False,hoverinfo='label+percent'))
            fig.add_annotation(text=f'<b>{rate:.1%}</b>',x=.5,y=.5,showarrow=False,font_size=24)
            chart(fig,155,key=f'{key}_ring')
            st.caption(label)
            if scored: st.caption(f'{d.churn_probability.notna().sum():,} of {len(d):,} accounts scored')
        with b:
            st.metric('Monthly revenue',money(d.monthly_plan_cost.sum()))
            if scored: st.metric('Expected MRR exposure',money(d.expected_mrr_exposure.sum()))
            else: st.metric('Observed churn MRR',money(d.observed_churn_mrr.sum()))
        if explanations is not None and scored:
            e=explanations[explanations.customer_id.isin(d.customer_id)]
            pos=e[e.contribution>0].groupby('feature').contribution.sum().nlargest(3)
            st.markdown('**Top positive model contributions**')
            if pos.empty: st.caption('No positive contributions returned.')
            for f,v in pos.items(): st.write(f'• {LABELS.get(f,f)} · {v/len(d):+.2f} mean log-odds contribution per account')
        else:
            st.markdown('**Top observed signals**')
            for _,r in signal_summary(d).sort_values('Accounts',ascending=False).head(3).iterrows():
                st.write(f"• {r['Signal']} · {r['Share (%)']:.1f}% of segment")
            st.caption('Observed characteristics, not model explanations.')
    with right:
        st.subheader('Suggested retention actions', anchor=False)
        segment_suggestions(s, key)


def segment_suggestions(segment, key):
    try:
        url, model, _ = suggestion_settings()
    except SuggestionError:
        st.caption('Connect Unsloth chat in Model + Settings to get suggestions.')
        return

    accounts = segment['data']
    selection = accounts.filter(items=['customer_id', 'churn_probability'])
    fingerprint = sha256(pd.util.hash_pandas_object(selection, index=False).values.tobytes()).hexdigest()
    cache_key = (key, fingerprint, url, model)
    suggestions = st.session_state.setdefault('segment_suggestions', {})
    if st.button('Refresh segment suggestions' if cache_key in suggestions else 'Get segment suggestions',
                 key=f'{key}_suggestions'):
        try:
            with st.spinner('Getting segment retention suggestions…'):
                result = generate_segment_retention_actions(segment['name'], segment['definition'], accounts)
                # Keep only the most recent result for each segment and page.
                for previous in [entry for entry in suggestions if entry[0] == key]:
                    suggestions.pop(previous)
                suggestions[cache_key] = result
        except SuggestionError as exc:
            st.warning(str(exc))

    if cache_key in suggestions:
        steps, ranked = suggestions[cache_key]
        if steps:
            st.markdown('\n'.join(f'{index}. {step}' for index, step in enumerate(steps, 1)))
            st.caption('Qwen-prioritized actions for manual review' if ranked
                       else 'Qwen did not return a valid ranking. Showing actions based on segment measurements.')
        else:
            st.info('No measured signals matched the available retention actions.')
    else:
        st.caption('Prioritize next steps using the measurements for the accounts in this segment.')


def carousel(d,base,explanations,key='home'):
    items=[s for s in segments(d) if not s['data'].empty]
    with st.container(border=True):
        st.subheader('Customer Segment Preview', anchor=False)
        st.caption('Explore overlapping operational signals and practical next steps. Ranked by '+('expected MRR exposure.' if 'churn_probability' in d else 'total monthly revenue, not predicted risk.'))
        if not items: st.info('No segments match the selected accounts.');return
        state=f'{key}_idx'; st.session_state.setdefault(state,0); st.session_state[state]%=len(items)
        prev,mid,nxt=st.columns([1,3,1],vertical_alignment='center')
        with prev:
            if st.button('‹ Previous',key=f'{key}_prev',use_container_width=True): st.session_state[state]=(st.session_state[state]-1)%len(items)
        with nxt:
            if st.button('Next ›',key=f'{key}_next',use_container_width=True): st.session_state[state]=(st.session_state[state]+1)%len(items)
        with mid: st.caption(f"Segment {st.session_state[state]+1} of {len(items)}")
        s=items[st.session_state[state]]
        segment_card(s,base,explanations,f'{key}_{s["name"]}')

def insights(d,explanations,key='insights'):
    scored='churn_probability' in d and d.churn_probability.notna().any()
    with st.container(border=True):
        st.subheader('Predictive Insights', anchor=False)
        st.caption('Historical outcomes and observed signals until the model is connected.' if not scored else 'Model outputs describe associations, not proven causes.')
        choice=st.segmented_control('Insight view',['Risk Overview','Revenue at Risk','Churn Drivers'],default='Risk Overview',label_visibility='collapsed',key=f'{key}_view') or 'Risk Overview'
        if choice=='Risk Overview':
            if scored:
                counts=d.risk_tier.value_counts().reindex(['Low','Medium','High'],fill_value=0); colors=[GREEN,AMBER,RED]
                if d.churn_probability.isna().any():
                    counts.loc['Pending']=int(d.churn_probability.isna().sum()); colors.append(MUTED)
                st.caption('Predicted risk tiers using thresholds configured in the sidebar.')
            else:
                counts=d[TARGET].value_counts().reindex([0,1],fill_value=0);counts.index=['Retained','Churned'];colors=[GREEN,VIOLET]
                st.caption('Observed outcomes during Jan–Mar 2026 · predicted risk distribution pending.')
            fig=go.Figure()
            for (name,n),color in zip(counts.items(),colors):
                share=n/len(d)*100
                fig.add_trace(go.Bar(x=[share],y=['Accounts'],orientation='h',name=name,marker_color=color,text=f'{share:.1f}%' if share>=6 else '',textposition='inside',customdata=[int(n)],hovertemplate='%{customdata:,} accounts · %{x:.1f}%<extra>%{fullData.name}</extra>'))
            fig.update_layout(barmode='stack',xaxis=dict(range=[0,100],visible=False),yaxis=dict(visible=False)); chart(fig,160,key=f'{key}_risk')
        elif choice=='Revenue at Risk':
            by=st.selectbox('Group by',['industry','plan_type','billing_cycle'],format_func=LABELS.get,key=f'{key}_by')
            val='expected_mrr_exposure' if scored else 'observed_churn_mrr'
            g=d.groupby(by,as_index=False)[val].sum(min_count=1).dropna(subset=[val]).sort_values(val)
            name='Expected monthly revenue exposure' if scored else 'Monthly revenue associated with observed churn'
            st.caption(name+' · not realized cash loss or cumulative 90-day loss.')
            fig=px.bar(g,y=by,x=val,orientation='h',labels={by:LABELS[by],val:name},color_discrete_sequence=[VIOLET]);fig.update_xaxes(tickprefix='$'); chart(fig,max(260,35*len(g)),key=f'{key}_revenue')
        else:
            if scored and explanations is not None:
                e=explanations[explanations.customer_id.isin(d.customer_id)].assign(magnitude=lambda r:r.contribution.abs())
                imp=e.groupby('feature',as_index=False).magnitude.sum(); imp.magnitude/=len(d); imp['feature']=imp.feature.map(lambda f:LABELS.get(f,f)); imp=imp.sort_values('magnitude').tail(12)
                if not imp.empty: chart(px.bar(imp,x='magnitude',y='feature',orientation='h',labels={'magnitude':'Mean absolute log-odds contribution per account','feature':'Feature'},color_discrete_sequence=[VIOLET]),max(260,32*len(imp)),key=f'{key}_importance')
                else: st.info('No model explanations returned for this selection.')
            else: st.caption('Model explainability is disabled. Showing measured operational signals instead.')
            g=signal_summary(d).sort_values('Monthly revenue')
            fig=px.bar(g,x='Monthly revenue',y='Signal',orientation='h',color_discrete_sequence=[VIOLET],hover_data={'Share (%)':':.1f','Observed churn rate (%)':':.1f','Accounts':True});fig.update_xaxes(tickprefix='$');chart(fig,340,key=f'{key}_signals')
            st.caption('Monthly revenue of accounts meeting each rule; groups overlap and must not be summed. This is not predicted revenue at risk.')
            st.dataframe(g.sort_values('Accounts',ascending=False),hide_index=True,use_container_width=True,column_config={'Monthly revenue':st.column_config.NumberColumn(format='$%.0f'),'Share (%)':st.column_config.NumberColumn(format='%.1f%%'),'Observed churn rate (%)':st.column_config.NumberColumn(format='%.1f%%')})

def account_table(d,explanations,key='accounts',full=False):
    st.subheader('Customer Accounts', anchor=False)
    st.caption('Select an account to explore its profile. '+('Ranked by expected monthly revenue exposure.' if 'churn_probability' in d else 'Manual review ordered by observed signal count and monthly revenue; not predicted risk.'))
    scored='churn_probability' in d and d.churn_probability.notna().any()
    # Additional local filters, on top of portfolio filters.
    with st.expander('Account filters',expanded=False):
        a,b,c=st.columns(3)
        with a: min_tickets=st.number_input('Minimum support tickets',min_value=0,value=0,key=f'{key}_tickets')
        with b: min_open=st.number_input('Minimum open tickets',min_value=0,value=0,key=f'{key}_open')
        with c: signal=st.selectbox('Observed signal',['All']+signal_summary(d).Signal.tolist(),key=f'{key}_sig')
        d=d[(d.support_tickets_90d>=min_tickets)&(d.unresolved_tickets>=min_open)]
        if signal!='All': d=d[d.observed_signals.str.contains(signal,regex=False)]
        if scored:
            risk=st.multiselect('Risk tier',['Low','Medium','High'],key=f'{key}_risk_filter');d=d[d.risk_tier.isin(risk)] if risk else d
            if explanations is not None:
                e=explanations[explanations.contribution>0].sort_values('contribution',ascending=False).drop_duplicates('customer_id')
                driver=st.selectbox('Top model driver',['All']+sorted(e.feature.unique().tolist()),format_func=lambda x:LABELS.get(x,x),key=f'{key}_driver')
                if driver!='All': d=d[d.customer_id.isin(e.loc[e.feature==driver,'customer_id'])]
    if d.empty: st.info('No accounts match. Adjust filters.');return
    order_options=['Observed signal count','Monthly revenue','Usage decline']+(['Expected revenue at risk','Churn probability'] if scored else [])
    order=st.selectbox('Sort accounts by',order_options,index=3 if scored else 0,key=f'{key}_order')
    field={'Observed signal count':'signal_count','Monthly revenue':'monthly_plan_cost','Usage decline':'usage_change_90d_pct','Expected revenue at risk':'expected_mrr_exposure','Churn probability':'churn_probability'}[order]
    d=d.sort_values([field,'customer_id'],ascending=[order=='Usage decline',True])
    cols=['customer_id','industry','plan_type','monthly_plan_cost','usage_change_90d_pct','unresolved_tickets']
    if scored:
        cols[4:4]=['churn_probability','risk_tier','expected_mrr_exposure']
        if 'prediction_source' in d: cols.append('prediction_source')
        if explanations is not None:
            e=explanations[explanations.contribution>0].sort_values('contribution',ascending=False).drop_duplicates('customer_id').set_index('customer_id').feature
            d=d.assign(top_model_driver=d.customer_id.map(e).map(lambda f:LABELS.get(f,f) if pd.notna(f) else 'Not returned'));cols.append('top_model_driver')
    if full: cols+=['company_size','billing_cycle','dataset_split','observed_signals']
    labels={**LABELS,'top_model_driver':'Top model driver'}
    result=d[cols].rename(columns=labels)
    # The table remains sortable and scrollable without stretching the page.
    config={'Monthly revenue':st.column_config.NumberColumn(format='$%.2f'),'Usage change (90d)':st.column_config.NumberColumn(format='%.1f%%'),'Churn probability':st.column_config.ProgressColumn(min_value=0,max_value=1,format='percent'),'Expected MRR exposure':st.column_config.NumberColumn(format='$%.2f')}
    # Native selectable dataframe, with explicit selectbox fallback for accessibility.
    event=st.dataframe(result,hide_index=True,use_container_width=True,height=380 if full else 310,column_config={k:v for k,v in config.items() if k in result.columns},on_select='rerun',selection_mode='single-row',key=f'{key}_table_{order}')
    st.caption(f'{len(d):,} matching accounts · Click a row or choose an ID below. Horizontal scrolling reveals additional columns.')
    default=None
    if event.selection.rows and event.selection.rows[0]<len(d): default=int(event.selection.rows[0])
    picked=st.selectbox('Open customer profile',d.customer_id.tolist(),index=default,placeholder='Choose customer ID',key=f'{key}_profile_{order}_{default}')
    st.download_button('Export matching accounts',d.drop(columns=['observed_churn_mrr'],errors='ignore').to_csv(index=False),f'lifeline_{key}.csv','text/csv',key=f'{key}_export')
    if picked: profile(d[d.customer_id==picked],explanations,key=f'{key}_{picked}')

def profile(d,explanations,key):
    r=d.iloc[0];scored='churn_probability' in d and pd.notna(r.churn_probability)
    with st.container(border=True):
        st.subheader(r.customer_id, anchor=False);st.caption(f'{r.industry} · {r.plan_type} · {r.company_size:,} employees · {r.billing_cycle}')
        kpis([('$','Monthly revenue',money(r.monthly_plan_cost),'Monthly-equivalent USD'),('↗','Usage change',f'{r.usage_change_90d_pct:+.1f}%','Trailing 90 days vs preceding 90'),('◇','Churn probability',f'{r.churn_probability:.1%}' if scored else 'Pending','Model '+('output' if scored else 'not connected'))])
        if scored and 'prediction_source' in d: st.caption('Prediction source: '+r.prediction_source)
        a,b=st.columns(2)
        with a:
            st.markdown('**Account measurements**')
            fields=['subscription_start_date','avg_monthly_usage_hours','monthly_active_users','days_since_last_activity','core_feature_adoption_pct','support_tickets_90d','unresolved_tickets','avg_resolution_hours','satisfactory_resolution_pct','late_payments_6mo','recent_price_increase_pct','billing_disputes_6mo']
            vals=[]
            for f in fields:
                v=r[f];vals.append('Not available' if pd.isna(v) else f'{v:,.1f}%' if f.endswith('_pct') else f'{v:,.1f}' if isinstance(v,float) else str(v))
            st.dataframe(pd.DataFrame({'Metric':[LABELS.get(f,f) for f in fields],'Value':vals}),hide_index=True,use_container_width=True)
            st.markdown('**Observed signals**');st.write(r.observed_signals)
            if scored and explanations is not None:
                e=explanations[explanations.customer_id==r.customer_id].copy(); e['magnitude']=e.contribution.abs();e=e.nlargest(8,'magnitude').sort_values('contribution');e['feature']=e.feature.map(lambda x:LABELS.get(x,x))
                if not e.empty: chart(px.bar(e,x='contribution',y='feature',orientation='h',color=e.contribution.gt(0).map({True:'Increases risk',False:'Decreases risk'}),color_discrete_map={'Increases risk':RED,'Decreases risk':GREEN},labels={'contribution':'Log-odds contribution','feature':'Feature'}),280,key=f'{key}_explain')
            else: st.caption('Model explainability is disabled.')
        with b:
            st.markdown('**Next steps**')
            account_suggestions(d, key)
            with st.expander('Recorded 90-day outcome (historical label)'):
                st.write('Churned' if r[TARGET]==1 else 'Did not churn in the observation window')
                if r[TARGET]==1: st.write('Recorded end date: '+str(r.actual_subscription_end_date));st.write('Recorded reason: '+(str(r.churn_reason) if pd.notna(r.churn_reason) else 'Not recorded'))
                st.caption('Post-snapshot information, never used as a predictive input or as an account recommendation.')
