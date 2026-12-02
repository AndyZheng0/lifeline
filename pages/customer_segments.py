import pandas as pd
import plotly.express as px
import streamlit as st
from analytics import segments,money
from data_loader import TARGET
from theme import chart, VIOLET,space
from components import segment_card

def render(d,base,explanations):
    st.title('Customer Segments', anchor=False);st.caption('Explore measurable account conditions and compare each group to the portfolio.')
    ss=segments(d); rows=[]
    for s in ss:
        x=s['data']; rows.append({'Segment':s['name'],'Accounts':len(x),'Observed churn (%)':100*x[TARGET].mean(),'Monthly revenue':x.monthly_plan_cost.sum(),'Usage change (%)':x.usage_change_90d_pct.mean(),'Satisfactory resolution (%)':x.satisfactory_resolution_pct.mean(),'Late payments per account':x.late_payments_6mo.mean()})
    g=pd.DataFrame(rows)
    with st.container(border=True):
        st.subheader('Compare segments', anchor=False)
        field=st.selectbox('Compare by',list(g.columns[1:]),index=1,key='segment_comparison')
        fig=px.bar(g.sort_values(field),x=field,y='Segment',orientation='h',color_discrete_sequence=[VIOLET]);chart(fig,320,key='segment_chart')
        st.dataframe(g,hide_index=True,use_container_width=True,column_config={'Monthly revenue':st.column_config.NumberColumn(format='$%.0f'),'Observed churn (%)':st.column_config.NumberColumn(format='%.1f%%'),'Usage change (%)':st.column_config.NumberColumn(format='%.1f%%'),'Satisfactory resolution (%)':st.column_config.NumberColumn(format='%.1f%%'),'Late payments per account':st.column_config.NumberColumn(format='%.2f')})
        st.caption('Segments overlap. Missing satisfaction ratings are excluded from averages; account-level averages are not ticket-weighted.')
    space(); choice=st.selectbox('Explore a segment',[s['name'] for s in ss])
    with st.container(border=True): segment_card(next(s for s in ss if s['name']==choice),base,explanations,'segments_detail_'+choice)
