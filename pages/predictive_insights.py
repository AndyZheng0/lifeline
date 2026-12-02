import streamlit as st
import plotly.express as px
from data_loader import TARGET
from theme import chart,VIOLET,space
from components import insights,profile,LABELS

def render(d,base,explanations):
    st.title('Predictive Insights', anchor=False);st.caption('Understand account outcomes, model risk when available, and financial exposure.')
    insights(d,explanations,'predict_page');space()
    with st.container(border=True):
        st.subheader('Compare customer groups', anchor=False)
        by=st.radio('Group by',['industry','plan_type'],format_func=LABELS.get,horizontal=True,key='predict_group')
        field='churn_probability' if 'churn_probability' in d and d.churn_probability.notna().any() else TARGET
        g=d.groupby(by,as_index=False)[field].mean().sort_values(field);g[field]*=100
        chart(px.bar(g,x=field,y=by,orientation='h',labels={by:LABELS[by],field:'Mean predicted churn (%)' if field!=TARGET else 'Observed churn (%)'},color_discrete_sequence=[VIOLET]),max(260,34*len(g)),key='compare_group')
    space(); chosen=st.selectbox('Individual account prediction',d.customer_id.tolist(),index=None,placeholder='Select an account')
    if chosen: profile(d[d.customer_id==chosen],explanations,'predict_'+chosen)
