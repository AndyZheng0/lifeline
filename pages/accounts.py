import streamlit as st
from components import account_table,action_tracker
from theme import space

def render(d,base,explanations):
    st.title('Accounts');st.caption('Search the customer database, review account metrics and organize follow-ups.')
    with st.container(border=True): account_table(d,explanations,'accounts_page',full=True)
    space();action_tracker('accounts_tracker')
