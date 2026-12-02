import streamlit as st
from components import account_table
from theme import space

def render(d,base,explanations):
    st.title('Accounts', anchor=False);st.caption('Search the customer database and review account metrics.')
    with st.container(border=True): account_table(d,explanations,'accounts_page',full=True)
