import html
import streamlit as st
VIOLET='#8B5CF6'; RED='#FF526A'; AMBER='#F5B94C'; GREEN='#43CFA0'; CYAN='#36C6D0'; MUTED='#B8C0DC'

def safe(v): return html.escape(str(v))

def apply():
    st.html('''<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    html, body {
    font-family: Inter, Arial, sans-serif;
    }
    [data-testid="stSidebar"]{background:#12172C;border-right:1px solid #303B5B;}
    [data-testid="stSidebarNav"] a[aria-current="page"]{background:#39285f;border-radius:9px;}
    .block-container{max-width:1500px;padding:2rem clamp(1rem,3vw,3rem) 3rem;}
    h1{letter-spacing:-.035em;font-size:clamp(1.85rem,3vw,2.6rem)!important;} h2,h3{letter-spacing:-.025em;}
    [data-testid="stVerticalBlockBorderWrapper"], [data-testid="stLayoutWrapper"]:has(> [data-testid="stVerticalBlock"]){min-width:0;}
    [data-testid="stVerticalBlockBorderWrapper"]{border-radius:14px;background:#19213A;}
    [data-testid="stHorizontalBlock"]{gap:1rem;flex-wrap:wrap;}
    [data-testid="stColumn"]{min-width:0;}
    .ll-kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,225px),1fr));gap:16px;margin:8px 0 28px;}
    .ll-kpi{background:#19213A;border:1px solid #303B5B;border-radius:14px;padding:20px;min-width:0;display:flex;flex-direction:column;gap:8px;min-height:154px;}
    .ll-kpi-label{font-size:13px;color:#D4D9ED;font-weight:600;display:flex;align-items:center;gap:9px;line-height:1.35;}
    .ll-icon{width:34px;height:34px;background:#3A2B69;color:#C6B3FF;border-radius:9px;display:grid;place-items:center;font-size:20px;flex-shrink:0;}
    .ll-value{font-size:clamp(1.8rem,2.5vw,2.3rem);font-weight:700;letter-spacing:-.045em;overflow-wrap:anywhere;line-height:1.12;}
    .ll-note{font-size:12px;color:#B8C0DC;line-height:1.45;overflow-wrap:anywhere;}
    .ll-banner{display:flex;flex-wrap:wrap;gap:8px 22px;padding:12px 16px;background:#19213A;border:1px solid #303B5B;border-radius:11px;margin:6px 0 16px;font-size:13px;}
    .ll-action{border:1px solid #384465;border-radius:11px;padding:14px;background:#252E4B;margin-top:6px;overflow-wrap:anywhere;}
    .ll-action strong{font-size:15px;} .ll-action p{font-size:13px;color:#B8C0DC;margin:6px 0 0;line-height:1.5;}
    .ll-section{height:24px;} [data-testid="stDataFrame"]{border-radius:10px;}
    [data-testid="stMetricValue"]{font-size:clamp(1.35rem,2.3vw,2rem)!important;}
    @media(max-width:900px){.ll-kpis{grid-template-columns:repeat(2,minmax(0,1fr));}.block-container{padding-top:1.5rem;}}
    @media(max-width:640px){.ll-kpis{grid-template-columns:1fr;gap:10px;}.ll-kpi{min-height:0;padding:16px;}.block-container{padding-left:1rem;padding-right:1rem;} [data-testid="stHorizontalBlock"]{flex-direction:column!important;} [data-testid="stColumn"]{width:100%!important;flex:1 1 100%!important;}}
    </style>''')

def kpis(cards):
    items=[]
    for icon,label,value,note in cards:
        items.append(f'<div class="ll-kpi"><div class="ll-kpi-label"><span class="ll-icon">{safe(icon)}</span>{safe(label)}</div><div class="ll-value">{safe(value)}</div><div class="ll-note">{safe(note)}</div></div>')
    st.html('<div class="ll-kpis">'+''.join(items)+'</div>')

def space(): st.html('<div class="ll-section"></div>')
def action(title,desc,why): st.html(f'<div class="ll-action"><strong>{safe(title)}</strong><p>{safe(desc)}</p><p><b>Why:</b> {safe(why)}</p></div>')

def chart(fig,height=300,key=None):
    fig.update_layout(template='plotly_dark',paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',font=dict(color='#F5F6FC',size=12),height=height,margin=dict(l=8,r=12,t=18,b=15),legend=dict(orientation='h',y=-.2),autosize=True)
    fig.update_xaxes(gridcolor='#303B5B',automargin=True);fig.update_yaxes(gridcolor='#303B5B',automargin=True)
    st.plotly_chart(fig,use_container_width=True,config={'displayModeBar':False,'responsive':True},key=key)
