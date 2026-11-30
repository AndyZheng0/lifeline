"""Transparent observed signals, not churn predictions or proven causes."""
import pandas as pd
from data_loader import TARGET

# name, transparent definition, selector, action list (title, description, rationale)
SEGMENTS = [
 ('Declining Product Usage','Usage declined by at least 20% over 90 days.',lambda d:d.usage_change_90d_pct<=-20,[('Schedule adoption consultation','Ask the account what changed in their workflows.','A usage decline may indicate disengagement.'),('Offer targeted training','Demonstrate features aligned with the account’s goals.','Training may remove barriers to regular use.')]),
 ('Low Feature Adoption','Fewer than 40% of core features used.',lambda d:d.core_feature_adoption_pct<40,[('Review unused features','Identify features useful to this customer.','Low adoption can indicate unrealized value.'),('Provide tailored tutorials','Offer a short training session on relevant features.','Targeted resources may improve adoption.')]),
 ('High Support Friction','At least 2 open tickets, or satisfaction below 60%, or average resolution above 48 hours.',lambda d:(d.unresolved_tickets>=2)|(d.satisfactory_resolution_pct<60)|(d.avg_resolution_hours>48),[('Escalate unresolved tickets','Review open issues and assign ownership.','Open issues or long resolution times warrant support review.'),('Schedule service recovery call','Ask about recent support experiences and agree on next steps.','Low satisfaction may reflect unresolved customer needs.')]),
 ('Pricing Pressure','Price increased at least 10% in the last six months.',lambda d:d.recent_price_increase_pct>=10,[('Review pricing and value','Discuss value delivered and the effect of the price change.','Recent increases can warrant a pricing conversation.'),('Assess plan fit','Consider a plan aligned with current needs before offering discounts.','A right-sized plan may improve perceived value.')]),
 ('Billing and Payment Issues','At least 2 late payments or 1 billing dispute in six months.',lambda d:(d.late_payments_6mo>=2)|(d.billing_disputes_6mo>=1),[('Investigate billing disputes','Check invoices and clarify outstanding charges.','Disputes may point to correctable billing friction.'),('Discuss payment arrangements','Confirm invoicing contacts and appropriate terms.','Late payments may indicate billing or budget difficulties.')]),
 ('Inactive Accounts','At least 14 days since meaningful product activity.',lambda d:d.days_since_last_activity>=14,[('Initiate re-engagement','Reach out to understand why activity stopped.','Inactivity may signal a workflow or adoption problem.'),('Offer a guided restart','Help the account resume a useful workflow.','A low-effort restart may remove barriers.')])]

SIGNALS = [
 ('Declining usage',lambda d:d.usage_change_90d_pct<=-20),('Low feature adoption',lambda d:d.core_feature_adoption_pct<40),('Low support satisfaction',lambda d:d.satisfactory_resolution_pct<60),('Unresolved tickets',lambda d:d.unresolved_tickets>=2),('Slow ticket resolution',lambda d:d.avg_resolution_hours>48),('Recent price increase',lambda d:d.recent_price_increase_pct>=10),('Billing disputes',lambda d:d.billing_disputes_6mo>=1),('Late payments',lambda d:d.late_payments_6mo>=2),('Inactivity',lambda d:d.days_since_last_activity>=14)]


def enrich(df, predictions=None, threshold=.5, medium=.25):
    d=df.copy()
    d['observed_churn_mrr']=d.monthly_plan_cost*d[TARGET]
    flags=pd.DataFrame({name:fn(d).fillna(False) for name,fn in SIGNALS},index=d.index)
    d['signal_count']=flags.sum(axis=1)
    d['observed_signals']=flags.apply(lambda r:', '.join(r.index[r]) or 'None flagged',axis=1)
    d['manual_action']='Routine check-in'
    # Deterministic order: later rules take priority. No prediction is implied.
    for name,definition,rule,acts in reversed(SEGMENTS):
        d.loc[rule(d).fillna(False),'manual_action']=acts[0][0]
    if predictions is not None:
        d=d.merge(predictions,on='customer_id',how='left',validate='one_to_one')
        d['expected_mrr_exposure']=d.churn_probability*d.monthly_plan_cost
        d['risk_tier']=pd.cut(d.churn_probability,[-float('inf'),medium,threshold,float('inf')],labels=['Low','Medium','High'],right=False)
    return d


def segments(d):
    items=[]
    for name,definition,rule,actions in SEGMENTS:
        group=d.loc[rule(d).fillna(False)]
        items.append(dict(name=name,definition=definition,data=group,actions=actions))
    key='expected_mrr_exposure' if 'expected_mrr_exposure' in d else 'monthly_plan_cost'
    return sorted(items,key=lambda s:s['data'][key].sum(),reverse=True)


def signal_summary(d):
    rows=[]
    for name,fn in SIGNALS:
        g=d.loc[fn(d).fillna(False)]
        rows.append({'Signal':name,'Accounts':len(g),'Share (%)':100*len(g)/len(d) if len(d) else 0,'Monthly revenue':g.monthly_plan_cost.sum(),'Observed churn rate (%)':100*g[TARGET].mean() if len(g) else None})
    return pd.DataFrame(rows)


def money(n):
    if pd.isna(n): return '—'
    return f'${n/1e6:,.2f}M' if abs(n)>=1e6 else f'${n/1e3:,.1f}K' if abs(n)>=1e3 else f'${n:,.0f}'
