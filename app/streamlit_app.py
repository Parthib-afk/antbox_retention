import sys
from pathlib import Path
import pandas as pd, streamlit as st
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.policy import evaluate, select

def money(x, places=0):
    return f"{'-' if x < 0 else ''}${abs(x):,.{places}f}"

st.set_page_config(page_title="Retention targeting", layout="wide")
d = st.cache_data(pd.read_csv)(ROOT / "artifacts" / "test_predictions.csv")
st.title("Who is worth saving?")
st.caption(f"Out-of-time test window from {d.cutoff.iloc[0][:10]}, 90 days, {len(d):,} active customers. "
           "Sales are in GBP, treated 1:1 with the dollar costs.")
s = st.sidebar
budget = s.slider("Budget per quarter ($)", 500, 30000, 5000, 500)
cost = s.slider("Offer cost ($)", 1, 100, 15)
margin = s.slider("Gross margin", 0.05, 0.80, 0.30, 0.05)
save = s.slider("Save rate", 0.05, 0.80, 0.25, 0.05)

r = pd.DataFrame(evaluate(d, budget, cost, margin, save))
for col, row in zip(st.columns(3), r.itertuples()):
    col.metric(row.policy, money(row.net_profit), f"ROI {row.roi:.0%}",
               delta_color="off", delta_arrow="off")
    col.caption(f"{row.targeted} customers targeted")
st.bar_chart(r.set_index("policy").net_profit)

st.subheader("Look up a test customer")
cid = st.selectbox("Customer ID", d.customer.sort_values())
i = d.index[d.customer == cid][0]
ev = d.p[i] * save * margin * d.spend90[i] - cost
chosen = i in select(d, "C", budget, cost, margin, save)
a, b, c = st.columns(3)
a.metric("Chance of leaving", f"{d.p[i]:.0%}")
b.metric("Expected net value", money(ev, 2))
c.metric("Policy C decision", "Target" if chosen else "Skip")
if ev > 0 and not chosen:
    st.info("Positive value, but ranked below the budget cut.")