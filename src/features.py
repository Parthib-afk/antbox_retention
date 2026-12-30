"""Part B: point-in-time features and labels. Features only ever see rows before the cutoff."""
import pandas as pd

CUTOFFS = [pd.Timestamp(d) for d in ("2010-09-16", "2010-12-15", "2011-03-15", "2011-06-13", "2011-09-11")]
HORIZON = pd.Timedelta(days=90)
LOOKBACK = pd.Timedelta(days=365)
FEATURES = ["recency", "orders", "spend", "spend90", "tenure", "products", "cancel_share"]

def features(df, cutoff):
    past = df[(df.InvoiceDate < cutoff) & (df.InvoiceDate >= cutoff - LOOKBACK)]
    buys = past[~past.cancel]
    g = buys.groupby("customer")  # active = at least one purchase in the last 365 days
    x = pd.DataFrame({
        "recency": (cutoff - g.InvoiceDate.max()).dt.days,
        "tenure": (cutoff - g.InvoiceDate.min()).dt.days,
        "orders": g.Invoice.nunique(),
        "products": g.StockCode.nunique(),
    })
    x["spend"] = past.groupby("customer").revenue.sum().reindex(x.index).clip(lower=0)
    recent = past[past.InvoiceDate >= cutoff - HORIZON]
    x["spend90"] = recent.groupby("customer").revenue.sum().reindex(x.index).fillna(0).clip(lower=0)
    x["cancel_share"] = past.groupby("customer").cancel.mean().reindex(x.index)
    x["country"] = buys.sort_values("InvoiceDate").groupby("customer").Country.last()
    return x

def snapshot(df, cutoff):
    x = features(df, cutoff)
    fut = df[(df.InvoiceDate >= cutoff) & (df.InvoiceDate < cutoff + HORIZON) & ~df.cancel]
    x["churned"] = (~x.index.isin(fut.customer)).astype(int)
    x["cutoff"] = cutoff
    return x.reset_index()
