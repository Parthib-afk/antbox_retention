"""Part A: clean the raw workbook and reconcile rows and revenue."""
import pandas as pd

NON_PRODUCT = r"(?i)^(POST|DOT|M|C2|C3|D|S|B|BANK CHARGES|ADJUST2?|AMAZONFEE|CRUK|TEST\d+|gift_.*)$"

def load(path):
    a, b = pd.read_excel(path, sheet_name=None).values()
    return a.assign(sheet=1), b.assign(sheet=2)

def clean(a, b):
    df = pd.concat([a, b], ignore_index=True)
    df["revenue"] = df.Quantity * df.Price
    report = [("raw input", len(df), df.revenue.sum())]

    def drop(mask, reason):
        nonlocal df
        report.append((f"removed: {reason}", int(mask.sum()), df.revenue[mask].sum()))
        df = df[~mask]

    drop((df.sheet == 1) & (df.InvoiceDate >= b.InvoiceDate.min()), "Dec 2010 overlap between sheets")
    drop(df.duplicated(), "exact duplicate line")
    drop(df.StockCode.astype(str).str.strip().str.match(NON_PRODUCT), "non-product code")
    drop(df.Price <= 0, "zero or negative price")
    drop(df["Customer ID"].isna(), "missing Customer ID")
    report.append(("clean output", len(df), df.revenue.sum()))
    rep = pd.DataFrame(report, columns=["step", "rows", "revenue"])
    removed = rep.iloc[1:-1]
    assert rep.rows.iloc[0] == removed.rows.sum() + rep.rows.iloc[-1], "rows do not reconcile"
    assert abs(rep.revenue.iloc[0] - removed.revenue.sum() - rep.revenue.iloc[-1]) < 0.01, "revenue does not reconcile"

    df = df.rename(columns={"Customer ID": "customer"}).astype({"customer": int, "Invoice": str})
    df["cancel"] = df.Invoice.str.startswith("C") | (df.Quantity < 0)
    return df.drop(columns="sheet"), rep

def customer_table(df):
    buys = df[~df.cancel]
    t = df.groupby("customer").agg(net_revenue=("revenue", "sum"), first_seen=("InvoiceDate", "min"),
                                   last_seen=("InvoiceDate", "max"), n_countries=("Country", "nunique"))
    t["orders"] = buys.groupby("customer").Invoice.nunique()
    t["cancel_lines"] = df.groupby("customer").cancel.sum()
    # primary country: most lines, ties broken alphabetically
    c = df.groupby(["customer", "Country"]).size().rename("n").reset_index()
    t["country"] = c.sort_values(["customer", "n", "Country"], ascending=[True, False, True]).drop_duplicates("customer").set_index("customer").Country
    t["orders"] = t.orders.fillna(0).astype(int)
    t["wholesale"] = t.net_revenue > t.net_revenue.quantile(0.99)  # descriptive only, never a model input
    return t.reset_index()
