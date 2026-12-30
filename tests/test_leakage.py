import pandas as pd
from pandas.testing import assert_frame_equal
from src.features import CUTOFFS, HORIZON, features, snapshot

def ledger():
    rows = [(1, "100", "2011-01-05", 50.0, False), (2, "101", "2011-02-01", 20.0, False),
            (1, "C102", "2011-04-01", -50.0, True), (2, "103", "2011-04-02", 9.0, False)]
    d = pd.DataFrame(rows, columns=["customer", "Invoice", "InvoiceDate", "revenue", "cancel"])
    return d.assign(InvoiceDate=pd.to_datetime(d.InvoiceDate), StockCode="1", Country="United Kingdom")

def test_future_rows_cannot_change_features():
    d, cut = ledger(), pd.Timestamp("2011-03-15")
    assert_frame_equal(features(d, cut), features(d[d.InvoiceDate < cut], cut))

def test_late_cancellation_not_visible():
    assert features(ledger(), pd.Timestamp("2011-03-15")).loc[1, "spend"] == 50.0

def test_label():
    s = snapshot(ledger(), pd.Timestamp("2011-03-15")).set_index("customer")
    assert s.churned.to_dict() == {1: 1, 2: 0}

def test_horizons_do_not_overlap():
    assert all(a + HORIZON <= b for a, b in zip(CUTOFFS, CUTOFFS[1:]))
