# Who is worth saving? (UCI Online Retail II)

## Run
Python 3.12+. Put `online_retail_II.xlsx` (from the UCI repository) in `data/`.

    pip install -r requirements.txt
    python -m pytest
    python -m src.run data/online_retail_II.xlsx
    streamlit run app/streamlit_app.py

## Recommendation
Use policy C (expected value): on the 11 Sep to 9 Dec 2011 test window, a $5,000 budget returned about $4,773 net (95% CI $2,753 to $6,909).
Days-since-purchase and churn-only targeting each lost almost the whole budget.
The biggest risk is that the 25% save rate is assumed, not measured: at 30% margin the policy loses money below about 12.8%, so run a holdout test first.

## Decisions
- **Cleaning:** removals are applied in order and reconcile (`artifacts/data_quality.csv`). The two sheets overlap in early Dec 2010. Exact duplicate lines are treated as export duplicates (a judgement call: some may be real repeat scans).
- **Cancellations:** kept as negative lines and netted only once their own date is before the cutoff.
- **Wholesale:** kept, log-transformed in the model, flagged in the customer table and audited as a slice.
- **Countries:** the customer table uses the country with most lines; point-in-time features use the latest.
- **Active:** at least one purchase in the previous 365 days, including one-order customers.
- **Churn:** no purchase invoice in the 90 days from the cutoff (a purchase later cancelled still counts).
- **Currency:** GBP sales treated 1:1 with dollar costs.

## Leakage check
Features are computed only from rows with `InvoiceDate < cutoff`. `tests/test_leakage.py` shows that deleting every row on or after the cutoff leaves features unchanged, and that a late cancellation is invisible.
Training uses only windows whose 90-day label period ended by the test cutoff. No random split; 90-day horizons do not overlap.
**Interpretation:** an order cancelled after the cutoff still appears as it looked at the cutoff. Removing it would itself use future information.

## Results
All four walk-forward windows are in `artifacts/metrics.csv` and `profits.csv`. Logistic regression beat the recency baseline on PR-AUC, ROC-AUC and Brier in all four.

A simple rule, "target the top 333 by last-90-day spend", made only about $726 on the final window, against $4,773 for C.

## Limitations
- A and B mostly pick customers with zero last-90-day spend, so under the brief's spend definition they cannot earn anything. This says as much about that definition as about the policies.
- C can never target a customer who bought nothing in the last 90 days.
- The model overpredicts churn on the final window (mean about 0.62 vs 0.49 actual), likely Q4 seasonality. No calibration step is applied, so treat expected values as optimistic.
- It is weak on one-order customers (ROC-AUC about 0.60).
- Confidence intervals resample targeted customers only; they ignore model and assumption uncertainty.
- Tenure drift is partly an artefact: the data starts in Dec 2009, so early windows have shorter histories.
- Profit assumes the save rate is the same for every churner.
