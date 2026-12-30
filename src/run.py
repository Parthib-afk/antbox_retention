"""Run everything: python -m src.run data/online_retail_II.xlsx"""
import sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import ks_2samp
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from src.clean import load, clean, customer_table
from src.features import CUTOFFS, FEATURES, HORIZON, snapshot
from src.policy import evaluate, gains, select

def model():
    return make_pipeline(FunctionTransformer(np.log1p), StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))

def psi(a, b, bins=10):
    edges = np.unique(np.quantile(a, np.linspace(0, 1, bins + 1)))[1:-1]
    k = len(edges) + 1
    pa = np.bincount(np.searchsorted(edges, a), minlength=k) / len(a)
    pb = np.bincount(np.searchsorted(edges, b), minlength=k) / len(b)
    pa, pb = np.clip(pa, 1e-4, None), np.clip(pb, 1e-4, None)
    return float(((pb - pa) * np.log(pb / pa)).sum())

def main(path):
    df, report = clean(*load(path))
    report.to_csv("artifacts/data_quality.csv", index=False)
    customer_table(df).to_csv("artifacts/customers.csv", index=False)
    snaps = [snapshot(df, c) for c in CUTOFFS]
    metrics, profits, drift = [], [], []
    for i in range(1, len(CUTOFFS)):  # walk forward: train only on windows that closed before the test cutoff
        train, test = pd.concat(snaps[:i]), snaps[i].copy()
        assert (train.cutoff + HORIZON <= CUTOFFS[i]).all()
        for name, cols in [("recency baseline", ["recency"]), ("logistic regression", FEATURES)]:
            p = model().fit(train[cols], train.churned).predict_proba(test[cols])[:, 1]
            metrics.append({"test_cutoff": CUTOFFS[i].date(), "model": name, "n": len(test),
                            "churn_rate": test.churned.mean(), "pr_auc": average_precision_score(test.churned, p),
                            "roc_auc": roc_auc_score(test.churned, p), "brier": brier_score_loss(test.churned, p)})
        test["p"] = p
        for budget in (5000, int(0.10 * len(test)) * 15):
            for r in evaluate(test, budget=budget, boot=2000):
                profits.append({"test_cutoff": CUTOFFS[i].date(), "budget": budget, **r})
    for c in FEATURES:
        a, b = pd.concat(snaps[:-1])[c].to_numpy(), snaps[-1][c].to_numpy()
        drift.append({"feature": c, "psi": psi(a, b), "ks": ks_2samp(a, b).statistic})

    # final window outputs
    test.to_csv("artifacts/test_predictions.csv", index=False)
    whole = test.spend > test.spend.quantile(0.95)
    slices = {"wholesale (top 5% spend)": whole, "retail": ~whole, "single order": test.orders == 1,
              "repeat": test.orders > 1, "UK": test.country == "United Kingdom",
              "international": test.country != "United Kingdom"}
    audit = [{"slice": k, "n": int(m.sum()), "churn_rate": test.churned[m].mean(), "mean_p": test.p[m].mean(),
              "roc_auc": roc_auc_score(test.churned[m], test.p[m]), "brier": brier_score_loss(test.churned[m], test.p[m])}
             for k, m in slices.items()]
    chosen = select(test, "C", 5000, 15, 0.30, 0.25)  # list fixed at the planning assumptions
    grid = [{"save_rate": s, "margin": g, "net_profit_C": gains(test, chosen, 15, g, s).sum()}
            for s in (0.05, 0.10, 0.15, 0.25, 0.35) for g in (0.10, 0.20, 0.30, 0.40, 0.50)]
    heat = pd.DataFrame(grid).pivot(index="save_rate", columns="margin", values="net_profit_C")
    fig, ax = plt.subplots()
    lim = np.abs(heat.values).max()
    ax.imshow(heat, cmap="RdYlGn", vmin=-lim, vmax=lim, origin="lower")
    for (i, j), v in np.ndenumerate(heat.values):
        ax.text(j, i, f"{v:,.0f}", ha="center", va="center")
    ax.set_xticks(range(5), heat.columns); ax.set_yticks(range(5), heat.index)
    ax.set_xlabel("Actual margin"); ax.set_ylabel("Actual save rate"); ax.set_title("Policy C net profit")
    fig.savefig("artifacts/breakeven.png", dpi=150); plt.close(fig)
    for name, rows in [("metrics", metrics), ("profits", profits), ("drift", drift), ("slices", audit), ("breakeven", grid)]:
        pd.DataFrame(rows).to_csv(f"artifacts/{name}.csv", index=False)

    y, x = calibration_curve(test.churned, test.p, n_bins=10, strategy="quantile")
    plt.plot([0, 1], [0, 1], "--", label="perfect"); plt.plot(x, y, "o-", label="logistic regression")
    plt.xlabel("Predicted churn probability"); plt.ylabel("Observed churn rate")
    plt.title(f"Reliability, test cutoff {CUTOFFS[-1].date()}"); plt.legend(); plt.savefig("artifacts/reliability.png", dpi=150)

    pd.set_option("display.width", 200)
    for n in ("data_quality", "metrics", "profits", "drift", "slices", "breakeven"):
        print(f"\n== {n}\n", pd.read_csv(f"artifacts/{n}.csv").round(3).to_string(index=False))

if __name__ == "__main__":
    main(sys.argv[1])
