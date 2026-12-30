"""Part D: the three targeting policies, shared by the pipeline and the app."""
import numpy as np

def select(d, policy, budget, cost, margin, save):
    n = int(budget // cost)
    ev = d.p * save * margin * d.spend90 - cost
    if policy == "A": order = d.recency.sort_values(ascending=False, kind="stable")
    elif policy == "B": order = d.p.sort_values(ascending=False, kind="stable")
    else: order = ev[ev > 0].sort_values(ascending=False, kind="stable")
    return order.index[:n]

def gains(d, idx, cost, margin, save):
    s = d.loc[idx]
    return (s.churned * save * margin * s.spend90 - cost).to_numpy()

def evaluate(d, budget=5000, cost=15, margin=0.30, save=0.25, boot=0, seed=0):
    out = []
    rng = np.random.default_rng(seed)
    for p, name in [("A", "A. Heuristic"), ("B", "B. Churn-only"), ("C", "C. Expected value")]:
        g = gains(d, select(d, p, budget, cost, margin, save), cost, margin, save)
        row = {"policy": name, "targeted": len(g), "net_profit": g.sum(),
               "roi": g.sum() / (len(g) * cost) if len(g) else 0.0}
        if boot and len(g):  # resamples targeted customers; model and selection held fixed
            sims = rng.choice(g, (boot, len(g))).sum(axis=1)
            row["ci_low"], row["ci_high"] = np.percentile(sims, [2.5, 97.5])
        out.append(row)
    return out
