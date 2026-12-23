"""Proof-of-concept retention budget allocation (SciPy SLSQP).

Saved revenue per segment = value_at_risk * max_save * (1 - exp(-spend / (customers * cost))).
max_save and cost are ASSUMPTIONS, not estimated from data.
"""
import numpy as np
from scipy.optimize import minimize

def allocate(customers, budget=10000, max_save=0.15, cost=10.0, floor=0.05, cap=0.5):
    d = customers.assign(AtRisk=customers["ChurnProb"] * customers["Monetary"])
    t = d.groupby("Segment").agg(customers=("AtRisk", "size"), value_at_risk=("AtRisk", "sum"))
    n, v, k = t["customers"].to_numpy(), t["value_at_risk"].to_numpy(), len(t)
    cap = max(cap, 1 / k)

    def saved(share):
        return v * max_save * (1 - np.exp(-share * budget / (n * cost)))

    equal = np.full(k, 1 / k)
    scale = max(saved(equal).sum(), 1e-9)
    res = minimize(lambda s: -saved(s).sum() / scale, equal, method="SLSQP",
                   bounds=[(floor, cap)] * k,
                   constraints={"type": "eq", "fun": lambda s: s.sum() - 1})
    share = res.x if res.success else equal
    t["budget"] = share * budget
    t["expected_saved"] = saved(share)
    summary = {"budget": budget, "optimised_saved": float(saved(share).sum()),
               "equal_split_saved": float(saved(equal).sum()), "converged": bool(res.success)}
    return t.reset_index(), summary
