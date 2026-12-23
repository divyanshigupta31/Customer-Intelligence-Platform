"""Synthetic data in the Online Retail II schema, for testing only."""
import numpy as np
import pandas as pd

def make(n_customers=400, seed=0):
    rng = np.random.default_rng(seed)
    rows, inv = [], 500000
    start = pd.Timestamp("2009-12-01")
    for cid in range(10000, 10000 + n_customers):
        life, rate = rng.integers(60, 740), rng.uniform(10, 90)
        day = rng.uniform(0, 200)
        while day < min(day + life, 738):
            inv += 1
            prefix = "C" if rng.random() < 0.03 else ""
            for _ in range(rng.integers(1, 6)):
                qty = int(rng.integers(1, 20)) * (-1 if prefix else 1)
                rows.append((f"{prefix}{inv}", str(rng.integers(20000, 20200)), qty,
                             start + pd.Timedelta(days=float(day)), float(rng.uniform(0.5, 15)), cid))
            gap = rng.exponential(rate) + 1
            day += gap
            life -= gap
            if life <= 0:
                break
    return pd.DataFrame(rows, columns=["Invoice", "StockCode", "Quantity", "InvoiceDate", "Price", "Customer ID"])
