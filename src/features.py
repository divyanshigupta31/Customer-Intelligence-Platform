"""Customer-level RFM and behavioural features, using data up to `as_of` only."""
import pandas as pd

def build_features(sales, cancels, as_of):
    s = sales[sales["InvoiceDate"] <= as_of]
    g = s.groupby("Customer ID")
    f = g.agg(last=("InvoiceDate", "max"), first=("InvoiceDate", "min"),
              Frequency=("Invoice", "nunique"), Monetary=("LineTotal", "sum"),
              Diversity=("StockCode", "nunique"), Units=("Quantity", "sum"))
    f["Recency"] = (as_of - f["last"]).dt.days
    f["Tenure"] = (f["last"] - f["first"]).dt.days
    f["AvgOrderValue"] = f["Monetary"] / f["Frequency"]
    f["AvgBasketSize"] = f["Units"] / f["Frequency"]
    returns = cancels[cancels["InvoiceDate"] <= as_of].groupby("Customer ID")["Invoice"].nunique()
    returns = returns.reindex(f.index).fillna(0)
    f["ReturnRate"] = returns / (returns + f["Frequency"])
    return f.drop(columns=["last", "first", "Units"])
