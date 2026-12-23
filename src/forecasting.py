"""Weekly revenue forecast with lag-based Ridge regression."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

def weekly_revenue(sales):
    w = sales.set_index("InvoiceDate")["LineTotal"].resample("W-SUN").sum()
    if sales["InvoiceDate"].max().normalize() < w.index[-1]:
        w = w.iloc[:-1]  # drop the incomplete last week
    return w

def row(history, date, t):
    angle = 2 * np.pi * date.isocalendar()[1] / 52
    return [history[-1], history[-2], history[-4], np.mean(history[-4:]),
            np.sin(angle), np.cos(angle), t]

def forecast(sales, test_weeks=12, horizon=8):
    w = weekly_revenue(sales)
    values, dates = list(w.values), w.index
    X = np.array([row(values[:i], dates[i], i) for i in range(4, len(w))])
    y = w.values[4:]
    model = Ridge(alpha=1.0).fit(X[:-test_weeks], y[:-test_weeks])
    pred, actual = model.predict(X[-test_weeks:]), y[-test_weeks:]
    naive = w.values[-test_weeks - 1:-1]
    err = lambda p: {"mae": float(np.abs(actual - p).mean()),
                     "rmse": float(np.sqrt(((actual - p) ** 2).mean())),
                     "mape": float(np.abs((actual - p) / np.maximum(actual, 1)).mean())}
    metrics = {"model_one_week_ahead": err(pred), "naive_last_week": err(naive)}
    model.fit(X, y)
    future = []
    for step in range(1, horizon + 1):
        date = dates[-1] + pd.Timedelta(weeks=step)
        nxt = max(float(model.predict([row(values, date, len(values))])[0]), 0)
        values.append(nxt)
        future.append((date, nxt))
    table = pd.concat([
        pd.DataFrame({"week": dates, "actual": w.values}),
        pd.DataFrame(future, columns=["week", "forecast"])], ignore_index=True)
    return table, metrics
