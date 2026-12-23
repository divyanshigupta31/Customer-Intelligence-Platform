"""90-day churn: no purchase in the 90 days after a snapshot date."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from .features import build_features

HORIZON = pd.Timedelta(days=90)

def labelled(sales, cancels, snapshot):
    X = build_features(sales, cancels, snapshot)
    after = sales[(sales["InvoiceDate"] > snapshot) & (sales["InvoiceDate"] <= snapshot + HORIZON)]
    y = (~X.index.isin(after["Customer ID"])).astype(int)
    return X, y

def train_churn(sales, cancels):
    """Train on an earlier window, test on the following one, then score today."""
    end = sales["InvoiceDate"].max()
    X_tr, y_tr = labelled(sales, cancels, end - 2 * HORIZON)
    X_te, y_te = labelled(sales, cancels, end - HORIZON)
    model = make_pipeline(FunctionTransformer(np.log1p), StandardScaler(),
                          LogisticRegression(max_iter=1000))
    model.fit(X_tr, y_tr)
    p = model.predict_proba(X_te)[:, 1]
    metrics = {"roc_auc": float(roc_auc_score(y_te, p)),
               "pr_auc": float(average_precision_score(y_te, p)),
               "test_churn_rate": float(y_te.mean()),
               "train_customers": len(X_tr), "test_customers": len(X_te)}
    model.fit(X_te, y_te)  # refit on the latest labelled window
    now = build_features(sales, cancels, end)
    scores = pd.Series(model.predict_proba(now)[:, 1], index=now.index, name="ChurnProb")
    return scores, metrics
