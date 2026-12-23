import pandas as pd
from run_pipeline import run
from src import churn, data
from tests.sample_data import make

def test_end_to_end(tmp_path):
    make().to_csv(tmp_path / "s.csv", index=False)
    r = run(tmp_path / "s.csv", tmp_path / "out")
    assert 0 <= r["churn"]["roc_auc"] <= 1
    a = pd.read_csv(tmp_path / "out" / "allocation.csv")
    assert abs(a["budget"].sum() - 10000) < 1

def test_churn_features_ignore_the_future():
    sales, cancels, _ = data.clean(make(100))
    snap = sales["InvoiceDate"].max() - churn.HORIZON
    X, _ = churn.labelled(sales, cancels, snap)
    assert (X["Recency"] >= 0).all()
    X2, _ = churn.labelled(sales[sales["InvoiceDate"] <= snap], cancels, snap)
    pd.testing.assert_frame_equal(X, X2)
