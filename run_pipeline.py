import argparse
import json
from pathlib import Path
from src import churn, data, features, forecasting, insights, optimize, segmentation

def run(path, out="outputs", budget=10000):
    out = Path(out)
    out.mkdir(exist_ok=True)
    sales, cancels, quality = data.clean(data.load_raw(path))
    feats = features.build_features(sales, cancels, sales["InvoiceDate"].max())
    customers, seg_info, anova = segmentation.segment(feats)
    scores, churn_metrics = churn.train_churn(sales, cancels)
    customers = customers.join(scores)
    series, fc_metrics = forecasting.forecast(sales)
    allocation, opt = optimize.allocate(customers, budget)

    risk = customers.groupby("Segment")["ChurnProb"].mean()
    facts = {"churn_roc_auc": round(churn_metrics["roc_auc"], 3),
             "forecast_next_8_weeks": round(float(series["forecast"].sum())),
             "segments": [{"Segment": r.Segment, "customers": int(r.customers),
                           "churn_risk_pct": round(float(risk[r.Segment]) * 100, 1),
                           "budget": round(float(r.budget))} for r in allocation.itertuples()]}

    customers.to_csv(out / "customers.csv")
    anova.to_csv(out / "anova.csv", index=False)
    series.to_csv(out / "forecast.csv", index=False)
    allocation.to_csv(out / "allocation.csv", index=False)
    report = {"data_quality": quality, "segmentation": seg_info, "churn": churn_metrics,
              "forecast": fc_metrics, "optimisation": opt, "insight": insights.summarise(facts)}
    (out / "report.json").write_text(json.dumps(report, indent=2))
    return report

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/raw/online_retail_II.xlsx")
    ap.add_argument("--budget", type=float, default=10000)
    a = ap.parse_args()
    print(json.dumps(run(a.data, budget=a.budget), indent=2))
