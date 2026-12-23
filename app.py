import json
from pathlib import Path
import pandas as pd
import streamlit as st

OUT = Path("outputs")
st.set_page_config(page_title="Customer intelligence", layout="wide")
st.title("Customer intelligence")
if not (OUT / "report.json").exists():
    st.info("No results yet. Run `python run_pipeline.py` first.")
    st.stop()

report = json.loads((OUT / "report.json").read_text())
customers = pd.read_csv(OUT / "customers.csv")
tabs = st.tabs(["Summary", "Segments", "Churn", "Forecast", "Budget"])

with tabs[0]:
    ins = report["insight"]
    st.write(ins["text"].replace("$", "\\$"))
    st.caption(f"Written by: {ins['source']}")
    if ins["unverified_numbers"]:
        st.warning(f"Check these numbers, not found in the results: {ins['unverified_numbers']}")
with tabs[1]:
    s = report["segmentation"]
    st.metric("Silhouette score", f"{s['silhouette'][str(s['k'])]:.3f}", help=f"k = {s['k']}")
    st.bar_chart(customers["Segment"].value_counts())
    st.dataframe(customers.groupby("Segment")[["Recency", "Frequency", "Monetary"]].median())
    st.subheader("ANOVA across segments")
    st.dataframe(pd.read_csv(OUT / "anova.csv"), hide_index=True)
with tabs[2]:
    st.metric("ROC-AUC (later time window)", f"{report['churn']['roc_auc']:.3f}")
    st.subheader("Highest-value customers at risk")
    risky = customers.assign(AtRisk=customers["ChurnProb"] * customers["Monetary"])
    st.dataframe(risky.nlargest(25, "AtRisk")[["Customer ID", "Segment", "ChurnProb", "Monetary"]], hide_index=True)
with tabs[3]:
    st.line_chart(pd.read_csv(OUT / "forecast.csv", parse_dates=["week"]).set_index("week"))
    st.dataframe(pd.DataFrame(report["forecast"]).T)
with tabs[4]:
    st.caption("Proof of concept: the response rate and cost per customer are assumed.")
    a = pd.read_csv(OUT / "allocation.csv")
    st.bar_chart(a.set_index("Segment")["budget"])
    st.dataframe(a, hide_index=True)
