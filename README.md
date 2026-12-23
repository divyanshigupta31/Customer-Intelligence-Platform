# Customer Intelligence Platform

Customer analytics on [Online Retail II (UCI)](https://archive.ics.uci.edu/dataset/502/online+retail+ii):
segmentation, 90-day churn, revenue forecasting, budget allocation and a local-LLM summary.

## Run
    pip install -r requirements.txt
    # put online_retail_II.xlsx in data/raw/
    ollama pull llama3.1        # optional; a template summary is used without it
    python run_pipeline.py
    streamlit run app.py
    python -m pytest

## Flow
load and clean -> RFM features -> PCA + K-Means -> churn -> forecast -> budget optimiser -> summary -> dashboard

## Method
- **Segments:** log + scale, PCA (90% variance), K-Means, k from 3 to 6 by silhouette. One-way ANOVA per feature.
- **Churn:** no purchase in the next 90 days. Logistic regression trained on one window, tested on the next.
- **Forecast:** Ridge regression on weekly lags and seasonality, compared with a last-week baseline.
- **Budget:** SLSQP with diminishing returns, 5% floor and 50% cap per segment.
- **Insights:** Llama 3.1 through Ollama; numbers absent from the results are flagged.

## Limitations
- ANOVA on clustering inputs is expected to be significant; read effect size, and AvgBasketSize (not an input).
- The test window covers the holiday season, so churn and forecast scores may differ in other periods.
- The forecast score is one week ahead; the 8-week forecast is recursive and less reliable.
- The optimiser's response rate and cost are assumptions, not measured.
- The number check does not verify that a number is attached to the right claim.
