"""PCA + K-Means, chosen by silhouette and checked with one-way ANOVA."""
import numpy as np
import pandas as pd
from scipy.stats import f_oneway
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

INPUTS = ["Recency", "Frequency", "Monetary", "AvgOrderValue", "Diversity", "Tenure", "ReturnRate"]

def segment(features, k_range=range(3, 7), seed=42):
    X = StandardScaler().fit_transform(np.log1p(features[INPUTS]))
    pca = PCA(n_components=0.90)
    Z = pca.fit_transform(X)
    fits, scores = {}, {}
    for k in k_range:
        fits[k] = KMeans(k, n_init=10, random_state=seed).fit_predict(Z)
        scores[k] = float(silhouette_score(Z, fits[k], sample_size=min(5000, len(Z)), random_state=seed))
    k = max(scores, key=scores.get)
    out = features.assign(Cluster=fits[k])
    out["Segment"] = out["Cluster"].map(name_clusters(out))
    info = {"k": k, "silhouette": scores, "pca_components": int(pca.n_components_),
            "explained_variance": float(pca.explained_variance_ratio_.sum())}
    return out, info, anova(out)

def name_clusters(df):
    med = df[["Recency", "Monetary"]].median()
    names = {}
    for c, g in df.groupby("Cluster"):
        recent = g["Recency"].median() <= med["Recency"]
        valuable = g["Monetary"].median() >= med["Monetary"]
        name = {(True, True): "Champions", (True, False): "Recent low-spend",
                (False, True): "At risk", (False, False): "Hibernating"}[(recent, valuable)]
        names[c] = f"{name} ({c})" if name in names.values() else name
    return names

def anova(df):
    """AvgBasketSize is not a clustering input, so it is the more independent check."""
    rows = []
    for col in ["Recency", "Frequency", "Monetary", "AvgBasketSize"]:
        y = np.log1p(df[col])
        groups = [y[df["Cluster"] == c] for c in sorted(df["Cluster"].unique())]
        F, p = f_oneway(*groups)
        between = sum(len(g) * (g.mean() - y.mean()) ** 2 for g in groups)
        rows.append({"feature": col, "F": F, "p_value": p,
                     "eta_squared": between / ((y - y.mean()) ** 2).sum()})
    return pd.DataFrame(rows)
