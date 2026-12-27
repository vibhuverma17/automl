"""Telco customer churn: 7,043 customers, 26.5% of whom left. The h2o and pycaret projects share this split."""

from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import make_column_selector, make_column_transformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

URL = "https://raw.githubusercontent.com/srivatsan88/YouTubeLI/master/dataset/WA_Fn-UseC_-Telco-Customer-Churn.csv"
CSV = Path(__file__).resolve().parent.parent / "data" / "telco_churn.csv"


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    """80% train, 20% test, stratified on churn. Models only see the test set for the final score."""
    if not CSV.exists():
        CSV.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(URL, CSV)
    df = pd.read_csv(CSV).drop(columns="customerID")
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)  # blank for 11 brand-new customers
    df["Churn"] = (df["Churn"] == "Yes").astype(int)
    train, test = train_test_split(df, test_size=0.2, stratify=df["Churn"], random_state=0)
    return train.reset_index(drop=True), test.reset_index(drop=True)


def baseline(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """One-hot encoding and logistic regression, all defaults."""
    encode = make_column_transformer((StandardScaler(), make_column_selector(dtype_include="number")),
                                     (OneHotEncoder(handle_unknown="ignore"), make_column_selector(dtype_exclude="number")))
    model = make_pipeline(encode, LogisticRegression(max_iter=1000)).fit(train.drop(columns="Churn"), train["Churn"])
    return model.predict_proba(test.drop(columns="Churn"))[:, 1]


def auc(y: pd.Series, p: np.ndarray, base: np.ndarray | None = None, n: int = 2000) -> dict:
    """Test AUC with a 95% bootstrap interval, and the same for the gap to the baseline."""
    y, p = np.asarray(y), np.asarray(p)
    draws = [i for i in np.random.default_rng(0).integers(0, len(y), (n, len(y)))]
    out = {"auc": float(roc_auc_score(y, p)), "ci": np.percentile([roc_auc_score(y[i], p[i]) for i in draws], [2.5, 97.5]).tolist()}
    if base is not None:
        gaps = [roc_auc_score(y[i], p[i]) - roc_auc_score(y[i], base[i]) for i in draws]
        out["gap"], out["gap_ci"] = float(roc_auc_score(y, p) - roc_auc_score(y, base)), np.percentile(gaps, [2.5, 97.5]).tolist()
    return out
