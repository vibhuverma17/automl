"""Auto_NLP's two classifier routes against a plain TF-IDF + logistic regression, on the same reviews."""

from __future__ import annotations

import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
(DATA / "nltk").mkdir(parents=True, exist_ok=True)
os.environ["NLTK_DATA"] = str(DATA / "nltk")  # keep Auto_NLP's corpus downloads inside the project

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score
from sklearn.pipeline import make_pipeline

from .data import load

N_TRAIN, N_TEST = 5000, 5000
ROUTES = {"Auto_NLP, naive Bayes": 299, "Auto_NLP, random forest": 300}


def auto_nlp(k: int) -> tuple[np.ndarray, float]:
    from autoviml.Auto_NLP import Auto_NLP

    train, test = load(N_TRAIN, N_TEST)
    t0 = time.time()
    # The test labels are left out, so the search cannot see them.
    *_, p = Auto_NLP("text", train, test[["text"]], "label", score_type="accuracy", top_num_features=k, verbose=0, build_model=True)
    plt.close("all")
    return np.asarray(p), time.time() - t0


def reproduce(out: Path) -> dict:
    train, test = load(N_TRAIN, N_TEST)
    y, preds, seconds = test["label"].to_numpy(), {}, {}

    t0 = time.time()
    model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True), LogisticRegression(C=10, max_iter=1000))
    preds["TF-IDF + logistic regression"] = model.fit(train["text"], train["label"]).predict(test["text"])
    seconds["TF-IDF + logistic regression"] = time.time() - t0

    # top_num_features: 300 or more switches Auto_NLP from naive Bayes to a random forest. The search may keep more.
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context("spawn")) as pool:
        for name, (p, t) in zip(ROUTES, pool.map(auto_nlp, ROUTES.values())):
            preds[name], seconds[name] = p, t

    fig, ax = plt.subplots(1, 3, figsize=(12, 4))
    for a, (name, p) in zip(ax, preds.items()):
        ConfusionMatrixDisplay.from_predictions(y, p, display_labels=["Negative", "Positive"], cmap="Blues", colorbar=False, ax=a)
        a.set_title(name, fontsize=10)
    fig.tight_layout(); fig.savefig(out / "confusion.png", dpi=130); plt.close(fig)
    return {"train": len(train), "test": len(test),
            "models": {k: {"accuracy": float(accuracy_score(y, p)), "seconds": round(seconds[k], 1)} for k, p in preds.items()}}


def format_report(r: dict) -> str:
    lines = [f"IMDB: {r['train']} training reviews, {r['test']} test reviews", "", f"{'Model':<42}{'Test accuracy':>14}{'± 95%':>8}{'Time':>9}"]
    for m, v in r["models"].items():
        half = 1.96 * (v["accuracy"] * (1 - v["accuracy"]) / r["test"]) ** 0.5
        lines.append(f"{m:<42}{v['accuracy']:>14.1%}{half:>8.1%}{v['seconds']:>8.0f}s")
    return "\n".join(lines)
