"""Ten models in H2O AutoML, ranked by cross-validation, then the leader on the test set."""

from __future__ import annotations

import os
import time
from pathlib import Path

import jdk4py

os.environ["JAVA_HOME"] = str(jdk4py.JAVA_HOME)  # a Java 17 runtime from PyPI: H2O 3.46 supports Java 8-17

import h2o
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from h2o.automl import H2OAutoML

from .data import auc, baseline, load


def frame(df) -> h2o.H2OFrame:
    f = h2o.H2OFrame(df)
    for c in df.columns:
        if df[c].dtype == object or c == "Churn":
            f[c] = f[c].asfactor()
    return f


def reproduce(out: Path) -> dict:
    train, test = load()
    h2o.init(nthreads=4, max_mem_size="4g", verbose=False)
    h2o.no_progress()
    try:
        t0 = time.time()
        aml = H2OAutoML(max_models=10, seed=10, nfolds=5, sort_metric="AUC", exclude_algos=["StackedEnsemble", "DeepLearning"])
        aml.train(x=[c for c in train.columns if c != "Churn"], y="Churn", training_frame=frame(train))
        seconds = time.time() - t0
        p = aml.leader.predict(frame(test)).as_data_frame(use_multi_thread=False)["p1"].to_numpy()
        board = aml.leaderboard.as_data_frame(use_multi_thread=False)[["model_id", "auc"]]
        importance = aml.leader.varimp(use_pandas=True)[["variable", "percentage"]]
        aml.leader.download_mojo(path=str(out / "leader_mojo.zip"))
    finally:
        h2o.cluster().shutdown()

    base = baseline(train, test)
    top = importance.head(12)[::-1]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(top["variable"], top["percentage"], color="#185FA5")
    ax.set_xlabel("Share of the leader's variable importance")
    fig.tight_layout(); fig.savefig(out / "importance.png", dpi=130); plt.close(fig)

    leader = board["model_id"][0].split("_")[0]
    return {"train": len(train), "test": len(test), "search_seconds": seconds, "cv": "5-fold AUC",
            "scores": {"Logistic regression (baseline)": auc(test["Churn"], base), f"H2O leader ({leader})": auc(test["Churn"], p, base)},
            "leaderboard": [{"model": m.split("_AutoML")[0] + ("" if "model" not in m else " " + m.split("_")[-1]), "auc": float(a)} for m, a in board.itertuples(index=False)],
            "importance": dict(importance.itertuples(index=False))}


def format_report(r: dict) -> str:
    lines = [f"Telco churn: {r['train']} training customers, {r['test']} test customers", "",
             f"{'Model':<46}{'Test AUC':>9}{'95% interval':>17}{'Gap to baseline':>27}"]
    for m, v in r["scores"].items():
        gap = f"{v['gap']:+.3f} ({v['gap_ci'][0]:+.3f} to {v['gap_ci'][1]:+.3f})" if "gap" in v else "-"
        lines.append(f"{m:<46}{v['auc']:>9.3f}{v['ci'][0]:>10.3f}–{v['ci'][1]:.3f}{gap:>28}")
    lines += ["", f"Leaderboard, {r['cv']} on the training set ({r['search_seconds']:.0f} s)"]
    lines += [f"  {row['model']:<44}{row['auc']:.4f}" for row in r["leaderboard"]]
    return "\n".join(lines)
