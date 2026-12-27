"""Compare PyCaret's classifiers by cross-validation, tune XGBoost as the notebook does, then test."""

from __future__ import annotations

import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pycaret.classification import ClassificationExperiment
from sklearn.metrics import RocCurveDisplay, brier_score_loss

from .data import auc, baseline, load


def reproduce(out: Path) -> dict:
    train, test = load()
    t0 = time.time()
    exp = ClassificationExperiment()
    exp.setup(train, target="Churn", test_data=test, index=False, fold=5, session_id=0, verbose=False, html=False, n_jobs=4)
    best = exp.compare_models(sort="AUC", verbose=False)
    board = exp.pull()
    tuned = exp.tune_model(exp.create_model("xgboost", verbose=False), optimize="AUC", verbose=False)
    tuned_cv = float(exp.pull().loc["Mean", "AUC"])
    seconds = time.time() - t0

    x_test = exp.get_config("X_test_transformed")

    def predict(model):
        # Not predict_model: it rounds to four decimals, which erases the tuned model's ranking (see the README).
        return model.predict_proba(x_test)[:, 1]

    base, name = baseline(train, test), board["Model"].iloc[0]
    preds = {"Logistic regression (baseline)": base, f"PyCaret best ({name})": predict(best), "PyCaret tuned XGBoost": predict(tuned)}
    fig, ax = plt.subplots(figsize=(6, 5.5))
    for (label, p), c in zip(preds.items(), ("#87867F", "#185FA5", "#993C1D")):
        RocCurveDisplay.from_predictions(test["Churn"], p, name=label, ax=ax, color=c)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(out / "roc.png", dpi=130); plt.close(fig)

    rows = [{"model": m, "auc": float(a)} for m, a in zip(board["Model"], board["AUC"])] + [{"model": "XGBoost, tuned", "auc": tuned_cv}]
    p = preds["PyCaret tuned XGBoost"]
    collapse = {"learning_rate": float(tuned.get_params()["learning_rate"]), "scale_pos_weight": float(tuned.get_params()["scale_pos_weight"]),
                "min": float(p.min()), "max": float(p.max()), "auc_rounded": auc(test["Churn"], p.round(4))["auc"]}
    return {"tuned": collapse, "brier": {k: float(brier_score_loss(test["Churn"], v)) for k, v in preds.items()},
            "train": len(train), "test": len(test), "search_seconds": seconds, "cv": "5-fold AUC",
            "scores": {k: auc(test["Churn"], p, None if p is base else base) for k, p in preds.items()},
            "leaderboard": sorted(rows, key=lambda r: -r["auc"])}


def format_report(r: dict) -> str:
    lines = [f"Telco churn: {r['train']} training customers, {r['test']} test customers", "",
             f"{'Model':<46}{'Test AUC':>9}{'95% interval':>17}{'Gap to baseline':>27}"]
    for m, v in r["scores"].items():
        gap = f"{v['gap']:+.3f} ({v['gap_ci'][0]:+.3f} to {v['gap_ci'][1]:+.3f})" if "gap" in v else "-"
        lines.append(f"{m:<46}{v['auc']:>9.3f}{v['ci'][0]:>10.3f}–{v['ci'][1]:.3f}{gap:>28}")
    lines += ["", f"Leaderboard, {r['cv']} on the training set ({r['search_seconds']:.0f} s)"]
    lines += [f"  {row['model']:<44}{row['auc']:.4f}" for row in r["leaderboard"]]
    t = r["tuned"]
    lines += ["", "Brier score on the test set (lower is better; always predicting the churn rate scores 0.195)"]
    lines += [f"  {k:<44}{v:.3f}" for k, v in r["brier"].items()]
    lines += ["", f"The tuned XGBoost has learning rate {t['learning_rate']:g} and scale_pos_weight {t['scale_pos_weight']:g}, so its probabilities",
              f"all lie between {t['min']:.6f} and {t['max']:.6f}. Rounded to four decimals, its AUC is {t['auc_rounded']:.3f}."]
    return "\n".join(lines)
