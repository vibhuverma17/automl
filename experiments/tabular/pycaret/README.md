# PyCaret on customer churn

PyCaret compares 15 classifiers (one of them a dummy) on 5,634 customers by 5-fold AUC, then tunes XGBoost. The results are scored once on 1,409
others.

**Results: [report](results/report.txt).** The best model matches logistic regression, and the tuned one is unusable as a
probability.

**In short:** a search gives you exactly what you score it on. AUC rewards order, so nothing stopped the tuner from
choosing a model whose probabilities are all the same.

![ROC curves of three models, almost on top of each other](results/figures/roc.png)

## Quick start

```bash
brew install libomp                   # macOS only: XGBoost and LightGBM need it
uv sync
uv run python run.py reproduce        # about 30 seconds
uv run python run.py report
```

## Results

| Model | Test AUC | Gap to baseline | Brier score |
|---|---|---|---|
| **Logistic regression** | **0.852** | – | **0.134** |
| Best of 15 (gradient boosting) | 0.849 | −0.002 (−0.009 to +0.005) | 0.135 |
| Tuned XGBoost | 0.839 | −0.012 (−0.021 to −0.003) | 0.504 |

The Brier score is the mean squared error of the probabilities; always predicting the churn rate scores 0.195.

**What went wrong with tuning.** The tuner picked a learning rate of 0.0000001 and weighted churners 20.5 times. The
model barely moves from its starting point, so every prediction lies between 0.821133 and 0.821137. Those tiny
differences still order customers well, which is all AUC measures.

**A trap on top.** PyCaret's `predict_model` rounds probabilities to four decimals. Here that makes them identical, and
the measured AUC falls from 0.839 to 0.500. The code scores with `predict_proba` instead.

## Code

- `churn_pycaret/data.py`: download, split, baseline and scoring, shared with [H2O](../h2o/).
- `churn_pycaret/experiment.py`: the comparison, the tuning, the scores and the ROC figure.

## Differences from the notebook

The original is [`notebook/Pycaret_AUTOML.ipynb`](notebook/Pycaret_AUTOML.ipynb), saved without outputs.

- **Same test set as H2O**, a fixed seed, and a baseline.
- **Tuned with 5 folds** instead of 6, to match the comparison.
- **Calibration checked**, which is what exposed the tuned model.
- **The SHAP plot is dropped**, to avoid another dependency.
