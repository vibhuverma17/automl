# H2O AutoML on customer churn

H2O trains ten models on 5,634 customers, ranks them by 5-fold AUC, and its leader is scored once on 1,409 others.

**Results: [report](results/report.txt).** The leader matches logistic regression; it does not beat it.

**In short:** nine seconds of search is cheap, but on a small table the baseline was already at the ceiling.

![Variable importance: tenure and contract type lead](results/figures/importance.png)

## Quick start

```bash
uv sync
uv run python run.py reproduce        # about 30 seconds
uv run python run.py report
```

No Java needed: a Java 17 runtime installs with the Python packages. The leader is also saved as
`runs/leader_mojo.zip`, H2O's format for scoring outside Python.

## Results

| Model | Test AUC | 95% interval | Gap to baseline |
|---|---|---|---|
| **Logistic regression** | **0.852** | 0.830–0.872 | – |
| H2O leader (GBM) | 0.850 | 0.829–0.872 | −0.002 (−0.008 to +0.005) |

Cross-validated AUC on the training set runs from 0.823 to 0.847 across the ten models. The full leaderboard is in the
report. Intervals come from 2,000 bootstrap samples of the test set.

## Code

- `churn_h2o/data.py`: download, split, baseline and scoring, shared with [PyCaret](../pycaret/).
- `churn_h2o/experiment.py`: the search, the leader's test score and the importance figure.

## Differences from the notebook

The original is [`notebook/H2O_Setup_and_Base_Run.ipynb`](notebook/H2O_Setup_and_Base_Run.ipynb), saved without outputs.

- **Cross-validation** instead of one validation split, plus a fixed, stratified test set.
- **Baseline added.**
- **No XGBoost on Macs.** H2O does not include it for Apple silicon and skips it, so results on Linux may differ.
- **H2O 3.46.0.7 is pinned.** The newest release (3.48) asks for a licence key.
