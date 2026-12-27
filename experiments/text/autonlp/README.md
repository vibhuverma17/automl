# Auto_NLP on film reviews

AutoViML's `Auto_NLP` learns to tell positive IMDB reviews from negative ones. It trains on 5,000 reviews and is tested on
5,000 others, next to TF-IDF with logistic regression.

**Results: [report](results/report.txt).** The baseline wins by almost five points, and takes seconds instead of minutes.

**In short:** a search can only find what is on its menu. Auto_NLP offers naive Bayes or a random forest here, and
never tries logistic regression, which suits this problem.

![Confusion matrices of the baseline and Auto_NLP's two models](results/figures/confusion.png)

## Quick start

```bash
brew install libomp                   # macOS only: LightGBM needs it
uv sync
uv run python run.py reproduce        # about 5 minutes, plus an 84 MB download the first time
uv run python run.py report
```

## Results

| Model | Test accuracy | Time |
|---|---|---|
| **TF-IDF + logistic regression** | **88.6 ± 0.9%** | 3 s |
| Auto_NLP, naive Bayes | 83.9 ± 1.0% | 5 min |
| Auto_NLP, random forest | 83.7 ± 1.0% | 4 min |

The ranges are 95% intervals from the size of the test set. The two routes ran side by side, so alone each would be
faster. The baseline uses one- and two-word terms and C = 10, set once and not tuned.

Auto_NLP picks its classifier from `top_num_features`: below 300 it uses naive Bayes, otherwise a random forest. The
name misleads, because it is only a lower limit: the naive Bayes run kept 3,465 features.

## Code

- `autonlp/data.py`: downloads IMDB (Maas et al., 2011) and draws the samples.
- `autonlp/experiment.py`: the baseline, both Auto_NLP routes and the figure.

## Differences from the notebook

The original is [`notebook/AUTONLP_Sentiment_Analysis.ipynb`](notebook/AUTONLP_Sentiment_Analysis.ipynb), saved without
outputs.

- **It could not run as written.** It treats `Auto_NLP` as a class with a `fit` method; it is a function that returns the
  data, a pipeline and the predictions.
- **No outer cross-validation.** Auto_NLP already cross-validates inside, and picking the best of five folds adds luck.
- **5,000 reviews** instead of 25,000, to keep the search to minutes.
- **Baseline added**, and the test labels are withheld from the tool.
- **Old library versions are pinned** (IPython below 9, pandas below 3), since AutoViML 0.2.2 breaks on newer ones.
