# automl

AutoML on tables, text and images: one illustrated page that explains what these tools do, and a small experiment for
each, all run on a Mac and all compared with a simple baseline.

**Read the page: [AutoML in Practice: Tables, Text and Images](https://vibhuverma17.github.io/automl/)**

![An AutoML search: prepare, pick a model, cross-validate, rank, then test once](docs/gifs/automl_search.gif)

**What came out:** none of the three search tools beat a baseline that trains in seconds. What did help was
transfer learning: starting from a pre-trained network beat training from scratch by 15 points.

## The four parts

| Part | What it covers | Code |
|---|---|---|
| [I. How AutoML works](https://vibhuverma17.github.io/automl/#part-one) | The search loop, baselines, why leaderboards flatter | page only |
| [II. Tables](https://vibhuverma17.github.io/automl/#part-two) | H2O and PyCaret on customer churn, AUC against calibration | [2 experiments](experiments/tabular/) |
| [III. Text](https://vibhuverma17.github.io/automl/#part-three) | The classic text pipeline, Auto_NLP on film reviews | [1 experiment](experiments/text/) |
| [IV. Images](https://vibhuverma17.github.io/automl/#part-four) | Transfer learning and fine-tuning with MobileNetV2 | [1 experiment](experiments/images/) |

[`docs/`](docs/) lists every section.

## Experiments

Every number is on a test set the search never saw. Each project's README has the setup, the full results and what
changed from the original notebook.

| Experiment | Main result here | Baseline |
|---|---|---|
| **Part II** | | |
| [H2O AutoML](experiments/tabular/h2o/) | 0.850 test AUC on customer churn | 0.852, logistic regression |
| [PyCaret](experiments/tabular/pycaret/) | 0.849 for the best of 15 models; 0.839 for tuned XGBoost, with unusable probabilities | 0.852, logistic regression |
| **Part III** | | |
| [Auto_NLP](experiments/text/autonlp/) | 83.9% accuracy on film reviews, after 5 minutes | 88.6% in 3 seconds, TF-IDF + logistic regression |
| **Part IV** | | |
| [Transfer learning](experiments/images/transfer_learning/) | 95.1% on Rock Paper Scissors with frozen ImageNet features; fine-tuning adds nothing | 80.2%, same network from scratch |

## Run one

Every project is self-contained and uses [uv](https://docs.astral.sh/uv/). For example:

```bash
cd experiments/tabular/h2o
uv sync
uv run python run.py reproduce    # about 30 seconds
uv run python run.py report
```

The others follow the same pattern; their run times and downloads are in each project's README. On a Mac, PyCaret and
Auto_NLP also need `brew install libomp`.

## Layout

- [`docs/`](docs/): the page (`index.html`), its GIF and figures, and the script that draws the GIF.
- [`experiments/`](experiments/): one folder per part, one project per tool, each with its code, results and the
  original notebook.
