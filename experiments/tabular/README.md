# Tables

Two AutoML tools on the same problem and the same split, for [Part II of the page](https://vibhuverma17.github.io/automl/#part-two). For other
kinds of data, see [text](../text/) and [images](../images/).

The data is Telco customer churn: 7,043 customers, 19 columns, 26.5% of whom left.

## [H2O AutoML](h2o/)

![Variable importance: tenure and contract type lead](h2o/results/figures/importance.png)

**Idea:** Train a set of tree and linear models on a Java server, rank them by cross-validation, and export the winner
for production.

**Our result:** The winner, a gradient boosting model, scores 0.850 test AUC. Logistic regression with default settings
scores 0.852.

[Code and full results](h2o/) · [Explained on the page](https://vibhuverma17.github.io/automl/#p-h2o)

## [PyCaret](pycaret/)

![ROC curves of three models, almost on top of each other](pycaret/results/figures/roc.png)

**Idea:** Compare every scikit-learn style classifier in one call, then tune a favourite.

**Our result:** The best of 15 candidates scores 0.849, again level with logistic regression. Tuning XGBoost for AUC gave
a model that ranks customers well (0.839) but gives all of them the same churn probability, 0.8211.

[Code and full results](pycaret/) · [Explained on the page](https://vibhuverma17.github.io/automl/#p-pycaret)
