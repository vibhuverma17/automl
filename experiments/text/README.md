# Text

One experiment for [Part III of the page](../../docs/index.html#part-three). For tables, see [tabular](../tabular/); for photos,
[images](../images/).

## [Auto_NLP](autonlp/)

![Confusion matrices of the baseline and Auto_NLP's two models](autonlp/results/figures/confusion.png)

**Idea:** Automate the classic text pipeline: clean, build TF-IDF features, select the useful ones, tune a classifier.

**Our result:** On 5,000 IMDB reviews, about five minutes of search gives 83.9% accuracy. TF-IDF with logistic regression
gives 88.6% in three seconds.

[Code and full results](autonlp/) · [Explained on the page](../../docs/index.html#p-autonlp)
