# Images

One experiment for [Part IV of the page](https://vibhuverma17.github.io/automl/#part-four). For the search-based tools, see
[tabular](../tabular/) and [text](../text/).

## [Transfer learning](transfer_learning/)

![Confusion matrices: from scratch, frozen features, fine-tuned](transfer_learning/results/figures/confusion.png)

**Idea:** Start from a network that already learned to see on ImageNet, and train only a small new layer on top.

**Our result:** With 2,016 training images, frozen ImageNet features reach 95.1% test accuracy in half a minute. The same
network from scratch reaches 80.2% in over six minutes. Fine-tuning afterwards does not help here (93.6%).

[Code and full results](transfer_learning/) · [Explained on the page](https://vibhuverma17.github.io/automl/#p-transfer)
