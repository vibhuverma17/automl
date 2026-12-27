# Transfer learning on Rock Paper Scissors

MobileNetV2 classifies hand photos three ways: trained from scratch, with ImageNet weights frozen under a new final layer, and
with its last 30 layers then fine-tuned. Three seeds each.

**Results: [report](results/report.txt).** Pre-trained features beat training from scratch by about 15 points. Fine-tuning adds
nothing.

**In short:** with about 2,000 images, what the network learned elsewhere matters more than what you can teach it.

![Confusion matrices: from scratch, frozen features, fine-tuned](results/figures/confusion.png)

## Quick start

```bash
uv sync
uv run python run.py reproduce        # about 8 minutes on a CPU, plus downloads the first time
uv run python run.py report
```

## Results

| Model | Validation accuracy | Test accuracy (372 images) | Training time per run |
|---|---|---|---|
| From scratch, 8 epochs | 100.0% | 80.2 ± 4.0% | 6.5 min |
| **Frozen features, 3 epochs** | 99.9% | **95.1 ± 4.1%** | 31 s |
| + fine-tuning, 5 more epochs | 100.0% | 93.6 ± 3.2% | +61 s |

**Validation says all three are perfect.** The validation images are a random part of the training set, so they look
much like it. The separate test set shows the real differences. Test on data collected apart from the training data
whenever you can.

**From scratch varies between runs.** A second full run gave 78.5 ± 4.7% with the same seeds; the pre-trained results
repeated exactly.

**Fine-tuning's drop is not a finding.** It is 1.5 points with a spread of 3 to 4 between seeds. Nearly every error, before
and after, is paper mistaken for something else.

**A batch-normalization trap.** Keras builds MobileNetV2 with a batch-norm momentum of 0.999, which needs thousands of steps to
settle. Our first from-scratch run took 504 steps: it learned the training set but was tested with stale statistics,
predicted one class for everything and scored 33%. A momentum of 0.9 fixes it.

## Code

- `transfer_learning/experiment.py`: the data, the three training schemes and the figure.

## Differences from the notebook

The original is [`notebook/Transfer_Learning_Image_Data.ipynb`](notebook/Transfer_Learning_Image_Data.ipynb), saved without
outputs.

- **Fine-tuning is implemented.** The notebook describes it, but its code stops at the frozen model.
- **Added:** the from-scratch control and three seeds.
- **160-pixel images** instead of 224, to train faster on a CPU.
