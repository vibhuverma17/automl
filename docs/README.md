# The page

[`index.html`](index.html) is the whole page. It is self-contained apart from the images in [`figures/`](figures/) and
[`gifs/`](gifs/), so it opens in any browser straight from this folder. To publish it as a site, serve this folder with
GitHub Pages.

The figures are copies of the ones in each experiment's `results/figures/`. To redraw the GIF, run this from the
repo root:

```bash
uv run --with pillow python docs/gifs/make_gifs.py
```

## Every section

### [Part I · How AutoML works](index.html#part-one)

- **1** · [What gets automated](index.html#p-loop)
- **2** · [Start with a baseline](index.html#p-baseline)
- **3** · [Why the top of a leaderboard is optimistic](index.html#p-board)

### [Part II · Tables](index.html#part-two)

- **4** · [H2O AutoML](index.html#p-h2o)
- **5** · [PyCaret](index.html#p-pycaret)
- **6** · [You get what you optimize](index.html#p-metric)

### [Part III · Text](index.html#part-three)

- **7** · [The classic text pipeline](index.html#p-nlp)
- **8** · [Auto_NLP](index.html#p-autonlp)

### [Part IV · Images](index.html#part-four)

- **9** · [Transfer learning](index.html#p-transfer)
- **10** · [Fine-tuning](index.html#p-finetune)

### [Checklist · When to use AutoML](index.html#part-when)
