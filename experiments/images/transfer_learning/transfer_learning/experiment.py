"""The same network three ways: ImageNet weights frozen, then fine-tuned, and random weights as a control."""

from __future__ import annotations

import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
DATA = Path(__file__).resolve().parent.parent / "data"

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SIZE, BATCH, SEEDS, HEAD_EPOCHS, TUNE_EPOCHS, TUNE_LAYERS = 160, 32, 3, 3, 5, 30
CLASSES = ["Rock", "Paper", "Scissors"]
STAGES = {"scratch": "From scratch", "frozen": "Frozen ImageNet features", "tuned": "+ fine-tuning"}


def arrays() -> dict[str, np.ndarray]:
    cache = DATA / f"rps_{SIZE}.npz"
    if not cache.exists():
        import tensorflow as tf
        import tensorflow_datasets as tfds

        out = {}
        for split in ("train", "test"):
            ds = tfds.load("rock_paper_scissors", split=split, as_supervised=True, data_dir=DATA)
            x, y = zip(*[(tf.image.resize(a, (SIZE, SIZE)).numpy().astype("uint8"), int(b)) for a, b in ds])
            out[f"x_{split}"], out[f"y_{split}"] = np.stack(x), np.array(y)
        np.savez(cache, **out)
    return dict(np.load(cache))


def train_one(job: tuple[str, int]) -> dict:
    kind, seed = job
    import keras
    import tensorflow as tf

    tf.config.threading.set_intra_op_parallelism_threads(3)
    keras.utils.set_random_seed(seed)
    d = arrays()
    order = np.random.default_rng(seed).permutation(len(d["x_train"]))
    x, y = d["x_train"][order], d["y_train"][order]
    cut = int(0.8 * len(x))
    val = (x[cut:], y[cut:])

    base = keras.applications.MobileNetV2(input_shape=(SIZE, SIZE, 3), include_top=False, weights=None if kind == "scratch" else "imagenet")
    base.trainable = kind == "scratch"
    if kind == "scratch":
        # Keras's default momentum, 0.999, needs thousands of steps to settle. With only 504, the network would
        # learn but be tested with stale statistics, and always predict one class.
        for layer in base.layers:
            if isinstance(layer, keras.layers.BatchNormalization):
                layer.momentum = 0.9
    inputs = keras.Input((SIZE, SIZE, 3))
    h = keras.layers.Rescaling(1 / 127.5, offset=-1)(inputs)
    h = base(h) if kind == "scratch" else base(h, training=False)  # keep ImageNet's batch-norm statistics
    model = keras.Model(inputs, keras.layers.Dense(3, activation="softmax")(keras.layers.GlobalAveragePooling2D()(h)))

    def fit(epochs, lr):
        model.compile(optimizer=keras.optimizers.Adam(lr), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        t0 = time.time()
        hist = model.fit(x[:cut], y[:cut], validation_data=val, batch_size=BATCH, epochs=epochs, verbose=0).history["val_accuracy"]
        p = model.predict(d["x_test"], verbose=0).argmax(1)
        return {"seed": seed, "test_accuracy": float((p == d["y_test"]).mean()), "val_accuracy": [float(v) for v in hist],
                "seconds": round(time.time() - t0, 1),
                "confusion": np.histogram2d(d["y_test"], p, bins=(3, 3), range=((0, 3), (0, 3)))[0].astype(int).tolist()}

    if kind == "scratch":
        return {"scratch": fit(HEAD_EPOCHS + TUNE_EPOCHS, 1e-3)}
    stages = {"frozen": fit(HEAD_EPOCHS, 1e-3)}
    base.trainable = True
    for layer in base.layers[:-TUNE_LAYERS]:
        layer.trainable = False
    stages["tuned"] = fit(TUNE_EPOCHS, 1e-5)
    return stages


def reproduce(out: Path) -> dict:
    d = arrays()
    runs: dict[str, list] = {k: [] for k in STAGES}
    jobs = [(k, s) for k in ("scratch", "pretrained") for s in range(SEEDS)]
    with ProcessPoolExecutor(max_workers=3, mp_context=mp.get_context("spawn")) as pool:
        for r in pool.map(train_one, jobs):
            for stage, v in r.items():
                runs[stage].append(v)

    fig, ax = plt.subplots(1, 3, figsize=(12, 4))
    for a, (k, title) in zip(ax, STAGES.items()):
        cm = np.sum([r["confusion"] for r in runs[k]], axis=0)
        a.imshow(cm, cmap="Blues")
        for i, j in np.ndindex(3, 3):
            a.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
        a.set_xticks(range(3), CLASSES); a.set_yticks(range(3), CLASSES)
        a.set_title(title); a.set_xlabel("Predicted")
    ax[0].set_ylabel("True")
    fig.tight_layout(); fig.savefig(out / "confusion.png", dpi=130); plt.close(fig)
    return {"train": int(0.8 * len(d["x_train"])), "test": len(d["x_test"]), "runs": runs}


def format_report(r: dict) -> str:
    lines = [f"Rock Paper Scissors: {r['train']} training images, {r['test']} test images, {SEEDS} seeds", "",
             f"{'Model':<28}{'Validation':>12}{'Test accuracy':>18}{'Time per run':>14}"]
    for k, name in STAGES.items():
        t = np.array([v["test_accuracy"] for v in r["runs"][k]]) * 100
        val = np.mean([v["val_accuracy"][-1] for v in r["runs"][k]])
        lines.append(f"{name:<28}{val:>12.1%}{f'{t.mean():.1f} ± {t.std(ddof=1):.1f}%':>18}{np.mean([v['seconds'] for v in r['runs'][k]]):>13.0f}s")
    return "\n".join(lines)
