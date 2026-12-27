"""IMDB movie reviews (Maas et al., 2011), read straight from the archive: 25,000 to train on, 25,000 to test."""

from __future__ import annotations

import tarfile
import urllib.request
from pathlib import Path

import pandas as pd

URL = "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"
DATA = Path(__file__).resolve().parent.parent / "data"


def load(n_train: int, n_test: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    cache = DATA / "imdb.csv.gz"
    if not cache.exists():
        DATA.mkdir(exist_ok=True)
        archive = DATA / "aclImdb_v1.tar.gz"
        if not archive.exists():
            urllib.request.urlretrieve(URL, archive)
        rows = []
        with tarfile.open(archive) as tar:
            for f in tar:
                parts = f.name.split("/")
                if f.isfile() and len(parts) == 4 and parts[2] in ("pos", "neg"):
                    rows.append((parts[1], int(parts[2] == "pos"), tar.extractfile(f).read().decode("utf-8")))
        pd.DataFrame(rows, columns=["split", "label", "text"]).to_csv(cache, index=False)
    df = pd.read_csv(cache)
    train, test = (df[df["split"] == s].drop(columns="split").sample(n, random_state=0).reset_index(drop=True)
                   for s, n in (("train", n_train), ("test", n_test)))
    return train, test
