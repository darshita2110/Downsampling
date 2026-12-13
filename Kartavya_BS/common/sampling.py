"""
Random class-stratified sampling of labelled pixels - the protocol of the band-selection literature.

For every repetition r = 0..N_REPEATS-1 (seed = RANDOM_SEED + r):
    for every class c:
        n_train(c) = max(MIN_TRAIN_PER_CLASS, round(TRAIN_RATIO * n(c)))   (capped so >= MIN_TEST_PER_CLASS stay)
        n_train(c) pixels of class c are drawn at random (no spatial constraint) -> training set
        all other labelled pixels of class c                                  -> test set
No spatial block / half-image split is used (that was the protocol of the earlier Kartavya toolkit).
"""
import numpy as np

from common import config as gcfg


def stratified_split(y, ratio, seed, min_train=None, min_test=None):
    """Indices into y: (train_idx, test_idx)."""
    min_train = gcfg.MIN_TRAIN_PER_CLASS if min_train is None else min_train
    min_test = gcfg.MIN_TEST_PER_CLASS if min_test is None else min_test
    rng = np.random.default_rng(seed)
    train, test = [], []
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        rng.shuffle(idx)
        n = len(idx)
        k = int(round(ratio * n))
        k = max(k, min(min_train, n - min_test))
        k = min(k, n - min_test)
        k = max(k, 1) if n > 1 else 0
        train.append(idx[:k])
        test.append(idx[k:])
    return np.sort(np.concatenate(train)), np.sort(np.concatenate(test))


def make_splits(y, ratio, n_repeats=None, seed=None):
    n_repeats = gcfg.N_REPEATS if n_repeats is None else n_repeats
    seed = gcfg.RANDOM_SEED if seed is None else seed
    return [stratified_split(y, ratio, seed + r) for r in range(n_repeats)]


def describe_splits(y, splits):
    rows = []
    for c in np.unique(y):
        n = int((y == c).sum())
        tr = [int(np.sum(y[s[0]] == c)) for s in splits]
        rows.append({"class": int(c), "labeled": n, "train": tr[0], "test": n - tr[0]})
    return rows
