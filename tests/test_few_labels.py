"""Decision 18: the label picks are nested, the right size, and never mark a success as a failure."""
import pathlib
import sys
from importlib import import_module

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "experiments"))


def test_label_picks():
    f = import_module("18_few_labels")
    labels = np.array(["success"] * 440 + ["slip"] * 145 + ["miss"] * 95)
    fold = np.arange(len(labels)) % 5
    for k in range(5):
        prev = f.labelled(labels, fold, k, 0, 0)
        assert not prev.any()
        for n in f.COUNTS:
            y = f.labelled(labels, fold, k, n, 0)
            in_train = (labels != "success") & (fold != k)
            assert not y[labels == "success"].any()
            assert y[fold != k].sum() == (in_train.sum() if n == "all" else n)
            assert y[fold == k].any()
            assert not (prev & ~y).any()                 # nested
            use = f.available(labels, y)                 # 'removed' version: no unlabelled failure is trained on
            assert use[labels == "success"].all() and (use & (labels != "success") == y).all()
            prev = y
        assert (prev == (labels != "success")).all()     # 'all' labels every failure
    assert (f.labelled(labels, fold, 0, 20, 0) != f.labelled(labels, fold, 0, 20, 1)).any()
