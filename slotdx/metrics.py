import numpy as np
from sklearn.metrics import (roc_auc_score, balanced_accuracy_score, f1_score, accuracy_score,
                             cohen_kappa_score, recall_score)


def compute(probs, y, dataset):
    pred = probs.argmax(1)
    C = probs.shape[1]
    m = dict(
        macro_auc=float(roc_auc_score(y, probs, multi_class="ovr", average="macro", labels=list(range(C)))),
        bal_acc=float(balanced_accuracy_score(y, pred)),
        macro_f1=float(f1_score(y, pred, average="macro")),
        acc=float(accuracy_score(y, pred)),
        per_class_recall=[float(r) for r in recall_score(y, pred, average=None, labels=list(range(C)), zero_division=0)],
    )
    if dataset == "ham":
        m["mel_auc"] = float(roc_auc_score(y == 4, probs[:, 4]))
    if dataset == "aptos":
        m["qwk"] = float(cohen_kappa_score(y, pred, weights="quadratic"))
    return m


def primary(probs, y, dataset):
    if dataset == "cub":
        return accuracy_score(y, probs.argmax(1))
    if dataset in ("aptos", "messidor", "idrid"):
        return cohen_kappa_score(y, probs.argmax(1), weights="quadratic")
    return roc_auc_score(y, probs, multi_class="ovr", average="macro", labels=list(range(probs.shape[1])))


def paired_bootstrap(pa, pb, y, dataset, n=1000, seed=0):
    """Difference primary(a) - primary(b) with a 95% percentile interval over test-set resamples."""
    rng = np.random.default_rng(seed)
    d0 = primary(pa, y, dataset) - primary(pb, y, dataset)
    ds = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if dataset not in ("cub",) and len(np.unique(y[i])) < pa.shape[1]:
            continue
        ds.append(primary(pa[i], y[i], dataset) - primary(pb[i], y[i], dataset))
    lo, hi = np.percentile(ds, [2.5, 97.5])
    return float(d0), float(lo), float(hi)
