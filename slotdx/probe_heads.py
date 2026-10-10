"""Linear-probe sufficiency of the representation entering the final classifier of non-iterative heads
(B2, B2F, B2D, B1, AP), for comparison with the probe on the SlotDx state at equal compute.

python -m slotdx.probe_heads --dataset ham  -> runs/<ds>/probe_heads.json
"""
import argparse
import glob
import json
import os
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from .analysis import load_run, fit_probe, dev
from .data import DATASETS
from .train import Features, autocast


def final_linear(model):
    lin = [m for m in model.modules() if isinstance(m, torch.nn.Linear)]
    return lin[-1]  # the classifier is the last Linear registered in every baseline head


@torch.no_grad()
def penultimate(model, feats, bs=256):
    lin, store = final_linear(model), []
    h = lin.register_forward_hook(lambda m, i, o: store.append(i[0].float().cpu()))
    model.eval()
    for i in range(0, len(feats), bs):
        with autocast():
            model(feats.batch(np.arange(i, min(i + bs, len(feats)))))
    h.remove()
    return torch.cat(store)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--features", default="features")
    a = ap.parse_args()
    ds = a.dataset
    C = len(DATASETS[ds]["classes"])
    tr = Features(a.features, ds, "train", dev, views=1)
    va = Features(a.features, ds, "val", dev).to_gpu()
    te = Features(a.features, ds, "test", dev).to_gpu()
    out = {}
    for m in ("b1", "ap", "b2", "b2f", "b2d"):
        vals = []
        for run in sorted(glob.glob(f"runs/{ds}/{m}/seed[0-9]")):
            model, _, _ = load_run(run)
            Z = [penultimate(model, f) for f in (tr, va, te)]
            p = fit_probe(Z[0], tr.y, Z[1], va.y, C, ds)(Z[2])
            vals.append(float(roc_auc_score(te.y, p, multi_class="ovr")))
        out[m] = [float(np.mean(vals)), float(np.std(vals)), len(vals)]
        print(ds, m, out[m], flush=True)
    json.dump(out, open(f"runs/{ds}/probe_heads.json", "w"), indent=1)


if __name__ == "__main__":
    main()
