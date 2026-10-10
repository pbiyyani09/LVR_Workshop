"""Why does iteration not help? Per-step dynamics of the trained iterative heads, plus a test-time shortcut check.

python -m slotdx.mechanism --dataset ham   -> runs/<ds>/mechanism.json
  per step t: relative state change, glimpse-map change, readout agreement with the final prediction,
              and single-step image sensitivity (donor image tokens at step t only -> output change / donor adoption)
  shortcut:   primary metric with border tokens removed / with only border tokens, for every head
"""
import argparse
import glob
import json
import os
import numpy as np
import torch

from .analysis import load_run, dev
from .data import DATASETS
from .metrics import primary
from .train import Features, autocast


@torch.no_grad()
def dynamics(model, te, bs=128, seed=0):
    y = te.y
    T = model.T
    rng = np.random.default_rng(seed)
    donors = np.array([rng.choice(np.where(y != y[i])[0]) for i in range(len(y))])
    ds_, dg, agree, base_pred = [[] for _ in range(T)], [[] for _ in range(T)], [[] for _ in range(T)], []
    img_change, img_adopt = [[] for _ in range(T)], [[] for _ in range(T)]
    for i in range(0, len(y), bs):
        idx = np.arange(i, min(i + bs, len(y)))
        x, xd = te.batch(idx), te.batch(donors[idx])
        with autocast():
            Xp, Xd = model.project(x), model.project(xd)
            S = model.init(len(x))
            prevS, prevG, states = S, None, []
            for t in range(T):
                S, _, G = model.step(S, Xp, t)
                ds_[t].append(((S - prevS).float().flatten(1).norm(dim=1) / prevS.float().flatten(1).norm(dim=1).clamp_min(1e-6)).cpu())
                if G is not None and prevG is not None:
                    g1 = torch.nn.functional.normalize(G.float(), dim=-1); g0 = torch.nn.functional.normalize(prevG.float(), dim=-1)
                    dg[t].append((1 - (g1 * g0).sum(-1)).mean(1).cpu())
                prevS, prevG = S, G
                states.append(S)
            final = model.readout(S).float().argmax(1)
            base_pred.append(final.cpu())
            for t in range(T):
                agree[t].append((model.readout(states[t]).float().argmax(1) == final).float().cpu())
            for ts in range(T):  # donor tokens at step ts only
                S = model.init(len(x))
                for t in range(T):
                    S, _, _ = model.step(S, Xd if t == ts else Xp, t)
                p = model.readout(S).float().argmax(1)
                img_change[ts].append((p != final).float().cpu())
                img_adopt[ts].append((p.cpu().numpy() == y[donors[idx]]).astype(np.float32))
    cat = lambda L: [float(torch.cat(l).mean()) if len(l) else None for l in L]
    return dict(state_rel_change=cat(ds_), glimpse_change=cat(dg), readout_agree_with_final=cat(agree),
                single_step_image_swap_change=cat(img_change),
                single_step_image_swap_adopt_minus_chance=[float(np.concatenate(l).mean() - 1 / len(np.unique(y))) for l in img_adopt])


@torch.no_grad()
def masked_eval(model, te, keep, ds, bs=256):
    probs = []
    model.eval()
    for i in range(0, len(te), bs):
        x = te.batch(np.arange(i, min(i + bs, len(te))))[:, keep]
        with autocast():
            probs.append(model(x).float().softmax(-1).cpu())
    return float(primary(torch.cat(probs).numpy(), te.y, ds))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--features", default="features")
    a = ap.parse_args()
    ds = a.dataset
    g = DATASETS[ds]["img_size"] // 14
    te = Features(a.features, ds, "test", dev).to_gpu()
    out = {"dynamics": {}, "shortcut": {}}
    for m in ("slotdx", "b3", "rg", "sa"):
        per = []
        for run in sorted(glob.glob(f"runs/{ds}/{m}/seed[0-9]")):
            model, _, _ = load_run(run)
            per.append(dynamics(model, te))
        if per:
            out["dynamics"][m] = {k: np.nanmean(np.array([[np.nan if v is None else v for v in p[k]] for p in per], float), 0).tolist()
                                  for k in per[0]}
            print(ds, m, {k: np.round(v, 3).tolist() for k, v in out["dynamics"][m].items()}, flush=True)
    rr, cc = np.meshgrid(np.arange(g), np.arange(g), indexing="ij")
    border = ((rr < 2) | (rr >= g - 2) | (cc < 2) | (cc >= g - 2)).reshape(-1)
    keep_center = np.concatenate([[0], 1 + np.where(~border)[0]])  # CLS + non-border patches
    keep_border = np.concatenate([[0], 1 + np.where(border)[0]])
    for m in ("slotdx", "b4", "b3", "b2f", "b2d", "b1", "ap", "sa", "rg"):
        res = {"full": [], "no_border": [], "border_only": []}
        for run in sorted(glob.glob(f"runs/{ds}/{m}/seed[0-9]")):
            model, _, _ = load_run(run)
            res["full"].append(masked_eval(model, te, np.arange(te.views[0].shape[1]), ds))
            res["no_border"].append(masked_eval(model, te, keep_center, ds))
            res["border_only"].append(masked_eval(model, te, keep_border, ds))
        out["shortcut"][m] = {k: [float(np.mean(v)), float(np.std(v))] for k, v in res.items()}
        print(ds, m, "shortcut", {k: round(v[0], 4) for k, v in out["shortcut"][m].items()}, flush=True)
    json.dump(out, open(f"runs/{ds}/mechanism.json", "w"), indent=1)


if __name__ == "__main__":
    main()
