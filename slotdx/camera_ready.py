"""Camera-ready checks that reuse existing checkpoints (no training).

python -m slotdx.camera_ready  -> runs/camera_ready.json
  mosaic: on-distribution null at t*=1. Each slot comes from a different-class image, drawn independently per slot.
  calibrated: donor and Gaussian adoption against the chance level implied by class imbalance, and class-balanced donors.
  readout: the trained readout applied after each step (T=3 model read out early vs the T=1 model).
"""
import glob
import json
import os
import numpy as np
import torch

from .analysis import load_run, all_states, rollout, dev
from .framework import step_readouts
from .metrics import primary
from .train import Features, autocast

DATASETS = ("ham", "aptos", "cub")


def other_class_donor(y, rng, balanced=False):
    """One different-class donor per image, drawn over images (as in swap_suite) or uniformly over classes first."""
    C = int(y.max()) + 1
    by = [np.where(y == c)[0] for c in range(C)]
    other = [np.where(y != c)[0] for c in range(C)]
    if not balanced:
        return np.array([rng.choice(other[c]) for c in y])
    return np.array([rng.choice(by[rng.choice([k for k in range(C) if k != c and len(by[k])])]) for c in y])


def _run(model, te, states, t_star, bs=128):
    """Predictions when the state after t_star is replaced; states(idx) returns the replacement."""
    preds = []
    for i in range(0, len(te.y), bs):
        idx = np.arange(i, min(i + bs, len(te.y)))
        new = states(idx).to(dev)

        def ov(t, St, new=new):
            return new.reshape(St.shape).to(St.dtype) if t == t_star else None
        with autocast():
            l, _ = rollout(model, te.batch(idx), override=ov)
        preds.append(l.argmax(1).cpu().numpy())
    return np.concatenate(preds)


@torch.no_grad()
def mosaic(model, te, t_star=1, n_sets=3):
    """Each slot from its own different-class donor. Adoption is averaged over slots; `unused` is the same rate for
    donors of the same distribution that were not swapped in, i.e. the chance level under class imbalance."""
    y = te.y
    Ste, base = all_states(model, te)
    base = base.argmax(1).numpy()
    K, D = model.K, model.D
    S = Ste[t_star].reshape(len(y), K, D)
    change, adopt, unused = [], [], []
    for s in range(n_sets):
        rng = np.random.default_rng(s)
        donors = np.stack([other_class_donor(y, rng) for _ in range(K)], 1)
        ctrl = np.stack([other_class_donor(y, rng) for _ in range(K)], 1)
        p = _run(model, te, lambda idx: torch.stack([S[donors[idx, k], k] for k in range(K)], 1), t_star)
        change.append(float((p != base).mean()))
        adopt.append(float((p[:, None] == y[donors]).mean()))
        unused.append(float((p[:, None] == y[ctrl]).mean()))
    return float(np.mean(change)), float(np.mean(adopt)), float(np.mean(unused))


@torch.no_grad()
def calibrated(model, te, tr, t_star=1, n_sets=3):
    """Whole-state donor adoption and Gaussian-null adoption against imbalance-aware chance, plus class-balanced donors."""
    y = te.y
    Ste, base = all_states(model, te)
    base = base.argmax(1).numpy()
    S = Ste[t_star]
    r = {k: [] for k in ("diff", "diff_unused", "bal", "bal_unused", "gauss", "gauss_unused", "gauss_change", "gauss_keep_rec", "gauss_top", "mean", "mean_unused", "mean_change", "same_change", "same_keep")}
    mean_state = all_states(model, tr)[0][t_star].mean(0)
    for s in range(n_sets):
        rng = np.random.default_rng(s)
        g = torch.Generator().manual_seed(s)
        d, c = other_class_donor(y, rng), other_class_donor(y, rng)
        p = _run(model, te, lambda idx: S[d[idx]], t_star)
        r["diff"].append((p == y[d]).mean()); r["diff_unused"].append((p == y[c]).mean())
        db, cb = other_class_donor(y, rng, True), other_class_donor(y, rng, True)
        p = _run(model, te, lambda idx: S[db[idx]], t_star)
        r["bal"].append((p == y[db]).mean()); r["bal_unused"].append((p == y[cb]).mean())

        def gauss(idx):
            rec = S[idx]
            z = torch.randn(rec.shape, generator=g)
            return z / z.norm(dim=1, keepdim=True) * rec.norm(dim=1, keepdim=True)
        p = _run(model, te, gauss, t_star)
        r["gauss"].append((p == y[d]).mean()); r["gauss_unused"].append((p == y[c]).mean())
        r["gauss_change"].append((p != base).mean()); r["gauss_keep_rec"].append((p == y).mean())
        r["gauss_top"].append(np.bincount(p, minlength=int(y.max()) + 1).max() / len(p))
        p = _run(model, te, lambda idx: mean_state.expand(len(idx), -1), t_star)
        r["mean"].append((p == y[d]).mean()); r["mean_unused"].append((p == y[c]).mean()); r["mean_change"].append((p != base).mean())
        same = np.array([rng.choice(np.where((y == y[i]) & (np.arange(len(y)) != i))[0]) for i in range(len(y))])
        p = _run(model, te, lambda idx: S[same[idx]], t_star)
        r["same_change"].append((p != base).mean()); r["same_keep"].append((p == y).mean())
    return {k: float(np.mean(v)) for k, v in r.items()}


def _calib_rows(te, tr, ds, src):
    rows = {}
    for m in ("slotdx", "b3", "sa", "rg"):
        c = [calibrated(load_run(run)[0], te, tr) for run in sorted(glob.glob(f"runs/{src}/{m}/seed[0-9]"))]
        rows[m] = {k: float(np.mean([x[k] for x in c])) for k in c[0]}
        rows[m]["adopt_gain"] = [float(np.mean([x["diff"] - x["diff_unused"] for x in c])), float(np.std([x["diff"] - x["diff_unused"] for x in c]))]
        rows[m]["bal_gain"] = [float(np.mean([x["bal"] - x["bal_unused"] for x in c])), float(np.std([x["bal"] - x["bal_unused"] for x in c]))]
        print(ds, m, "calibrated", {k: (np.round(v, 3).tolist()) for k, v in rows[m].items()}, flush=True)
    return rows


def main():
    out = json.load(open("runs/camera_ready.json")) if os.path.exists("runs/camera_ready.json") else {}
    for ds in DATASETS + ("messidor", "idrid"):
        src = "aptos" if ds in ("messidor", "idrid") else ds
        te = Features("features", ds, "test", dev).to_gpu()
        tr = Features("features", src, "train", dev, views=1)
        y = te.y
        out.setdefault(ds, {})
        out[ds]["calibrated"] = _calib_rows(te, tr, ds, src)
        if ds not in DATASETS:
            continue
        if "mosaic" not in out[ds]:
            out[ds]["mosaic"] = {}
            for m in ("slotdx", "b3", "sa"):
                r = [mosaic(load_run(run)[0], te) for run in sorted(glob.glob(f"runs/{ds}/{m}/seed[0-9]"))]
                out[ds]["mosaic"][m] = dict(change=float(np.mean([x[0] for x in r])), adopt=float(np.mean([x[1] for x in r])),
                                            unused=float(np.mean([x[2] for x in r])), n=len(r))
        if "readout" not in out[ds]:
            per = {}
            out[ds]["readout"] = {}
            for m in ("slotdx", "b4"):
                rows = []
                for run in sorted(glob.glob(f"runs/{ds}/{m}/seed[0-9]")):
                    P = step_readouts(load_run(run)[0], te)
                    rows.append([[float(primary(p, y, ds)), float((p.argmax(1) == y).mean())] for p in P])
                per[m] = np.array(rows)  # seeds, steps, (primary, acc)
                out[ds]["readout"][m] = dict(primary=per[m][:, :, 0].mean(0).tolist(), acc=per[m][:, :, 1].mean(0).tolist())
            k = min(len(per["slotdx"]), len(per["b4"]))
            out[ds]["readout"]["step1_minus_b4_per_seed"] = (per["slotdx"][:k, 0, 0] - per["b4"][:k, 0, 0]).tolist()
            out[ds]["readout"]["stepT_minus_step1_per_seed"] = (per["slotdx"][:k, -1, 0] - per["slotdx"][:k, 0, 0]).tolist()
    json.dump(out, open("runs/camera_ready.json", "w"), indent=1)


if __name__ == "__main__":
    main()
