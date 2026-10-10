"""Qualitative figures (paper Fig. 5 and Figs. S5-S12) from a trained SlotDx run.

python -m slotdx.qualitative --dataset ham   -> paper/figs/qual_<ds>_{traj,swap,slots,fail}.png and fig5_qualitative.png
Each glimpse pixel is coloured by the slot with the largest glimpse mass, opacity proportional to that mass.
Per-step labels are linear-probe predictions on the state after that step (green = correct, red = wrong).
"""
import argparse
import os
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb

from .analysis import load_run, all_states, fit_probe, dev
from .data import DATASETS, load_image
from .train import Features, autocast

SLOT_COLORS = ["#e15759", "#4e79a7", "#59a14f", "#b07aa1", "#f28e2b", "#17becf", "#9c755f", "#ff9da7",
               "#bab0ac", "#edc948", "#76b7b2", "#af7aa1"]
OUT = "paper/figs"


def overlay(img, G, g):
    """img HxWx3 uint8, G [K, P] glimpse over patch tokens -> RGB array with slot colours."""
    H = img.shape[0]
    Gp = G.reshape(G.shape[0], g, g)
    k = Gp.argmax(0)
    m = Gp.max(0)
    m = m / (m.max() + 1e-9)
    col = np.array([to_rgb(SLOT_COLORS[i % len(SLOT_COLORS)]) for i in range(G.shape[0])])[k]  # g,g,3
    col = np.kron(col, np.ones((H // g, H // g, 1)))
    a = np.kron(m, np.ones((H // g, H // g)))[..., None] * 0.85
    grey = img.mean(-1, keepdims=True).repeat(3, -1) / 255.0
    return (grey * (1 - a) + col * a).clip(0, 1)


@torch.no_grad()
def run_glimpses(model, x, override=None):
    Xp = model.project(x)
    S = model.init(len(x))
    Gs, Ss = [], []
    for t in range(model.T):
        S, _, G = model.step(S, Xp, t)
        if override is not None:
            S2 = override(t, S)
            if S2 is not None:
                S = S2
        Gs.append(G.float()[:, :, 1:].cpu().numpy()); Ss.append(S.float().flatten(1).cpu())
    return Gs, Ss, model.readout(S).float().softmax(-1).cpu().numpy()


def label(c, classes, ds):
    return f"grade {classes[c]}" if ds == "aptos" else classes[c]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--run", default=None)
    ap.add_argument("--features", default="features")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    ds = a.dataset
    run = a.run or f"runs/{ds}/slotdx/seed0"
    classes = DATASETS[ds]["classes"]
    size = DATASETS[ds]["img_size"]
    g = size // 14
    os.makedirs(OUT, exist_ok=True)
    plt.rcParams.update({"font.size": 7, "font.family": "serif"})
    model, cfg_a, cfg = load_run(run)
    C = len(classes)
    meta = pd.read_csv(os.path.join(a.features, ds, "meta.csv"))
    tmeta = meta[meta.split == "test"].reset_index(drop=True)
    tr = Features(a.features, ds, "train", dev, views=1)
    va = Features(a.features, ds, "val", dev).to_gpu()
    te = Features(a.features, ds, "test", dev).to_gpu()
    y = te.y
    Str, _ = all_states(model, tr)
    Sva, _ = all_states(model, va)
    Ste, logits = all_states(model, te)
    probes = [fit_probe(Str[t], tr.y, Sva[t], va.y, C, ds) for t in range(model.T)]
    P = np.stack([probes[t](Ste[t]) for t in range(model.T)])  # T, n, C
    pred = P.argmax(-1)
    final = logits.softmax(-1).numpy()
    rng = np.random.default_rng(a.seed)
    img = lambda i: np.asarray(load_image(tmeta.path[i], size, ds == "aptos"))

    def traj_fig(idx, name, title):
        n = len(idx)
        fig, ax = plt.subplots(n, model.T + 2, figsize=(1.6 * (model.T + 2), 1.65 * n), squeeze=False)
        for r, i in enumerate(idx):
            Gs, _, out = run_glimpses(model, te.batch([i]))
            im = img(i)
            ax[r, 0].imshow(im); ax[r, 0].set_ylabel(f"true: {label(y[i], classes, ds)}")
            for t in range(model.T):
                ax[r, t + 1].imshow(overlay(im, Gs[t][0], g))
                c = pred[t, i]
                ax[r, t + 1].set_xlabel(f"{label(c, classes, ds)} ({P[t, i, c]:.2f})", color="green" if c == y[i] else "red")
            ax[r, -1].barh(range(C), out[0], color=["#2e7d32" if k == y[i] else "#aaaaaa" for k in range(C)])
            ax[r, -1].set_yticks(range(C), [label(k, classes, ds) for k in range(C)]); ax[r, -1].invert_yaxis(); ax[r, -1].set_xlim(0, 1)
            for t in range(model.T + 1):
                ax[r, t].set_xticks([]); ax[r, t].set_yticks([]) if t else ax[r, t].set_yticks([])
        for t, h in enumerate(["input"] + [f"glimpse, t={k + 1}" for k in range(model.T)] + ["model output"]):
            ax[0, t].set_title(h)
        fig.suptitle(title, y=1.0); fig.tight_layout(); fig.savefig(f"{OUT}/{name}.png", dpi=170, bbox_inches="tight"); plt.close(fig)

    # ---- trajectories: test images whose probe prediction changes between step 1 and step T (random, fixed seed)
    changed = np.where(pred[0] != pred[-1])[0]
    pick = rng.choice(changed, min(4, len(changed)), replace=False) if len(changed) else rng.choice(len(y), 4, replace=False)
    traj_fig(pick, f"qual_{ds}_traj", f"Latent reasoning across steps ({'HAM10000' if ds == 'ham' else 'APTOS-2019'}): randomly drawn test images whose probe prediction changes")
    # ---- failures: most confident wrong final predictions
    wrong = np.where(final.argmax(1) != y)[0]
    fail = wrong[np.argsort(-final[wrong].max(1))][:3]
    traj_fig(fail, f"qual_{ds}_fail", "Most confident errors")

    # ---- state swap rows: donor (own state), recipient, recipient + donor state at t*=1, recipient + Gaussian state
    def swap_fig(pairs, name):
        fig, ax = plt.subplots(len(pairs), 4, figsize=(6.6, 1.75 * len(pairs)), squeeze=False)
        for r, (d, i) in enumerate(pairs):
            Gd, Sd, od = run_glimpses(model, te.batch([d]))
            Gi, Si, oi = run_glimpses(model, te.batch([i]))
            donor_state = torch.as_tensor(Ste[1][d]).to(dev)
            Gs_, _, os_ = run_glimpses(model, te.batch([i]), lambda t, S: donor_state.reshape(S.shape).to(S.dtype) if t == 1 else None)
            z = torch.randn(Ste[1][i].shape, generator=torch.Generator().manual_seed(r))
            gauss = (z / z.norm() * Ste[1][i].norm()).to(dev)
            Gg, _, og = run_glimpses(model, te.batch([i]), lambda t, S: gauss.reshape(S.shape).to(S.dtype) if t == 1 else None)
            for c, (G, o, im, truth) in enumerate([(Gd, od, img(d), y[d]), (Gi, oi, img(i), y[i]), (Gs_, os_, img(i), y[i]), (Gg, og, img(i), y[i])]):
                ax[r, c].imshow(overlay(im, np.mean([G_[0] for G_ in G], 0), g)); ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
                k = o[0].argmax()
                ax[r, c].set_xlabel(f"pred {label(k, classes, ds)} ({o[0, k]:.2f})", color="green" if k == truth else "red")
            ax[r, 0].set_ylabel(f"donor: {label(y[d], classes, ds)}\nrecipient: {label(y[i], classes, ds)}")
        for c, h in enumerate(["donor (own state)", "recipient", "+ donor state (t*=1)", "+ Gaussian state"]):
            ax[0, c].set_title(h)
        fig.tight_layout(); fig.savefig(f"{OUT}/{name}.png", dpi=170, bbox_inches="tight"); plt.close(fig)

    ok = np.where(final.argmax(1) == y)[0]
    pairs = []
    for _ in range(3):
        i = rng.choice(ok)
        d = rng.choice(ok[y[ok] != y[i]])
        pairs.append((d, i))
    swap_fig(pairs, f"qual_{ds}_swap")

    # ---- where each slot looks: one correctly classified image per class
    K = model.K
    fig, ax = plt.subplots(C, K + 1, figsize=(0.95 * (K + 1), 1.0 * C), squeeze=False)
    for c in range(C):
        cand = ok[y[ok] == c]
        if not len(cand):
            continue
        i = rng.choice(cand)
        Gs, _, _ = run_glimpses(model, te.batch([i]))
        Gm = np.mean([G_[0] for G_ in Gs], 0)
        im = img(i)
        ax[c, 0].imshow(im); ax[c, 0].set_ylabel(label(c, classes, ds), rotation=0, ha="right", va="center")
        for k in range(K):
            one = np.zeros_like(Gm); one[k] = Gm[k]
            ax[c, k + 1].imshow(overlay(im, one, g))
            p = Gm[k] / Gm[k].sum()
            ax[c, k + 1].text(0.97, 0.03, f"{1 / (p ** 2).sum():.1f}", transform=ax[c, k + 1].transAxes, ha="right", va="bottom",
                              fontsize=5, color="white", bbox=dict(fc="#333", ec="none", pad=1))
        for k in range(K + 1):
            ax[c, k].set_xticks([]); ax[c, k].set_yticks([])
    for k in range(K):
        ax[0, k + 1].set_title(f"slot {k}", color=SLOT_COLORS[k])
    fig.tight_layout(); fig.savefig(f"{OUT}/qual_{ds}_slots.png", dpi=170, bbox_inches="tight"); plt.close(fig)
    print("wrote", [f"qual_{ds}_{n}.png" for n in ("traj", "fail", "swap", "slots")])


if __name__ == "__main__":
    main()
