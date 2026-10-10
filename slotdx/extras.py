"""Supplementary analyses: lesion-mask glimpse mass after swaps, shortcut check, slot health,
cross-seed slot alignment, clinical-relevance numbers.

python -m slotdx.extras --dataset ham --masks ~/Datasets/lvr/ham_masks
Writes runs/<ds>/extras.json
"""
import argparse
import glob
import json
import os
import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import roc_auc_score, roc_curve

from .analysis import load_run, all_states, fit_probe, dev
from .data import DATASETS
from .train import Features, autocast


# ------------------------------------------------------------------ glimpse maps under interventions

@torch.no_grad()
def glimpses(model, X, override=None):
    """Per-step glimpse maps [T, B, K, N] (N includes CLS at index 0) for SlotDx, optionally with a state override."""
    Xp = model.project(X)
    S = model.init(len(X))
    Gs = []
    for t in range(model.T):
        S, _, G = model.step(S, Xp, t)
        if override is not None:
            S2 = override(t, S)
            if S2 is not None:
                S = S2
        Gs.append(G.float())
    return torch.stack(Gs), model.readout(S).float()


def patch_lesion_fraction(mask_path, size, patch=14):
    """Lesion fraction per patch token, with the same resize + centre crop as the image pipeline."""
    m = Image.open(mask_path).convert("L")
    w, h = m.size
    s = size / min(w, h)
    m = m.resize((max(size, round(w * s)), max(size, round(h * s))), Image.NEAREST)
    w, h = m.size
    l, t = (w - size) // 2, (h - size) // 2
    a = (np.asarray(m.crop((l, t, l + size, t + size))) > 127).astype(np.float32)
    g = size // patch
    return a.reshape(g, patch, g, patch).mean((1, 3)).reshape(-1)


def lesion_swap(model, te, Ste, lesion, t_star=1, n_sets=3, bs=128):
    """Glimpse mass inside the lesion at the last step after a different-class state swap vs a Gaussian swap."""
    y = te.y
    res = {"diff": [], "gauss": [], "none": []}
    for s in range(n_sets):
        rng = np.random.default_rng(s)
        g = torch.Generator().manual_seed(s)
        donors = np.array([rng.choice(np.where(y != y[i])[0]) for i in range(len(y))])
        per = {k: [] for k in res}
        for i in range(0, len(y), bs):
            idx = np.arange(i, min(i + bs, len(y)))
            x = te.batch(idx)
            les = torch.as_tensor(lesion[idx], device=dev)
            rec = Ste[t_star][idx]
            z = torch.randn(rec.shape, generator=g)
            gauss = (z / z.norm(dim=1, keepdim=True) * rec.norm(dim=1, keepdim=True)).to(dev)
            for k, new in (("none", None), ("diff", Ste[t_star][donors[idx]].to(dev)), ("gauss", gauss)):
                ov = None if new is None else (lambda t, S, new=new: new.reshape(S.shape).to(S.dtype) if t == t_star else None)
                with autocast():
                    G, _ = glimpses(model, x, ov)
                Gl = G[-1][:, :, 1:]  # last step, patch tokens only
                Gl = Gl / Gl.sum(-1, keepdim=True)
                per[k].append((Gl * les[:, None, :]).sum(-1).mean(1).cpu().numpy())  # mass in lesion, mean over slots
        for k in res:
            res[k].append(np.concatenate(per[k]))
    return {k: np.mean(v, 0) for k, v in res.items()}


# ------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--masks", default=None)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--features", default="features")
    a = ap.parse_args()
    ds = a.dataset
    C = len(DATASETS[ds]["classes"])
    size = DATASETS[ds]["img_size"]
    g = size // 14
    meta = pd.read_csv(os.path.join(a.features, ds, "meta.csv"))
    tmeta = meta[meta.split == "test"].reset_index(drop=True)
    tr = Features(a.features, ds, "train", dev, views=1)
    va = Features(a.features, ds, "val", dev).to_gpu()
    te = Features(a.features, ds, "test", dev).to_gpu()
    out = {}
    seeds = sorted(glob.glob(os.path.join(a.runs, ds, "slotdx", "seed[0-9]")))

    # lesion fractions (HAM only)
    lesion_te = None
    if a.masks:
        mp = {os.path.basename(p).replace("_segmentation.png", ""): p
              for p in glob.glob(os.path.join(os.path.expanduser(a.masks), "**", "*.png"), recursive=True)}
        lesion_te = np.stack([patch_lesion_fraction(mp[i], size) for i in tmeta.image_id])
        out["lesion_fraction_mean"] = float(lesion_te.mean())

    # ---------------- per seed: slot health, glimpse patterns, lesion swap
    health, patterns, swaps = [], [], []
    for run in seeds:
        model, cfg_a, cfg = load_run(run)
        Ste, _ = all_states(model, te)
        Gall, Aall = [], []
        with torch.no_grad():
            for i in range(0, len(te), 128):
                x = te.batch(np.arange(i, min(i + 128, len(te))))
                Xp = model.project(x)
                S = model.init(len(x))
                gs, as_ = [], []
                with autocast():
                    for t in range(model.T):
                        S, A, G = model.step(S, Xp, t)
                        gs.append(G.float()); as_.append(A.float())
                Gall.append(torch.stack(gs).mean(0).cpu()); Aall.append(torch.stack(as_).mean(0).cpu())
        Gm = torch.cat(Gall)[:, :, 1:]  # [n, K, P] time-averaged glimpse, patch tokens
        Am = torch.cat(Aall)            # [n, K, N] competitive read
        K = Gm.shape[1]
        Gn = torch.nn.functional.normalize(Gm, dim=-1)
        ov = (Gn @ Gn.transpose(1, 2))
        off = ~torch.eye(K, dtype=torch.bool)
        ST = Ste[-1].reshape(len(te), K, -1)
        Sn = torch.nn.functional.normalize(ST, dim=-1)
        cs = Sn @ Sn.transpose(1, 2)
        share = Am.sum(-1) / Am.sum((1, 2))[:, None]  # share of token evidence per slot
        health.append(dict(glimpse_overlap_mean=float(ov[:, off].mean()), glimpse_overlap_max=float(ov[:, off].mean(0).max()),
                           state_cosine_mean=float(cs[:, off].mean()), dead_slots=int((share.mean(0) < 0.02).sum()),
                           min_slot_share=float(share.mean(0).min())))
        patterns.append(Gm.permute(1, 0, 2).reshape(K, -1).numpy())  # per slot: glimpse maps over all test images
        if lesion_te is not None:
            r = lesion_swap(model, te, Ste, lesion_te)
            swaps.append({k: float(v.mean()) for k, v in r.items()} | {"diff_minus_gauss": float((r["diff"] - r["gauss"]).mean())})
            print(run, "lesion mass", swaps[-1])
        print(run, "health", health[-1])
    out["slot_health"] = health
    if swaps:
        d = np.array([s["diff_minus_gauss"] for s in swaps])
        out["lesion_swap"] = dict(per_seed=swaps, diff_minus_gauss=[float(d.mean()), float(d.std())])

    # ---------------- cross-seed alignment of slot glimpse patterns (Hungarian on correlation)
    al = []
    for i in range(len(patterns)):
        for j in range(i + 1, len(patterns)):
            a_, b_ = patterns[i], patterns[j]
            za = (a_ - a_.mean(1, keepdims=True)) / (a_.std(1, keepdims=True) + 1e-9)
            zb = (b_ - b_.mean(1, keepdims=True)) / (b_.std(1, keepdims=True) + 1e-9)
            corr = za @ zb.T / za.shape[1]
            r, c = linear_sum_assignment(-corr)
            al.append(float(corr[r, c].mean()))
    out["cross_seed_slot_alignment"] = dict(mean_matched_corr=float(np.mean(al)), min=float(np.min(al)), max=float(np.max(al)), pairs=len(al))
    print("alignment", out["cross_seed_slot_alignment"])

    # ---------------- shortcut check on frozen backbone tokens
    def region_feats(f, mask_fn):
        z = []
        for i in range(0, len(f), 256):
            idx = np.arange(i, min(i + 256, len(f)))
            x = f.batch(idx)[:, 1:].float()  # patch tokens
            m = mask_fn(idx).to(x.device)  # [b, P] weights
            z.append(((x * m[..., None]).sum(1) / (m.sum(1, keepdim=True) + 1e-6)).cpu())
        return torch.cat(z)
    rr, cc = np.meshgrid(np.arange(g), np.arange(g), indexing="ij")
    border = torch.tensor(((rr < 2) | (rr >= g - 2) | (cc < 2) | (cc >= g - 2)).reshape(-1), dtype=torch.float32)
    center = torch.tensor(((rr >= g // 4) & (rr < g - g // 4) & (cc >= g // 4) & (cc < g - g // 4)).reshape(-1), dtype=torch.float32)
    sc = {}
    for name, w in (("border_ring", border), ("center", center)):
        fn = lambda idx, w=w: w[None].expand(len(idx), -1)
        p = fit_probe(region_feats(tr, fn), tr.y, region_feats(va, fn), va.y, C, ds)(region_feats(te, fn))
        sc[name] = float(roc_auc_score(te.y, p, multi_class="ovr"))
    if a.masks:  # lesion vs non-lesion tokens, masks for all splits
        def lesion_of(split):
            sub = meta[meta.split == split]
            return np.stack([patch_lesion_fraction(mp[i], size) for i in sub.image_id])
        L = {s: torch.tensor(lesion_of(s)) for s in ("train", "val")}
        L["test"] = torch.tensor(lesion_te)
        for name, f_ in (("lesion_tokens", lambda L_: (L_ > 0.5).float()), ("non_lesion_tokens", lambda L_: (L_ <= 0.05).float())):
            feats = [region_feats(F_, lambda idx, L_=L[s]: f_(L_[idx])) for F_, s in ((tr, "train"), (va, "val"), (te, "test"))]
            p = fit_probe(feats[0], tr.y, feats[1], va.y, C, ds)(feats[2])
            sc[name] = float(roc_auc_score(te.y, p, multi_class="ovr"))
    out["shortcut_probe_macro_auc"] = sc
    print("shortcut", sc)

    # ---------------- clinical relevance from saved predictions (SlotDx vs B2F and B4)
    y = te.y
    def load_probs(m):
        return [np.load(f) for f in sorted(glob.glob(os.path.join(a.runs, ds, m, "seed[0-9]", "test_probs.npy")))]
    clin = {}
    for m in ("slotdx", "b2f", "b4"):
        P_ = load_probs(m)
        if ds == "ham":
            fnr = []
            for p in P_:
                fpr, tpr, _ = roc_curve(y == 4, p[:, 4])
                k = np.argmin(np.abs((1 - fpr) - tpr))  # sensitivity = specificity
                fnr.append(1 - tpr[k])
            clin[m] = dict(mel_fnr_at_eer=[float(np.mean(fnr)), float(np.std(fnr))])
        else:
            acc23 = [float((p.argmax(1)[np.isin(y, [2, 3])] == y[np.isin(y, [2, 3])]).mean()) for p in P_]
            clin[m] = dict(acc_grades_2_3=[float(np.mean(acc23)), float(np.std(acc23))])
    out["clinical"] = clin
    print("clinical", clin)
    json.dump(out, open(os.path.join(a.runs, ds, "extras.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
