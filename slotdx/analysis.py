"""Latent-state utility battery for a trained iterative head.

python -m slotdx.analysis --run runs/ham/slotdx/seed0
  H2  per-step linear probes (+ shuffled-label null, backbone floor, untrained-model control)
  H3  state swap at t* (different-class / same-class / mean / norm-matched Gaussian), donor-class adoption
  NEW image swap at t* (keep the state, continue on a different-class image's tokens)
  H4  per-slot mean ablation -> K x C recall-effect matrix, bootstrap CIs, Benjamini-Hochberg
      trajectory: per-step probe entropy and direction of prediction changes
t* is 0-indexed: the state produced by step t* is replaced, and steps t*+1..T-1 still run.
"""
import argparse
import json
import os
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from . import models
from .data import DATASETS
from .train import Features, autocast, open_split
from .metrics import primary

dev = "cuda" if torch.cuda.is_available() else "cpu"


def load_run(run):
    cfg = json.load(open(os.path.join(run, "metrics.json")))
    a = cfg["config"]
    C = len(DATASETS[a["dataset"]]["classes"])
    m = models.build(a["model"], C, **cfg["model_kwargs"]).to(dev)
    m.load_state_dict(torch.load(os.path.join(run, "ckpt.pt"), map_location=dev))
    return m.eval(), a, cfg


@torch.no_grad()
def rollout(model, X, S=None, t_from=0, override=None, X_after=None):
    """Run steps t_from..T-1. override(t, S) may replace the state after step t.
    X_after: tokens used for steps after the override step (image swap)."""
    Xp = model.project(X)
    Xa = model.project(X_after) if X_after is not None else Xp
    S = model.init(len(X)) if S is None else S
    states, swapped = [], False
    for t in range(t_from, model.T):
        S, _, _ = model.step(S, Xa if swapped else Xp, t)
        if override is not None:
            S2 = override(t, S)
            if S2 is not None:
                S, swapped = S2, True
        states.append(S)
    return model.readout(S).float(), states


@torch.no_grad()
def all_states(model, feats, bs=128):
    """Per-step states [T, N, K*D] and final logits, in eval mode."""
    st, lg = [], []
    for i in range(0, len(feats), bs):
        x = feats.batch(np.arange(i, min(i + bs, len(feats))))
        with autocast():
            l, s = rollout(model, x)
        lg.append(l.cpu())
        st.append(torch.stack([z.float().flatten(1) for z in s]).cpu())
    return torch.cat(st, 1), torch.cat(lg)


# ------------------------------------------------------------------ H2: probes

def fit_probe(Ztr, ytr, Zva, yva, C, dataset, lams=(0.007, 0.07, 0.7), iters=200):
    """L2-regularised multinomial logistic regression (exact, full-batch L-BFGS on GPU) on standardised
    features, class-balanced; the penalty is chosen on validation. lam = 1/(2*C*n) in sklearn terms,
    i.e. the default grid corresponds to sklearn C ~ {1e-2, 1e-3, 1e-4} at n ~ 7k."""
    mu, sd = Ztr.mean(0, keepdim=True), Ztr.std(0, keepdim=True) + 1e-6
    f = lambda Z: ((Z - mu) / sd).to(dev).float()
    Xtr, Xva = f(Ztr), f(Zva)
    yt = torch.as_tensor(ytr, device=dev)
    cnt = np.bincount(ytr, minlength=C)
    w = torch.tensor(cnt.sum() / (C * np.maximum(cnt, 1)), dtype=torch.float32, device=dev)
    best = None
    for lam in lams:
        lin = torch.nn.Linear(Xtr.shape[1], C).to(dev)
        torch.nn.init.zeros_(lin.weight); torch.nn.init.zeros_(lin.bias)
        opt = torch.optim.LBFGS(lin.parameters(), lr=1, max_iter=iters, history_size=20, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = F.cross_entropy(lin(Xtr), yt, weight=w) + lam * lin.weight.pow(2).sum()
            loss.backward()
            return loss
        opt.step(closure)
        with torch.no_grad():
            pv = lin(Xva).softmax(-1).cpu().numpy()
        s = primary(pv, yva, dataset)
        if best is None or s > best[0]:
            best = (s, lin)
    lin = best[1]
    return lambda Z: lin(f(Z)).softmax(-1).detach().cpu().numpy()


def probe_suite(model, tr, va, te, a, C, cfg):
    ds = a["dataset"]
    Str, _ = all_states(model, tr)
    Sva, _ = all_states(model, va)
    Ste, _ = all_states(model, te)
    out = {"per_step": [], "per_step_probs": []}
    for t in range(model.T):
        p = fit_probe(Str[t], tr.y, Sva[t], va.y, C, ds)(Ste[t])
        out["per_step"].append(float(roc_auc_score(te.y, p, multi_class="ovr")))
        out["per_step_probs"].append(p)
    # last - first, paired bootstrap on macro-AUC
    rng = np.random.default_rng(0)
    p1, pT = out["per_step_probs"][0], out["per_step_probs"][-1]
    diffs = []
    for _ in range(1000):
        i = rng.integers(0, len(te.y), len(te.y))
        if len(np.unique(te.y[i])) < C:
            continue
        diffs.append(roc_auc_score(te.y[i], pT[i], multi_class="ovr") - roc_auc_score(te.y[i], p1[i], multi_class="ovr"))
    out["last_minus_first"] = [out["per_step"][-1] - out["per_step"][0], *np.percentile(diffs, [2.5, 97.5]).tolist()]
    # shuffled-label null on the last step
    ysh = np.random.default_rng(1).permutation(tr.y)
    out["shuffled_null"] = float(roc_auc_score(te.y, fit_probe(Str[-1], ysh, Sva[-1], va.y, C, ds)(Ste[-1]), multi_class="ovr"))
    # backbone floor: probe on [CLS, mean patch] of the frozen tokens
    def bb(f):
        z = []
        for i in range(0, len(f), 256):
            x = f.batch(np.arange(i, min(i + 256, len(f))))
            z.append(torch.cat([x[:, 0], x[:, 1:].mean(1)], -1).cpu())
        return torch.cat(z)
    out["backbone_floor"] = float(roc_auc_score(te.y, fit_probe(bb(tr), tr.y, bb(va), va.y, C, ds)(bb(te)), multi_class="ovr"))
    # untrained control: same architecture, random init, same probe protocol
    torch.manual_seed(123)
    rnd = models.build(a["model"], C, **cfg["model_kwargs"]).to(dev).eval()
    Rtr, _ = all_states(rnd, tr); Rva, _ = all_states(rnd, va); Rte, _ = all_states(rnd, te)
    out["untrained_per_step"] = [float(roc_auc_score(te.y, fit_probe(Rtr[t], tr.y, Rva[t], va.y, C, ds)(Rte[t]),
                                                     multi_class="ovr")) for t in range(model.T)]
    # trajectory: entropy and direction of per-step probe prediction changes
    ent = [float((-(p * np.log(p + 1e-12)).sum(1)).mean()) for p in out["per_step_probs"]]
    pr0, prT = p1.argmax(1), pT.argmax(1)
    ch = pr0 != prT
    out["trajectory"] = dict(entropy=ent, n_changed=int(ch.sum()),
                             to_correct=float((prT[ch] == te.y[ch]).mean()) if ch.any() else None,
                             away=float((pr0[ch] == te.y[ch]).mean()) if ch.any() else None)
    del out["per_step_probs"]
    return out, Str


# ------------------------------------------------------------------ H3: state swap and image swap

@torch.no_grad()
def swap_suite(model, te, Str, ytr, C, t_star, n_sets=3, bs=128):
    y = te.y
    T = model.T
    Ste, base_logits = all_states(model, te)
    base = base_logits.argmax(1).numpy()
    K = Ste.shape[-1]
    mean_state = Str[t_star].mean(0)
    res = {}
    for cond in ("diff", "same", "mean", "gauss", "image"):
        rates, adopts = [], []
        for s in range(n_sets):
            rng = np.random.default_rng(s)
            donors = np.array([rng.choice(np.where((y != y[i]) if cond in ("diff", "image", "mean", "gauss")
                                                   else ((y == y[i]) & (np.arange(len(y)) != i)))[0]) for i in range(len(y))])
            preds = []
            g = torch.Generator().manual_seed(s)
            for i in range(0, len(y), bs):
                idx = np.arange(i, min(i + bs, len(y)))
                x = te.batch(idx)
                shape = model.init(len(idx)).shape if not hasattr(model, "K") else (len(idx), -1, model.D)
                if cond == "image":
                    xd = te.batch(donors[idx])
                    with autocast():
                        l, _ = rollout(model, x, override=lambda t, S: S if t == t_star else None, X_after=xd)
                else:
                    if cond in ("diff", "same"):
                        new = Ste[t_star][donors[idx]]
                    elif cond == "mean":
                        new = mean_state.expand(len(idx), -1)
                    else:
                        rec = Ste[t_star][idx]
                        z = torch.randn(rec.shape, generator=g)
                        new = z / z.norm(dim=1, keepdim=True) * rec.norm(dim=1, keepdim=True)
                    new = new.to(dev)

                    def ov(t, S, new=new):
                        return new.reshape(S.shape).to(S.dtype) if t == t_star else None
                    with autocast():
                        l, _ = rollout(model, x, override=ov)
                preds.append(l.argmax(1).cpu().numpy())
            p = np.concatenate(preds)
            rates.append(float((p != base).mean()))
            adopts.append(float((p == y[donors]).mean()))
        res[cond] = dict(change=float(np.mean(rates)), adopt=float(np.mean(adopts)),
                         adopt_minus_chance=float(np.mean(adopts) - 1 / C))
    res["chance"] = 1 / C
    return res


# ------------------------------------------------------------------ H4: slot ablation

@torch.no_grad()
def slot_ablation(model, te, Str, C, t_star, n_boot=1000, q=0.05, bs=256):
    if not hasattr(model, "K") or model.__class__.__name__ != "SlotDx":
        return None
    K, D = model.K, model.D
    y = te.y
    mean_slots = Str[t_star].reshape(-1, K, D).mean(0).to(dev)
    _, base_logits = all_states(model, te)
    base = base_logits.argmax(1).numpy()
    preds = np.zeros((K, len(y)), int)
    for k in range(K):
        out = []
        for i in range(0, len(y), bs):
            x = te.batch(np.arange(i, min(i + bs, len(y))))

            def ov(t, S):
                if t != t_star:
                    return None
                S = S.clone(); S[:, k] = mean_slots[k].to(S.dtype)
                return S
            with autocast():
                l, _ = rollout(model, x, override=ov)
            out.append(l.argmax(1).cpu().numpy())
        preds[k] = np.concatenate(out)

    def recall(p, yy):  # vectorised per-class recall (nan for classes absent from the resample)
        tot = np.bincount(yy, minlength=C).astype(float)
        hit = np.bincount(yy[p == yy], minlength=C).astype(float)
        return np.where(tot > 0, hit / np.maximum(tot, 1), np.nan)

    eff = np.stack([recall(preds[k], y) - recall(base, y) for k in range(K)])  # K x C
    rng = np.random.default_rng(0)
    boots = np.zeros((n_boot, K, C))
    for b in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        rb = recall(base[i], y[i])
        boots[b] = np.stack([recall(preds[k][i], y[i]) - rb for k in range(K)])
    lo, hi = np.nanpercentile(boots, 2.5, 0), np.nanpercentile(boots, 97.5, 0)
    pval = np.minimum(1, 2 * np.minimum((boots >= 0).mean(0), (boots <= 0).mean(0)))
    # Benjamini-Hochberg
    flat = pval.flatten()
    order = np.argsort(flat)
    m = len(flat)
    thresh = q * (np.arange(1, m + 1) / m)
    passed = flat[order] <= thresh
    kmax = np.max(np.where(passed)[0]) + 1 if passed.any() else 0
    sig_bh = np.zeros(m, bool); sig_bh[order[:kmax]] = True
    a = np.abs(eff) + 1e-12
    pk = a / a.sum(1, keepdims=True)
    ent = (-(pk * np.log(pk)).sum(1) / np.log(C)).tolist()
    return dict(effect=eff.tolist(), ci_lo=lo.tolist(), ci_hi=hi.tolist(), p=pval.tolist(),
                n_sig_uncorrected=int((pval < 0.05).sum()), n_sig_bh=int(sig_bh.sum()), n_cells=m,
                sig_bh=sig_bh.reshape(K, C).tolist(), norm_entropy=ent)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--features", default="features")
    ap.add_argument("--t_star", type=int, nargs="+", default=None)
    ap.add_argument("--skip_probes", action="store_true")
    ap.add_argument("--probes_only", action="store_true", help="recompute probes, keep swap/ablation results")
    args = ap.parse_args(argv)
    out_path = os.path.join(args.run, "analysis.json")
    model, a, cfg = load_run(args.run)
    C = len(DATASETS[a["dataset"]]["classes"])
    zf = a.get("zoom_features")
    tr = open_split(args.features, zf, a["dataset"], "train", dev, views=1)
    va = open_split(args.features, zf, a["dataset"], "val", dev).to_gpu()
    te = open_split(args.features, zf, a["dataset"], "test", dev).to_gpu()
    if args.probes_only:
        res = json.load(open(out_path)) if os.path.exists(out_path) else {}
        res["probes"], _ = probe_suite(model, tr, va, te, a, C, cfg)
        print("probes", np.round(res["probes"]["per_step"], 4).tolist(), "Δ", np.round(res["probes"]["last_minus_first"], 4).tolist())
        json.dump(res, open(out_path, "w"), indent=1)
        return
    res = {}
    if not args.skip_probes:
        res["probes"], Str = probe_suite(model, tr, va, te, a, C, cfg)
        print("probes", res["probes"]["per_step"], "Δ", res["probes"]["last_minus_first"])
    else:
        Str, _ = all_states(model, tr)
    t_stars = args.t_star if args.t_star is not None else list(range(model.T - 1))
    res["swap"], res["ablation"] = {}, {}
    for ts in t_stars:
        res["swap"][str(ts)] = swap_suite(model, te, Str, tr.y, C, ts)
        print("swap t*", ts, {k: (v if isinstance(v, float) else {kk: round(vv, 3) for kk, vv in v.items()})
                              for k, v in res["swap"][str(ts)].items()})
        ab = slot_ablation(model, te, Str, C, ts)
        if ab is not None:
            res["ablation"][str(ts)] = ab
            print("ablation t*", ts, "sig", ab["n_sig_uncorrected"], "BH", ab["n_sig_bh"], "/", ab["n_cells"])
    json.dump(res, open(out_path, "w"), indent=1)


if __name__ == "__main__":
    main()
