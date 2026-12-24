"""Use-vs-utility framework metrics, adaptive exit and hard-case analysis.

python -m slotdx.framework   -> paper/framework.json and paper/figs/fig_use_utility.png, fig_adaptive_exit.png

Definitions (per configuration and dataset):
  Causal Use  CU  = (A_swap - A_null) / (1 - A_null), where A_swap is the rate at which a different-class donor state
                   swapped in after step 1 moves the prediction to the donor's class and A_null the same rate for a
                   norm-matched Gaussian state (interchange-intervention accuracy, normalised against the null).
  Utility Gain UG = primary(T-step model) - primary(matched 1-step model), seed-pooled paired bootstrap 95% CI.
  First-Read Dominance FRD = share of prediction changes caused by a donor image shown at step 1 only, among the
                   changes caused by showing it at any single step (from slotdx.mechanism).
"""
import glob
import json
import os
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .analysis import load_run, dev
from .metrics import primary
from .report import load, seed_pooled_bootstrap
from .train import Features, autocast

OUT = "paper"


def labels(ds):
    m = pd.read_csv(f"features/{ds}/meta.csv")
    return m[m.split == "test"].label.values


def cu_of(run_dir, ts="1"):
    f = os.path.join(run_dir, "analysis.json")
    if not os.path.exists(f):
        return None
    sw = json.load(open(f)).get("swap", {})
    if not sw:
        return None
    s = sw[ts] if ts in sw else sw[max(sw, key=int)]  # T=2 models only have t*=0
    a, n = s["diff"]["adopt_minus_chance"] + s["chance"], s["gauss"]["adopt_minus_chance"] + s["chance"]
    return (a - n) / (1 - n)


def cu_mean(ds, name):
    v = [cu_of(r) for r in sorted(glob.glob(f"runs/{ds}/{name}/seed[0-9]"))]
    v = [x for x in v if x is not None]
    return (float(np.mean(v)), float(np.std(v)), len(v)) if v else None


# (label, iterative run name, matched 1-step run name)
CONFIGS = [("SlotDx T=3", "slotdx", "b4"), ("SlotDx T=2", "slotdx_T2", "b4"), ("SlotDx T=4", "slotdx_T4", "b4"),
           ("SlotDx T=6", "slotdx_T6", "b4"), ("Untied (B3)", "b3", "b4"),
           ("+ state dropout", "FIX_SD", "b4"), ("+ token dropout", "FIX_TK", "FIX_B4TK"),
           ("Zoom: new evidence per step", "slotdx_zoom", "b4_zsame"), ("Zoom tokens, same every step", "slotdx_zsame", "b4_zsame"),
           ("Global tokens (zoom setup)", "slotdx_zglobal", "b4_zglobal"),
           ("No diversity loss", "slotdx_f_v4_div0", "b4_f_v4_div0"), ("No augmentation", "slotdx_f_v1_divsel", "b4_f_v1_divsel"),
           ("Slot Attention", "sa", "sa_T1"), ("Recurrent glimpse", "rg", "rg_T1"),
           ("Zoom, 4 views: new evidence per step", "slotdx_za_zoom", "b4_za_same"),
           ("Zoom, 4 views: same every step", "slotdx_za_same", "b4_za_same")]


def resolve(ds, name):
    if name.startswith("FIX"):
        f = f"runs/{ds}/selected_fix.json"
        if not os.path.exists(f):
            return None
        sel = json.load(open(f))
        return {"FIX_SD": sel["slotdx_sd"], "FIX_TK": sel["slotdx_tk"], "FIX_B4TK": sel["b4_tk"]}[name]
    return name


def use_utility(ds):
    y = labels(ds)
    rows = []
    for lab, it, one in CONFIGS:
        it, one = resolve(ds, it), resolve(ds, one)
        if not it or not one:
            continue
        A, B = load("runs", ds, it), load("runs", ds, one)
        if not A or not B:
            continue
        d, lo, hi, k = seed_pooled_bootstrap(A, B, y, ds)
        cu = cu_mean(ds, it)
        rows.append(dict(config=lab, run=it, one_step=one, UG=[float(d), float(lo), float(hi)], seeds=k,
                         CU=cu, primary=float(np.mean([primary(r["probs"], y, ds) for r in A]))))
        print(ds, lab, "UG", round(d, 4), [round(lo, 4), round(hi, 4)], "CU", None if cu is None else round(cu[0], 3), flush=True)
    return rows


@torch.no_grad()
def step_readouts(model, te, bs=256):
    """Per-step readout probabilities [T, n, C] (meaningful for deep-supervision models)."""
    out = []
    for i in range(0, len(te), bs):
        x = te.batch(np.arange(i, min(i + bs, len(te))))
        with autocast():
            Xp = model.project(x)
            S = model.init(len(x))
            ps = []
            for t in range(model.T):
                S, _, _ = model.step(S, Xp, t)
                ps.append(model.readout(S).float().softmax(-1).cpu())
        out.append(torch.stack(ps))
    return torch.cat(out, 1).numpy()


def adaptive_exit(ds, name="slotdx_A"):
    """Exit after the first step whose max-probability >= tau; accuracy/primary vs mean steps used."""
    te = Features("features", ds, "test", dev).to_gpu()
    y = te.y
    curves, hard = [], []
    for run in sorted(glob.glob(f"runs/{ds}/{name}/seed[0-9]")):
        model, _, _ = load_run(run)
        P = step_readouts(model, te)  # T, n, C
        T = P.shape[0]
        c = []
        for tau in [0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.01]:
            conf = P.max(-1)
            exit_t = np.full(len(y), T - 1)
            for t in range(T - 1, -1, -1):
                exit_t = np.where(conf[t] >= tau, t, exit_t)
            pf = P[exit_t, np.arange(len(y))]
            c.append(dict(tau=tau, steps=float((exit_t + 1).mean()), primary=float(primary(pf, y, ds)), acc=float((pf.argmax(1) == y).mean())))
        curves.append(c)
        conf1 = P[0].max(-1)
        q = np.quantile(conf1, [0.2, 0.8])
        lo, hi = conf1 <= q[0], conf1 >= q[1]
        acc = lambda t, m: float((P[t][m].argmax(1) == y[m]).mean())
        hard.append(dict(low_conf_step1=acc(0, lo), low_conf_stepT=acc(T - 1, lo), high_conf_step1=acc(0, hi), high_conf_stepT=acc(T - 1, hi)))
    mean_curve = [dict(tau=c0["tau"], steps=float(np.mean([c[i]["steps"] for c in curves])),
                       primary=float(np.mean([c[i]["primary"] for c in curves])), acc=float(np.mean([c[i]["acc"] for c in curves])))
                  for i, c0 in enumerate(curves[0])]
    hard_m = {k: float(np.mean([h[k] for h in hard])) for k in hard[0]}
    print(ds, "adaptive exit", [(round(m["steps"], 2), round(m["primary"], 4)) for m in mean_curve], "| hard cases", {k: round(v, 3) for k, v in hard_m.items()}, flush=True)
    return dict(curve=mean_curve, hard_cases=hard_m, seeds=len(curves))


def main():
    res = {}
    for ds in ("ham", "aptos", "cub"):
        if not os.path.exists(f"features/{ds}/meta.csv"):
            continue
        res[ds] = {"use_utility": use_utility(ds)}
        if glob.glob(f"runs/{ds}/slotdx_A/seed[0-9]/ckpt.pt"):
            res[ds]["adaptive_exit"] = adaptive_exit(ds)
    os.makedirs(f"{OUT}/figs", exist_ok=True)
    json.dump(res, open(f"{OUT}/framework.json", "w"), indent=1)
    # ---- Use x Utility plane
    plt.rcParams.update({"font.size": 8, "font.family": "serif"})
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    mk = {"ham": "o", "aptos": "s", "cub": "^"}
    for ds, r in res.items():
        for row in r["use_utility"]:
            if row["CU"] is None:
                continue
            x, (u, lo, hi) = row["CU"][0], row["UG"]
            col = "#d1495b" if lo > 0 else ("#577590" if hi < 0 else "#888888")
            ax.errorbar(x, u, yerr=[[u - lo], [hi - u]], fmt=mk[ds], color=col, ms=5, capsize=2)
            ax.annotate(row["config"].replace("SlotDx ", ""), (x, u), fontsize=5.5, xytext=(3, 2), textcoords="offset points")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel("Causal Use (normalised donor adoption vs Gaussian null)")
    ax.set_ylabel("Utility Gain (T-step − matched 1-step)")
    for ds, m in mk.items():
        ax.plot([], [], m, color="#444", label={"ham": "HAM10000", "aptos": "APTOS-2019", "cub": "CUB-200"}[ds])
    ax.legend(fontsize=6, frameon=False)
    fig.tight_layout(); fig.savefig(f"{OUT}/figs/fig_use_utility.png", dpi=200); fig.savefig(f"{OUT}/figs/fig_use_utility.pdf"); plt.close(fig)
    print("wrote", f"{OUT}/framework.json")


if __name__ == "__main__":
    main()
