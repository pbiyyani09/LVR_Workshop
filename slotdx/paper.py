"""Collect every number used in the revised paper into paper/numbers.json and draw the figures.

python -m slotdx.paper
"""
import glob
import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .metrics import primary
from .report import load, seed_pooled_bootstrap

OUT = "paper"
DS = {"ham": "HAM10000", "aptos": "APTOS-2019", "cub": "CUB-200"}
MAIN = ["slotdx", "sa", "rg", "b0", "b1", "ap", "b2", "b2f", "b2d", "b4", "b3"]
VARIANTS = ["nograph", "noglimpse", "nocomp", "nograph_noglimpse", "rqg", "K4", "K12", "T2", "T4", "T6", "nodiv"]
COL = {"slotdx": "#d1495b", "sa": "#7b5ea7", "rg": "#2a9d8f", "b3": "#e9a03b", "b4": "#577590"}


def labels(ds):
    m = pd.read_csv(os.path.join("features", ds, "meta.csv"))
    return m[m.split == "test"].label.values


def analyses(ds, m):
    return [json.load(open(os.path.join(r, "analysis.json")))
            for r in sorted(glob.glob(f"runs/{ds}/{m}/seed[0-9]")) if os.path.exists(os.path.join(r, "analysis.json"))]


def ms(v):
    v = np.asarray(v, float)
    return [float(np.mean(v)), float(np.std(v)), int(len(v))]


def collect():
    eff = json.load(open("configs/efficiency.json"))
    N = {}
    for ds in DS:
        y = labels(ds)
        R = {m: load("runs", ds, m) for m in MAIN}
        keys = (["qwk"] if ds == "aptos" else []) + ["macro_auc", "bal_acc", "macro_f1", "acc"] + (["mel_auc"] if ds == "ham" else [])
        R = {m: v for m, v in R.items() if v}
        d = {"main": {}, "h1": {}, "analysis": {}, "variants": {}, "selected": {}}
        for m, rs in R.items():
            d["main"][m] = {k: ms([r["test"][k] for r in rs]) for k in keys}
            d["main"][m].update(params=eff[ds][m]["params"], flops=eff[ds][m]["flops"], head_ms=eff[ds][m]["head_ms"])
            sel = f"runs/{ds}/selected/{m}.json"
            if os.path.exists(sel):
                d["selected"][m] = json.load(open(sel))
        for m in [m for m in ["b2f", "b2d", "b2", "b4", "b3", "ap", "b1", "b0", "sa", "rg"] if m in R]:
            d["h1"][m] = list(seed_pooled_bootstrap(R["slotdx"], R[m], y, ds))
        for m in ["slotdx", "b3", "b4", "sa", "rg"]:
            an = analyses(ds, m)
            if not an:
                continue
            a = {"n": len(an)}
            pr = [x["probes"] for x in an if "probes" in x]
            if pr:
                a["probe_per_step"] = np.array([p["per_step"] for p in pr]).mean(0).tolist()
                a["probe_per_step_std"] = np.array([p["per_step"] for p in pr]).std(0).tolist()
                a["probe_lmf"] = ms([p["last_minus_first"][0] for p in pr])
                a["probe_lmf_ci_excl0"] = int(sum((p["last_minus_first"][1] > 0) or (p["last_minus_first"][2] < 0) for p in pr))
                a["probe_lmf_primary_seed"] = pr[0]["last_minus_first"]
                a["untrained_per_step"] = np.array([p["untrained_per_step"] for p in pr]).mean(0).tolist()
                a["shuffled_null"] = ms([p["shuffled_null"] for p in pr])
                a["backbone_floor"] = ms([p["backbone_floor"] for p in pr])
                tj = [p["trajectory"] for p in pr]
                a["entropy"] = np.array([t["entropy"] for t in tj]).mean(0).tolist()
                a["to_correct"] = ms([t["to_correct"] for t in tj if t["to_correct"] is not None])
            a["swap"] = {}
            for ts in an[0].get("swap", {}):
                a["swap"][ts] = {c: {"change": ms([x["swap"][ts][c]["change"] for x in an]),
                                     "adopt_minus_chance": ms([x["swap"][ts][c]["adopt_minus_chance"] for x in an])}
                                 for c in ("diff", "same", "mean", "gauss", "image")}
                a["swap"][ts]["chance"] = an[0]["swap"][ts]["chance"]
            a["ablation"] = {}
            for ts in (an[0].get("ablation") or {}):
                ab = [x["ablation"][ts] for x in an if x.get("ablation")]
                a["ablation"][ts] = dict(uncorrected=ms([b["n_sig_uncorrected"] for b in ab]), bh=ms([b["n_sig_bh"] for b in ab]),
                                         cells=ab[0]["n_cells"],
                                         entropy=[float(min(min(b["norm_entropy"]) for b in ab)), float(max(max(b["norm_entropy"]) for b in ab))])
            d["analysis"][m] = a
        base = R["slotdx"]
        for v in VARIANTS:
            rs = load("runs", ds, f"slotdx_{v}")
            if not rs:
                continue
            k = min(len(rs), len(base))
            e = dict(primary=ms([primary(r["probs"], y, ds) for r in rs]))
            f = f"runs/{ds}/slotdx_{v}/seed0/analysis.json"
            if os.path.exists(f):
                x = json.load(open(f))
                e["adopt_t1"] = x["swap"][max(x["swap"], key=int)]["diff"]["adopt_minus_chance"]
            d["variants"][v] = e
        full0 = analyses(ds, "slotdx")[0]
        d["variants"]["full"] = dict(primary=ms([primary(r["probs"], y, ds) for r in base]),
                                     adopt_t1=full0["swap"]["1"]["diff"]["adopt_minus_chance"])
        if ds == "cub":
            N[ds] = d
            continue
        N[ds] = d
    return N


def figures(N):
    DS = {"ham": "HAM10000", "aptos": "APTOS-2019"}  # these figures are two-dataset; CUB gets its own
    os.makedirs(f"{OUT}/figs", exist_ok=True)
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "font.family": "serif"})
    # ---------------- Fig 2: state swap
    fig, ax = plt.subplots(1, 3, figsize=(10, 2.8))
    conds = [("diff", "different-class", "#d1495b"), ("same", "same-class", "#f4a3a8"),
             ("mean", "mean state", "#bbbbbb"), ("gauss", "Gaussian", "#777777")]
    xs, xt = 0, []
    for ds in DS:
        for ts in ("0", "1"):
            s = N[ds]["analysis"]["slotdx"]["swap"][ts]
            for j, (c, lab, col) in enumerate(conds):
                ax[0].bar(xs + j * 0.2, s[c]["change"][0], 0.2, color=col, label=lab if xs == 0 else None)
            adopt = s["diff"]["adopt_minus_chance"][0] + s["chance"]
            ax[0].plot([xs - 0.1, xs + 0.1], [adopt, adopt], "k-", lw=2, label="adopts donor class" if xs == 0 else None)
            xt.append((xs + 0.3, f"{'HAM' if ds == 'ham' else 'APTOS'}\nt*={ts}"))
            xs += 1.2
    ax[0].set_xticks([a for a, _ in xt], [b for _, b in xt]); ax[0].set_ylabel("prediction-change rate"); ax[0].set_ylim(0, 1.3)
    ax[0].set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax[0].legend(fontsize=6, frameon=False, ncol=3, loc="upper left"); ax[0].set_title("(a)", loc="left")
    w = 0.2
    for i, m in enumerate(["slotdx", "b3", "sa", "rg"]):
        for k, ds in enumerate(DS):
            s = json.load(open("runs/camera_ready.json"))[ds]["calibrated"][m]["adopt_gain"]
            ax[1].bar(k + (i - 1.5) * w, s[0], w, yerr=s[1], color=COL[m], capsize=2,
                      label={"slotdx": "SlotDx", "b3": "B3 (untied)", "sa": "Slot Attention", "rg": "Rec. glimpse"}[m] if k == 0 else None)
    ax[1].axhline(0, color="k", lw=0.5); ax[1].set_xticks([0, 1], ["HAM", "APTOS"]); ax[1].set_ylabel("donor adoption above imbalance-aware chance (t*=1)", fontsize=7)
    ax[1].set_ylim(0, 0.75); ax[1].legend(fontsize=6, frameon=False, ncol=2, loc="upper center"); ax[1].set_title("(b)", loc="left")
    for k, ds in enumerate(DS):
        s = N[ds]["analysis"]["slotdx"]["swap"]
        for j, (c, lab, col) in enumerate([("diff", "state swap", "#d1495b"), ("image", "image swap", "#2a9d8f")]):
            vals = [s[ts][c]["adopt_minus_chance"][0] for ts in ("0", "1")]
            ax[2].plot([0, 1], vals, "o-" if k == 0 else "s--", color=col,
                       label=f"{lab} ({'HAM' if ds == 'ham' else 'APTOS'})")
    ax[2].axhline(0, color="k", lw=0.5); ax[2].set_xticks([0, 1], ["t*=0", "t*=1"]); ax[2].set_ylabel("adoption of donor class − 1/C")
    ax[2].legend(fontsize=6, frameon=False); ax[2].set_title("(c)", loc="left")
    fig.tight_layout(); fig.savefig(f"{OUT}/figs/fig2_state_swap.pdf"); fig.savefig(f"{OUT}/figs/fig2_state_swap.png", dpi=200); plt.close(fig)

    # ---------------- Fig 3: probes and T sweep
    fig, ax = plt.subplots(1, 4, figsize=(10, 2.5))
    for k, ds in enumerate(DS):
        a = N[ds]["analysis"]["slotdx"]
        t = np.arange(1, len(a["probe_per_step"]) + 1)
        ax[k].errorbar(t, a["probe_per_step"], yerr=a["probe_per_step_std"], fmt="o-", color=COL["slotdx"], capsize=2, label="SlotDx state $S_t$")
        ax[k].plot(t, a["untrained_per_step"], "s:", color="#888", label="untrained model (control)")
        ax[k].axhline(a["backbone_floor"][0], ls="--", color="#577590", lw=1, label="frozen-backbone probe")
        ax[k].set_xticks(t); ax[k].set_xlabel("step t (one trained model)"); ax[k].set_title(f"({'ab'[k]}) {DS[ds]}", loc="left")
        lm = a["probe_lmf"]
        ax[k].set_title(f"({'ab'[k]}) {DS[ds]}  (last−first {lm[0]:+.3f}±{lm[1]:.3f})", loc="left", fontsize=7)
        if k == 0:
            ax[k].set_ylabel("probe macro-AUC"); ax[k].legend(fontsize=5.5, frameon=True, framealpha=0.9, loc="center left")
        Ts, v, e = [], [], []
        for T, key in [(1, None), (2, "T2"), (3, "full"), (4, "T4"), (6, "T6")]:
            p = N[ds]["main"]["b4"]["qwk" if ds == "aptos" else "macro_auc"] if T == 1 else N[ds]["variants"][key]["primary"]
            Ts.append(T); v.append(p[0]); e.append(p[1])
        ax[k + 2].errorbar(Ts, v, yerr=e, fmt="o-", color=COL["slotdx"], capsize=2)
        for m, ls in [("b2f", "--"), ("b2d", ":")]:
            ax[k + 2].axhline(N[ds]["main"][m]["qwk" if ds == "aptos" else "macro_auc"][0], ls=ls, color="#577590", lw=1,
                              label={"b2f": "B2F (FLOP-matched)", "b2d": "B2D (dual-matched)"}[m])
        ax[k + 2].set_xticks(Ts); ax[k + 2].set_xlabel("steps trained T")
        ax[k + 2].set_ylabel("test " + ("QWK" if ds == "aptos" else "macro-AUC")); ax[k + 2].set_title(f"({'cd'[k]}) {DS[ds]}, vary T", loc="left")
        if k == 0:
            ax[k + 2].legend(fontsize=6, frameon=False)
    fig.tight_layout(); fig.savefig(f"{OUT}/figs/fig3_probes.pdf"); fig.savefig(f"{OUT}/figs/fig3_probes.png", dpi=200); plt.close(fig)

    # ---------------- Fig S1: H1 forest
    fig, ax = plt.subplots(1, 2, figsize=(8, 2.6))
    order = ["b2f", "b2d", "b2", "b4", "b3", "ap", "sa", "rg"]
    nm = {"b2f": "vs B2F", "b2d": "vs B2D", "b2": "vs B2", "b4": "vs B4 (T=1)", "b3": "vs B3", "ap": "vs AP", "sa": "vs SA", "rg": "vs RG"}
    for k, ds in enumerate(DS):
        for i, m in enumerate(order):
            d0, lo, hi, _ = N[ds]["h1"][m]
            c = "#d1495b" if lo > 0 else ("#577590" if hi < 0 else "#888")
            ax[k].plot([lo, hi], [i, i], color=c, lw=2); ax[k].plot(d0, i, "o", color=c)
        ax[k].axvline(0, color="k", lw=0.6); ax[k].set_yticks(range(len(order)), [nm[m] for m in order]); ax[k].invert_yaxis()
        ax[k].set_xlabel(f"Δ {'QWK' if ds == 'aptos' else 'macro-AUC'}, SlotDx − control (95% CI)"); ax[k].set_title(f"({'ab'[k]}) {DS[ds]}", loc="left")
    fig.tight_layout(); fig.savefig(f"{OUT}/figs/figS1_h1.pdf"); fig.savefig(f"{OUT}/figs/figS1_h1.png", dpi=200); plt.close(fig)


def main():
    N = collect()
    os.makedirs(OUT, exist_ok=True)
    json.dump(N, open(f"{OUT}/numbers.json", "w"), indent=1)
    figures(N)
    print("wrote", f"{OUT}/numbers.json and figures")


if __name__ == "__main__":
    main()
