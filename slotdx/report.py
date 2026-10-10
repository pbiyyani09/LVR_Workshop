"""Aggregate runs into the paper's tables (Markdown + JSON).

python -m slotdx.report --dataset ham
"""
import argparse
import glob
import json
import os
import numpy as np
import pandas as pd

from .data import DATASETS
from .metrics import primary

NAMES = {"slotdx": "SlotDx (T=3)", "sa": "SA (Slot Attention)", "rg": "RG (rec. glimpse)", "b0": "B0 (mean-pool)",
         "b1": "B1 (attn-pool)", "ap": "AP (attentive probe)", "b2": "B2 (param-matched)", "b2f": "B2F (FLOP-matched)",
         "b2d": "B2D (dual-matched)", "b4": "B4 (SlotDx T=1)", "b3": "B3 (untied unroll)"}


def load(runs, ds, name):
    out = []
    for d in sorted(glob.glob(os.path.join(runs, ds, name, "seed[0-9]"))):
        if os.path.exists(os.path.join(d, "test_probs.npy")):
            m = json.load(open(os.path.join(d, "metrics.json")))
            m["probs"] = np.load(os.path.join(d, "test_probs.npy"))
            m["dir"] = d
            out.append(m)
    return out


def seed_pooled_bootstrap(A, B, y, ds, n=1000, seed=0):
    """Primary(A) - Primary(B) averaged over the seeds both models share; 95% interval over test resamples."""
    k = min(len(A), len(B))
    pa, pb = [a["probs"] for a in A[:k]], [b["probs"] for b in B[:k]]
    d0 = np.mean([primary(a, y, ds) - primary(b, y, ds) for a, b in zip(pa, pb)])
    rng, ds_ = np.random.default_rng(seed), []
    C = pa[0].shape[1]
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if ds != "cub" and len(np.unique(y[i])) < C:
            continue
        ds_.append(np.mean([primary(a[i], y[i], ds) - primary(b[i], y[i], ds) for a, b in zip(pa, pb)]))
    lo, hi = np.percentile(ds_, [2.5, 97.5])
    return d0, lo, hi, k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--features", default="features")
    ap.add_argument("--matched", default="configs/matched.json")
    a = ap.parse_args()
    ds = a.dataset
    meta = pd.read_csv(os.path.join(a.features, ds, "meta.csv"))
    y = meta[meta.split == "test"].label.values
    flops = json.load(open(a.matched))[ds] if os.path.exists(a.matched) else {}
    lines = [f"# Results: {ds}\n"]
    keys = ["qwk"] if ds == "aptos" else []
    keys += ["macro_auc", "bal_acc", "macro_f1", "acc"] + (["mel_auc"] if ds == "ham" else [])

    # ---------------- main table
    lines.append("## Main table (mean ± std over seeds)\n")
    lines.append("| Model | n | " + " | ".join(keys) + " | params | FLOPs |")
    lines.append("|---" * (len(keys) + 4) + "|")
    R = {m: load(a.runs, ds, m) for m in NAMES}
    for m, rs in R.items():
        if not rs:
            continue
        cells = []
        for k in keys:
            v = np.array([r["test"][k] for r in rs])
            cells.append(f"{v.mean():.3f} ± {v.std():.3f}")
        f = flops.get(m, {}).get("flops")
        lines.append(f"| {NAMES[m]} | {len(rs)} | " + " | ".join(cells) +
                     f" | {rs[0]['params']/1e6:.2f}M | {f/1e6:.0f}M |" if f else
                     f"| {NAMES[m]} | {len(rs)} | " + " | ".join(cells) + f" | {rs[0]['params']/1e6:.2f}M | – |")

    # ---------------- H1 paired differences
    lines.append("\n## H1: SlotDx minus control (primary metric; seed-pooled paired bootstrap, 95% CI)\n")
    lines.append("| vs | Δ | 95% CI | seeds | excludes 0 |")
    lines.append("|---|---|---|---|---|")
    h1 = {}
    if R["slotdx"]:
        for m in ["b2f", "b2d", "b2", "b4", "ap", "b1", "sa", "rg", "b3"]:
            if R[m]:
                d, lo, hi, k = seed_pooled_bootstrap(R["slotdx"], R[m], y, ds)
                h1[m] = (d, lo, hi)
                lines.append(f"| {NAMES[m]} | {d:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {k} | {'yes' if lo > 0 or hi < 0 else 'no'} |")

    # ---------------- component ablations
    lines.append("\n## Component / architectural ablations (primary metric, mean over seeds)\n")
    lines.append("| Variant | n | primary | Δ vs full |")
    lines.append("|---|---|---|---|")
    base = np.mean([primary(r["probs"], y, ds) for r in R["slotdx"]]) if R["slotdx"] else np.nan
    for d in sorted(glob.glob(os.path.join(a.runs, ds, "slotdx_*"))):
        name = os.path.basename(d)
        if "_div" in name:
            continue
        rs = load(a.runs, ds, name)
        if rs:
            v = np.mean([primary(r["probs"], y, ds) for r in rs])
            lines.append(f"| {name} | {len(rs)} | {v:.3f} | {v - base:+.3f} |")

    # ---------------- analysis (H2-H4)
    lines.append("\n## Latent-state analyses\n")
    for m in ["slotdx", "b3", "b4", "sa", "rg"]:
        an = [json.load(open(os.path.join(r["dir"], "analysis.json"))) for r in R[m]
              if os.path.exists(os.path.join(r["dir"], "analysis.json"))]
        if not an:
            continue
        lines.append(f"### {NAMES[m]} ({len(an)} seeds)\n")
        pr = [x["probes"] for x in an if "probes" in x]
        if pr:
            ps = np.array([p["per_step"] for p in pr])
            lmf = np.array([p["last_minus_first"] for p in pr])
            lines.append(f"- H2 probe macro-AUC per step: {np.round(ps.mean(0), 3).tolist()} (± {np.round(ps.std(0), 3).tolist()})")
            lines.append(f"- H2 last − first: {lmf[:, 0].mean():+.3f} ± {lmf[:, 0].std():.3f}; seeds with CI excluding 0: "
                         f"{int((lmf[:, 1] > 0).sum())}/{len(lmf)}")
            lines.append(f"- untrained-model control per step: {np.round(np.mean([p['untrained_per_step'] for p in pr], 0), 3).tolist()}")
            lines.append(f"- shuffled-label null {np.mean([p['shuffled_null'] for p in pr]):.3f}; backbone floor "
                         f"{np.mean([p['backbone_floor'] for p in pr]):.3f}")
            tj = [p["trajectory"] for p in pr]
            lines.append(f"- trajectory entropy {np.round(np.mean([t['entropy'] for t in tj], 0), 3).tolist()}; "
                         f"changed→correct {np.nanmean([t['to_correct'] or np.nan for t in tj]):.3f}")
        for ts in sorted(an[0].get("swap", {})):
            sw = [x["swap"][ts] for x in an]
            row = " | ".join(f"{c}: change {np.mean([s[c]['change'] for s in sw]):.3f}, adopt−chance "
                             f"{np.mean([s[c]['adopt_minus_chance'] for s in sw]):+.3f} ± {np.std([s[c]['adopt_minus_chance'] for s in sw]):.3f}"
                             for c in ("diff", "same", "mean", "gauss", "image"))
            lines.append(f"- H3 swap t*={ts}: {row}")
        for ts in sorted(an[0].get("ablation", {}) or {}):
            ab = [x["ablation"][ts] for x in an if x.get("ablation")]
            if ab:
                lines.append(f"- H4 slot ablation t*={ts}: significant cells {np.mean([b['n_sig_uncorrected'] for b in ab]):.1f} "
                             f"uncorrected, {np.mean([b['n_sig_bh'] for b in ab]):.1f} ± {np.std([b['n_sig_bh'] for b in ab]):.1f} after BH "
                             f"(of {ab[0]['n_cells']}); normalized entropy range "
                             f"{min(min(b['norm_entropy']) for b in ab):.2f}–{max(max(b['norm_entropy']) for b in ab):.2f}")
        lines.append("")
    # ablation variants: swap adoption
    rows = []
    for d in sorted(glob.glob(os.path.join(a.runs, ds, "slotdx_*", "seed0", "analysis.json"))):
        x = json.load(open(d))
        ts = max(x["swap"], key=int) if x.get("swap") else None
        if ts is not None:
            rows.append(f"| {d.split(os.sep)[-3]} | {x['swap'][ts]['diff']['adopt_minus_chance']:+.3f} |")
    if rows:
        lines += ["| Variant (seed 0) | swap adopt − chance (last t*) |", "|---|---|"] + rows

    txt = "\n".join(lines)
    os.makedirs(os.path.join(a.runs, ds), exist_ok=True)
    open(os.path.join(a.runs, ds, "REPORT.md"), "w").write(txt)
    print(txt)


if __name__ == "__main__":
    main()
