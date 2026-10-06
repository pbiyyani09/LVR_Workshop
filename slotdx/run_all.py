"""Experiment orchestration. Every stage is resumable (finished runs are skipped), so stages/models
can be split across machines (local GPU, Colab) that share the same runs/ directory.

python -m slotdx.run_all --dataset ham --stage select          # LR (and diversity weight) on val, seed 0
python -m slotdx.run_all --dataset ham --stage seeds --seeds 0 1 2 3 4
python -m slotdx.run_all --dataset ham --stage ablations
python -m slotdx.run_all --dataset ham --stage analysis
"""
import argparse
import glob
import json
import os

from . import train, analysis

MAIN = ["b0", "b1", "ap", "b2", "b2f", "b2d", "b4", "b3", "slotdx", "sa", "rg"]
LRS = [1e-4, 3e-4, 1e-3]
DIVS = [0.0, 0.01, 0.1]
ABLATIONS = {  # name -> extra train args (applied on top of the selected SlotDx config)
    "nograph": ["--no_graph"], "noglimpse": ["--no_glimpse"], "nocomp": ["--no_competitive"],
    "nograph_noglimpse": ["--no_graph", "--no_glimpse"], "rqg": ["--order", "rqg"],
    "K4": ["--K", "4"], "K12": ["--K", "12"], "T2": ["--T", "2"], "T4": ["--T", "4"], "T6": ["--T", "6"],
    "nodiv": ["--lambda_div", "0"],
}


def common(a):
    return ["--dataset", a.dataset, "--features", a.features, "--out", a.out, "--epochs", str(a.epochs)]


def selected(a, model):
    """Selected hyperparameters live in one file per model so parallel workers never clobber each other."""
    d = os.path.join(a.out, a.dataset, "selected")
    os.makedirs(d, exist_ok=True)
    sel = {os.path.basename(f)[:-5]: json.load(open(f)) for f in glob.glob(os.path.join(d, "*.json"))}
    return sel, d, sel.get(model)


def stage_select(a):
    sel, path, _ = selected(a, None)
    for m in a.models:
        if m in sel:
            continue
        scores = {}
        for lr in LRS:
            r = train.main(common(a) + ["--model", m, "--seed", "0", "--lr", str(lr), "--select_only"])
            scores[lr] = r["val_primary"]
        best_lr = max(scores, key=scores.get)
        entry = dict(lr=best_lr, val=scores)
        if m in ("slotdx", "b3", "b4"):
            ds = {}
            for lam in DIVS:
                r = train.main(common(a) + ["--model", m, "--seed", "0", "--lr", str(best_lr), "--lambda_div", str(lam),
                                            "--select_only", "--tag", f"_div{lam:g}"])
                ds[lam] = r["val_primary"]
            entry["lambda_div"] = max(ds, key=ds.get)
            entry["val_div"] = ds
        json.dump(entry, open(os.path.join(path, f"{m}.json"), "w"), indent=1)
        print("SELECTED", m, entry)


def model_args(a, m):
    _, _, s = selected(a, m)
    if s is None:
        raise SystemExit(f"run --stage select for {m} first")
    args = ["--model", m, "--lr", str(s["lr"])]
    if "lambda_div" in s:
        args += ["--lambda_div", str(s["lambda_div"])]
    return args


def stage_seeds(a):
    for m in a.models:
        for s in a.seeds:
            train.main(common(a) + model_args(a, m) + ["--seed", str(s)])


def stage_ablations(a):
    base = model_args(a, "slotdx")
    for name, extra in ABLATIONS.items():
        if a.ablations and name not in a.ablations:
            continue
        args = list(base)
        if "--lambda_div" in extra:  # override selected value
            i = args.index("--lambda_div"); del args[i:i + 2]
        for s in a.seeds:
            train.main(common(a) + args + extra + ["--seed", str(s), "--tag", "_" + name])


def stage_analysis(a):
    runs = []
    for m in a.models:
        if m in ("slotdx", "b3", "b4", "sa", "rg"):
            runs += sorted(glob.glob(os.path.join(a.out, a.dataset, m, "seed[0-9]")))
    runs += sorted(glob.glob(os.path.join(a.out, a.dataset, "slotdx_*", "seed0")))
    for r in runs:
        if os.path.exists(os.path.join(r, "analysis.json")) or not os.path.exists(os.path.join(r, "ckpt.pt")):
            continue
        print("ANALYSIS", r)
        skip = "slotdx_" in r  # ablation variants: swap/ablation only
        analysis.main(["--run", r, "--features", a.features] + (["--skip_probes"] if skip else []))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--stage", required=True, choices=["select", "seeds", "ablations", "analysis"])
    ap.add_argument("--models", nargs="+", default=MAIN)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--ablations", nargs="*", default=None)
    ap.add_argument("--features", default="features")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--epochs", type=int, default=40)
    a = ap.parse_args()
    {"select": stage_select, "seeds": stage_seeds, "ablations": stage_ablations, "analysis": stage_analysis}[a.stage](a)


if __name__ == "__main__":
    main()
