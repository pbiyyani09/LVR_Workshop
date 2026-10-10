"""Evaluate APTOS-2019-trained heads on external test sets (Messidor-2, IDRiD) without retraining.

python -m slotdx.ext_eval --ext messidor   -> runs/<ext>/ext_eval.json
  - test metrics of every APTOS model and seed; seed-pooled paired bootstrap SlotDx vs each control
  - H3 state/image swap and H4 slot ablation on the external images (state means from APTOS train)
"""
import argparse
import glob
import json
import os
import numpy as np
import torch

from .analysis import load_run, all_states, swap_suite, slot_ablation, dev
from .metrics import compute
from .report import seed_pooled_bootstrap
from .train import Features, predict

MODELS = ["slotdx", "b4", "b3", "b2f", "b2d", "b2", "b1", "b0", "ap", "sa", "rg"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ext", required=True, choices=["messidor", "idrid"])
    ap.add_argument("--src", default="aptos")
    ap.add_argument("--features", default="features")
    ap.add_argument("--extra_models", nargs="*", default=[])
    a = ap.parse_args()
    te = Features(a.features, a.ext, "test", dev).to_gpu()
    tr = Features(a.features, a.src, "train", dev, views=1)
    y = te.y
    C = 5
    out = {"n": int(len(y)), "class_counts": np.bincount(y, minlength=C).tolist(), "metrics": {}, "h1": {}, "analysis": {}}
    preds = {}
    for m in MODELS + a.extra_models:
        rs = []
        for run in sorted(glob.glob(f"runs/{a.src}/{m}/seed[0-9]")):
            model, _, _ = load_run(run)
            p = predict(model, te)
            rs.append({"probs": p, "test": compute(p, y, "aptos")})
        if not rs:
            continue
        preds[m] = rs
        out["metrics"][m] = {k: [float(np.mean([r["test"][k] for r in rs])), float(np.std([r["test"][k] for r in rs])), len(rs)]
                             for k in ("qwk", "macro_auc", "bal_acc", "acc")}
        print(a.ext, m, {k: round(v[0], 4) for k, v in out["metrics"][m].items()}, flush=True)
    for m in preds:
        if m != "slotdx":
            out["h1"][m] = list(seed_pooled_bootstrap(preds["slotdx"], preds[m], y, "aptos"))
    print("H1", {m: [round(x, 4) for x in v[:3]] for m, v in out["h1"].items()}, flush=True)
    for m in ("slotdx", "b3", "rg", "sa"):
        res = []
        for run in sorted(glob.glob(f"runs/{a.src}/{m}/seed[0-9]")):
            model, _, _ = load_run(run)
            Str, _ = all_states(model, tr)
            r = {"swap": {str(ts): swap_suite(model, te, Str, tr.y, C, ts) for ts in range(model.T - 1)}}
            ab = slot_ablation(model, te, Str, C, 1)
            if ab is not None:
                r["ablation"] = {k: ab[k] for k in ("n_sig_uncorrected", "n_sig_bh", "n_cells", "norm_entropy")}
            res.append(r)
        if res:
            s = {"adopt_minus_chance_t1": [float(np.mean([r["swap"]["1"]["diff"]["adopt_minus_chance"] for r in res])),
                                           float(np.std([r["swap"]["1"]["diff"]["adopt_minus_chance"] for r in res]))],
                 "gauss_adopt_t1": float(np.mean([r["swap"]["1"]["gauss"]["adopt_minus_chance"] for r in res])),
                 "image_swap_adopt_t1": float(np.mean([r["swap"]["1"]["image"]["adopt_minus_chance"] for r in res]))}
            if "ablation" in res[0]:
                s["h4_bh"] = [float(np.mean([r["ablation"]["n_sig_bh"] for r in res])), float(np.std([r["ablation"]["n_sig_bh"] for r in res]))]
                s["h4_uncorrected"] = float(np.mean([r["ablation"]["n_sig_uncorrected"] for r in res]))
                s["cells"] = res[0]["ablation"]["n_cells"]
            out["analysis"][m] = s
            print(a.ext, m, "analysis", s, flush=True)
    os.makedirs(f"runs/{a.ext}", exist_ok=True)
    json.dump(out, open(f"runs/{a.ext}/ext_eval.json", "w"), indent=1)


if __name__ == "__main__":
    main()
