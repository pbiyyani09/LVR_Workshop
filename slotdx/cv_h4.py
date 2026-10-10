"""H4 with five-fold cross-validation on APTOS-2019 train+val (n = 3,296), leaving the test set untouched.

For each fold: train SlotDx (validated hyperparameters) on the other four folds (10% of them held out for early
stopping), then run the slot-ablation test on the held-out fold. Slot indices are not aligned across fold models,
so significant-cell counts are reported per fold (mean ± std), not pooled into one matrix.

python -m slotdx.cv_h4 --dataset aptos
"""
import argparse
import json
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from . import train, analysis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="aptos")
    ap.add_argument("--features", default="features")
    ap.add_argument("--work", default="features_cv")
    ap.add_argument("--out", default="runs_cv")
    ap.add_argument("--folds", type=int, default=5)
    a = ap.parse_args()
    ds = a.dataset
    src = os.path.join(a.features, ds)
    meta = pd.read_csv(os.path.join(src, "meta.csv"))
    X = np.concatenate([np.load(os.path.join(src, "train_v0.npy"), mmap_mode="r"),
                        np.load(os.path.join(src, "val_v0.npy"), mmap_mode="r")])
    pool = pd.concat([meta[meta.split == "train"], meta[meta.split == "val"]]).reset_index(drop=True)
    y = pool.label.values
    sel = json.load(open(f"runs/{ds}/selected/slotdx.json"))
    skf = StratifiedKFold(a.folds, shuffle=True, random_state=0)
    res = []
    for k, (trv, held) in enumerate(skf.split(np.zeros(len(y)), y)):
        d = os.path.join(a.work, f"fold{k}", ds)
        if not os.path.exists(os.path.join(d, "test_v0.npy")):
            os.makedirs(d, exist_ok=True)
            tr_i, va_i = train_test_split(trv, test_size=0.1, stratify=y[trv], random_state=0)
            m = pool.copy()
            m["split"] = "none"
            m.loc[tr_i, "split"], m.loc[va_i, "split"], m.loc[held, "split"] = "train", "val", "test"
            order = np.concatenate([tr_i, va_i, held])
            m.iloc[order].to_csv(os.path.join(d, "meta.csv"), index=False)  # rows grouped so split order == array order
            for name, idx in (("train", tr_i), ("val", va_i), ("test", held)):
                np.save(os.path.join(d, f"{name}_v0.npy"), X[idx])
        run_root = os.path.join(a.out, f"fold{k}")
        train.main(["--dataset", ds, "--features", os.path.join(a.work, f"fold{k}"), "--out", run_root, "--model", "slotdx",
                    "--lr", str(sel["lr"]), "--lambda_div", str(sel.get("lambda_div", 0.0)), "--seed", "0", "--tag", "_cv"])
        run = os.path.join(run_root, ds, "slotdx_cv", "seed0")
        if not os.path.exists(os.path.join(run, "analysis.json")):
            analysis.main(["--run", run, "--features", os.path.join(a.work, f"fold{k}"), "--skip_probes"])
        an = json.load(open(os.path.join(run, "analysis.json")))
        r = {ts: dict(n_held=int(len(held)), sig_uncorrected=v["n_sig_uncorrected"], sig_bh=v["n_sig_bh"], cells=v["n_cells"],
                      entropy=[min(v["norm_entropy"]), max(v["norm_entropy"])]) for ts, v in an["ablation"].items()}
        r["swap_adopt_t1"] = an["swap"]["1"]["diff"]["adopt_minus_chance"]
        res.append(r)
        print("fold", k, r, flush=True)
    summ = {ts: dict(sig_bh=[float(np.mean([r[ts]["sig_bh"] for r in res])), float(np.std([r[ts]["sig_bh"] for r in res]))],
                     sig_uncorrected=[float(np.mean([r[ts]["sig_uncorrected"] for r in res])), float(np.std([r[ts]["sig_uncorrected"] for r in res]))],
                     cells=res[0][ts]["cells"]) for ts in ("0", "1")}
    json.dump(dict(per_fold=res, summary=summ), open(os.path.join("runs", ds, "cv_h4.json"), "w"), indent=1)
    print("SUMMARY", summ)


if __name__ == "__main__":
    main()
