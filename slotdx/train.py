"""Train one head on cached tokens.

python -m slotdx.train --dataset ham --model slotdx --seed 0 --lr 3e-4
Outputs runs/<ds>/<model><tag>/seed<k>/{ckpt.pt,config.json,metrics.json,test_probs.npy,val_probs.npy}
"""
import argparse
import json
import os
import time
import numpy as np
import torch
import torch.nn.functional as F

from . import models
from .data import DATASETS
from .metrics import compute, primary


class Features:
    """Memory-mapped cached tokens. Train split has several flipped views; one is sampled per item per epoch."""

    def __init__(self, root, dataset, split, device, views=None):
        import pandas as pd
        d = os.path.join(root, dataset)
        meta = pd.read_csv(os.path.join(d, "meta.csv"))
        self.y = meta[meta.split == split].label.values.astype(np.int64)
        n_avail = sum(os.path.exists(os.path.join(d, f"{split}_v{v}.npy")) for v in range(8))
        self.views = [np.load(os.path.join(d, f"{split}_v{v}.npy"), mmap_mode="r")
                      for v in range(min(n_avail, views or n_avail))]
        self.device = device
        self.gpu = None

    def __len__(self):
        return len(self.y)

    def to_gpu(self):  # used for val/test (single view)
        self.gpu = torch.from_numpy(np.ascontiguousarray(self.views[0])).to(self.device)
        return self

    def batch(self, idx, rng=None):
        if self.gpu is not None:
            return self.gpu[torch.as_tensor(idx, device=self.device)].float()
        idx = np.asarray(idx)
        v = rng.integers(0, len(self.views), len(idx)) if rng is not None else np.zeros(len(idx), int)
        out = np.empty((len(idx),) + self.views[0].shape[1:], np.float16)
        for k in np.unique(v):
            sel = np.where(v == k)[0]
            order = np.argsort(idx[sel])  # sorted reads are much faster on a memmap
            out[sel[order]] = self.views[k][idx[sel][order]]
        return torch.from_numpy(out).to(self.device, non_blocking=True).float()


@torch.no_grad()
def predict(model, feats, bs=256):
    model.eval()
    probs = []
    for i in range(0, len(feats), bs):
        x = feats.batch(np.arange(i, min(i + bs, len(feats))))
        with autocast():
            probs.append(model(x).float().softmax(-1).cpu())
    return torch.cat(probs).numpy()


def autocast():
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16)


def model_kwargs(args):
    kw = {}
    if args.model in ("b2", "b2f", "b2d", "rg"):
        kw = json.load(open(args.matched))[args.dataset][args.model]["kw"]
    if args.model in ("slotdx", "b3", "b4"):
        kw = dict(K=args.K, T=args.T, D=args.D, use_graph=not args.no_graph, use_glimpse=not args.no_glimpse,
                  competitive=not args.no_competitive, order=args.order)
    if args.model == "sa":
        kw = dict(K=args.K, T=args.T, D=args.D)
    if args.model == "rg" and args.T != 3:
        kw["T"] = args.T
    return kw


def run_name(args):
    tag = args.tag
    if args.model in ("slotdx", "b3") and not tag:
        parts = []
        if args.T != 3: parts.append(f"T{args.T}")
        if args.K != 8: parts.append(f"K{args.K}")
        if args.no_graph: parts.append("nograph")
        if args.no_glimpse: parts.append("noglimpse")
        if args.no_competitive: parts.append("nocomp")
        if args.order != "rgg": parts.append(args.order)
        if args.lambda_div == 0: parts.append("nodiv")
        tag = "_" + "_".join(parts) if parts else ""
    return f"{args.model}{tag}"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(DATASETS))
    ap.add_argument("--model", required=True)
    ap.add_argument("--features", default="features")
    ap.add_argument("--matched", default="configs/matched.json")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--tag", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lambda_div", type=float, default=0.1)
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--T", type=int, default=3)
    ap.add_argument("--D", type=int, default=256)
    ap.add_argument("--no_graph", action="store_true")
    ap.add_argument("--no_glimpse", action="store_true")
    ap.add_argument("--no_competitive", action="store_true")
    ap.add_argument("--order", default="rgg", choices=["rgg", "rqg"])
    ap.add_argument("--views", type=int, default=None, help="number of cached train views to use")
    ap.add_argument("--select_only", action="store_true", help="skip test evaluation (LR selection)")
    args = ap.parse_args(argv)

    out = os.path.join(args.out, args.dataset, run_name(args), f"seed{args.seed}" + (f"_lr{args.lr:g}" if args.select_only else ""))
    if os.path.exists(os.path.join(out, "metrics.json")):
        print("exists:", out)
        return json.load(open(os.path.join(out, "metrics.json")))
    os.makedirs(out, exist_ok=True)

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    C = len(DATASETS[args.dataset]["classes"])
    tr = Features(args.features, args.dataset, "train", dev, args.views)
    va = Features(args.features, args.dataset, "val", dev).to_gpu()

    kw = model_kwargs(args)
    model = models.build(args.model, C, **kw).to(dev)
    counts = np.bincount(tr.y, minlength=C)
    w = torch.tensor(counts.sum() / (C * counts), dtype=torch.float32, device=dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps_per_ep = int(np.ceil(len(tr) / args.bs))
    total, warm = args.epochs * steps_per_ep, 2 * steps_per_ep
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + np.cos(np.pi * min(1, s / total))))
    ytr = torch.as_tensor(tr.y, device=dev)

    best, best_ep, t0 = -1e9, -1, time.time()
    for ep in range(args.epochs):
        model.train()
        perm = rng.permutation(len(tr))
        for i in range(steps_per_ep):
            idx = perm[i * args.bs:(i + 1) * args.bs]
            x = tr.batch(idx, rng)
            with autocast():
                if getattr(model, "iterative", False) and args.model in ("slotdx", "b3", "b4"):
                    logits, aux = model(x, return_all=True)
                    loss = F.cross_entropy(logits.float(), ytr[idx], weight=w)
                    if args.lambda_div > 0:
                        loss = loss + args.lambda_div * models.diversity_loss(aux["G"]).float()
                else:
                    loss = F.cross_entropy(model(x).float(), ytr[idx], weight=w)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        pv = predict(model, va)
        score = primary(pv, va.y, args.dataset)
        if score > best:
            best, best_ep = score, ep
            torch.save(model.state_dict(), os.path.join(out, "ckpt.pt"))
            np.save(os.path.join(out, "val_probs.npy"), pv)
        print(f"ep {ep:3d} loss {loss.item():.4f} val {score:.4f} best {best:.4f}@{best_ep} ({time.time()-t0:.0f}s)", flush=True)

    model.load_state_dict(torch.load(os.path.join(out, "ckpt.pt"), map_location=dev))
    res = dict(config=vars(args), model_kwargs=kw, best_epoch=best_ep, val_primary=float(best),
               params=models.n_params(model), val=compute(np.load(os.path.join(out, "val_probs.npy")), va.y, args.dataset))
    if not args.select_only:
        te = Features(args.features, args.dataset, "test", dev).to_gpu()
        pt = predict(model, te)
        np.save(os.path.join(out, "test_probs.npy"), pt)
        res["test"] = compute(pt, te.y, args.dataset)
        print("TEST", {k: v for k, v in res["test"].items() if k != "per_class_recall"})
    else:
        os.remove(os.path.join(out, "ckpt.pt"))
    json.dump(res, open(os.path.join(out, "metrics.json"), "w"), indent=1)
    return res


if __name__ == "__main__":
    main()
