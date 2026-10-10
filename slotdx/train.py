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

    def batch_view(self, idx, v):
        idx = np.asarray(idx)
        return torch.from_numpy(np.asarray(self.views[v][idx])).to(self.device, non_blocking=True).float()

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


class ConcatFeatures:
    """[global tokens | zoomed-quadrant tokens] for the same images, with the same flip view drawn for both."""

    def __init__(self, base, zoom):
        self.base, self.zoom, self.y = base, zoom, base.y
        n = min(len(base.views), len(zoom.views))
        self.views = list(range(n))
        self.device, self.gpu = base.device, None

    def __len__(self):
        return len(self.y)

    def to_gpu(self):
        self.base.to_gpu(); self.zoom.to_gpu()
        self.gpu = True
        return self

    def batch_view(self, idx, v):
        return torch.cat([self.base.batch_view(idx, v), self.zoom.batch_view(idx, v)], 1)

    def batch(self, idx, rng=None):
        if self.gpu:
            return torch.cat([self.base.batch(idx), self.zoom.batch(idx)], 1)
        idx = np.asarray(idx)
        v = rng.integers(0, len(self.views), len(idx)) if rng is not None else np.zeros(len(idx), int)
        out = None
        for k in np.unique(v):
            sel = np.where(v == k)[0]
            xb = self.batch_view(idx[sel], k)
            if out is None:
                out = torch.empty((len(idx),) + tuple(xb.shape[1:]), device=xb.device)
            out[torch.as_tensor(sel, device=xb.device)] = xb
        return out


def open_split(features, zoom_features, dataset, split, device, views=None):
    f = Features(features, dataset, split, device, views)
    if zoom_features:
        f = ConcatFeatures(f, Features(zoom_features, dataset, split, device, views))
    return f


@torch.no_grad()
def predict(model, feats, bs=256, tta=False):
    """Softmax probabilities; with tta, averaged over every cached (flipped) view of the split."""
    model.eval()
    views = range(len(feats.views)) if tta else [None]
    out = 0
    for v in views:
        probs = []
        for i in range(0, len(feats), bs):
            idx = np.arange(i, min(i + bs, len(feats)))
            x = feats.batch(idx) if v is None else feats.batch_view(idx, v)
            with autocast():
                probs.append(model(x).float().softmax(-1).cpu())
        out = out + torch.cat(probs).numpy()
    return out / len(views)


def autocast():
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16)


def model_kwargs(args):
    kw = {}
    if args.model in ("b2", "b2f", "b2d", "rg"):
        kw = json.load(open(args.matched))[args.dataset][args.model]["kw"]
    if args.model in ("slotdx", "b3", "b4"):
        g = DATASETS[args.dataset]["img_size"] // 14
        kw_s = dict(schedule=args.schedule, n_global=g * g + 1) if args.zoom_features else {}
        kw = dict(**kw_s, K=args.K, T=args.T, D=args.D, use_graph=not args.no_graph, use_glimpse=not args.no_glimpse,
                  competitive=not args.no_competitive, order=args.order, readout=args.readout,
                  gru_residual=not args.no_gru_residual, dropout=args.dropout,
                  state_drop=args.state_drop, token_keep=args.token_keep)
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
    ap.add_argument("--readout", default="linear", choices=["linear", "mlp"])
    ap.add_argument("--no_gru_residual", action="store_true")
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--zoom_features", default=None, help="also feed zoomed-quadrant tokens (features_zoom)")
    ap.add_argument("--gpu_train", action="store_true", help="keep the (single-view) train split on the GPU")
    ap.add_argument("--schedule", default="same", choices=["same", "global", "zoom"])
    ap.add_argument("--state_drop", type=float, default=0.0, help="dropout on the carried state before steps t>0 (train only)")
    ap.add_argument("--token_keep", type=float, default=1.0, help="fraction of patch tokens each step sees (train only)")
    ap.add_argument("--deep_sup", type=float, default=0.0, help="weight of CE on intermediate-step readouts")
    ap.add_argument("--views", type=int, default=None, help="number of cached train views to use")
    ap.add_argument("--unfreeze", type=int, default=0, help="fine-tune the last N backbone blocks (needs mid-block features)")
    ap.add_argument("--backbone_lr_mult", type=float, default=0.1)
    ap.add_argument("--loss", default="wce", choices=["wce", "balanced_softmax"])
    ap.add_argument("--label_smoothing", type=float, default=0.0)
    ap.add_argument("--ema", type=float, default=0.0, help="EMA decay of the weights (0 = off); EMA weights are evaluated")
    ap.add_argument("--tta", action="store_true", help="average predictions over cached flip views at evaluation")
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
    tr = open_split(args.features, args.zoom_features, args.dataset, "train", dev, args.views)
    if args.gpu_train:
        tr.to_gpu()
    va = open_split(args.features, args.zoom_features, args.dataset, "val", dev)
    if not args.tta:
        va.to_gpu()

    kw = model_kwargs(args)
    model = models.build(args.model, C, **kw)
    groups = [{"params": model.parameters(), "lr": args.lr}]
    if args.unfreeze:
        tail = models.BackboneTail(DATASETS[args.dataset]["img_size"], start=12 - args.unfreeze)
        model = models.Unfrozen(tail, model)
        groups = [{"params": model.head.parameters(), "lr": args.lr},
                  {"params": model.tail.parameters(), "lr": args.lr * args.backbone_lr_mult}]
    model = model.to(dev)
    counts = np.bincount(tr.y, minlength=C)
    w = torch.tensor(counts.sum() / (C * counts), dtype=torch.float32, device=dev)
    log_prior = torch.tensor(np.log(counts / counts.sum()), dtype=torch.float32, device=dev)

    def crit(logits, y):
        if args.loss == "balanced_softmax":
            return F.cross_entropy(logits.float() + log_prior, y, label_smoothing=args.label_smoothing)
        return F.cross_entropy(logits.float(), y, weight=w, label_smoothing=args.label_smoothing)

    opt = torch.optim.AdamW(groups, lr=args.lr, weight_decay=args.wd)
    ema = None
    if args.ema > 0:
        from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
        ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(args.ema))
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
                    loss = crit(logits, ytr[idx])
                    if args.deep_sup > 0:
                        for S_t in aux["states"][:-1]:
                            loss = loss + args.deep_sup * crit(model.readout(S_t), ytr[idx])
                    if args.lambda_div > 0:
                        loss = loss + args.lambda_div * models.diversity_loss(aux["G"]).float()
                else:
                    loss = crit(model(x), ytr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if ema is not None:
                ema.update_parameters(model)
        evm = ema.module if ema is not None else model
        pv = predict(evm, va, tta=args.tta)
        score = primary(pv, va.y, args.dataset)
        if score > best:
            best, best_ep = score, ep
            torch.save(evm.state_dict(), os.path.join(out, "ckpt.pt"))
            np.save(os.path.join(out, "val_probs.npy"), pv)
        print(f"ep {ep:3d} loss {loss.item():.4f} val {score:.4f} best {best:.4f}@{best_ep} ({time.time()-t0:.0f}s)", flush=True)

    model.load_state_dict(torch.load(os.path.join(out, "ckpt.pt"), map_location=dev))
    res = dict(config=vars(args), model_kwargs=kw, best_epoch=best_ep, val_primary=float(best),
               params=models.n_params(model), val=compute(np.load(os.path.join(out, "val_probs.npy")), va.y, args.dataset))
    if not args.select_only:
        te = open_split(args.features, args.zoom_features, args.dataset, "test", dev)
        if not args.tta:
            te.to_gpu()
        pt = predict(model, te, tta=args.tta)
        np.save(os.path.join(out, "test_probs.npy"), pt)
        res["test"] = compute(pt, te.y, args.dataset)
        print("TEST", {k: v for k, v in res["test"].items() if k != "per_class_recall"})
    else:
        os.remove(os.path.join(out, "ckpt.pt"))
    json.dump(res, open(os.path.join(out, "metrics.json"), "w"), indent=1)
    return res


if __name__ == "__main__":
    main()
