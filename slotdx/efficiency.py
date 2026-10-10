"""Params, FLOPs and batch-1 fp16 head latency on cached tokens for every head -> configs/efficiency.json."""
import json
import time
from types import SimpleNamespace
import torch
from . import models
from .train import model_kwargs

HEADS = ["slotdx", "sa", "rg", "b0", "b1", "ap", "b2", "b2f", "b2d", "b4", "b3"]


def main(reps=5, iters=300):
    dev, out = "cuda", {}
    for ds, N, C in [("ham", 257, 7), ("aptos", 577, 5), ("cub", 257, 200)]:
        out[ds] = {}
        for m in HEADS:
            a = SimpleNamespace(model=m, dataset=ds, matched="configs/matched.json", K=8, T=3, D=256, no_graph=False,
                                no_glimpse=False, no_competitive=False, order="rgg", readout="linear",
                                no_gru_residual=False, dropout=0.0, zoom_features=None, schedule="same", state_drop=0.0, token_keep=1.0)
            net = models.build(m, C, **model_kwargs(a))
            P, F = models.n_params(net), models.head_flops(net, N)
            net = net.to(dev).eval()
            x = torch.randn(1, N, 384, device=dev)
            runs = []
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                for _ in range(30):
                    net(x)
                for _ in range(reps):
                    torch.cuda.synchronize(); t = time.perf_counter()
                    for _ in range(iters):
                        net(x)
                    torch.cuda.synchronize(); runs.append((time.perf_counter() - t) / iters * 1e3)
            out[ds][m] = dict(params=P, flops=F, head_ms=float(sorted(runs)[len(runs) // 2]),
                              gpu=torch.cuda.get_device_name())
            print(ds, m.ljust(7), f"{P/1e6:.2f}M {F/1e6:.0f}MFLOPs {out[ds][m]['head_ms']:.2f}ms")
    json.dump(out, open("configs/efficiency.json", "w"), indent=1)


if __name__ == "__main__":
    main()
