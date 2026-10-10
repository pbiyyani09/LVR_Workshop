"""Size the matched non-iterative controls (B2: params, B2F: FLOPs, B2D: both within 5%) and the
FLOP-matched recurrent-glimpse baseline against SlotDx, separately for each token count.

python -m slotdx.match  -> writes configs/matched.json
"""
import itertools
import json
import os
from .models import build, n_params, head_flops
from .data import DATASETS

TOKENS = {"ham": 257, "aptos": 577, "cub": 257}


def main(out="configs/matched.json", K=8, T=3, D=256):
    res = json.load(open(out)) if os.path.exists(out) else {}
    for ds, N in TOKENS.items():
        if ds in res:
            continue
        C = len(DATASETS[ds]["classes"])
        ref = build("slotdx", C, K=K, T=T, D=D)
        P, F = n_params(ref), head_flops(ref, N)
        r = {"slotdx": dict(params=P, flops=F)}
        # B2: attention pooling + deep MLP, parameter-matched
        best = min(((abs(n_params(build("b2", C, mlp_hidden=h, mlp_layers=L)) - P), h, L)
                    for h in range(256, 2049, 32) for L in (1, 2, 3)))
        r["b2"] = dict(kw=dict(mlp_hidden=best[1], mlp_layers=best[2]))
        # B2F: token transformer, FLOP-matched
        cands = []
        for d, L, mr in itertools.product(range(64, 321, 16), (1, 2, 3, 4), (2, 4)):
            m = build("b2f", C, D=d, L=L, heads=4, mlp_ratio=mr)
            cands.append((d, L, mr, n_params(m), head_flops(m, N)))
        f_best = min(cands, key=lambda c: abs(c[4] - F) / F)
        r["b2f"] = dict(kw=dict(D=f_best[0], L=f_best[1], heads=4, mlp_ratio=f_best[2]))
        # B2D: wider/deeper token transformer + post-pool MLP so that both params and FLOPs match
        d_cands = []
        for d, L, mr, p_, f_ in cands:
            if abs(f_ - F) / F > 0.05 or p_ > P:
                continue
            for h in range(128, 2049, 64):
                for ml in (1, 2):
                    m = build("b2d", C, D=d, L=L, heads=4, mlp_ratio=mr, mlp_hidden=h, mlp_layers=ml)
                    d_cands.append((max(abs(n_params(m) - P) / P, abs(f_ - F) / F), -L, d, L, mr, h, ml))
        e, _, d, L, mr, h, ml = min(d_cands)
        r["b2d"] = dict(kw=dict(D=d, L=L, heads=4, mlp_ratio=mr, mlp_hidden=h, mlp_layers=ml))
        # RG: FLOP-matched latent width
        rg = min(((abs(head_flops(build("rg", C, D=d, heads=8), N) - F), d) for d in range(128, 1025, 32)))
        r["rg"] = dict(kw=dict(D=rg[1], heads=8))
        for k in ("b2", "b2f", "b2d", "rg"):
            m = build(k, C, **r[k]["kw"])
            r[k].update(params=n_params(m), flops=head_flops(m, N))
        res[ds] = r
        for k, v in r.items():
            print(f"{ds:6s} {k:7s} params={v['params']/1e6:6.3f}M flops={v['flops']/1e6:7.0f}M  {v.get('kw', '')}")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
