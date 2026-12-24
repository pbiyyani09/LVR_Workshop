"""Write every LaTeX table of the paper from the result files (no hand-copied numbers).

python -m slotdx.latex   -> paper_tex/tables/*.tex
"""
import glob
import json
import os
import numpy as np
import pandas as pd

from .metrics import primary
from .report import load, seed_pooled_bootstrap

OUT = "paper_tex/tables"
N = json.load(open("paper/numbers.json"))
F = json.load(open("paper/framework.json"))
EFF = json.load(open("configs/efficiency.json"))
EXT = {e: json.load(open(f"runs/{e}/ext_eval.json")) for e in ("messidor", "idrid")}
MECH = {d: json.load(open(f"runs/{d}/mechanism.json")) for d in ("ham", "aptos", "cub")}
EXTRAS = {d: json.load(open(f"runs/{d}/extras.json")) for d in ("ham", "aptos")}
CV = json.load(open("runs/aptos/cv_h4.json"))
PH = {d: json.load(open(f"runs/{d}/probe_heads.json")) for d in ("ham", "aptos")}
CR = json.load(open("runs/camera_ready.json"))
CUBP = json.load(open("runs/cub/probe_acc.json"))
S1P = json.load(open("runs/step1_probe_acc.json"))
NAMES = [("slotdx", r"\method{} ($T{=}3$)"), ("b4", r"\method{} $T{=}1$ (B4)"), ("b3", "Untied unroll (B3)"),
         ("sa", "Slot Attention (SA)"), ("rg", "Recurrent glimpse (RG)"), ("b0", "Mean pool (B0)"),
         ("b1", "Attention pool (B1)"), ("ap", "Attentive probe (AP)"), ("b2", "Param-matched (B2)"),
         ("b2f", "FLOP-matched (B2F)"), ("b2d", "Dual-matched (B2D)")]
PRIM = {"ham": "macro_auc", "aptos": "qwk", "cub": "acc"}


def y_of(ds):
    m = pd.read_csv(f"features/{ds}/meta.csv")
    return m[m.split == "test"].label.values


def fmt(v, pct=False, d=3):
    return f"{100 * v:.1f}" if pct else f"{v:.{d}f}"


def ci(v, pct=False, scale=1):
    d, lo, hi = v[0] * scale, v[1] * scale, v[2] * scale
    p = 2 if scale == 100 else 3
    s = f"${d:+.{p}f}$ [${lo:+.{p}f}$, ${hi:+.{p}f}$]"
    return r"{\boldmath " + s + "}" if (lo > 0 or hi < 0) else s


def write(name, body):
    """Scale every tabular to the column (table) or text width (table*) so nothing overflows."""
    import re
    width = r"\textwidth" if r"\begin{table*}" in body else r"\columnwidth"
    body = re.sub(r"(\\begin\{tabular\}.*?\\end\{tabular\})",
                  lambda m: r"\begin{adjustbox}{max width=" + width + "}" + m.group(1) + r"\end{adjustbox}", body, flags=re.S)
    if name in ("checks.tex", "zoom.tex"):  # wide main-paper tables may also sit at a page bottom
        body = body.replace(r"\begin{table*}[t]", r"\begin{table*}[!tb]")
    if name.startswith("s_"):  # two-column supplement: column tables near their text, wide tables at page tops
        body = (body.replace(r"\begin{table}[t]", r"\begin{table*}[!tb]").replace(r"\end{table}", r"\end{table*}")
                    .replace(r"\end{table**}", r"\end{table*}").replace(r"\begin{table*}[t]", r"\begin{table*}[!tb]"))
    os.makedirs(OUT, exist_ok=True)
    open(os.path.join(OUT, name), "w").write(body)
    print("wrote", name)


def boot(ds, a, b):
    A, B = load("runs", ds, a), load("runs", ds, b)
    if not A or not B:
        return None
    d, lo, hi, _ = seed_pooled_bootstrap(A, B, y_of(ds), ds)
    return [d, lo, hi]


# ------------------------------------------------------------------ Table 1: main results across five test sets
def table_main():
    cols = []
    best = {}
    def val(m, where):
        if where in ("ham", "aptos", "cub"):
            v = N[where]["main"].get(m, {}).get(PRIM[where])
            return None if v is None else v[:2]
        v = EXT[where]["metrics"].get(m, {}).get("qwk")
        return None if v is None else v[:2]
    for where in ("ham", "aptos", "messidor", "idrid", "cub"):
        best[where] = max(val(m, where)[0] for m, _ in NAMES if val(m, where) is not None and m != "b0")
    rows = []
    for m, nm in NAMES:
        cells = []
        for where in ("ham", "aptos", "messidor", "idrid", "cub"):
            v = val(m, where)
            if v is None:
                cells.append("--"); continue
            pct = where == "cub"
            s = f"{fmt(v[0], pct)}" + (r"\,{\scriptsize$\pm$" + (f"{100*v[1]:.1f}" if pct else f"{v[1]:.3f}") + "}")
            cells.append(r"\textbf{" + s + "}" if abs(v[0] - best[where]) < 1e-12 else s)
        e = EFF["ham"][m]
        rows.append(f"{nm} & " + " & ".join(cells) + f" & {e['params']/1e6:.2f} & {e['flops']/1e6:.0f} \\\\")
        if m == "b4" or m == "rg":
            rows.append(r"\midrule")
    body = r"""\begin{table*}[t]
\centering
\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lccccc|cc}
\toprule
 & HAM10000 & APTOS-2019 & Messidor-2$^\dagger$ & IDRiD$^\dagger$ & CUB-200 & Params & FLOPs \\
Head & macro-AUC & QWK & QWK & QWK & top-1 (\%) & (M) & (M) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{Test performance of every head on frozen DINOv2-S tokens (mean$\pm$std over five seeds; best non-trivial head in bold). $^\dagger$External test sets evaluated with the APTOS-2019-trained heads, no retraining. Parameters and FLOPs are for HAM10000 (257 tokens); APTOS-2019 uses 577 tokens (\cref{tab:s-eff}). B2, B2F and B2D are matched to \method{} in parameters, FLOPs, and both, within 3\%.}
\label{tab:main}
\end{table*}
"""
    write("main_results.tex", body)


# ------------------------------------------------------------------ Table 2: hypothesis verdicts
def table_verdicts():
    H, A, C = N["ham"], N["aptos"], N["cub"]
    s1 = lambda ds: CR[ds]["calibrated"]["slotdx"]["adopt_gain"]
    ab = lambda d: d["analysis"]["slotdx"]["ablation"]["1"]["bh"]
    lmf = lambda d: d["analysis"]["slotdx"]["probe_lmf"]
    mk = lambda ok: r"\cmark" if ok else r"\xmark"
    h1 = {ds: N[ds]["h1"]["b4"] for ds in ("ham", "aptos", "cub")}
    ext_h1 = {e: EXT[e]["h1"]["b4"] for e in ("messidor", "idrid")}
    ext_s = {e: EXT[e]["analysis"]["slotdx"] for e in ("messidor", "idrid")}
    row_h1 = [f"{mk(h1['ham'][1] > 0)} ${h1['ham'][0]:+.3f}$", f"{mk(h1['aptos'][1] > 0)} ${h1['aptos'][0]:+.3f}$",
              f"{mk(ext_h1['messidor'][1] > 0)} ${ext_h1['messidor'][0]:+.3f}$", f"{mk(ext_h1['idrid'][1] > 0)} ${ext_h1['idrid'][0]:+.3f}$",
              f"{mk(h1['cub'][1] > 0)} ${100 * h1['cub'][0]:+.2f}$ pts"]
    row_h2 = [f"{mk(False)} ${lmf(H)[0]:+.3f}$", f"{mk(False)} ${lmf(A)[0]:+.3f}$", "--", "--",
              f"{mk(False)} ${100 * CUBP['last_minus_first'][0]:+.2f}$ pts"]
    row_h3 = [f"{mk(True)} ${s1(d)[0]:.2f}$" for d in ("ham", "aptos", "messidor", "idrid", "cub")]
    row_h4 = [f"{mk(True)} {ab(H)[0]:.1f}/56", f"{mk(False)} {ab(A)[0]:.1f}/40",
              f"{mk(True)} {ext_s['messidor']['h4_bh'][0]:.1f}/40", f"{mk(True)} {ext_s['idrid']['h4_bh'][0]:.1f}/40",
              f"{mk(False)} {ab(C)[0]:.1f}/1600"]
    rows = [("H1 utility: $T{=}3$ minus $T{=}1$", row_h1), ("H2 sufficiency: probe last$-$first", row_h2),
            ("H3 causal use: donor adoption$-$chance", row_h3), ("H4 slot necessity: FDR cells", row_h4)]
    body = r"""\begin{table*}[t]
\centering
\small
\setlength{\tabcolsep}{5pt}
\begin{tabular}{lccccc}
\toprule
Pre-declared hypothesis & HAM10000 & APTOS-2019 & Messidor-2 & IDRiD & CUB-200 \\
\midrule
""" + "\n".join(f"{n} & " + " & ".join(r) + r" \\" for n, r in rows) + r"""
\bottomrule
\end{tabular}
\caption{Verdicts of the four pre-declared hypotheses (\cref{sec:framework}) for \method{} ($T{=}3$), five seeds. \cmark{} means the pre-declared rule is met (95\% interval excludes zero in the stated direction, resampling test images; for H4, cells surviving Benjamini--Hochberg at $q{=}0.05$). H1 is measured in the primary metric (macro-AUC, QWK, top-1 accuracy). H3 is donor adoption above imbalance-aware chance (\cref{sec:framework}). Messidor-2 and IDRiD are external test sets for the APTOS-2019 models; the probe test (H2) needs a training split and is not run on them. On APTOS-2019 the 366-image test set leaves H4 underpowered; the five-fold cross-validation gives $""" + f"{CV['summary']['1']['sig_bh'][0]:.1f}\\pm{CV['summary']['1']['sig_bh'][1]:.1f}" + r"""$/40 per fold (\cref{sec:s-h4}).}
\label{tab:verdicts}
\end{table*}
"""
    write("verdicts.tex", body)


# ------------------------------------------------------------------ Table 3: evidence vs iteration (zoom)
def table_zoom():
    comps = [("New evidence helps one read", "b4_zsame", "b4_zglobal", "b4_za_same", "b4_f_v4_div0"),
             ("New evidence helps three reads", "slotdx_zoom", "slotdx_zglobal", "slotdx_za_zoom", "slotdx_f_v4_div0"),
             ("Sequential access vs one read of everything", "slotdx_zoom", "b4_zsame", "slotdx_za_zoom", "b4_za_same"),
             ("Three reads vs one read, same tokens", "slotdx_zsame", "b4_zsame", "slotdx_za_same", "b4_za_same")]
    rows = []
    for lab, a, b, a4, b4 in comps:
        cells = []
        for ds in ("ham", "aptos", "cub"):
            v = boot(ds, a, b)
            cells.append("--" if v is None else ci(v, scale=100 if ds == "cub" else 1))
        cells.append(ci(boot("cub", a4, b4), scale=100))
        rows.append(f"{lab} & " + " & ".join(cells) + r" \\")
    body = r"""\begin{table*}[t]
\centering
\small
\setlength{\tabcolsep}{6pt}
\begin{tabular}{lcccc}
\toprule
Comparison & HAM10000 & APTOS-2019 & CUB-200 (pts) & CUB-200, 4 views (pts) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{Evidence versus iteration. Step 1 reads the global tokens; ``new evidence'' adds four $2\times$-zoomed quadrants (1{,}024 / 2{,}304 extra tokens). Seed-pooled paired bootstrap, 95\% intervals, five seeds; bold intervals exclude zero. The first three data columns use one training view (no flip augmentation); the last uses the four flip views of the main results, with no diversity loss and the learning rate selected from $\{3{\cdot}10^{-4}, 10^{-3}\}$ on validation.}
\label{tab:zoom}
\end{table*}
"""
    write("zoom.tex", body)


# ------------------------------------------------------------------ Supplement tables
def table_s_full():
    out = []
    for ds, title in (("ham", "HAM10000"), ("aptos", "APTOS-2019"), ("cub", "CUB-200")):
        keys = {"ham": ["macro_auc", "bal_acc", "macro_f1", "acc", "mel_auc"], "aptos": ["qwk", "macro_auc", "bal_acc", "macro_f1", "acc"],
                "cub": ["acc", "bal_acc", "macro_f1"]}[ds]
        hdr = {"macro_auc": "Macro-AUC", "bal_acc": "Bal. acc.", "macro_f1": "Macro-F1", "acc": "Acc.", "mel_auc": "Mel. AUC", "qwk": "QWK"}
        rows = []
        for m, nm in NAMES:
            r = N[ds]["main"].get(m)
            if not r:
                continue
            rows.append(f"{nm} & " + " & ".join(f"{r[k][0]:.3f}\\,{{\\scriptsize$\\pm${r[k][1]:.3f}}}" for k in keys) +
                        f" & {EFF[ds][m]['flops']/1e6:.0f} \\\\")
        out.append(r"""\begin{table*}[t]
\centering
\small
\setlength{\tabcolsep}{5pt}
\begin{tabular}{l""" + "c" * (len(keys) + 1) + r"""}
\toprule
Head & """ + " & ".join(hdr[k] for k in keys) + r""" & FLOPs (M) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{""" + title + r""": all metrics, mean$\pm$std over five seeds.}
\label{tab:s-full-""" + ds + r"""}
\end{table*}
""")
    write("s_full.tex", "\n".join(out))


def seed_diffs(ds, a, b, scale):
    A, B = load("runs", ds, a), load("runs", ds, b)
    y = y_of(ds)
    k = min(len(A), len(B))
    return scale * np.array([primary(A[i]["probs"], y, ds) - primary(B[i]["probs"], y, ds) for i in range(k)])


def table_s_h1():
    order = [("b4", "B4 ($T{=}1$)"), ("b3", "B3"), ("b2f", "B2F"), ("b2d", "B2D"), ("b2", "B2"), ("ap", "AP"), ("b1", "B1"), ("sa", "SA"), ("rg", "RG")]
    rows = []
    for m, nm in order:
        cells = [ci(N[ds]["h1"][m], scale=100 if ds == "cub" else 1) if m in N[ds]["h1"] else "--" for ds in ("ham", "aptos", "cub")]
        cells += [ci(EXT[e]["h1"][m]) if m in EXT[e]["h1"] else "--" for e in ("messidor", "idrid")]
        rows.append(f"{nm} & " + " & ".join(cells) + r" \\")
    write("s_h1.tex", r"""\begin{table*}[t]
\centering
\scriptsize
\begin{tabular}{lccccc}
\toprule
\method{} minus & HAM10000 & APTOS-2019 & CUB-200 (pts) & Messidor-2 & IDRiD \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{Primary-metric difference between \method{} ($T{=}3$) and every control, seed-pooled paired bootstrap (1{,}000 test resamples, five seeds); bold intervals exclude zero. Intervals resample test images only and are not corrected for multiple comparisons.}
\label{tab:s-h1}
\end{table*}
""")
    rows = []
    for m, nm in (("b4", "B4 ($T{=}1$)"), ("b2f", "B2F"), ("b2d", "B2D")):
        cells, seeds = [], []
        for ds in ("ham", "aptos", "cub"):
            sc = 100 if ds == "cub" else 1
            cells.append(ci(N[ds]["h1"][m], scale=sc))
            d = seed_diffs(ds, "slotdx", m, sc)
            p = 2 if ds == "cub" else 3
            seeds.append(f"${d.mean():+.{p}f}\\pm{d.std(ddof=1):.{p}f}$ ({int((d > 0).sum())}/{len(d)})")
        rows.append(f"{nm} & " + " & ".join(cells) + r" \\")
        rows.append(r"\quad per seed & " + " & ".join(seeds) + r" \\")
    write("h1.tex", r"""\begin{table}[t]
\centering
\scriptsize
\setlength{\tabcolsep}{2pt}
\begin{tabular}{lccc}
\toprule
\method{} minus & HAM10000 & APTOS-2019 & CUB-200 (pts) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{Primary-metric difference from the single-step and compute-matched heads. First line: seed-pooled paired bootstrap over test images (bold excludes zero), not corrected for multiple comparisons. Second line: mean$\pm$std over the five training seeds, with the number of seeds in which \method{} is higher. All comparisons, including the external sets, are in \cref{tab:s-h1}.}
\label{tab:h1}
\end{table}
""")


def table_s_use_utility():
    rows = []
    for ds, title in (("ham", "HAM10000"), ("aptos", "APTOS-2019"), ("cub", "CUB-200")):
        for r in F[ds]["use_utility"]:
            cu = "--" if r["CU"] is None else f"{r['CU'][0]:.2f}"
            rows.append(f"{title} & {r['config']} & {cu} & {ci(r['UG'], scale=100 if ds == 'cub' else 1)} \\\\")
        rows.append(r"\midrule")
    write("s_use_utility.tex", r"""\begin{table}[t]
\centering
\scriptsize
\setlength{\tabcolsep}{2pt}
\begin{tabular}{llcc}
\toprule
Data & Configuration & CU & UG [95\% CI] \\
\midrule
""" + "\n".join(rows[:-1]) + r"""
\bottomrule
\end{tabular}
\caption{Causal Use (CU) and Utility Gain (UG) for every configuration (UG in the primary metric; CUB in accuracy points). Each configuration is compared with its matched one-step model trained identically. CU from seed 0--4 where available.}
\label{tab:s-uu}
\end{table}
""")


def table_s_mechanism():
    rows = []
    for ds, title in (("ham", "HAM10000"), ("aptos", "APTOS-2019"), ("cub", "CUB-200")):
        for m, nm in (("slotdx", r"\method"), ("b3", "B3"), ("rg", "RG"), ("sa", "SA")):
            d = MECH[ds]["dynamics"].get(m)
            if not d:
                continue
            ch = d["single_step_image_swap_change"]
            ag = d["readout_agree_with_final"]
            gc = d["glimpse_change"]
            frd = ch[0] / sum(ch)
            rows.append(f"{title} & {nm} & " + " / ".join(f"{100*x:.0f}" for x in ch) + f" & {frd:.2f} & " +
                        " / ".join(f"{100*x:.0f}" for x in ag) + " & " + " / ".join("--" if x is None else f"{x:.2f}" for x in gc[1:]) + r" \\")
        rows.append(r"\midrule")
    write("s_mechanism.tex", r"""\begin{table}[t]
\centering
\scriptsize
\setlength{\tabcolsep}{2pt}
\begin{tabular}{llccccc}
\toprule
Data & Head & Image-swap change (\%) & FRD & Readout agree (\%) & Glimpse $\Delta$ \\
 & & step 1 / 2 / 3 & & step 1 / 2 / 3 & step 2 / 3 \\
\midrule
""" + "\n".join(rows[:-1]) + r"""
\bottomrule
\end{tabular}
\caption{Per-step dynamics (mean of five seeds). Image-swap change: share of predictions that change when only that step reads a different-class image. FRD: first-read dominance (share attributable to step 1). Readout agree: intermediate readout equals the final prediction. Glimpse $\Delta$: $1-\cos$ between consecutive glimpse maps.}
\label{tab:s-mech}
\end{table}
""")


def table_s_probes():
    rows = []
    for ds, title in (("ham", "HAM10000"), ("aptos", "APTOS-2019")):
        for m, nm in (("slotdx", r"\method"), ("b3", "B3"), ("rg", "RG"), ("sa", "SA")):
            a = N[ds]["analysis"].get(m)
            if not a or "probe_per_step" not in a:
                continue
            rows.append(f"{title} & {nm} & " + " / ".join(f"{x:.3f}" for x in a["probe_per_step"]) +
                        f" & ${a['probe_lmf'][0]:+.3f}\\pm{a['probe_lmf'][1]:.3f}$ & {a['probe_lmf_ci_excl0']}/5 & " +
                        " / ".join(f"{x:.3f}" for x in a["untrained_per_step"]) + f" & {a['backbone_floor'][0]:.3f} & {a['shuffled_null'][0]:.2f} \\\\")
    rows.append(r"\midrule")
    rows.append(f"CUB-200 (acc.) & \\method & " + " / ".join(f"{x:.3f}" for x in CUBP["per_step"]) +
                f" & ${CUBP['last_minus_first'][0]:+.3f}\\pm{CUBP['last_minus_first'][1]:.3f}$ & -- & -- & -- & -- \\\\")
    hp = " & ".join(f"{PH[d]['b2f'][0]:.3f}/{PH[d]['b2d'][0]:.3f}/{PH[d]['ap'][0]:.3f}" for d in ("ham", "aptos"))
    write("s_probes.tex", r"""\begin{table*}[t]
\centering
\scriptsize
\begin{tabular}{llccccccc}
\toprule
Data & Head & Probe by step & Last$-$first & CI excl.\ 0 & Untrained network & Backbone probe & Shuffled null \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{Linear-probe sufficiency (L2 logistic regression, penalty chosen on validation; macro-AUC unless noted; five seeds). ``Untrained network'' applies the same probe to a randomly initialised copy of the head. For comparison, probes on the classifier input of B2F/B2D/AP reach """ + hp.replace(" & ", " (HAM10000) and ") + r""" (APTOS-2019).}
\label{tab:s-probes}
\end{table*}
""")


def table_s_ablations():
    ab = [("full", "Full step block"), ("nograph", "No concept graph"), ("noglimpse", "No glimpse re-query"), ("nocomp", "No competitive norm."),
          ("nograph_noglimpse", "No graph, no glimpse"), ("rqg", "Order read$\\to$glimpse$\\to$graph"), ("K4", "$K{=}4$"), ("K12", "$K{=}12$"),
          ("T2", "$T{=}2$"), ("T4", "$T{=}4$"), ("T6", "$T{=}6$"), ("nodiv", "No diversity loss")]
    rows = []
    for k, nm in ab:
        cells = []
        for ds in ("ham", "aptos"):
            v = N[ds]["variants"].get(k)
            if not v:
                cells += ["--", "--"]; continue
            cells += [f"{v['primary'][0]:.3f} ({v['primary'][2]})", "--" if v.get("adopt_t1") is None else f"{v['adopt_t1']:.2f}"]
        rows.append(f"{nm} & " + " & ".join(cells) + r" \\")
    write("s_ablations.tex", r"""\begin{table}[t]
\centering
\scriptsize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lcccc}
\toprule
 & \multicolumn{2}{c}{HAM10000} & \multicolumn{2}{c}{APTOS-2019} \\
Variant & AUC (seeds) & Adopt. & QWK (seeds) & Adopt. \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{Component and architectural ablations (primary metric, number of seeds in brackets; swap adoption above $1/C$ at the last $t^\star$, seed 0). Seed standard deviation of the full model is $\approx$0.002 (HAM10000) and $\approx$0.012 (APTOS-2019).}
\label{tab:s-ablations}
\end{table}
""")


def table_s_training():
    """Interventions on training: pre-registered fixes, per-step supervision recipe, unfrozen backbone, CUB factor test."""
    rows = []
    for ds in ("ham", "aptos"):
        sel = json.load(open(f"runs/{ds}/selected_fix.json"))
        for lab, a, b in (("State dropout ($T{=}3$ vs $T{=}1$)", sel["slotdx_sd"], "b4"), ("Token dropout ($T{=}3$ vs $T{=}1$ + same)", sel["slotdx_tk"], sel["b4_tk"]),
                          ("Per-step supervision recipe", "slotdx_A", "b4_A"), ("Unfrozen last 2 blocks", "slotdx_unfrozen", "b4_unfrozen"),
                          ("Unfrozen, \\method{} vs B2D", "slotdx_unfrozen", "b2d_unfrozen")):
            v = boot(ds, a, b)
            rows.append(f"{'HAM10000' if ds == 'ham' else 'APTOS-2019'} & {lab} & {'--' if v is None else ci(v)} \\\\")
        rows.append(r"\midrule")
    for lab, a, b in (("4 flip views, $\\lambda_{div}{=}0.1$ (standard)", "slotdx", "b4"), ("4 flip views, $\\lambda_{div}{=}0$", "slotdx_f_v4_div0", "b4_f_v4_div0"),
                      ("1 view, $\\lambda_{div}{=}0.1$", "slotdx_f_v1_divsel", "b4_f_v1_divsel"), ("1 view, $\\lambda_{div}{=}0$", "slotdx_zglobal", "b4_zglobal"),
                      ("Unfrozen last 2 blocks", "slotdx_unfrozen", "b4_unfrozen"), ("Unfrozen, \\method{} vs B2D", "slotdx_unfrozen", "b2d_unfrozen")):
        v = boot("cub", a, b)
        rows.append(f"CUB-200 & {lab} & {'--' if v is None else ci(v, scale=100)} \\\\")
    write("training.tex", r"""\begin{table}[t]
\centering
\scriptsize
\setlength{\tabcolsep}{2pt}
\begin{tabular}{llc}
\toprule
Data & Intervention & $T{=}3$ minus $T{=}1$ [95\% CI] \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{Can training make iteration useful? Each row compares the three-step head with a one-step head trained identically (primary metric; CUB in accuracy points). Fixes were pre-declared with selection on validation only; the unfrozen control fine-tunes the last two DINOv2 blocks (five seeds); per-step supervision adds balanced softmax, label smoothing, EMA and flip TTA (three seeds; on HAM10000, accuracy $+1.2$ and balanced accuracy $-1.2$ points). The CUB row with one view and $\lambda_{div}{=}0$ uses the same runs as ``Global tokens'' in \cref{tab:s-uu}.}
\label{tab:training}
\end{table}
""")


def table_s_eff():
    rows = []
    for m, nm in NAMES:
        rows.append(f"{nm} & " + " & ".join(f"{EFF[d][m]['params']/1e6:.2f} & {EFF[d][m]['flops']/1e6:.0f} & {EFF[d][m]['head_ms']:.2f}" for d in ("ham", "aptos")) + r" \\")
    write("s_eff.tex", r"""\begin{table}[t]
\centering
\scriptsize
\setlength{\tabcolsep}{2pt}
\begin{tabular}{lcccccc}
\toprule
 & \multicolumn{3}{c}{HAM10000 / CUB (257 tok.)} & \multicolumn{3}{c}{APTOS-2019 (577 tok.)} \\
Head & Params & FLOPs & ms & Params & FLOPs & ms \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{Head size and batch-1 fp16 latency on cached tokens (RTX 4080 SUPER).}
\label{tab:s-eff}
\end{table}
""")


def table_s_checks():
    e = EXTRAS
    hh = lambda d, k: np.mean([x[k] for x in e[d]["slot_health"]])
    sc = {d: MECH[d]["shortcut"] for d in ("ham", "aptos", "cub")}
    rows = [
        r"Slot health & glimpse overlap / state cosine / dead slots & " + f"{hh('ham','glimpse_overlap_mean'):.2f} / {hh('ham','state_cosine_mean'):.2f} / {hh('ham','dead_slots'):.1f}" +
        f" & {hh('aptos','glimpse_overlap_mean'):.2f} / {hh('aptos','state_cosine_mean'):.2f} / {hh('aptos','dead_slots'):.1f}" + r" \\",
        r"Cross-seed slot alignment & Hungarian-matched glimpse correlation & " + f"{e['ham']['cross_seed_slot_alignment']['mean_matched_corr']:.2f} & {e['aptos']['cross_seed_slot_alignment']['mean_matched_corr']:.2f}" + r" \\",
        r"Shortcut (test-time) & \method{} full / no border / border only & " + " / ".join(f"{sc['ham']['slotdx'][k][0]:.3f}" for k in ("full", "no_border", "border_only")) +
        " & " + " / ".join(f"{sc['aptos']['slotdx'][k][0]:.3f}" for k in ("full", "no_border", "border_only")) + r" \\",
        r"Shortcut (probe) & border ring / centre (/ lesion / non-lesion) & " + " / ".join(f"{e['ham']['shortcut_probe_macro_auc'][k]:.3f}" for k in ("border_ring", "center", "lesion_tokens", "non_lesion_tokens")) +
        " & " + " / ".join(f"{e['aptos']['shortcut_probe_macro_auc'][k]:.3f}" for k in ("border_ring", "center")) + r" \\",
        r"Lesion mask & glimpse mass in lesion: donor swap $-$ Gaussian swap & " + f"${e['ham']['lesion_swap']['diff_minus_gauss'][0]:+.3f}\\pm{e['ham']['lesion_swap']['diff_minus_gauss'][1]:.3f}$ & --" + r" \\",
        r"Clinical & HAM: mel.\ FNR at EER (\method{}/B2F/B4); APTOS: grade 2--3 acc. & " +
        " / ".join(f"{e['ham']['clinical'][m]['mel_fnr_at_eer'][0]:.3f}" for m in ("slotdx", "b2f", "b4")) + " & " +
        " / ".join(f"{e['aptos']['clinical'][m]['acc_grades_2_3'][0]:.3f}" for m in ("slotdx", "b2f", "b4")) + r" \\",
    ]
    write("checks.tex", r"""\begin{table*}[t]
\centering
\scriptsize
\begin{tabular}{llcc}
\toprule
Check & Quantity & HAM10000 & APTOS-2019 \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{Robustness checks (five seeds). The HAM10000 shortcut check removes or keeps only the outer two-patch ring at test time; heads have no positional encoding, so this is well defined for all of them. Lesion masks are the official HAM10000 segmentations~\cite{tschandl2020human}.}
\label{tab:checks}
\end{table*}
""")


def table_s_external():
    rows = []
    for e, title in (("messidor", "Messidor-2"), ("idrid", "IDRiD")):
        for m, nm in (("slotdx", r"\method"), ("b3", "B3"), ("rg", "RG"), ("sa", "SA")):
            a = EXT[e]["analysis"].get(m)
            if not a:
                continue
            h4 = f"{a['h4_bh'][0]:.1f}$\\pm${a['h4_bh'][1]:.1f}" if "h4_bh" in a else "--"
            c = CR[e]["calibrated"][m]
            rows.append(f"{title} (n={EXT[e]['n']}) & {nm} & ${c['adopt_gain'][0]:.2f}\\pm{c['adopt_gain'][1]:.2f}$ & ${c['bal_gain'][0]:.2f}\\pm{c['bal_gain'][1]:.2f}$ & ${c['gauss'] - c['gauss_unused']:+.2f}$ & {h4} \\\\")
    cv = CV["summary"]
    rows.append(r"\midrule")
    rows.append(f"APTOS-2019 5-fold CV (n=3{{,}}296) & \\method & -- & -- & -- & {cv['1']['sig_bh'][0]:.1f}$\\pm${cv['1']['sig_bh'][1]:.1f} \\\\")
    write("external.tex", r"""\begin{table}[t]
\centering
\scriptsize
\setlength{\tabcolsep}{2pt}
\begin{tabular}{llcccc}
\toprule
Test set & Head & Adoption & Balanced donors & Gauss.\ null & H4 (FDR/40) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{Causal tests on external data (APTOS-2019-trained heads, $t^\star{=}1$, five seeds) and the APTOS-2019 cross-validated slot ablation (per fold, mean$\pm$std over five folds). Adoption is above imbalance-aware chance; balanced donors draw the donor class uniformly first. The effect is weak on Messidor-2 and the Gaussian null stays at chance.}
\label{tab:external}
\end{table}
""")
    rows = []


def main():
    table_main(); table_verdicts(); table_zoom()
    table_s_full(); table_s_h1(); table_s_use_utility(); table_s_mechanism(); table_s_probes()
    table_s_ablations(); table_s_training(); table_s_eff(); table_s_checks(); table_s_external()


if __name__ == "__main__":
    main()
