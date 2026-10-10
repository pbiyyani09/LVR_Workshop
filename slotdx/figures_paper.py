"""Paper figures that are not produced elsewhere: Use x Utility plane and the per-step mechanism figure.

python -m slotdx.figures_paper   -> paper_tex/figs/fig_use_utility.pdf, fig_mechanism.pdf (+ copies of other figures)
"""
import json
import re
import os
import shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "paper_tex/figs"
plt.rcParams.update({"font.size": 7.5, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False})
DSN = {"ham": "HAM10000", "aptos": "APTOS-2019", "cub": "CUB-200"}
MK = {"ham": "o", "aptos": "s", "cub": "^"}


def use_utility():
    F = json.load(open("paper/framework.json"))
    fig, ax = plt.subplots(figsize=(3.35, 2.55))
    for ds in ("ham", "aptos", "cub"):
        for r in F[ds]["use_utility"]:
            if r["CU"] is None:
                continue
            scale = 100  # points of the primary metric (macro-AUC, QWK or accuracy) x 100
            u, lo, hi = (np.array(r["UG"]) * scale).tolist()
            col = "#c0392b" if lo > 0 else ("#2c5d8a" if hi < 0 else "#8a8a8a")
            ax.errorbar(r["CU"][0], u, yerr=[[u - lo], [hi - u]], fmt=MK[ds], color=col, ms=4.2, capsize=1.5, lw=0.8,
                        mfc=col if ds != "aptos" else "white")
            if r["run"] == "slotdx":
                ax.annotate(DSN[ds], (r["CU"][0], u), fontsize=5.5, xytext=(4, 2), textcoords="offset points")
    ax.axhline(0, color="k", lw=0.6)
    ax.axhspan(-5, 0, color="#2c5d8a", alpha=0.04, lw=0)
    ax.axhspan(0, 2, color="#c0392b", alpha=0.04, lw=0)
    ax.set_xlabel("Causal Use (CU)")
    ax.set_ylabel("Utility Gain (UG, points)")
    for ds in ("ham", "aptos", "cub"):
        ax.plot([], [], MK[ds], color="#555", mfc="#555" if ds != "aptos" else "white", label=DSN[ds], ms=4)
    ax.plot([], [], "s", color="#c0392b", label="UG > 0 (95% CI)", ms=4)
    ax.plot([], [], "s", color="#2c5d8a", label="UG < 0 (95% CI)", ms=4)
    ax.legend(fontsize=5.5, frameon=False, loc="lower left", ncol=2)
    ax.set_xlim(0.45, 0.92)
    fig.tight_layout(pad=0.3)
    fig.savefig(f"{OUT}/fig_use_utility.pdf")
    plt.close(fig)


def mechanism():
    M = {d: json.load(open(f"runs/{d}/mechanism.json"))["dynamics"] for d in ("ham", "aptos", "cub")}
    fig, ax = plt.subplots(1, 3, figsize=(6.9, 1.75), sharey=True)
    heads = [("slotdx", "SlotDx", "#c0392b"), ("b3", "B3 (untied)", "#e59866"), ("rg", "RG", "#2a9d8f"), ("sa", "Slot Attention", "#7b5ea7")]
    w = 0.2
    for k, ds in enumerate(("ham", "aptos", "cub")):
        for i, (m, nm, col) in enumerate(heads):
            v = 100 * np.array(M[ds][m]["single_step_image_swap_change"])
            ax[k].bar(np.arange(3) + (i - 1.5) * w, v, w, color=col, label=nm if k == 0 else None)
        ax[k].set_xticks(range(3), ["step 1", "step 2", "step 3"])
        ax[k].set_title(DSN[ds], fontsize=7.5)
    ax[0].set_ylabel("pred. change (%)")
    ax[0].legend(fontsize=5.5, frameon=False, loc="upper right")
    fig.tight_layout(pad=0.3)
    fig.savefig(f"{OUT}/fig_mechanism.pdf")
    plt.close(fig)


def side_by_side(srcs, dst, gap=40):
    """Paste PNG panels next to each other at a common height (Fig. 6 and Fig. S1)."""
    from PIL import Image
    ims = [Image.open(p) for p in srcs]
    h = max(i.height for i in ims)
    ims = [i.resize((int(i.width * h / i.height), h)) for i in ims]
    out = Image.new("RGB", (sum(i.width for i in ims) + gap * (len(ims) - 1), h), "white")
    x = 0
    for i in ims:
        out.paste(i, (x, 0)); x += i.width + gap
    out.save(os.path.join(OUT, dst))


def copies():
    for src, dst in [("paper/figs/fig2_state_swap.pdf", "fig_state_swap.pdf"), ("paper/figs/fig3_probes.pdf", "fig_probes.pdf"),
                     ("paper/figs/figS1_h1.pdf", "fig_h1_forest.pdf")]:
        shutil.copy(src, os.path.join(OUT, dst))
    for ds in ("ham", "aptos", "cub"):
        for kind in ("traj", "swap", "slots", "fail"):
            p = f"paper/figs/qual_{ds}_{kind}.png"
            if os.path.exists(p):
                shutil.copy(p, os.path.join(OUT, f"qual_{ds}_{kind}.png"))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    use_utility(); mechanism(); copies()
    side_by_side(["paper/figs/qual_ham_swap.png", "paper/figs/qual_cub_swap.png"], "fig_qual_swap.png")
    side_by_side(["paper/figs/qual_ham_fail.png", "paper/figs/qual_aptos_fail.png"], "fig_failures.png", gap=50)
    used = set(re.findall(r"includegraphics(?:\[[^]]*\])?\{([^}]+)\}", open("paper_tex/main.tex").read()))
    for f in os.listdir(OUT):  # keep only figures the paper uses
        if f not in used:
            os.remove(os.path.join(OUT, f))
    print("figures written")
