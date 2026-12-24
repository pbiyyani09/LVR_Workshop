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
ARCH_IMAGE = os.path.expanduser("~/Datasets/lvr/ham/HAM10000_images_part_1/ISIC_0024306.jpg")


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
            if r["run"] in ("slotdx", "sa"):
                off = {"ham": (-8, -11), "aptos": (6, 5), "cub": (-40, -10)}[ds] if r["run"] == "sa" else (4, 2)
                ax.annotate(DSN[ds] if r["run"] == "slotdx" else f"SA, {DSN[ds]}", (r["CU"][0], u), fontsize=5.5, xytext=off, textcoords="offset points")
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
    ax.set_xlim(0.2, 0.92)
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


def arch(input_image):
    """Figure 2 as a vector drawing; coordinates are in a 760 x 353 canvas with y pointing down."""
    from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, FancyArrowPatch, Polygon
    from PIL import Image, ImageOps
    with plt.rc_context({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "pdf.fonttype": 42}):
        fig = plt.figure(figsize=(7.0, 353 / 760 * 7.0))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, 760); ax.set_ylim(353, 0); ax.axis("off")
        DK, BL, TEAL, PUR, RED, OR = "#222222", "#3f6fa3", "#1f8f80", "#6a4fa3", "#d9483b", "#f0a33c"
        LB, DB = "#b9cfe4", "#3f6a96"

        def box(x0, y0, x1, y1, fc, ec, lw=0.9, ls="-", r=5, z=2):
            ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))

        def txt(x, y, t, size=6.6, ha="center", color=DK, **kw):
            ax.text(x, y, t, fontsize=size, ha=ha, va="center", color=color, zorder=6, **kw)

        def arrow(a, b, color=DK, lw=1.0, ls="-", rad=0, ms=7):
            ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw, ls=ls, shrinkA=0, shrinkB=0,
                                         connectionstyle=f"arc3,rad={rad}", zorder=5))

        def line(xs, ys, color=DK, lw=1.0, ls="-"):
            ax.plot(xs, ys, color=color, lw=lw, ls=ls, zorder=4, solid_capstyle="butt")

        def vstack(x, y0, y1, n, fc, w=11):
            h = (y1 - y0) / n
            for i in range(n):
                ax.add_patch(Rectangle((x, y0 + i * h), w, h, fc=fc, ec="#444444", lw=0.35, zorder=5))

        def hstack(x, y, n, fc, w=8, h=9, cross=None):
            for i in range(n):
                ax.add_patch(Rectangle((x + i * w, y), w, h, fc="white" if i == cross else fc, ec="#444444", lw=0.3, zorder=5))
            if cross is not None:
                ax.plot([x + cross * w, x + (cross + 1) * w], [y + h, y], color="#444444", lw=0.6, zorder=6)

        def snow(x, y, r=4.2, color="#5b95c9"):
            for a in (0, 60, 120):
                c, s_ = r * np.cos(np.radians(a)), r * np.sin(np.radians(a))
                line([x - c, x + c], [y - s_, y + s_], color=color, lw=0.8)

        def tri(x, y, r=4, color=RED):
            ax.add_patch(Polygon([(x - r, y + r * 0.8), (x + r, y + r * 0.8), (x, y - r * 0.9)], fc=color, ec="none", zorder=6))

        # legend and settings
        for x, c, t in ((6, LB, "backbone tokens"), (84, DB, "projected tokens"), (170, OR, "slot vectors")):
            ax.add_patch(Rectangle((x, 8), 9, 9, fc=c, ec="#444444", lw=0.35)); txt(x + 13, 12.5, t, ha="left", size=6.2)
        snow(10.5, 29); txt(19, 29, "frozen", ha="left", size=6.2)
        tri(88.5, 29); txt(97, 29, "trained", ha="left", size=6.2)
        for y, t in ((50, "HAM10000: 224 px, 257 tokens, 7 classes"), (63, "APTOS-2019: 336 px, 577 tokens, 5 grades"), (76, r"default $K=8$, $T=3$, $D=256$")):
            txt(6, y, t, ha="left", size=6.2)
        # input to projected tokens
        im = ImageOps.fit(Image.open(input_image).convert("RGB"), (240, 240))
        ax.imshow(np.asarray(im), extent=(5, 62, 178, 121), zorder=3, interpolation="bilinear", aspect="auto")
        ax.set_xlim(0, 760); ax.set_ylim(353, 0)
        txt(33.5, 188, "Input image", size=6.4); txt(36, 198, "dermoscopy / fundus", size=5.6)
        box(80, 112, 150, 180, "#dce9f5", "#5b95c9", lw=1.0, r=7)
        txt(115, 130, r"DINOv2-S", size=7.4, fontweight="bold"); txt(115, 144, "backbone", size=6.4); snow(115, 162, r=6)
        arrow((62, 146), (80, 146)); arrow((150, 146), (163, 146))
        vstack(164, 120, 172, 5, LB); txt(169.5, 111, r"$X$", size=7.5)
        arrow((175, 146), (190, 146))
        box(190, 128, 232, 166, "#fdeee0", "#e0703c", r=5); txt(211, 141, "Linear", size=6.6); txt(211, 153, "proj.", size=6.6)
        arrow((232, 146), (247, 146))
        vstack(248, 120, 172, 5, DB); txt(253.5, 110, r"$X^{\prime}$", size=7.5)
        # iterative block
        box(279, 40, 632, 208, "#f2f2f1", "#555555", lw=1.0, r=7, z=1)
        txt(455, 52, r"Iterative step block  (shared weights, $\times T$)", size=7.8, fontweight="bold"); tri(618, 52)
        txt(226, 92, r"learned $S_0$", size=6.4); arrow((254, 92), (284, 92), ms=6, lw=0.8)
        vstack(285, 76, 166, 8, OR); txt(290.5, 67, r"$S_{t-1}$", size=7.2)
        for x0, x1, a, b, c, d in ((312, 400, "(1) Competitive", "read", "softmax over slots", "GRU + MLP"),
                                   (418, 510, "(2) Concept", "graph", r"slot $\leftrightarrow$ slot attn.", r"+ learned bias $B$"),
                                   (527, 620, "(3) Glimpse", "re-query", "softmax over tokens", "residual + MLP")):
            box(x0, 81, x1, 195, "white", "#e0703c", lw=1.0, r=4)
            m = (x0 + x1) / 2
            txt(m, 93, a, size=7.2, fontweight="bold"); txt(m, 105, b, size=7.2, fontweight="bold")
            txt(m, 172, c, size=5.9); txt(m, 183, d, size=5.9)
        arrow((296, 131), (312, 131))
        for x0, x1, t in ((400, 418, r"$S^{a}$"), (510, 527, r"$S^{b}$")):
            arrow((x0, 138), (x1, 138)); txt((x0 + x1) / 2, 128, t, size=7)
        # read icon: slots x tokens attention
        rng = np.random.default_rng(3)
        A = rng.random((5, 10)) ** 2.2
        ax.imshow(A, extent=(326, 386, 159, 122), cmap="Oranges", vmin=0, vmax=1.1, zorder=4, interpolation="nearest", aspect="auto")
        # graph icon
        th = np.radians(np.arange(0, 360, 60) + 30)
        px, py = 464 + 19 * np.cos(th), 140 + 17 * np.sin(th)
        for i in range(6):
            for j in range(i + 1, 6):
                if (i + j) % 2 or j - i == 1:
                    line([px[i], px[j]], [py[i], py[j]], color="#c98a3a", lw=0.5)
        for x, y in zip(px, py):
            ax.add_patch(Circle((x, y), 3.2, fc=OR, ec="#8a5a1a", lw=0.4, zorder=5))
        # glimpse icon
        ax.add_patch(Rectangle((551, 121), 46, 40, fc="#f4ece4", ec="#bbbbbb", lw=0.4, zorder=3))
        for x, y, r_, c in ((566, 136, 11, "#d9483b"), (579, 145, 12, "#3f8f80"), (582, 132, 8, "#6a4fa3"), (569, 149, 8, "#e0a030")):
            ax.add_patch(Circle((x, y), r_, fc=c, alpha=0.45, ec="none", zorder=4))
        arrow((620, 131), (643, 131))
        vstack(643, 80, 170, 8, OR); txt(648.5, 70, r"$S_{t}$", size=7.2)
        arrow((654, 140), (662, 140), ms=6)
        box(662, 120, 707, 160, "#fdeee0", "#e0703c", r=5); txt(684.5, 133, "Linear", size=6.6); txt(684.5, 146, "readout", size=6.6); 
        arrow((707, 140), (719, 140), ms=6)
        for i, h in enumerate((8, 12, 7, 42, 11, 16, 9)):
            ax.add_patch(Rectangle((721 + i * 5.2, 164 - h), 4.2, h, fc="#d9583b" if i == 3 else "#c4c4c4", ec="none", zorder=4))
        txt(735, 176, "class logits", size=6.2); txt(735, 188, r"$f(S_T)$", size=6.6)
        # recurrence and token routes
        line([648.5, 648.5, 293, 293], [62, 25, 25, 61], color="#555555", ls=(0, (3, 2)), lw=0.9)
        arrow((293, 56), (293, 61), color="#555555", ms=6)
        txt(470, 17, r"recurrence: $S_t$ is the next step's input, until $t=T$", size=6.4)
        line([253.5, 253.5, 580], [172, 226, 226], color=BL, lw=1.1)
        line([355, 355], [226, 200], color=BL, lw=1.1); arrow((355, 202), (355, 195), color=BL, ms=7)
        line([580, 580], [226, 200], color=BL, lw=1.1); arrow((580, 202), (580, 195), color=BL, ms=7)
        txt(377, 203, r"$k,v(X^{\prime})$", size=6.2, color=BL); txt(596, 203, r"$k(X^{\prime})$", size=6.2, color=BL)
        txt(465, 237, "image tokens (keys / values)", size=6.4, color=BL)
        # interventions
        box(8, 248, 748, 348, "#fbfbfa", "#999999", lw=0.8, ls=(0, (4, 3)), r=6, z=1)
        txt(290, 257, "Interventions on the latent state", size=7.8, fontweight="bold")
        box(20, 266, 255, 342, "#fbe6e3", RED, lw=1.0, r=4)
        txt(137, 279, r"State swap at $t^\star$ $\rightarrow$ H3", size=7.8, color=RED, fontweight="bold")
        hstack(30, 292, 8, OR, w=6.4); arrow((83, 296.5), (100, 296.5), color=RED, ms=6); hstack(102, 292, 8, OR, w=6.4)
        txt(180, 296.5, r"$\rightarrow$ pred $=j$?", size=6.8, ha="left")
        txt(55, 309, r"donor (class $j$)", size=6); txt(128, 309, r"into image of class $i$", size=6)
        txt(137, 328, "nulls: same-class, mean, Gaussian, mosaic", size=6.2)
        box(265, 266, 500, 342, "#ece7f4", PUR, lw=1.0, r=4)
        txt(382, 279, r"Slot ablation at $t^\star$ $\rightarrow$ H4", size=7.8, color=PUR, fontweight="bold")
        hstack(290, 292, 8, OR, w=8, cross=3); arrow((360, 296.5), (380, 296.5), color=PUR, ms=6)
        txt(388, 296.5, r"$\Delta$recall ($K\times C$)", size=6.8, ha="left"); txt(318, 309, r"$\bar{s}_k$", size=6.4)
        txt(382, 328, r"bootstrap CI + BH ($q=0.05$)", size=6.2)
        box(512, 266, 735, 342, "#e2f2ef", TEAL, lw=1.0, r=4)
        txt(623, 279, r"Linear probe, every $t$ $\rightarrow$ H2", size=7.8, color=TEAL, fontweight="bold")
        hstack(530, 292, 8, OR, w=6.4); arrow((583, 296.5), (598, 296.5), color=TEAL, ms=6)
        box(598, 289, 636, 304, "white", TEAL, lw=0.8, r=3); txt(617, 296.5, "probe", size=6.4)
        arrow((636, 296.5), (650, 296.5), color=TEAL, ms=6); txt(654, 296.5, r"AUC at $t$", size=6.8, ha="left")
        txt(623, 328, r"on the frozen state $S_t$", size=6.2)
        # intervention targets
        arrow((135, 266), (285, 165), color=RED, lw=0.9, ls=(0, (3, 2)), rad=-0.18)
        arrow((385, 266), (291, 168), color=PUR, lw=0.9, ls=(0, (3, 2)), rad=0.12)
        arrow((625, 266), (648, 172), color=TEAL, lw=0.9, ls=(0, (3, 2)), rad=0.15)
        fig.savefig(f"{OUT}/arch.pdf")
        plt.close(fig)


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
    arch(ARCH_IMAGE)
    side_by_side(["paper/figs/qual_ham_swap.png", "paper/figs/qual_cub_swap.png"], "fig_qual_swap.png")
    side_by_side(["paper/figs/qual_ham_fail.png", "paper/figs/qual_aptos_fail.png"], "fig_failures.png", gap=50)
    used = set(re.findall(r"includegraphics(?:\[[^]]*\])?\{([^}]+)\}", open("paper_tex/main.tex").read()))
    for f in os.listdir(OUT):  # keep only figures the paper uses
        if f not in used:
            os.remove(os.path.join(OUT, f))
    print("figures written")
