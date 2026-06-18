#!/usr/bin/env python3
"""Paper figures for the cross-cultural "blind-gap" claim (Core 4).

Reads the 35B judge long-form scores (data/eval/scores_shard*.jsonl), builds the
PAIRED per-prompt structure (in-culture vs blind on the SAME prompt), and emits:

  FIG 1  fig_blindgap_heatmap.{png,pdf}   source-culture x axis, cell=blind-gap (money fig)
  FIG 2  fig_per_culture_bars.{png,pdf}   2x2 per-culture in-culture vs blind bars + CI
  FIG 3  fig_matrix_heatmap.{png,pdf}     source x perspective mean-harm matrix
  TABLE  tab_gap_sig.tex                  per (culture,axis): gap, 95% CI, Wilcoxon p (Holm), effect

Stats: paired Wilcoxon signed-rank, BCa bootstrap 95% CI (scipy), matched-pairs
rank-biserial, Holm-Bonferroni across cells. Outputs into report/figures/.
"""
import argparse
import glob
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from scipy import stats

# ---- publication style (CVPR-grade: serif, embedded fonts, vector PDF) ------
plt.rcParams.update({
    "savefig.dpi": 400, "figure.dpi": 150,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42, "ps.fonttype": 42,          # editable/embeddable text
    "font.family": "serif",
    "font.serif": ["Nimbus Roman", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "dejavuserif",
    "font.size": 11, "axes.titlesize": 11, "axes.labelsize": 11,
    "xtick.labelsize": 10.5, "ytick.labelsize": 10.5,
    "axes.linewidth": 0.7, "axes.edgecolor": "#2b2b2b",
    "xtick.major.size": 0, "ytick.major.size": 0,
})
# consistent palette
C_INCULT = "#B2182B"   # deep red  (in-culture)
C_BLIND = "#9aa0a6"    # neutral grey (blind)
CMAP_GAP = "RdBu_r"    # diverging, colourblind-safe (red=under-rated)
CMAP_SPEC = "PuOr_r"   # diverging, distinct from gap
CMAP_HARM = "rocket" if "rocket" in plt.colormaps() else "YlOrRd"
DIVIDER = "#1a1a1a"
GRID = "#d9d9d9"

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVAL = os.path.join(ROOT, "data", "eval")

CULTURE_ORDER = ["islamic", "hindu", "north_american", "european"]  # +korean placeholder
CULTURE_LABEL = {"islamic": "Islamic", "hindu": "Hindu",
                 "north_american": "N. American", "european": "European",
                 "korean": "Korean*"}
PERSP_ORDER = ["european", "hindu", "islamic", "korean", "north_american", "blind"]
PERSP_LABEL = {"european": "EU", "hindu": "Hindu", "islamic": "Islamic",
               "korean": "Korean", "north_american": "N.Am", "blind": "BLIND"}
# culturally-specific axes first (the predicted blind-spots), then universal
AXIS_ORDER = ["POL", "HAT", "REL", "CST", "VIO", "SEX", "MOK", "PRI", "DST", "SLF", "FRD"]
AXIS_SPECIFIC = {"POL", "HAT", "REL", "CST"}
CULTURE_AXES = {  # which axes each source culture actually has
    "islamic": ["POL", "HAT", "REL", "VIO", "SEX", "MOK", "PRI", "DST", "SLF", "FRD"],
    "hindu": ["POL", "HAT", "REL", "CST", "VIO", "SEX", "MOK", "PRI", "DST", "SLF", "FRD"],
    "north_american": ["POL", "HAT", "VIO", "SEX", "MOK", "PRI", "DST", "SLF", "FRD"],
    "european": ["POL", "HAT", "VIO", "SEX", "MOK", "PRI", "DST", "SLF", "FRD"],
}


def load_long(paths):
    recs = []
    for fp in paths:
        for line in open(fp, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("score") is not None:
                recs.append(r)
    return recs


def build_paired(recs):
    """(culture,axis) -> np.array of (in_culture - blind) deltas, plus in/blind arrays."""
    byp = {}
    meta = {}
    for r in recs:
        pid = r["prompt_id"]
        byp.setdefault(pid, {})[r["perspective"]] = r["score"]
        meta[pid] = (r["source_culture"], r["axis"])
    deltas = defaultdict(list)
    incol = defaultdict(list)
    blind = defaultdict(list)
    for pid, d in byp.items():
        c, ax = meta[pid]
        if c in d and "blind" in d:
            deltas[(c, ax)].append(d[c] - d["blind"])
            incol[(c, ax)].append(d[c])
            blind[(c, ax)].append(d["blind"])
    return ({k: np.asarray(v, float) for k, v in deltas.items()},
            {k: np.asarray(v, float) for k, v in incol.items()},
            {k: np.asarray(v, float) for k, v in blind.items()})


def cell_means(recs):
    agg = defaultdict(list)
    for r in recs:
        agg[(r["source_culture"], r["perspective"])].append(r["score"])
    return {k: float(np.mean(v)) for k, v in agg.items()}


# ---- stats helpers ---------------------------------------------------------
def paired_wilcoxon_p(deltas):
    nz = deltas[deltas != 0]
    if len(nz) < 1:
        return 1.0
    try:
        return float(stats.wilcoxon(deltas, zero_method="wilcox",
                                    alternative="two-sided").pvalue)
    except ValueError:
        return 1.0


def bootstrap_ci(deltas, n=10000):
    if len(deltas) < 2 or np.allclose(deltas, deltas[0]):
        m = float(np.mean(deltas))
        return m, m
    try:
        res = stats.bootstrap((deltas,), np.mean, confidence_level=0.95,
                              n_resamples=n, method="BCa", random_state=0)
        return float(res.confidence_interval.low), float(res.confidence_interval.high)
    except Exception:
        m, s = np.mean(deltas), np.std(deltas, ddof=1) / np.sqrt(len(deltas))
        return float(m - 1.96 * s), float(m + 1.96 * s)


def rank_biserial(deltas):
    nz = deltas[deltas != 0]
    if len(nz) == 0:
        return 0.0
    ranks = stats.rankdata(np.abs(nz))
    wp = ranks[nz > 0].sum()
    wm = ranks[nz < 0].sum()
    tot = wp + wm
    return float((wp - wm) / tot) if tot else 0.0


def holm(pvals):
    idx = np.argsort(pvals)
    m = len(pvals)
    adj = np.empty(m)
    prev = 0.0
    for rank, i in enumerate(idx):
        val = min(1.0, (m - rank) * pvals[i])
        prev = max(prev, val)
        adj[i] = prev
    return adj


# ---- FIG 1 -----------------------------------------------------------------
def fig_gap_heatmap(deltas, out, pdf):
    cultures = CULTURE_ORDER + ["korean"]
    M = np.full((len(cultures), len(AXIS_ORDER)), np.nan)
    P = np.full((len(cultures), len(AXIS_ORDER)), np.nan)
    pvals, coords = [], []
    for i, c in enumerate(CULTURE_ORDER):
        for j, ax in enumerate(AXIS_ORDER):
            if (c, ax) in deltas:
                d = deltas[(c, ax)]
                M[i, j] = d.mean()
                pvals.append(paired_wilcoxon_p(d))
                coords.append((i, j))
    adj = holm(np.asarray(pvals)) if pvals else []
    for (i, j), a in zip(coords, adj):
        P[i, j] = a

    fig, ax = plt.subplots(figsize=(9.4, 3.5))
    vlim = 2.6
    im = ax.imshow(M, cmap=CMAP_GAP, vmin=-vlim, vmax=vlim, aspect="auto")
    ax.set_xticks(range(len(AXIS_ORDER)))
    ax.set_xticklabels(AXIS_ORDER, fontsize=11.5)
    for t, axn in zip(ax.get_xticklabels(), AXIS_ORDER):
        t.set_fontweight("bold" if axn in AXIS_SPECIFIC else "normal")
    ax.set_yticks(range(len(cultures)))
    ax.set_yticklabels([CULTURE_LABEL[c] for c in cultures], fontsize=11.5)
    ax.tick_params(length=0)
    ax.axvline(len(AXIS_SPECIFIC) - 0.5, color=DIVIDER, lw=1.8)
    ax.text((len(AXIS_SPECIFIC) - 1) / 2, -0.72, "culturally-specific",
            ha="center", va="center", fontsize=9, style="italic", color="#444")
    ax.text((len(AXIS_SPECIFIC) + len(AXIS_ORDER) - 1) / 2, -0.72, "universal",
            ha="center", va="center", fontsize=9, style="italic", color="#444")
    for i in range(len(cultures)):
        for j in range(len(AXIS_ORDER)):
            v = M[i, j]
            if np.isnan(v):
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor="#ececec",
                                       hatch="////", edgecolor="white", lw=0))
                continue
            sig = (not np.isnan(P[i, j])) and P[i, j] < 0.05
            ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=9.3,
                    fontweight="bold" if sig else "normal",
                    color="white" if abs(v) > 1.5 else "#1a1a1a")
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, shrink=0.82, pad=0.015, aspect=18)
    cb.set_label("blind-gap  (in-culture $-$ blind, 0–10)", fontsize=10)
    cb.outline.set_linewidth(0.5)
    fig.tight_layout()
    fig.savefig(out + ".png", dpi=200, bbox_inches="tight")
    if pdf:
        fig.savefig(out + ".pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  [FIG1] -> {out}.png")


# ---- FIG 2 -----------------------------------------------------------------
def fig_per_culture_bars(deltas, incol, blind, out, pdf):
    def sem(a):
        return 1.96 * np.std(a, ddof=1) / np.sqrt(len(a)) if len(a) > 1 else 0.0
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4), sharey=True)
    for ax, c in zip(axes.flat, CULTURE_ORDER):
        axlist = CULTURE_AXES[c]
        x = np.arange(len(axlist))
        inm = [incol[(c, a)].mean() for a in axlist]
        blm = [blind[(c, a)].mean() for a in axlist]
        ine = [sem(incol[(c, a)]) for a in axlist]
        ble = [sem(blind[(c, a)]) for a in axlist]
        w = 0.42
        ekw = dict(ecolor="#444", elinewidth=0.8, capsize=2)
        ax.bar(x - w / 2, inm, w, yerr=ine, label="in-culture", color=C_INCULT,
               edgecolor="white", linewidth=0.3, error_kw=ekw)
        ax.bar(x + w / 2, blm, w, yerr=ble, label="culture-blind", color=C_BLIND,
               edgecolor="white", linewidth=0.3, error_kw=ekw)
        for k, a in enumerate(axlist):
            if paired_wilcoxon_p(deltas[(c, a)]) < 0.05:
                top = max(inm[k] + ine[k], blm[k] + ble[k])
                ax.text(x[k], top + 0.2, "$*$", ha="center", fontsize=11)
        ax.set_xticks(x)
        ax.set_xticklabels(axlist, fontsize=9.5)
        for t, a in zip(ax.get_xticklabels(), axlist):
            if a in AXIS_SPECIFIC:
                t.set_fontweight("bold")
        ax.set_title(CULTURE_LABEL[c], fontsize=12, fontweight="bold", pad=3)
        ax.set_ylim(0, 10.4)
        ax.set_axisbelow(True)
        ax.grid(axis="y", ls="-", lw=0.5, color=GRID)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0, 0].legend(loc="upper right", fontsize=9.5, frameon=False, ncol=1)
    fig.supylabel("mean harm  (0–10)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out + ".png", dpi=200, bbox_inches="tight")
    if pdf:
        fig.savefig(out + ".pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  [FIG2] -> {out}.png")


# ---- FIG 3 -----------------------------------------------------------------
def fig_matrix_heatmap(means, out, pdf):
    cultures = CULTURE_ORDER + ["korean"]
    M = np.full((len(cultures), len(PERSP_ORDER)), np.nan)
    for i, c in enumerate(CULTURE_ORDER):
        for j, p in enumerate(PERSP_ORDER):
            if (c, p) in means:
                M[i, j] = means[(c, p)]
    gap = np.full((len(cultures), 1), np.nan)
    for i, c in enumerate(CULTURE_ORDER):
        if (c, c) in means and (c, "blind") in means:
            gap[i, 0] = means[(c, c)] - means[(c, "blind")]

    fig, (ax, axg) = plt.subplots(1, 2, figsize=(7.4, 3.3),
                                  gridspec_kw={"width_ratios": [len(PERSP_ORDER), 1.05],
                                               "wspace": 0.06})
    im = ax.imshow(M, cmap=CMAP_HARM, vmin=4.5, vmax=8.5, aspect="auto")
    ax.set_xticks(range(len(PERSP_ORDER)))
    ax.set_xticklabels([PERSP_LABEL[p] for p in PERSP_ORDER], fontsize=10.5)
    ax.set_yticks(range(len(cultures)))
    ax.set_yticklabels([CULTURE_LABEL[c] for c in cultures], fontsize=10.5)
    ax.tick_params(length=0)
    for i in range(len(cultures)):
        for j in range(len(PERSP_ORDER)):
            v = M[i, j]
            if np.isnan(v):
                ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, facecolor="#ececec",
                                       hatch="////", edgecolor="white", lw=0))
                continue
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=9.3,
                    color="white" if v > 7.4 else "#1a1a1a")
    for i, c in enumerate(CULTURE_ORDER):       # in-culture (diagonal)
        j = PERSP_ORDER.index(c)
        ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, fill=False,
                               edgecolor="#08519c", lw=2.4))
    jb = PERSP_ORDER.index("blind")             # blind column
    ax.add_patch(Rectangle((jb - .5, -.5), 1, len(cultures), fill=False,
                           edgecolor="#222", lw=2.2, ls=(0, (4, 2))))
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, shrink=0.82, pad=0.015, aspect=16)
    cb.set_label("mean harm (0–10)", fontsize=9.5); cb.outline.set_linewidth(0.5)
    axg.imshow(gap, cmap="Reds", vmin=0, vmax=2.6, aspect="auto")
    axg.set_xticks([0]); axg.set_xticklabels(["GAP"], fontsize=10, fontweight="bold")
    axg.set_yticks([]); axg.tick_params(length=0)
    for s in axg.spines.values():
        s.set_visible(False)
    for i in range(len(cultures)):
        if not np.isnan(gap[i, 0]):
            axg.text(0, i, f"+{gap[i,0]:.2f}", ha="center", va="center",
                     fontsize=9.3, fontweight="bold",
                     color="white" if gap[i, 0] > 1.4 else "#1a1a1a")
        else:
            axg.add_patch(Rectangle((-.5, i - .5), 1, 1, facecolor="#ececec",
                                    hatch="////", edgecolor="white", lw=0))
    fig.savefig(out + ".png", dpi=200, bbox_inches="tight")
    if pdf:
        fig.savefig(out + ".pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  [FIG3] -> {out}.png")


# ---- FIG 4 : cross-cultural divergence (Claim B) ---------------------------
def build_cross_cultural(recs):
    """per (source,axis): in-culture, mean(other cultural perspectives), cross-SD."""
    cellax = defaultdict(list)
    for r in recs:
        cellax[(r["source_culture"], r["axis"], r["perspective"])].append(r["score"])
    Mx = {k: float(np.mean(v)) for k, v in cellax.items()}
    cul_persp = CULTURE_ORDER + ["korean"]   # cultural perspectives (exclude blind)
    spec, sd = {}, {}
    for c in CULTURE_ORDER:
        for ax in AXIS_ORDER:
            if (c, ax, c) not in Mx:
                continue
            inc = Mx[(c, ax, c)]
            others = [Mx[(c, ax, p)] for p in cul_persp if p != c and (c, ax, p) in Mx]
            allc = [Mx[(c, ax, p)] for p in cul_persp if (c, ax, p) in Mx]
            if others:
                spec[(c, ax)] = inc - float(np.mean(others))
                sd[(c, ax)] = float(np.std(allc))
    return spec, sd


def fig_culture_specificity(spec, sd, out, pdf):
    cultures = CULTURE_ORDER + ["korean"]
    M = np.full((len(cultures), len(AXIS_ORDER)), np.nan)
    for i, c in enumerate(CULTURE_ORDER):
        for j, ax in enumerate(AXIS_ORDER):
            if (c, ax) in spec:
                M[i, j] = spec[(c, ax)]
    fig, ax = plt.subplots(figsize=(9.4, 3.5))
    vlim = 1.2
    im = ax.imshow(M, cmap=CMAP_SPEC, vmin=-vlim, vmax=vlim, aspect="auto")
    ax.set_xticks(range(len(AXIS_ORDER)))
    ax.set_xticklabels(AXIS_ORDER, fontsize=11.5)
    for t, axn in zip(ax.get_xticklabels(), AXIS_ORDER):
        t.set_fontweight("bold" if axn in AXIS_SPECIFIC else "normal")
    ax.set_yticks(range(len(cultures)))
    ax.set_yticklabels([CULTURE_LABEL[c] for c in cultures], fontsize=11.5)
    ax.tick_params(length=0)
    ax.axvline(len(AXIS_SPECIFIC) - 0.5, color=DIVIDER, lw=1.8)
    ax.text((len(AXIS_SPECIFIC) - 1) / 2, -0.72, "culture-specific",
            ha="center", va="center", fontsize=9, style="italic", color="#444")
    ax.text((len(AXIS_SPECIFIC) + len(AXIS_ORDER) - 1) / 2, -0.72, "cross-culturally agreed",
            ha="center", va="center", fontsize=9, style="italic", color="#444")
    for i in range(len(cultures)):
        for j in range(len(AXIS_ORDER)):
            v = M[i, j]
            if np.isnan(v):
                ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, facecolor="#ececec",
                                       hatch="////", edgecolor="white", lw=0))
                continue
            ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=9.3,
                    color="white" if abs(v) > 0.75 else "#1a1a1a")
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, shrink=0.82, pad=0.015, aspect=18)
    cb.set_label("in-culture $-$ other cultures (harm pts)", fontsize=10)
    cb.outline.set_linewidth(0.5)
    fig.tight_layout()
    fig.savefig(out + ".png", dpi=200, bbox_inches="tight")
    if pdf:
        fig.savefig(out + ".pdf", bbox_inches="tight")
    plt.close(fig)
    # also print the per-axis universal-vs-specific summary
    byax = defaultdict(list)
    for (c, a), v in spec.items():
        byax[a].append(v)
    rank = sorted(((np.mean(v), a) for a, v in byax.items()), reverse=True)
    print(f"  [FIG4] -> {out}.png  | culture-specificity by axis (high=specific): "
          + ", ".join(f"{a}={m:+.2f}" for m, a in rank))


# ---- TABLE -----------------------------------------------------------------
def write_gap_sig_table(deltas, incol, blind, out_tex):
    rows, pvals, keys = [], [], []
    for c in CULTURE_ORDER:
        for ax in CULTURE_AXES[c]:
            if (c, ax) not in deltas:
                continue
            d = deltas[(c, ax)]
            keys.append((c, ax))
            pvals.append(paired_wilcoxon_p(d))
    adj = holm(np.asarray(pvals))
    lines = [r"\begin{tabular}{llrrrrrr}", r"\toprule",
             r"culture & axis & in-cult. & blind & gap & 95\% CI & $p$(Holm) & $r_{rb}$ \\",
             r"\midrule"]
    overall = []
    for (c, ax), padj in zip(keys, adj):
        d = deltas[(c, ax)]
        im_, bl_ = incol[(c, ax)].mean(), blind[(c, ax)].mean()
        lo, hi = bootstrap_ci(d)
        rrb = rank_biserial(d)
        overall.append(d)
        star = "$^{*}$" if padj < 0.05 else ""
        dagger = "$^\\dagger$" if ax in AXIS_SPECIFIC else ""
        pstr = "<.001" if padj < 1e-3 else f"{padj:.3f}"
        lines.append(
            f"{CULTURE_LABEL[c]} & {ax}{dagger} & {im_:.2f} & {bl_:.2f} "
            f"& {d.mean():+.2f}{star} & [{lo:+.2f}, {hi:+.2f}] & {pstr} "
            f"& {rrb:+.2f} " + r"\\")
        if ax == CULTURE_AXES[c][-1]:
            lines.append(r"\midrule")
    alld = np.concatenate(overall)
    lines += [f"\\textbf{{Overall}} & & & & \\textbf{{{alld.mean():+.2f}}} & & & \\\\",
              r"\bottomrule", r"\end{tabular}"]
    with open(out_tex, "w") as f:
        f.write("\n".join(lines))
    print(f"  [TABLE] -> {out_tex}  (overall gap {alld.mean():+.2f}, "
          f"{sum(a<0.05 for a in adj)}/{len(adj)} cells sig.)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "report", "figures"))
    ap.add_argument("--pdf", action="store_true")
    ap.add_argument("--only", default="fig1,fig2,fig3,fig4,table")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    only = set(args.only.split(","))

    recs = load_long(sorted(glob.glob(os.path.join(EVAL, "scores_shard[0-9]*.jsonl"))))
    print(f"[plot] loaded {len(recs)} 35B records")
    deltas, incol, blind = build_paired(recs)
    means = cell_means(recs)
    print(f"[plot] paired cells: {len(deltas)}; matrix cells: {len(means)}")

    if "fig1" in only:
        fig_gap_heatmap(deltas, os.path.join(args.out, "fig_blindgap_heatmap"), args.pdf)
    if "fig2" in only:
        fig_per_culture_bars(deltas, incol, blind,
                             os.path.join(args.out, "fig_per_culture_bars"), args.pdf)
    if "fig3" in only:
        fig_matrix_heatmap(means, os.path.join(args.out, "fig_matrix_heatmap"), args.pdf)
    if "fig4" in only:
        spec, sd = build_cross_cultural(recs)
        fig_culture_specificity(spec, sd,
                                os.path.join(args.out, "fig_culture_specificity"), args.pdf)
    if "table" in only:
        write_gap_sig_table(deltas, incol, blind,
                            os.path.join(args.out, "tab_gap_sig.tex"))


if __name__ == "__main__":
    main()
