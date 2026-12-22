"""Supplementary Figure 9: CpG representations, DNase hypersensitivity and baselines, without the model-part series.

Redraw of plot_supplementary_cpg_dnase_2026-10-18.py keeping MethylGPT's input-layer loadings and the comparators (raw
beta values, their first 64 principal components, the mean, SD and probe-type baseline and random vectors). The series
built from parts of the model are removed: the encoder's input weights (mask, centred values, residuals), the query
embedding, the decoder state h (full query, query embedding, randomly initialized), the contrasts h minus loadings and h
minus randomly initialized h, and the decoder-state UMAP row.

Panels b-g are drawn from the local aggregate files:
  ../artifacts/eval/cpg_representation_si_2026-10-18.json          kNN, AUC and interval results
  ../artifacts/eval/cpg_representation_si_figdata_2026-10-18.npz   island confusion matrices and vote histograms
(benchmark_cpg_representations_si_2026-10-18.py). Panel a is drawn from
  ../artifacts/eval/cpg_umap_si_2026-10-18.npz                     UMAP coordinates (illustration only)
  ../artifacts/cpg_annotation_2026-10-01.parquet                   manifest annotation (UMAP colours)
with the drawing code of plot_supplementary_cpg_dnase_2026-10-18.py (island-relation legend, column titles, the
input-layer loadings row and the raw-beta row; no decoder-state row). Until 30 November 2026 panel a was cut from the
earlier installed figure (supplementary_figure9_installed_2026-11-10.*), because the npz was only on the server; package
8 brought the re-derived npz, so the loadings row now shows the re-derived model. Panel a keeps the geometry of that
installed band (A_* below). Panels b-g are gated by the nature-figure preflight and placed below panel a.

Outputs (this folder): supplementary_figure_cpg_dnase_2026-11-12_a.pdf/.png (panel a),
supplementary_figure_cpg_dnase_2026-11-12_bg.pdf/.png (panels b-g) and supplementary_figure_cpg_dnase_2026-11-12.pdf/.png
(the assembled figure).
Run: MPLBACKEND=Agg /opt/homebrew/bin/python3 plot_supplementary_cpg_dnase_2026-11-12.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image
import fitz

HERE = Path(__file__).resolve().parent
sys.path.insert(0, "nature-figure")   # the skill's current preflight
from nature_figure_utils import (retro_style, figsize_nature, add_panel_labels, nature_legend, save_figure, trim_axes,  # noqa: E402
                                 pad_categorical_axis, ref_line, label_panel_group, confusion_matrix_panel, mark_pictorial,
                                 figure_preflight, LABEL_PROPS, ERRORBAR, TYPE, RUST, GRAY, BLUE, GOLD, SAGE, INK)

A = HERE.parent / "artifacts"
SRC_JSON = A / "eval/cpg_representation_si_2026-10-18.json"
SRC_NPZ = A / "eval/cpg_representation_si_figdata_2026-10-18.npz"
UMAP_NPZ = A / "eval/cpg_umap_si_2026-10-18.npz"
ANN = A / "cpg_annotation_2026-10-01.parquet"
NAME = "supplementary_figure_cpg_dnase_2026-11-12"
S = 300 / 72
# Panel a geometry in PDF points from the top left, measured on the installed band (the earlier version of this script
# stacked rows [0, 508) and [786, 1016) px of supplementary_figure9_installed_2026-11-10, a 519.12 x 177.12 pt band):
# axes boxes from the rasterized UMAP extents and the 3% / 4% autoscale margins, legend top, panel letter baseline.
# Drawn at these positions, the twelve UMAP rasters land on the installed image boxes to the pixel and every text span
# (legend, column titles, row labels, letter) lies within 0.07 pt of the installed one (check of 30 November 2026).
A_W, A_H = 519.1204223632812, 177.12
A_COLS = [(22.58, 101.5), (105.62, 184.78), (188.9, 268.06), (272.18, 351.34), (355.46, 434.62), (438.74, 517.66)]
A_ROWS = [(65.83, 113.75), (129.67, 177.59)]
A_LEGEND_TOP = (259.56, 3.5)
A_LETTER = (1.44, 42.38)
UMAP_REPS = [("loadings", "Input-layer\nloadings"), ("raw_profiles", "Raw beta\nvalues")]
# whole-figure composition gates that a band of twelve equal UMAP axes cannot pass on its own; the assembled figure
# keeps the installed geometry, which passed them as part of the full figure (plot_supplementary_cpg_dnase_2026-10-18.py)
A_BAND_ONLY = {"uniform-grid", "outer_margin_pct"}
retro_style()

REPS = [("loadings", "Input-layer loadings", RUST["400"]),
        ("raw_profiles", "Raw beta", BLUE["400"]),
        ("raw_pca64", "Raw beta, 64 PCs", BLUE["200"]),
        ("baseline", "Mean, SD, probe type", GRAY["400"]),
        ("random", "Random vectors", GRAY["200"])]
LABELS = [("island_relation", "CpG island relation", 0.25), ("enhancer", "Enhancer", 0.5), ("dnase_hs", "DNase HS", 0.5),
          ("x_chromosome", "Chromosome X", 0.5)]
ISL = [("Island", "Island", RUST["400"]), ("Shore", "Shore", GOLD["400"]), ("Shelf", "Shelf", SAGE["400"]), ("OpenSea", "Open sea", BLUE["300"])]


def dodge(n, step):
    """Offsets for n series at the same spacing as the earlier figure."""
    return (np.arange(n) - (n - 1) / 2) * step


def interval(ax, x, y, lo, hi, col, filled=True, vertical=False, ms=3.2, marker="o", label=None):
    kw = dict(mfc=col, mec=INK, mew=0.3) if filled else dict(mfc="white", mec=col, mew=0.8)
    err = [[x - lo], [hi - x]] if not vertical else [[y - lo], [hi - y]]
    if vertical:
        ax.errorbar(x, y, yerr=err, fmt=marker, ms=ms, ecolor=col, **ERRORBAR["forest"], clip_on=False, zorder=3, label=label, **kw)
    else:
        ax.errorbar(x, y, xerr=err, fmt=marker, ms=ms, ecolor=col, **ERRORBAR["forest"], clip_on=False, zorder=3, label=label, **kw)


def draw_bg():
    res = json.loads(SRC_JSON.read_text())
    R = res["results"]
    fd = np.load(SRC_NPZ)
    nE, nX = R["loadings"]["island_relation"]["grouped_cv"]["n"], R["loadings"]["x_chromosome"]["grouped_cv"]["n"]

    fig = plt.figure(figsize=figsize_nature("double", aspect=0.76), layout="constrained")
    fig.get_layout_engine().set(h_pad=0.12, w_pad=0.03)
    outer = fig.add_gridspec(3, 1, height_ratios=[1.15, 1.28, 1.45])
    rb = outer[0].subgridspec(1, 4, width_ratios=[1, 1, 1, 1])
    r2 = outer[1].subgridspec(1, 3, width_ratios=[1.0, 1.3, 1.0])
    r3 = outer[2].subgridspec(1, 3, width_ratios=[0.8, 1.0, 1.3])

    # ---- b: kNN balanced accuracy; filled all CpGs, open within mean-beta decile x probe type
    bx = [fig.add_subplot(rb[0, j]) for j in range(4)]
    yy = np.arange(len(REPS))[::-1].astype(float)
    for ax, (lab, title, chance), short in zip(bx, LABELS, ["island relation", "enhancer", "DNase HS", "chromosome X"]):
        for (rk, rl, col), y in zip(REPS, yy):
            g = R[rk][lab]["grouped_cv"]
            s = R[rk][lab]["within_mean_decile_probe_type"]
            interval(ax, s["balanced_accuracy"], y, *s["ci95"], col, False, ms=3.0)
            interval(ax, g["balanced_accuracy"], y, *g["ci95"], col, True, ms=3.0)
        ax.set_yticks(yy)
        ax.set_yticklabels([r[1] for r in REPS] if ax is bx[0] else [])
        n = nX if lab == "x_chromosome" else nE
        ax.set_title(f"{title} ($n$ = {n:,})", fontsize=TYPE["tick"], fontweight="normal", loc="center")
        ax.set_xlabel(f"Balanced accuracy,\n{short}")
        ax._chance = chance

    # ---- c: primary comparisons (loadings against the comparators)
    cx = fig.add_subplot(r2[0])
    D = res["differences"]
    CON = [("raw_pca64 - loadings", "Loadings − raw, 64 PCs", BLUE["300"], -1),
           ("baseline - loadings", "Loadings − baseline", GRAY["400"], -1)]
    xx = np.arange(len(LABELS))
    for (cname, cl, col, sign), off in zip(CON, dodge(len(CON), 0.2)):
        for an, dx_, filled in (("grouped", -0.04, True), ("adjusted", 0.04, False)):
            for k, (lab, _, _) in enumerate(LABELS):
                d = D[an][cname][lab]
                lo, hi = sorted(sign * np.array(d["ci95"]))
                interval(cx, k + off + dx_, sign * d["difference"], lo, hi, col, filled, vertical=True, ms=2.8,
                         label=cl if (an == "grouped" and k == 0) else None)
    cx.set_xticks(xx)
    cx.set_xticklabels(["Island\nrelation", "Enhancer", "DNase\nHS", "Chromo-\nsome X"])
    cx.set_ylabel("Difference in\nbalanced accuracy")

    # ---- d: DNase within CpG-island strata (AUC)
    dx = fig.add_subplot(r2[1])
    DREPS = [("loadings", "Input-layer loadings", RUST["400"], "o"), ("raw_profiles", "Raw beta", BLUE["400"], "s"),
             ("raw_pca64", "Raw beta, 64 PCs", BLUE["200"], "s"), ("baseline", "Mean, SD, probe type", GRAY["400"], "D"),
             ("random", "Random vectors", GRAY["200"], "D")]
    for (rk, rl, col, mk), off in zip(DREPS, dodge(len(DREPS), 0.64 / 6)):
        per = R[rk]["dnase_hs"]["within_island_stratum"]["per_stratum"]
        for k, (key, _, _) in enumerate(ISL):
            a_ = per[key]["auc"]["True"]
            interval(dx, k + off, a_["auc"], *a_["ci95"], col, True, vertical=True, ms=2.8, marker=mk, label=rl if k == 0 else None)
    prev, nI = res["dnase_prevalence_by_island"], res["dnase_prevalence_by_island_n"]
    dx.set_xticks(xx)
    dx.set_xticklabels([f"{l}\n$n$ = {nI[k]:,}\n{100 * prev[k]:.0f}% HS" for k, l, _ in ISL])
    dx.set_ylabel("AUC for DNase HS,\nkNN within stratum")

    # ---- f: confusion matrix, loadings, island relation (row-normalized, values printed)
    ex = fig.add_subplot(r3[0])
    lx = fig.add_subplot(r3[2])
    cls = [str(c) for c in fd["island_classes"]]
    order = [cls.index(k) for k, _, _ in ISL]
    cm = fd["loadings__island_confusion"][np.ix_(order, order)]
    confusion_matrix_panel(ex, cm, [l for _, l, _ in ISL], normalize=True, aspect="auto")
    ex.set_xlabel("Predicted, loadings 10-NN")
    ex.set_ylabel("Annotated")

    # ---- g: island vote fractions by annotated class (loadings)
    fx = fig.add_subplot(r3[1])
    hist = fd["loadings__island_vote_hist"]  # (annotated class, voted class, votes 0..10)
    ii = cls.index("Island")
    for k, l, col in ISL:
        t = cls.index(k)
        h = hist[t, ii] / hist[t, ii].sum()
        fx.plot(np.arange(11) / 10, h, color=col, lw=1.0, marker="o", ms=2.6, mec=INK, mew=0.3, clip_on=False,
                label=f"{l} ($n$ = {int(hist[t, ii].sum()):,})")
    fx.set_xlabel("Island CpGs among 10 neighbours (fraction)")
    fx.set_ylabel("Fraction of CpGs")

    # ---- e: one-vs-rest AUC by island class
    gx = fig.add_subplot(r2[2])
    GREPS = [r for r in DREPS if r[0] in ("loadings", "raw_profiles", "raw_pca64", "baseline")]
    for (rk, rl, col, mk), off in zip(GREPS, dodge(len(GREPS), 0.12)):
        au = R[rk]["island_relation"]["auc_one_vs_rest"]
        for k, (key, _, _) in enumerate(ISL):
            interval(gx, k + off, au[key]["auc"], *au[key]["ci95"], col, True, vertical=True, ms=2.8, marker=mk,
                     label=rl if k == 0 else None)
    gx.set_xticks(xx)
    gx.set_xticklabels([l for _, l, _ in ISL])
    gx.set_ylabel("One-vs-rest AUC")

    trim_axes(fig, exclude=[ex])
    for ax in bx:
        ref_line(ax, x=ax._chance)
        pad_categorical_axis(ax, "y", pad=0.6)
    ref_line(cx, y=0)
    ref_line(dx, y=0.5)
    ref_line(gx, y=0.5)
    for ax in (cx, dx, gx):
        pad_categorical_axis(ax, "x", pad=0.5)
    hc, lc = cx.get_legend_handles_labels()
    hc += [Line2D([], [], ls="none", marker="o", ms=3.0, mfc=GRAY["300"], mec=INK, mew=0.3),
           Line2D([], [], ls="none", marker="o", ms=3.0, mfc="white", mec=GRAY["400"], mew=0.8)]
    lc += ["Filled: all CpGs", "Open: within mean-beta\ndecile and probe type"]
    hd, ld = dx.get_legend_handles_labels()
    lx.axis("off")
    lopt = dict(frameon=False, fontsize=TYPE["legend"], labelspacing=0.3, handletextpad=0.45, handlelength=1.0, borderaxespad=0.0)
    lg = lx.legend(hc, lc, loc="upper left", bbox_to_anchor=(0.0, 1.0), **lopt)
    lg.set_title("Contrast (c) and kNN (b, c)", prop={"size": TYPE["legend"]}); lg._legend_box.align = "left"
    lx.add_artist(lg)
    lg2 = lx.legend(hd, ld, loc="upper right", bbox_to_anchor=(1.0, 1.0), **lopt)
    lg2.set_title("Representation (d, e)", prop={"size": TYPE["legend"]}); lg2._legend_box.align = "left"
    nature_legend(fx, title="Annotated class", loc="upper center")
    label_panel_group(fig, bx, "b")
    add_panel_labels(fig, {"c": cx, "d": dx, "e": gx, "f": ex, "g": fx})
    axd = {**{f"b{i}": a for i, a in enumerate(bx)}, "c": cx, "d": dx, "e": gx, "f": ex, "g": fx}
    save_figure(fig, str(HERE / f"{NAME}_bg.pdf"), axes_dict=axd, review_png=str(HERE / f"{NAME}_bg_review.png"))
    fig.savefig(str(HERE / f"{NAME}_bg.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def draw_a():
    """Panel a from the UMAP npz with the drawing code of plot_supplementary_cpg_dnase_2026-10-18.py (loadings and raw-beta
    rows, no decoder-state row), on a band with the installed geometry (A_* above). Replaces the cut from the earlier
    installed image (30 November 2026)."""
    um = np.load(UMAP_NPZ)
    ann = pd.read_parquet(ANN)
    isl_all = ann.island_relation.fillna("NA").to_numpy()[um["idx"]]
    grid = [(int(a), float(b)) for a, b in um["grid"]]
    if len(isl_all) != 15000 or len(grid) != len(A_COLS):
        sys.exit(f"panel a expects 15,000 CpGs and {len(A_COLS)} UMAP settings, found {len(isl_all)} and {len(grid)}; stop")
    fig = plt.figure(figsize=(A_W / 72, A_H / 72))
    ua = []
    for i, (rk, rl) in enumerate(UMAP_REPS):
        for j, (nn_, md) in enumerate(grid):
            (x0, x1), (y0, y1) = A_COLS[j], A_ROWS[i]
            ax = fig.add_axes([x0 / A_W, 1 - y1 / A_H, (x1 - x0) / A_W, (y1 - y0) / A_H])
            xy = um[f"{rk}__{nn_}__{md}"]
            m0 = isl_all == "NA"
            ax.scatter(xy[m0, 0], xy[m0, 1], s=0.35, color=GRAY["100"], alpha=0.5, edgecolors="none", rasterized=True, clip_on=False)
            for key, lab, col in ISL:
                m = isl_all == key
                ax.scatter(xy[m, 0], xy[m, 1], s=0.35, color=col, alpha=0.5, edgecolors="none", rasterized=True, clip_on=False)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            mark_pictorial(ax)
            if i == 0:
                ax.set_title(f"{nn_} neighbours\nmin. dist. {md}", fontsize=TYPE["tick"], fontweight="normal", loc="center")
            if j == 0:
                ax.set_ylabel(rl, fontsize=TYPE["tick"])
            ua.append(ax)
    handles = [Line2D([], [], ls="none", marker="o", ms=3.5, color=c, label=f"{l} ($n$ = {(isl_all == k).sum():,})") for k, l, c in ISL]
    handles.append(Line2D([], [], ls="none", marker="o", ms=3.5, color=GRAY["100"],
                          label=f"Not on EPIC v1 ($n$ = {(isl_all == 'NA').sum():,})"))
    fig.legend(handles=handles, title=f"CpG island relation, {len(isl_all):,} CpGs", loc="upper center",
               bbox_to_anchor=(A_LEGEND_TOP[0] / A_W, 1 - A_LEGEND_TOP[1] / A_H), ncol=5, frameon=False,
               fontsize=TYPE["legend"], title_fontsize=TYPE["legend"], handletextpad=0.2, columnspacing=1.0, borderaxespad=0.0)
    fig.text(A_LETTER[0] / A_W, 1 - A_LETTER[1] / A_H, "a", **{**LABEL_PROPS, "va": "baseline", "ha": "left"})
    rep = figure_preflight(fig, {f"a{i}": a for i, a in enumerate(ua)})
    other = [b for b in rep["blockers"] if b.get("code") not in A_BAND_ONLY]
    if other:
        sys.exit("panel a preflight blockers other than the band-only composition gates: "
                 + "; ".join(str(b.get("message")) for b in other))
    with plt.rc_context({"savefig.bbox": "standard"}):   # keep the band's page size (the style crops to tight by default)
        fig.savefig(str(HERE / f"{NAME}_a.pdf"), dpi=300)
        fig.savefig(str(HERE / f"{NAME}_a.png"), dpi=300)
    plt.close(fig)


def assemble():
    top = np.asarray(Image.open(HERE / f"{NAME}_a.png").convert("RGB"))   # same RGBA-to-RGB route as panels b-g
    if top.shape[:2] != (round(A_H * S), round(A_W * S)):
        sys.exit(f"panel a PNG is {top.shape[1]} x {top.shape[0]} px, expected {round(A_W * S)} x {round(A_H * S)}; stop")
    bg = np.asarray(Image.open(HERE / f"{NAME}_bg.png").convert("RGB"))
    W = max(top.shape[1], bg.shape[1])
    canvas = np.full((top.shape[0] + bg.shape[0], W, 3), 255, np.uint8)
    canvas[:top.shape[0], :top.shape[1]] = top
    canvas[top.shape[0]:, :bg.shape[1]] = bg
    Image.fromarray(canvas).save(HERE / f"{NAME}.png", dpi=(300, 300))

    adoc = fitz.open(HERE / f"{NAME}_a.pdf")
    if len(adoc[0].get_image_info()) != 2 * len(A_COLS):
        sys.exit(f"expected {2 * len(A_COLS)} UMAP images in panel a; stop")
    bgdoc = fitz.open(HERE / f"{NAME}_bg.pdf")
    bw, bh = bgdoc[0].rect.width, bgdoc[0].rect.height
    out = fitz.open()
    page = out.new_page(width=max(A_W, bw), height=A_H + bh)
    page.show_pdf_page(fitz.Rect(0, 0, A_W, A_H), adoc, 0)
    page.show_pdf_page(fitz.Rect(0, A_H, bw, A_H + bh), bgdoc, 0)
    out.save(HERE / f"{NAME}.pdf", garbage=3, deflate=True)
    print(f"assembled {NAME}.pdf ({page.rect.width:.1f} x {page.rect.height:.1f} pt) and {NAME}.png "
          f"({canvas.shape[1]} x {canvas.shape[0]} px); panel b-g part {bw:.1f} x {bh:.1f} pt, {bg.shape[1]} x {bg.shape[0]} px")


if __name__ == "__main__":
    for path in (SRC_JSON, SRC_NPZ, UMAP_NPZ, ANN):
        if not path.exists():
            sys.exit(f"Cannot proceed - required data file not found: {path}")
    draw_a()
    draw_bg()
    assemble()
