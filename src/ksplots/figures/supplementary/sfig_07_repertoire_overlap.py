"""Supplementary Figure 7 — TCR repertoire overlap in KS tumors (panels A–F).

Reproduces panels **A–F** of the preprint's Figure 4
(bioRxiv 2024.02.06.579223, "T-cell repertoires in epidemic and endemic KS
tumors are idiosyncratic …"). Ported from the legacy R pipeline
(``legacy/rmd/ks_manuscript.Rmd``, the "Figure 3" code block) using the
packaged AIRR-seq data; panels G–K (pathogen-association and GLIPH/Jaccard)
are intentionally omitted.

Panels A–C — alluvial plots of the 500 most frequent TRB CDR3 sequences across
the NAT + three spatially distinct tumor biopsies taken at study entry (V01)
for representative subjects, two subjects per panel (mirrored around a dotted
divider):

* **A**  Endemic KS   — ``008_061`` (left) and ``008_057`` (right)
* **B**  Epidemic KS  — ``008_021`` (left) and ``008_048`` (right)
* **C**  Cross-cohort — ``008_021`` (Epidemic, left) and ``008_057`` (Endemic, right)

Each clone is coloured by its sharing pattern across the repertoires shown in
that panel:

======  =========  ==========================================================
colour  hex        meaning
======  =========  ==========================================================
grey    #f0f0f0    seen in a single repertoire (private)
orange  #d95f02    within one subject, shared NAT <-> tumor
purple  #7570b3    within one subject, shared tumor <-> tumor
green   #1b9e77    shared between the two subjects, NAT only
magenta #e7298a    shared between the two subjects, involving a tumor
======  =========  ==========================================================

Panels D–F — the Morisita-Horn repertoire-similarity index for every pairwise
comparison among the A/B/C/D (NAT + three-tumor) repertoires, grouped as
inter-subject NAT-NAT (green), intra-subject NAT-tumor (orange), intra-subject
tumor-tumor (purple) and inter-subject tumor-tumor (magenta):

* **D**  Endemic KS vs Endemic KS      (four groups)
* **E**  Epidemic KS vs Epidemic KS    (four groups)
* **F**  Endemic KS vs Epidemic KS     (inter-subject NAT-NAT and Tumor-Tumor)

A Mann-Whitney U test compares intra-subject NAT-tumor vs intra-subject
tumor-tumor on panels D and E (significance stars).

The Morisita-Horn index is computed directly from each repertoire's clone
proportions, ``C = 2*sum(p*q) / (sum(p^2) + sum(q^2))``; the preprint computed
the same quantity with CompAIRR.

Data source: ``load_raw_productive()`` (``study_annotated_nprod_table.parquet``)
and ``load_study_metadata()`` (subject cohort / tissue).
"""
from __future__ import annotations

import re
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch
from scipy.stats import mannwhitneyu

from ...io.metadata import load_study_metadata
from ...io.tcr import load_raw_productive

# --- Palette -----------------------------------------------------------------
GREY = "#f0f0f0"
ORANGE = "#d95f02"   # intra-subject NAT <-> tumor
PURPLE = "#7570b3"   # intra-subject tumor <-> tumor
GREEN = "#1b9e77"    # inter-subject NAT - NAT
MAGENTA = "#e7298a"  # inter-subject tumor - tumor

# Morisita-Horn comparison groups (panels D–F) -> fill colour.
GROUP_COLORS = {
    "Inter-subject\nNAT - NAT": GREEN,
    "Intra-subject\nNAT - Tumor": ORANGE,
    "Intra-subject\nTumor - Tumor": PURPLE,
    "Inter-subject\nTumor - Tumor": MAGENTA,
}
_GROUP_ORDER_FULL = [
    "Inter-subject\nNAT - NAT",
    "Intra-subject\nNAT - Tumor",
    "Intra-subject\nTumor - Tumor",
    "Inter-subject\nTumor - Tumor",
]
_GROUP_ORDER_CROSS = ["Inter-subject\nNAT - NAT", "Inter-subject\nTumor - Tumor"]

TOP_PER_SAMPLE = 500

# Alluvial panels: ordered (repertoire_id, x-axis label) for the eight bars,
# plus the two cohort annotations (left half / right half).
_ALLUVIAL_PANELS: dict[str, dict] = {
    "A": {
        "bars": [
            ("008_061_A", "NAT"), ("008_061_B", "Tumor B"),
            ("008_061_C", "Tumor C"), ("008_061_D", "Tumor D"),
            ("008_057_D", "Tumor D"), ("008_057_C", "Tumor C"),
            ("008_057_B", "Tumor B"), ("008_057_A", "NAT"),
        ],
        "left_label": "Endemic KS\nStudy Entry",
        "right_label": "Endemic KS\nStudy Entry",
    },
    "B": {
        "bars": [
            ("008_021_A", "NAT"), ("008_021_B", "Tumor B"),
            ("008_021_C", "Tumor C"), ("008_021_D", "Tumor D"),
            ("008_048_D", "Tumor D"), ("008_048_C", "Tumor C"),
            ("008_048_B", "Tumor B"), ("008_048_A", "NAT"),
        ],
        "left_label": "Epidemic KS\nStudy Entry",
        "right_label": "Epidemic KS\nStudy Entry",
    },
    "C": {
        "bars": [
            ("008_021_A", "NAT"), ("008_021_B", "Tumor B"),
            ("008_021_C", "Tumor C"), ("008_021_D", "Tumor D"),
            ("008_057_D", "Tumor D"), ("008_057_C", "Tumor C"),
            ("008_057_B", "Tumor B"), ("008_057_A", "NAT"),
        ],
        "left_label": "Epidemic KS\nStudy Entry",
        "right_label": "Endemic KS\nStudy Entry",
    },
}

_PANEL_LETTER_SIZE = 34
_SIG_FONTSIZE = 20
_rep_re = re.compile(r"^(008_\d+)_([A-Z])$")


# --- helpers -----------------------------------------------------------------
def _subject(rep: str) -> str:
    m = _rep_re.match(rep)
    return m.group(1) if m else rep


def _suffix(rep: str) -> str:
    m = _rep_re.match(rep)
    return m.group(2) if m else ""


def _per_rep_top(tcr: pd.DataFrame, rep: str) -> dict[str, float]:
    """Top-``TOP_PER_SAMPLE`` clones for one repertoire: junction -> frequency."""
    sub = tcr[tcr["repertoire_id"] == rep]
    sub = (
        sub.groupby("junction_aa", as_index=False)["duplicate_frequency"].sum()
        .sort_values("duplicate_frequency", ascending=False)
        .head(TOP_PER_SAMPLE)
    )
    return dict(zip(sub["junction_aa"], sub["duplicate_frequency"]))


def _sharing_colors(bars: list[tuple[str, str]], tcr: pd.DataFrame
                    ) -> tuple[dict[str, dict[str, float]], dict[str, str]]:
    """Return per-bar top-clone frequencies and a junction -> colour map.

    Colour follows the legacy R ``case_when`` (order matters):
      1. seen in 1 repertoire                      -> grey
      2. >1 subject & not NAT-only                 -> magenta
      3. >1 subject & NAT-only                     -> green
      4. 1 subject, seen>1, spans NAT and tumor    -> orange
      5. 1 subject, seen>1, tumor-only             -> purple
    """
    per_bar = {rep: _per_rep_top(tcr, rep) for rep, _ in bars}

    # Aggregate across bars: for each junction collect the suffix letters and
    # subjects it appears in, and how many repertoires ("seen").
    letters: dict[str, set[str]] = {}
    subjects: dict[str, set[str]] = {}
    seen: dict[str, int] = {}
    for rep, _ in bars:
        suf, subj = _suffix(rep), _subject(rep)
        for j in per_bar[rep]:
            letters.setdefault(j, set()).add(suf)
            subjects.setdefault(j, set()).add(subj)
            seen[j] = seen.get(j, 0) + 1

    colors: dict[str, str] = {}
    for j, n_seen in seen.items():
        reps, subs = letters[j], subjects[j]
        has_a = "A" in reps
        has_tumor = bool(reps & {"B", "C", "D"})
        if n_seen == 1:
            colors[j] = GREY
        elif len(subs) > 1 and reps != {"A"}:
            colors[j] = MAGENTA
        elif len(subs) > 1 and reps == {"A"}:
            colors[j] = GREEN
        elif len(subs) == 1 and n_seen > 1 and has_a and has_tumor:
            colors[j] = ORANGE
        elif len(subs) == 1 and n_seen > 1 and not has_a:
            colors[j] = PURPLE
        else:
            colors[j] = GREY
    return per_bar, colors


def _draw_alluvial(ax, panel: dict, tcr: pd.DataFrame) -> None:
    bars = panel["bars"]
    n = len(bars)
    per_bar, colors = _sharing_colors(bars, tcr)

    bar_w = 0.22
    x_pos = np.arange(n, dtype=float)

    # Stacked clone layout per bar, carrying forward the previous bar's order
    # so shared clones line up and ribbons cross cleanly.
    layouts: list[dict[str, tuple[float, float]]] = []
    prev_order: list[str] = []
    for rep, _ in bars:
        freq = per_bar[rep]
        present = set(freq)
        ordered = [c for c in prev_order if c in present]
        ordered += sorted(present - set(ordered), key=lambda c: freq[c], reverse=True)
        layout, y = {}, 0.0
        for cdr3 in ordered:
            h = float(freq[cdr3])
            layout[cdr3] = (y, y + h)
            y += h
        layouts.append(layout)
        prev_order = ordered

    # Clone bars (thin stacked rects, coloured by sharing class).
    for i, layout in enumerate(layouts):
        x = x_pos[i] - bar_w / 2
        for cdr3, (y0, y1) in layout.items():
            ax.add_patch(plt.Rectangle((x, y0), bar_w, y1 - y0,
                                       facecolor=colors[cdr3], edgecolor="black",
                                       linewidth=0.3))

    # Ribbons between consecutive bars (coloured clones drawn last, on top).
    for i in range(n - 1):
        a, b = layouts[i], layouts[i + 1]
        shared = set(a) & set(b)
        ordered = sorted(shared, key=lambda c: colors[c] != GREY)  # colour on top
        x_l, x_r = x_pos[i] + bar_w / 2, x_pos[i + 1] - bar_w / 2
        xs = np.linspace(x_l, x_r, 30)
        t = (xs - x_l) / (x_r - x_l)
        smooth = 3 * t**2 - 2 * t**3
        for cdr3 in ordered:
            y_l0, y_l1 = a[cdr3]
            y_r0, y_r1 = b[cdr3]
            col = colors[cdr3]
            alpha = 0.3 if col == GREY else 0.7
            y_lower = y_l0 + (y_r0 - y_l0) * smooth
            y_upper = y_l1 + (y_r1 - y_l1) * smooth
            ax.fill_between(xs, y_lower, y_upper, color=col, alpha=alpha, linewidth=0)

    ax.axvline(3.5, linestyle=":", color="black", linewidth=1.2)
    ax.annotate(panel["left_label"], (1.5, 0.95), ha="center", va="top", fontsize=16)
    ax.annotate(panel["right_label"], (5.5, 0.95), ha="center", va="top", fontsize=16)

    ax.set_xlim(-0.6, n - 0.4)
    ax.set_ylim(0, 1.0)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([lbl for _, lbl in bars], fontsize=13, rotation=0, ha="center")
    ax.set_xlabel("Repertoire ID", fontsize=19, fontweight="bold", labelpad=14)
    ax.set_ylabel("Frequency of CDR3 sequence", fontsize=19, fontweight="bold")
    ax.tick_params(axis="y", labelsize=13)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


def _morisita_horn(reps: dict[str, dict[str, float]]) -> pd.DataFrame:
    """Pairwise Morisita-Horn among repertoires (each junction -> proportion)."""
    names = list(reps)
    sq = {r: sum(v * v for v in reps[r].values()) for r in names}
    rows = []
    for a, b in combinations(names, 2):
        da, db = reps[a], reps[b]
        small, large = (da, db) if len(da) <= len(db) else (db, da)
        cross = sum(small[j] * large[j] for j in small if j in large)
        denom = sq[a] + sq[b]
        mh = (2 * cross / denom) if denom else 0.0
        rows.append((a, b, min(mh, 1.0)))
    return pd.DataFrame(rows, columns=["rep_one", "rep_two", "overlap"])


def _classify(mh: pd.DataFrame, phenotype: dict[str, str]) -> pd.DataFrame:
    def tumor_group(sa, sb):
        if sa == "A" and sb == "A":
            return "NAT - NAT"
        if (sa == "A") ^ (sb == "A"):
            return "NAT - Tumor"
        return "Tumor - Tumor"

    recs = []
    for r in mh.itertuples(index=False):
        subj_a, subj_b = _subject(r.rep_one), _subject(r.rep_two)
        suf_a, suf_b = _suffix(r.rep_one), _suffix(r.rep_two)
        sample_group = "Intra-subject" if subj_a == subj_b else "Inter-subject"
        tgroup = tumor_group(suf_a, suf_b)
        if sample_group == "Inter-subject" and tgroup == "NAT - Tumor":
            continue  # dropped in the reference figure
        pa, pb = phenotype.get(subj_a), phenotype.get(subj_b)
        if pa is None or pb is None:
            continue
        ks = " - ".join(sorted([pa, pb]))  # "Endemic KS - Epidemic KS" normalised
        recs.append((ks, f"{sample_group}\n{tgroup}", r.overlap))
    return pd.DataFrame(recs, columns=["ks_group", "color_group", "overlap"])


def _sig_stars(p: float) -> str:
    if p > 0.05:
        return "ns"
    if p > 0.01:
        return "*"
    if p > 0.001:
        return "**"
    if p > 0.0001:
        return "***"
    return "****"


def _draw_box(ax, df: pd.DataFrame, order: list[str], compare: bool) -> None:
    data = [df.loc[df["color_group"] == g, "overlap"].to_numpy() for g in order]
    bp = ax.boxplot(data, positions=range(len(order)), widths=0.6,
                    patch_artist=True, showfliers=True,
                    medianprops=dict(color="black"),
                    flierprops=dict(marker=".", markersize=4,
                                    markerfacecolor="black", markeredgecolor="black"))
    for patch, g in zip(bp["boxes"], order):
        patch.set_facecolor(GROUP_COLORS[g])
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order, fontsize=13)
    ax.set_ylabel("Morisita-Horn index", fontsize=19, fontweight="bold")
    # Ticks stay 0-1; the view extends a little above so the significance
    # bracket clears the top whisker (mirrors the R expand(mult=c(.05,.25))).
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylim(0, 1.18)
    ax.tick_params(axis="y", labelsize=13)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    if compare:
        g1 = "Intra-subject\nNAT - Tumor"
        g2 = "Intra-subject\nTumor - Tumor"
        x1, x2 = order.index(g1), order.index(g2)
        a = df.loc[df["color_group"] == g1, "overlap"].to_numpy()
        b = df.loc[df["color_group"] == g2, "overlap"].to_numpy()
        if len(a) and len(b):
            p = mannwhitneyu(a, b, alternative="two-sided").pvalue
            y = 1.04
            ax.plot([x1, x1, x2, x2], [y, y + 0.02, y + 0.02, y], color="black", lw=1.2)
            ax.text((x1 + x2) / 2, y + 0.03, _sig_stars(p), ha="center",
                    va="bottom", fontsize=_SIG_FONTSIZE)


# --- entry point -------------------------------------------------------------
def render(out_dir: Path) -> Path:
    # Data for the alluvials: just the four representative subjects at V01.
    alluvial_reps = sorted({rep for p in _ALLUVIAL_PANELS.values()
                            for rep, _ in p["bars"]})
    tcr = load_raw_productive(
        columns=["repertoire_id", "junction_aa", "duplicate_frequency"]
    ).dropna(subset=["junction_aa", "duplicate_frequency"])

    alluvial_tcr = tcr[tcr["repertoire_id"].isin(alluvial_reps)]

    # Data for Morisita-Horn: every NAT + three-tumor (A/B/C/D) repertoire.
    ad_mask = tcr["repertoire_id"].str.match(r"^008_\d+_[ABCD]$")
    ad = tcr[ad_mask]
    reps: dict[str, dict[str, float]] = {}
    for rep, grp in ad.groupby("repertoire_id"):
        freq = grp.groupby("junction_aa")["duplicate_frequency"].sum()
        total = freq.sum()
        if total > 0:
            reps[rep] = (freq / total).to_dict()

    meta = load_study_metadata()
    phenotype = dict(
        meta.dropna(subset=["patient_id", "phenotype"])
        .drop_duplicates("patient_id")
        .set_index("patient_id")["phenotype"]
    )
    mh = _classify(_morisita_horn(reps), phenotype)

    # Layout: top row alluvials A·B·C, bottom row boxplots D·E·F.
    fig = plt.figure(figsize=(24, 15))
    gs = GridSpec(2, 3, figure=fig, hspace=0.28, wspace=0.28,
                  left=0.06, right=0.97, top=0.95, bottom=0.12)

    alluvial_axes = {}
    for col, key in enumerate(("A", "B", "C")):
        ax = fig.add_subplot(gs[0, col])
        _draw_alluvial(ax, _ALLUVIAL_PANELS[key], alluvial_tcr)
        alluvial_axes[key] = ax

    box_specs = [
        ("D", "Endemic KS - Endemic KS", _GROUP_ORDER_FULL, True),
        ("E", "Epidemic KS - Epidemic KS", _GROUP_ORDER_FULL, True),
        ("F", "Endemic KS - Epidemic KS", _GROUP_ORDER_CROSS, False),
    ]
    box_axes = {}
    for col, (key, ks, order, cmp) in enumerate(box_specs):
        ax = fig.add_subplot(gs[1, col])
        _draw_box(ax, mh[mh["ks_group"] == ks], order, cmp)
        box_axes[key] = ax

    # Panel letters just outside each panel's y-axis.
    for key, ax in {**alluvial_axes, **box_axes}.items():
        pos = ax.get_position()
        fig.text(pos.x0 - 0.045, pos.y1, key, fontsize=_PANEL_LETTER_SIZE,
                 fontweight="bold", va="top", ha="left")

    # Shared colour legend (right margin).
    legend_handles = [
        Patch(facecolor=GREY, edgecolor="black", label="Private (one repertoire)"),
        Patch(facecolor=ORANGE, label="Intra-subject NAT – Tumor"),
        Patch(facecolor=PURPLE, label="Intra-subject Tumor – Tumor"),
        Patch(facecolor=GREEN, label="Inter-subject NAT – NAT"),
        Patch(facecolor=MAGENTA, label="Inter-subject Tumor – Tumor"),
    ]
    # Tuck the legend into panel F's empty upper area (its two boxes sit near 0).
    leg = box_axes["F"].legend(handles=legend_handles, loc="upper center",
                               bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=15,
                               title="Clone sharing / repertoire group")
    leg.get_title().set_fontsize(17)
    leg.get_title().set_fontweight("bold")

    out = Path(out_dir) / "Supplementary_Figure_07.pdf"
    fig.savefig(out)
    plt.close(fig)
    return out
