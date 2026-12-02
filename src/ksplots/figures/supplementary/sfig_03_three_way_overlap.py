"""Supplementary Figure 3 — three-way TRB overlap (tumor / skin / blood).

Built in response to reviewer #1, who asked for a supplementary figure
summarising the tumor / blood / skin TRB repertoire overlap in the participants
that have all three compartments sampled at the baseline visit (V01). Thirteen
U008 participants have a V01 tumor, a V01 normal-adjacent skin (NAT) and a V01
blood (PBMC) repertoire, all passing the analysis depth bar (tumor and NAT each
>=1000 unique productive rearrangements; the remaining five candidate
participants are dropped because their V01 NAT is shallow, 768-974 clones).

For each participant a single representative tumor is used — the deepest V01
lesion (suffix B/C/D). Clone identity is the amino-acid CDR3 (``junction_aa``);
per-repertoire proportions are renormalised to sum to one, exactly as in the
earlier overlap-figure code.

Three panels (one row):

* **A — Repertoire depth.** Grouped log-scale bars of the number of unique
  productive TRB sequences in each participant's tumor, skin (NAT) and blood
  (PBMC). A dashed line marks the 1,000-sequence inclusion threshold. This gives
  the reader the context in which to read the sharing: blood repertoires are
  ~10x deeper than the tumor/skin biopsies.

* **B — Pairwise repertoire overlap.** Paired Morisita-Horn index for the three
  comparisons (Tumor-Skin, Tumor-Blood, Skin-Blood), one connected line per
  participant coloured by KS phenotype. A Friedman test across the three paired
  comparisons, with post-hoc Wilcoxon signed-rank tests (Bonferroni x3),
  establishes that skin and blood share the least with one another while each
  shares significantly more with the tumor.

* **C — Where tumor clones are detected.** For each participant, the tumor
  repertoire partitioned (abundance-weighted) into the fraction found only in
  the tumor, shared with skin only, shared with blood only, or shared with all
  three compartments.

Participants are grouped Endemic KS then Epidemic KS along the x-axis of A & C,
and coloured by phenotype in B.

Data source: ``load_raw_productive()`` (``study_annotated_nprod_table.parquet``)
and ``load_study_metadata()`` (subject cohort / tissue / visit).
"""
from __future__ import annotations

import random
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import friedmanchisquare, wilcoxon

from ...io.metadata import load_study_metadata
from ...io.tcr import load_raw_productive

# Participants with a V01 tumor + V01 NAT (both >=1000 seqs) + V01 PBMC.
PARTICIPANTS = ["008_216", "008_217", "008_218", "008_219", "008_221", "008_222",
                "008_223", "008_229", "008_231", "008_232", "008_233", "008_234",
                "008_236"]

# --- Palette -----------------------------------------------------------------
ENDEMIC, EPIDEMIC = "#377eb8", "#e41a1c"          # phenotype colours (B, tick labels)
C_TUMOR, C_SKIN, C_BLOOD = "#d95f02", "#1b9e77", "#7570b3"  # compartment colours (A)

# Font to match the other regenerated figures (Arial, Liberation Sans fallback).
_FONT_STACK = ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"]

TITLE_FS, LEG_FS = 17, 13
_PANEL_LETTER_SIZE = 26

_subj_re = re.compile(r"^(008_\d+)_")


def _subject(rep: str) -> str:
    m = _subj_re.match(str(rep))
    return m.group(1) if m else str(rep)


def _morisita_horn(p: dict[str, float], q: dict[str, float]) -> float:
    keys = set(p) | set(q)
    a = np.array([p.get(k, 0.0) for k in keys])
    b = np.array([q.get(k, 0.0) for k in keys])
    d = (a * a).sum() + (b * b).sum()
    return float(2 * (a * b).sum() / d) if d else 0.0


def _phen_color(phen: str) -> str:
    return ENDEMIC if phen == "Endemic KS" else EPIDEMIC


def _stars(p: float) -> str:
    if p < 1e-4:
        return "****"
    if p < 1e-3:
        return "***"
    if p < 1e-2:
        return "**"
    if p < 5e-2:
        return "*"
    return "n.s."


def _compute(tcr: pd.DataFrame, meta: pd.DataFrame) -> list[dict]:
    """Per-participant depths, pairwise Morisita-Horn and tumor-clone partition."""
    v01 = meta[meta["visit_code"] == "V01"]
    phen = dict(
        meta.dropna(subset=["patient_id", "phenotype"])
        .drop_duplicates("patient_id")
        .set_index("patient_id")["phenotype"]
    )

    tumor_reps: dict[str, list[str]] = {}
    nat_reps: dict[str, str] = {}
    blood_reps: dict[str, str] = {}
    for _, r in v01.iterrows():
        s = _subject(r["repertoire_id"])
        if s not in PARTICIPANTS:
            continue
        if r["tissue_type"] == "Tumor":
            tumor_reps.setdefault(s, []).append(r["repertoire_id"])
        elif r["tissue_type"] == "NAT":
            nat_reps[s] = r["repertoire_id"]
        elif r["tissue_type"] == "PBMC":
            blood_reps[s] = r["repertoire_id"]

    depth = tcr["repertoire_id"].value_counts().to_dict()

    def props(rep: str) -> pd.Series:
        g = tcr[tcr["repertoire_id"] == rep].groupby("junction_aa")["duplicate_frequency"].sum()
        return g / g.sum()

    rows: list[dict] = []
    for s in PARTICIPANTS:
        cand = [r for r in tumor_reps.get(s, []) if r in depth]
        trep = max(cand, key=lambda r: depth[r])          # deepest V01 lesion
        nrep, brep = nat_reps[s], blood_reps[s]
        tp, np_, bp = props(trep), props(nrep), props(brep)
        T, N, B = set(tp.index), set(np_.index), set(bp.index)
        both = T & N & B
        skin_only = (T & N) - B
        blood_only = (T & B) - N
        tonly = T - N - B

        def ab(ss):
            return float(tp.loc[list(ss)].sum()) if ss else 0.0

        rows.append({
            "patient_id": s, "phenotype": phen.get(s, "?"), "tumor_rep": trep,
            "n_tumors": len(cand),
            "depth_tumor": depth[trep], "depth_nat": depth.get(nrep, 0),
            "depth_blood": depth.get(brep, 0),
            "MH_tumor_skin": _morisita_horn(tp.to_dict(), np_.to_dict()),
            "MH_tumor_blood": _morisita_horn(tp.to_dict(), bp.to_dict()),
            "MH_skin_blood": _morisita_horn(np_.to_dict(), bp.to_dict()),
            "ab_tumor_only": ab(tonly), "ab_shared_skin_only": ab(skin_only),
            "ab_shared_blood_only": ab(blood_only), "ab_shared_all3": ab(both),
        })
    return rows


# --- entry point -------------------------------------------------------------
def render(out_dir: Path) -> Path:
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = _FONT_STACK

    tcr = load_raw_productive(
        columns=["repertoire_id", "junction_aa", "duplicate_frequency"]
    ).dropna(subset=["junction_aa", "duplicate_frequency"])
    meta = load_study_metadata()

    rows = _compute(tcr, meta)

    order = sorted(rows, key=lambda r: (r["phenotype"] != "Endemic KS", r["patient_id"]))
    n_end = sum(1 for r in order if r["phenotype"] == "Endemic KS")

    ts = np.array([r["MH_tumor_skin"] for r in rows])
    tb = np.array([r["MH_tumor_blood"] for r in rows])
    sb = np.array([r["MH_skin_blood"] for r in rows])
    fr = friedmanchisquare(ts, tb, sb)
    p_ts_tb = wilcoxon(ts, tb).pvalue * 3
    p_ts_sb = wilcoxon(ts, sb).pvalue * 3
    p_tb_sb = wilcoxon(tb, sb).pvalue * 3

    print(f"[sfig03] participants: {len(rows)} ({n_end} endemic, {len(rows) - n_end} epidemic)")
    print(f"[sfig03] MH medians  tumor-skin={np.median(ts):.3f}  "
          f"tumor-blood={np.median(tb):.3f}  skin-blood={np.median(sb):.3f}")
    print(f"[sfig03] Friedman chi2={fr.statistic:.3f} p={fr.pvalue:.3e}")
    print(f"[sfig03] Wilcoxon (Bonferroni x3)  TS-TB={min(1, p_ts_tb):.3e}  "
          f"TS-SB={min(1, p_ts_sb):.3e}  TB-SB={min(1, p_tb_sb):.3e}")

    fig = plt.figure(figsize=(21, 6.6))
    gs = GridSpec(1, 3, width_ratios=[1.25, 0.8, 1.25], wspace=0.24,
                  left=0.05, right=0.99, top=0.80, bottom=0.13)

    # ---------- Panel A: repertoire depth ----------
    axA = fig.add_subplot(gs[0, 0])
    xA = np.arange(len(order))
    w = 0.26
    for off, key, col, lab in [(-w, "depth_tumor", C_TUMOR, "Tumor"),
                               (0, "depth_nat", C_SKIN, "Skin (NAT)"),
                               (w, "depth_blood", C_BLOOD, "Blood (PBMC)")]:
        axA.bar(xA + off, [r[key] for r in order], width=w, color=col, label=lab,
                edgecolor="white", linewidth=0.3)
    axA.set_yscale("log")
    axA.axhline(1000, color="#666", ls="--", lw=1)
    axA.text(-0.4, 660, "1,000-sequence inclusion threshold", ha="left", va="center",
             fontsize=10, color="#666", style="italic")
    axA.set_ylim(500, 90000)
    axA.tick_params(axis="y", which="major", length=7, width=1.3, labelsize=13)
    axA.tick_params(axis="y", which="minor", length=4, width=1.0)
    axA.set_ylabel("Unique productive TRB sequences", fontsize=16, fontweight="bold")
    axA.set_xticks(xA)
    axA.set_xticklabels([r["patient_id"].replace("008_", "") for r in order], rotation=60, fontsize=12)
    for tick, r in zip(axA.get_xticklabels(), order):
        tick.set_color(_phen_color(r["phenotype"]))
    axA.set_xlim(-0.6, len(order) - 0.4)
    axA.axvline(n_end - 0.5, color="#bbb", ls=":", lw=1)
    for s in ("top", "right"):
        axA.spines[s].set_visible(False)
    trA = axA.get_xaxis_transform()
    axA.text((n_end - 1) / 2, -0.13, "Endemic KS", transform=trA, ha="center", va="top",
             color=ENDEMIC, fontsize=15, fontweight="bold")
    axA.text((n_end + len(order) - 1) / 2, -0.13, "Epidemic KS", transform=trA, ha="center",
             va="top", color=EPIDEMIC, fontsize=15, fontweight="bold")
    axA.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False,
               fontsize=LEG_FS, columnspacing=1.4, handletextpad=0.5)
    axA.set_title("Repertoire depth", fontsize=TITLE_FS, fontweight="bold", pad=34)

    # ---------- Panel B: paired three-way Morisita-Horn ----------
    axB = fig.add_subplot(gs[0, 1])
    axB.boxplot([ts, tb, sb], positions=[0, 1, 2], widths=0.55, patch_artist=True,
                showfliers=False, medianprops=dict(color="black", lw=1.6),
                boxprops=dict(facecolor="#f0f0f0", edgecolor="#888"),
                whiskerprops=dict(color="#888"), capprops=dict(color="#888"), zorder=1)
    random.seed(3)
    for r in rows:
        jx = random.uniform(-0.13, 0.13)
        ys = [r["MH_tumor_skin"], r["MH_tumor_blood"], r["MH_skin_blood"]]
        xs = [jx, 1 + jx, 2 + jx]
        axB.plot(xs, ys, "-", color=_phen_color(r["phenotype"]), lw=1.0, alpha=0.55, zorder=2)
        axB.scatter(xs, ys, s=26, color=_phen_color(r["phenotype"]), edgecolor="white",
                    linewidth=0.5, zorder=3)
    axB.set_xticks([0, 1, 2])
    axB.set_xticklabels(["Tumor–Skin", "Tumor–Blood", "Skin–Blood"], fontsize=14)
    axB.set_ylabel("Morisita–Horn index", fontsize=16, fontweight="bold")
    axB.set_ylim(0, 1.06)
    axB.tick_params(axis="y", labelsize=13)
    for s in ("top", "right"):
        axB.spines[s].set_visible(False)

    def bracket(ax, x1, x2, y, p, dh=0.02):
        ax.plot([x1, x1, x2, x2], [y, y + dh, y + dh, y], color="black", lw=1.2)
        ax.text((x1 + x2) / 2, y + dh, _stars(p), ha="center", va="bottom", fontsize=13)

    bracket(axB, 0, 2, 0.90, p_ts_sb)
    bracket(axB, 1, 2, 0.80, p_tb_sb)
    axB.plot([0, 0, 1, 1], [0.70, 0.72, 0.72, 0.70], color="#999", lw=1.0)
    axB.text(0.5, 0.725, _stars(p_ts_tb), ha="center", va="bottom", fontsize=10, color="#555")
    axB.text(0.03, 0.98, "Friedman p = %.3f" % fr.pvalue, transform=axB.transAxes,
             ha="left", va="top", fontsize=11, color="#333")
    axB.legend(handles=[Line2D([0], [0], color=ENDEMIC, marker="o", lw=1.5, label="Endemic KS"),
                        Line2D([0], [0], color=EPIDEMIC, marker="o", lw=1.5, label="Epidemic KS")],
               loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False,
               fontsize=LEG_FS, columnspacing=1.4, handletextpad=0.5)
    axB.set_title("Pairwise repertoire overlap", fontsize=TITLE_FS, fontweight="bold", pad=34)

    # ---------- Panel C: tumor-repertoire partition ----------
    axC = fig.add_subplot(gs[0, 2])
    seg_keys = ["ab_tumor_only", "ab_shared_skin_only", "ab_shared_blood_only", "ab_shared_all3"]
    seg_lab = ["Tumor-only", "Shared w/ skin only", "Shared w/ blood only", "Shared w/ skin and blood"]
    seg_col = ["#d9d9d9", C_SKIN, C_BLOOD, "#e6ab02"]
    xC = np.arange(len(order))
    bottom = np.zeros(len(order))
    for k, c in zip(seg_keys, seg_col):
        vals = np.array([r[k] for r in order])
        axC.bar(xC, vals, bottom=bottom, color=c, width=0.8, edgecolor="white", linewidth=0.5)
        bottom += vals
    axC.set_xticks(xC)
    axC.set_xticklabels([r["patient_id"].replace("008_", "") for r in order], rotation=60, fontsize=12)
    for tick, r in zip(axC.get_xticklabels(), order):
        tick.set_color(_phen_color(r["phenotype"]))
    axC.set_ylabel("Fraction of tumor repertoire\n(abundance-weighted)", fontsize=16, fontweight="bold")
    axC.set_ylim(0, 1.0)
    axC.set_xlim(-0.7, len(order) - 0.3)
    axC.tick_params(axis="y", labelsize=13)
    for s in ("top", "right"):
        axC.spines[s].set_visible(False)
    axC.axvline(n_end - 0.5, color="#999", ls="--", lw=1)
    trC = axC.get_xaxis_transform()
    axC.text((n_end - 1) / 2, -0.13, "Endemic KS", transform=trC, ha="center", va="top",
             color=ENDEMIC, fontsize=15, fontweight="bold")
    axC.text((n_end + len(order) - 1) / 2, -0.13, "Epidemic KS", transform=trC, ha="center",
             va="top", color=EPIDEMIC, fontsize=15, fontweight="bold")
    axC.legend(handles=[Patch(facecolor=c, label=l) for c, l in zip(seg_col, seg_lab)],
               loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False,
               fontsize=LEG_FS, columnspacing=1.4, handletextpad=0.5)
    axC.set_title("Where tumor clones are detected", fontsize=TITLE_FS, fontweight="bold", pad=52)

    for ax, letter in [(axA, "A"), (axB, "B"), (axC, "C")]:
        ax.text(-0.13, 1.23, letter, transform=ax.transAxes, fontsize=_PANEL_LETTER_SIZE,
                fontweight="bold", va="top")

    out = Path(out_dir) / "Supplementary_Figure_03.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out
