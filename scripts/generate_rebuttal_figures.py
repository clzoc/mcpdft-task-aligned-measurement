#!/usr/bin/env python3
"""Generate three dedicated vector rebuttal figures for Response_to_Reviewers.pdf
addressing Reviewer 1 Major Comments 1, 2, and 3 directly with controlled .R1 vs .R2 data.
Saved into R2_manuscript/figures_rebuttal/ (never touches main manuscript figures/).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.ticker as mticker
import numpy as np

R2_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = R2_DIR / "data"
OUT_DIR = R2_DIR / "figures_rebuttal"
OUT_DIR.mkdir(exist_ok=True)

sys.path.insert(0, str(R2_DIR / "scripts"))
from nature_style import (
    C_BAL, C_BAL_BAR, C_BAL_L, C_INK, C_MUTED, C_PDFT, C_PDFT_BAR, C_PDFT_L,
    C_RHR, C_RHR_BAR, C_RHR_L, C_SP, C_SP_L,
    FS_INNER, FS_TITLE, apply_nature_rc, cubic_spline_xy, panel_label, style_ax,
)

apply_nature_rc()


# =============================================================================
# REBUTTAL FIGURE R1 (Major Comment 1)
# =============================================================================
def make_figR1() -> None:
    d1 = json.loads((DATA_DIR / "results_01_budget_and_controls_eq.json").read_text())

    fig = plt.figure(figsize=(6.95, 5.85), facecolor="#FFFFFF")
    gs = fig.add_gridspec(2, 2, hspace=0.45, wspace=0.30,
                          left=0.095, right=0.985, top=0.855, bottom=0.088)

    budgets_r1 = np.array([30, 60, 120, 240], dtype=float)
    r1_data = {
        "n2": {
            "title": r".R1 Audit — N$_2$ (1.10 Å, DQG SDP)",
            "U30_mu0": [22.78, 15.54, 13.21, 8.12],
            "U30_mu2": [6.80,  4.02,  5.16,  3.33],
            "S15_mu2": [7.98,  4.27,  3.35,  3.01],
            "R15_mu2": [8.72,  4.73,  4.26,  1.95],
            "R2_bal":  [d1["molecules"]["n2"]["arms"]["Derandomize_Dense_Balance"]["by_budget"][str(b)]["F"]["rmse"] for b in (30000,60000,120000,240000)],
        },
        "co": {
            "title": r".R1 Audit — CO (1.128 Å, DQG SDP)",
            "U30_mu0": [18.17, 14.24, 10.91, 6.18],
            "U30_mu2": [6.75,  5.92,  3.70,  2.17],
            "S15_mu2": [9.83,  4.49,  2.26,  2.53],
            "R15_mu2": [10.56, 4.89,  3.00,  1.96],
            "R2_bal":  [d1["molecules"]["co"]["arms"]["Derandomize_Dense_Balance"]["by_budget"][str(b)]["F"]["rmse"] for b in (30000,60000,120000,240000)],
        },
    }

    r1_curves = [
        ("U30_mu0", r".R1 Uniform30 ($\mu{=}0$)",        "#7F8894", "v", ":",  1.50, 5.2),
        ("U30_mu2", r".R1 Uniform30 ($\mu{=}2$)",        C_SP,      "^", "--", 1.55, 5.2),
        ("R15_mu2", r".R1 Random15 ($\mu{=}2$)",         C_RHR,     "d", "-.", 1.65, 6.0),
        ("S15_mu2", r".R1 Select15 ($\mu{=}2$)",         C_PDFT,    "s", "-",  1.65, 5.2),
        ("R2_bal",  r".R2 Joint design (0 SDP)",         C_BAL,     "o", "-",  2.05, 5.6),
    ]

    axes_top = []
    for col, mkey in enumerate(("n2", "co")):
        ax = fig.add_subplot(gs[0, col])
        axes_top.append(ax)
        style_ax(ax, grid=False)
        md = r1_data[mkey]
        ax.axhline(1.6, color="#868E96", lw=0.80, ls="--", zorder=1)
        if col == 0:
            ax.text(27.5, 1.38, r"1.6 m$E_{\mathrm{h}}$", fontsize=7.4, color="#555B62", va="top", ha="left")
        for ck, clbl, ccol, cmk, cls, clw, cms in r1_curves:
            ys = np.array(md[ck], dtype=float)
            ax.plot(budgets_r1, ys, color=ccol, marker=cmk, ls=cls, lw=clw, ms=cms,
                    markerfacecolor="#FFFFFF", markeredgecolor=ccol, markeredgewidth=1.35,
                    label=clbl, zorder=5 if ck == "R2_bal" else 3.5)

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks([30, 60, 120, 240])
        ax.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
        ax.set_xticklabels(["30k", "60k", "120k", "240k"], fontsize=FS_INNER)
        ax.set_xlim(25.5, 280)
        ax.set_ylim(0.30, 38)
        ax.set_xlabel(r"Total shot budget $B$", fontsize=9.0)
        if col == 0:
            ax.set_ylabel(r"MC-PDFT $E_F$ RMSE (m$E_{\mathrm{h}}$)", fontsize=9.0)
        ax.set_title(md["title"], fontsize=9.0, fontweight="bold", color=C_INK, pad=6)
        if col == 0:
            ax.annotate(r"$\mu{:}0{\to}2$ drives drop" + "\n" + r"(Select15 $\approx$ Random15)",
                        xy=(120, 4.75), xytext=(0.55, 0.77), textcoords="axes fraction",
                        fontsize=7.0, fontweight="bold", color=C_RHR, ha="center", va="top",
                        bbox=dict(facecolor="#FFFFFF", edgecolor="none", alpha=0.88, pad=0.4),
                        arrowprops=dict(arrowstyle="-|>,head_length=0.22,head_width=0.11",
                                        color=C_RHR, lw=0.80))
        else:
            ax.annotate(".R2 joint derandomized design\n(0 SDP, 5-batch fit)",
                        xy=(116, 0.66), xytext=(0.36, 0.045), textcoords="axes fraction",
                        fontsize=7.1, fontweight="bold", color=C_BAL, ha="center", va="bottom",
                        arrowprops=dict(arrowstyle="-|>,head_length=0.22,head_width=0.11",
                                        color=C_BAL, lw=0.80, connectionstyle="arc3,rad=0.14"))
        panel_label(ax, ["a", "b"][col], x=-0.20 if col == 0 else -0.15, y=1.05)

    handles, labels = axes_top[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.52, 0.992),
               ncol=3, frameon=False, handlelength=1.8, columnspacing=1.05, labelspacing=0.32, fontsize=7.6)

    # Panel c: .R2 Strictly Decoupled Hierarchy (Exact E_F variance reduction over random O(n))
    ax_c = fig.add_subplot(gs[1, 0])
    style_ax(ax_c, grid=False)
    mols_c = ["N$_2$\n1.10 Å", "CO\n1.13 Å", "C$_2$\n1.25 Å", "N$_2$\n2.40 Å", "Cr$_2$\n24q"]
    sd_rnd  = [math.sqrt(v) for v in (2.17, 1.80, 4.94, 1.240, 1.357)]
    sd_pool = [math.sqrt(v) if v is not None else np.nan for v in (1.27, 1.11, 2.55, None, None)]
    sd_iso  = [math.sqrt(v) if v is not None else np.nan for v in (0.78, 0.63, 2.03, 0.258, None)]
    sd_h    = [math.sqrt(v) for v in (0.69, 0.55, 1.44, 0.088, 0.639)]
    sd_hf   = [math.sqrt(v) for v in (0.60, 0.47, 1.28, 0.079, 0.404)]

    vr_pool = [(r / p) ** 2 if not np.isnan(p) else np.nan for r, p in zip(sd_rnd, sd_pool)]
    vr_iso  = [(r / i) ** 2 if not np.isnan(i) else np.nan for r, i in zip(sd_rnd, sd_iso)]
    vr_h    = [(r / h) ** 2 for r, h in zip(sd_rnd, sd_h)]
    vr_hf   = [(r / b) ** 2 for r, b in zip(sd_rnd, sd_hf)]

    xc = np.arange(len(mols_c))
    wc = 0.19
    ax_c.axhline(1.0, color=C_RHR, lw=0.90, ls="-.", zorder=1)

    bar_handles = []
    for vals, off, fc, lbl in [
        (vr_pool, -1.5, C_RHR_L,   "Pool of 500"),
        (vr_iso,  -0.5, C_SP_L,    "Isotropic"),
        (vr_h,    +0.5, C_PDFT_L,  "H-only design"),
        (vr_hf,   +1.5, C_BAL_BAR, "Joint design"),
    ]:
        for xi, v in zip(xc, vals):
            if not np.isnan(v):
                b = ax_c.bar(xi + off * wc, v, width=wc * 0.90, facecolor=fc, edgecolor=C_INK, lw=0.62,
                             label=lbl if xi == 0 else None, zorder=3)
                if xi == 0:
                    bar_handles.append(b)
    ax_c.text(3 + 1.5 * wc, vr_hf[3] + 0.4, f"{vr_hf[3]:.1f}×", ha="center", va="bottom",
              fontsize=7.3, fontweight="bold", color=C_BAL)
    ax_c.text(4 + 1.5 * wc, vr_hf[4] + 0.35, f"{vr_hf[4]:.1f}×", ha="center", va="bottom",
              fontsize=7.2, fontweight="bold", color=C_BAL)

    h_c, l_c = ax_c.get_legend_handles_labels()
    h_c.append(Line2D([0], [0], color=C_RHR, lw=0.95, ls="-."))
    l_c.append(r"Random Haar = 1$\times$")
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(mols_c, fontsize=7.5)
    ax_c.set_ylabel(r"Exact $E_F$ var. reduction ($\times$)", fontsize=8.8)
    ax_c.set_ylim(0, 18.8)
    ax_c.set_title(r".R2 Decoupled Gains (Identical WLS, 0 SDP)", fontsize=8.8, fontweight="bold", color=C_INK, pad=5)
    ax_c.legend(h_c, l_c, frameon=False, fontsize=7.0, loc="upper left", ncol=1,
                handlelength=1.05, handletextpad=0.35, labelspacing=0.18)
    panel_label(ax_c, "c", x=-0.20, y=1.05)

    # Panel d: .R2 64-stream unbiasedness verification (C2, CO, N2 at 120k)
    ax_d = fig.add_subplot(gs[1, 1])
    style_ax(ax_d, grid=False)
    cats = ["C$_2$\n$E_F$", "CO\n$E_F$", "N$_2$\n$E_F$", "C$_2$\n$E_H$", "CO\n$E_H$", "N$_2$\n$E_H$"]
    cross_m, cross_ci, pool_m, pool_ci = [], [], [], []
    for k in ("F", "H"):
        for m in ("c2", "co", "n2"):
            bc = d1["molecules"][m]["bias_control_120k_dense"]
            cross_m.append(bc["cross"][f"{k}_bias"])
            cross_ci.append(1.96 * bc["cross"][f"{k}_bias_se"])
            pool_m.append(bc["pooled"][f"{k}_bias"])
            pool_ci.append(1.96 * bc["pooled"][f"{k}_bias_se"])
    xd = np.arange(len(cats))
    wd = 0.36
    ax_d.axhline(0.0, color=C_INK, lw=0.80, zorder=2)
    ax_d.bar(xd - wd / 2, cross_m, width=wd * 0.88, yerr=cross_ci, capsize=2.0,
             error_kw=dict(lw=0.85, ecolor=C_INK), facecolor=C_BAL_BAR, edgecolor=C_INK, lw=0.65,
             label="5-batch split fit", zorder=4)
    ax_d.bar(xd + wd / 2, pool_m, width=wd * 0.88, yerr=pool_ci, capsize=2.0,
             error_kw=dict(lw=0.85, ecolor=C_RHR), facecolor=C_RHR_L, edgecolor=C_INK, lw=0.65,
             label="Unsplit fit (>10σ bias)", zorder=3)
    ax_d.axvline(2.5, color="#CBD3DC", lw=0.75, ls="--")
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels(cats, fontsize=7.5)
    ax_d.set_ylabel(r"Mean error, 64 streams (m$E_{\mathrm{h}}$)", fontsize=8.8)
    ax_d.set_ylim(-4.25, 1.05)
    ax_d.set_title(r".R2 Split vs. Unsplit Weighting (120k)", fontsize=8.8, fontweight="bold", color=C_INK, pad=5)
    ax_d.legend(frameon=False, fontsize=7.2, loc="lower left", handlelength=1.0, labelspacing=0.16)
    panel_label(ax_d, "d", x=-0.15, y=1.05)

    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"figR1_decoupling_r1_vs_r2.{ext}", dpi=300)
    plt.close(fig)
    print("Saved polished figR1_decoupling_r1_vs_r2.{pdf,png}")


# =============================================================================
# REBUTTAL FIGURE R2 (Major Comment 2)
# =============================================================================
def make_figR2() -> None:
    fig = plt.figure(figsize=(6.95, 3.20), facecolor="#FFFFFF")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.18, 1.0], wspace=0.30,
                          left=0.095, right=0.985, top=0.775, bottom=0.185)

    ax = fig.add_subplot(gs[0, 0])
    style_ax(ax, grid=False)
    labels_a = [
        "N$_2$ 1.10\n(.R1)", "CO\n(.R1)", "N$_2$ 1.60\n(.R1)",
        "N$_2$ 1.10\n(.R2)", "CO\n(.R2)", "N$_2$ 1.60\n(.R2)", "N$_2$ 2.50\n(.R2)", "C$_2$\n(.R2)",
    ]
    sn = json.loads(Path(__file__).resolve().parent.parent / "runs" / "r1_audit" / "scan_npe.json".read_text())
    s15_f = {x["bond_angstrom"]: x["absolute_rmse_mEh"] for s in sn["select15_mu2"]["summary"] if s["metric"] == "F" for x in s["pointwise_absolute_rmse_mEh"]}

    cls_err = [3.35, 2.16, 3.74, 4.38, 8.06, 18.10, 70.88, 13.50]
    q_err   = [3.35, 2.26, s15_f[1.6], 0.75, 0.68, 0.62, 0.29, 1.06]

    xa = np.arange(len(labels_a))
    wa = 0.36
    ax.axhline(1.6, color="#868E96", lw=0.80, ls="--", zorder=1)
    ax.axvline(2.5, color="#B8C2CC", lw=0.90, ls=":", zorder=2)

    ax.bar(xa[:3] - wa / 2, cls_err[:3], width=wa * 0.88, facecolor="#D6DCE5", edgecolor=C_INK, lw=0.65,
           label=".R1 Classical DQG $D_0$", zorder=3)
    ax.bar(xa[:3] + wa / 2, q_err[:3],   width=wa * 0.88, facecolor=C_RHR_BAR, edgecolor=C_INK, lw=0.65,
           label=r".R1 Select15 ($\mu{=}2$)", zorder=3)
    ax.bar(xa[3:] - wa / 2, cls_err[3:], width=wa * 0.88, facecolor=C_SP_L,    edgecolor=C_INK, lw=0.65,
           label=".R2 Classical SP (0 shots)", zorder=3)
    ax.bar(xa[3:] + wa / 2, q_err[3:],   width=wa * 0.88, facecolor=C_BAL_BAR, edgecolor=C_INK, lw=0.65,
           label=".R2 Joint design", zorder=3)

    ax.set_yscale("log")
    ax.set_ylim(0.18, 220)
    ax.set_xticks(xa)
    ax.set_xticklabels(labels_a, fontsize=6.8)
    ax.set_ylabel(r"$E_F$ error at 120k (m$E_{\mathrm{h}}$, log)", fontsize=8.6)
    ax.set_title(r"Classical Reference vs. Quantum $E_F$ Error", fontsize=8.8, fontweight="bold", color=C_INK, pad=6)
    ax.text(1.0, 125, r".R1 $D_0 \approx$ Select15", ha="center", va="top", fontsize=7.0, fontweight="bold", color=C_RHR)
    ax.text(5.1, 165, ".R2 6–240× below SP, all <1.6", ha="center", va="top", fontsize=7.0, fontweight="bold", color=C_BAL)
    h_a, l_a = ax.get_legend_handles_labels()
    fig.legend(h_a, l_a, loc="upper left", bbox_to_anchor=(0.06, 0.992), ncol=2, frameon=False,
               handlelength=1.0, handletextpad=0.35, columnspacing=0.90, labelspacing=0.25, fontsize=7.1)
    panel_label(ax, "a", x=-0.18, y=1.06)

    # Panel b: Complete classical compute cost
    ax_b = fig.add_subplot(gs[0, 1])
    style_ax(ax_b, grid=False)
    stages = [".R1 SDP\nN$_2$ 16q", ".R1 SDP\nScan", ".R2 Stp 1\n16–24q", ".R2 Stp 2\n16q", ".R2 Stp 2\n24q Cr$_2$", ".R2 Stp 4\n16–24q"]
    t_hi   = [179.0, 208.0, 0.20, 32.1, 232.0, 0.80]
    cols_b = [C_RHR_BAR, C_RHR_BAR, C_PDFT_L, C_BAL_L, C_BAL_BAR, C_PDFT_BAR]
    xb = np.arange(len(stages))
    for i in range(len(stages)):
        ax_b.bar(xb[i], t_hi[i], width=0.56, facecolor=cols_b[i], edgecolor=C_INK, lw=0.68, zorder=3)
    lbls_b = ["144–179s\n(6–17 GB)", "160–208s\n(SDP)", "0.04–0.2s", "19–32s\n(1× pre)", "182–232s\n(24q pre)", "0.1–0.8s\n(>1000×)"]
    for i, (yh, lt) in enumerate(zip(t_hi, lbls_b)):
        ax_b.text(xb[i], yh * 1.25, lt, ha="center", va="bottom", fontsize=6.4,
                  fontweight="bold" if i in (0, 5) else "normal",
                  color=C_RHR if i < 2 else (C_PDFT if i == 5 else C_INK), linespacing=1.05)
    ax_b.axvline(1.5, color="#B8C2CC", lw=0.90, ls=":", zorder=2)
    ax_b.set_yscale("log")
    ax_b.set_ylim(0.015, 2200)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(stages, fontsize=6.7)
    ax_b.set_ylabel("Wall-clock runtime (s, log)", fontsize=8.6)
    ax_b.set_title("Classical Compute Cost (.R1 SDP vs. .R2 Poly.)", fontsize=8.8, fontweight="bold", color=C_INK, pad=6)
    panel_label(ax_b, "b", x=-0.18, y=1.06)

    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"figR2_anchor_and_cost_r1_vs_r2.{ext}", dpi=300)
    plt.close(fig)
    print("Saved polished figR2_anchor_and_cost_r1_vs_r2.{pdf,png}")


# =============================================================================
# REBUTTAL FIGURE R3 (Major Comment 3)
# =============================================================================
def make_figR3() -> None:
    fig = plt.figure(figsize=(6.95, 2.85), facecolor="#FFFFFF")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.0, 1.15], wspace=0.33,
                          left=0.082, right=0.988, top=0.845, bottom=0.265)

    matched = json.loads((DATA_DIR / "matched_dense_controls.json").read_text())
    mf = matched["summary"]["f"]
    mh = matched["summary"]["h"]
    assert math.isclose(mf["pooled"], 1.64, abs_tol=0.01)
    assert math.isclose(mf["maximum"], 2.06, abs_tol=0.01)
    assert math.isclose(mf["relative"], 2.13, abs_tol=0.01)
    assert math.isclose(mf["npe"], 5.37, abs_tol=0.01)
    assert math.isclose(mh["npe"], 14.75, abs_tol=0.01)

    arms = [
        (".R1\nU30\nμ=0",      "#B8C0CA", 10.63, 15.55, 6.55, 15.88, 19.88),
        (".R1\nU30\nμ=2",      C_SP_L,    4.48,  6.49,  4.59, 11.77, 13.52),
        (".R1\nR15\nμ=2",      C_RHR_L,   3.64,  5.04,  3.42, 9.23,  12.78),
        (".R1\nS15\nμ=2",      C_RHR_BAR, 3.40,  4.48,  3.89, 10.84, 13.28),
        (".R2\nRand.\nHaar",  "#F4B886", mf["pooled"], mf["maximum"], mf["relative"], mf["npe"], mh["npe"]),
        (".R2\nH-only",        C_PDFT_L,  0.83,  1.10,  1.15, 2.66,  4.18),
        (".R2\nJoint",         C_BAL_BAR, 0.71,  0.94,  1.00, 2.27,  4.13),
    ]
    x = np.arange(len(arms))

    # Panel a: Pointwise E_F RMSE
    ax_a = fig.add_subplot(gs[0, 0])
    style_ax(ax_a, grid=False)
    ax_a.axhline(1.6, color="#868E96", lw=0.80, ls="--", zorder=1)
    ax_a.axvline(3.5, color="#B8C2CC", lw=0.85, ls=":", zorder=2)
    for i, (_, fc, pool_f, max_f, _, _, _) in enumerate(arms):
        ax_a.bar(i, pool_f, width=0.62, facecolor=fc, edgecolor=C_INK, lw=0.62, zorder=3)
        ax_a.scatter([i], [max_f], s=22, marker="d", facecolor="#FFFFFF", edgecolor=C_INK, lw=0.95, zorder=5)
    ax_a.text(5.72, 2.45, "0.71\n(max 0.94)", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=C_BAL)
    ax_a.annotate("", xy=(6.0, 1.15), xytext=(5.72, 2.38),
                  arrowprops=dict(arrowstyle="-|>,head_length=0.18,head_width=0.09", color=C_BAL, lw=0.75))
    ax_a.text(3, 4.90, "3.40", ha="center", va="bottom", fontsize=6.6, color=C_RHR, fontweight="bold")
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([a[0] for a in arms], fontsize=6.0)
    ax_a.set_ylabel(r"Pointwise $E_F$ RMSE (m$E_{\mathrm{h}}$)", fontsize=8.4)
    ax_a.set_ylim(0, 17.5)
    ax_a.set_title(r"Pointwise (bar=pool, $\diamond$=max)", fontsize=8.3, fontweight="bold", color=C_INK, pad=5)
    panel_label(ax_a, "a", x=-0.24, y=1.06)

    # Panel b: Relative Delta E_F(R) RMSE
    ax_b = fig.add_subplot(gs[0, 1])
    style_ax(ax_b, grid=False)
    ax_b.axhline(1.6, color="#868E96", lw=0.80, ls="--", zorder=1)
    ax_b.axvline(3.5, color="#B8C2CC", lw=0.85, ls=":", zorder=2)
    for i, (_, fc, _, _, rel_f, _, _) in enumerate(arms):
        ax_b.bar(i, rel_f, width=0.62, facecolor=fc, edgecolor=C_INK, lw=0.62, zorder=3)
    ax_b.text(3, 3.89 + 0.25, "3.89", ha="center", va="bottom", fontsize=6.7, color=C_RHR, fontweight="bold")
    ax_b.text(5.85, 1.95, "1.00\n(<1.6)", ha="center", va="bottom", fontsize=6.7, color=C_BAL, fontweight="bold")
    ax_b.annotate("", xy=(6.0, 1.06), xytext=(5.85, 1.90),
                  arrowprops=dict(arrowstyle="-|>,head_length=0.18,head_width=0.09", color=C_BAL, lw=0.75))
    ax_b.set_xticks(x)
    ax_b.set_xticklabels([a[0] for a in arms], fontsize=6.0)
    ax_b.set_ylabel(r"Relative $\Delta E_F(R)$ RMSE (m$E_{\mathrm{h}}$)", fontsize=8.4)
    ax_b.set_ylim(0, 7.8)
    ax_b.set_title(r"Relative $\Delta E_F(R)$ vs. 1.10 Å", fontsize=8.3, fontweight="bold", color=C_INK, pad=5)
    panel_label(ax_b, "b", x=-0.24, y=1.06)

    # Panel c: Per-stream NPE (E_F filled + E_H hatched)
    ax_c = fig.add_subplot(gs[0, 2])
    style_ax(ax_c, grid=False)
    ax_c.axvline(3.5, color="#B8C2CC", lw=0.85, ls=":", zorder=2)
    wc = 0.36
    for i, (_, fc, _, _, _, npe_f, npe_h) in enumerate(arms):
        ax_c.bar(i - wc / 2, npe_f, width=wc * 0.90, facecolor=fc, edgecolor=C_INK, lw=0.60,
                 label=r"$E_F$ NPE" if i == 6 else None, zorder=3)
        ax_c.bar(i + wc / 2, npe_h, width=wc * 0.90, facecolor="#FFFFFF", edgecolor=C_INK, lw=0.60,
                 hatch="///", label=r"$E_H$ NPE" if i == 6 else None, zorder=3)
    ax_c.text(5.80, 6.2, "2.27", ha="center", va="bottom", fontsize=6.7, fontweight="bold", color=C_BAL)
    ax_c.annotate("", xy=(6 - wc / 2, 2.45), xytext=(5.80, 6.0),
                  arrowprops=dict(arrowstyle="-|>,head_length=0.18,head_width=0.09", color=C_BAL, lw=0.75))
    ax_c.text(3.0, 14.0, "10.8", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=C_RHR)
    ax_c.set_xticks(x)
    ax_c.set_xticklabels([a[0] for a in arms], fontsize=6.0)
    ax_c.set_ylabel(r"Mean per-stream NPE (m$E_{\mathrm{h}}$)", fontsize=8.4)
    ax_c.set_ylim(0, 22.8)
    ax_c.set_title("Per-Stream NPE (4.8× Drop)", fontsize=8.3, fontweight="bold", color=C_INK, pad=5)
    ax_c.legend(frameon=False, fontsize=6.9, loc="upper right", handlelength=1.05, labelspacing=0.14)
    panel_label(ax_c, "c", x=-0.20, y=1.06)

    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"figR3_n2_scan_r1_vs_r2.{ext}", dpi=300)
    plt.close(fig)
    print("Saved polished figR3_n2_scan_r1_vs_r2.{pdf,png}")


if __name__ == "__main__":
    make_figR1()
    make_figR2()
    make_figR3()
