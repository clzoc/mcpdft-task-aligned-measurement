#!/usr/bin/env python3
"""Generate Figures 2, 3, and 4 at exact 1:1 double-column width (7.48 in = 190 mm)
for pure full-depth dense O(n) derandomized shadows comparing:
  - derandomize-dense (H+F) (T_{H+F}, royal blue C_BAL, circle 'o', solid)
  - derandomize-dense (H)   (T_H,     emerald teal C_PDFT, square 's', dashed)
  - random-dense            (Haar,    coral-orange C_RHR, narrow diamond 'd', dash-dot)
Strict 15 pt panel letters, 10 pt titles/axis labels, 8 pt internal text,
white-filled colored-border markers, cubic-spline smoothed curves, zero colons (:).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
import matplotlib.ticker as mticker
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nature_style import (
    C_BAL, C_BAL_BAR, C_BAL_L, C_DENSE, C_DENSE_BAR, C_DENSE_L,
    C_HAAR, C_HAAR_BAR, C_HAAR_L, C_INK, C_MINT, C_MUTED,
    C_PDFT, C_PDFT_BAR, C_PDFT_L, C_RHR, C_RHR_BAR, C_RHR_L, C_SP, C_SP_L,
    FS_INNER, FS_TITLE, TWO_COL_IN, apply_nature_rc, cubic_spline_xy,
    draw_half_violin, draw_molecule_3d, panel_label, strip_tag, style_ax,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
FIG_DIR = Path(__file__).resolve().parent.parent / "figures"
FIG_DIR.mkdir(exist_ok=True)

apply_nature_rc()


# =============================================================================
# FIGURE 2: Shot-Budget Scaling, Unscaled Components & 5-Fold Bias Audit
# =============================================================================
def make_fig2() -> None:
    d1 = json.loads((DATA_DIR / "results_01_budget_and_controls_eq.json").read_text())
    lit = json.loads((DATA_DIR / "results_literature_fcs_sv2rdm.json").read_text())
    budgets = np.array(d1["budgets"], dtype=float) / 1e3

    fig = plt.figure(figsize=(TWO_COL_IN, 6.26), facecolor="#FFFFFF")
    gs_outer = fig.add_gridspec(1, 2, width_ratios=[2.08, 1.04], wspace=0.32,
                                left=0.092, right=0.988, top=0.858, bottom=0.092)
    gs_left = gs_outer[0].subgridspec(2, 2, hspace=0.34, wspace=0.28)
    gs_right = gs_outer[1].subgridspec(2, 1, hspace=0.34)

    arm_cfg = [
        ("sv2RDM",                    "sv2RDM",                 C_DENSE, "v", (0, (4.5, 1.8, 1.2, 1.8)), 1.55, 5.4),
        ("FCS",                       "FCS",                    C_HAAR,  "^", ":",                       1.60, 5.5),
        ("MatchedK_RandHaar",         "random Haar", C_RHR,  "d", "-.",                      1.65, 6.2),
        ("Derandomize_Dense_H",       r"derandomize ($H$)",     C_PDFT,  "s", "--",                      1.70, 5.2),
        ("Derandomize_Dense_Balance", r"derandomize ($H{+}F$)", C_BAL,   "o", "-",                       2.05, 5.8),
    ]

    axes_b = {}
    for row, (obs, obs_lbl, ylims) in enumerate([
        ("F", r"MC-PDFT $E_F$ RMSE (m$E_{\mathrm{h}}$)", (0.28, 130)),
        ("H", r"Hamiltonian $E_H$ RMSE (m$E_{\mathrm{h}}$)", (0.55, 165)),
    ]):
        for col, (mol, mtag, m3d) in enumerate([
            ("c2", "C$_2$ (1.25 Å)",  "C2"),
            ("co", "CO (1.128 Å)",    "CO"),
        ]):
            ax = fig.add_subplot(gs_left[row, col])
            axes_b[(row, col)] = ax
            style_ax(ax, grid=False)
            md = d1["molecules"][mol]

            ax.axhline(1.6, color="#868E96", lw=0.80, ls="--", zorder=1)
            if col == 0:
                ax.text(11.4, 1.28 if row == 0 else 1.88, r"1.6 m$E_{\mathrm{h}}$",
                        fontsize=FS_INNER, color="#555B62",
                        va="top" if row == 0 else "bottom", ha="left")

            for akey, albl, acol, amk, als, alw, ams in arm_cfg:
                arm = lit["equilibrium"][mol][akey] if akey in ("FCS", "sv2RDM") else md["arms"][akey]
                ys = np.array([arm["by_budget"][str(int(b * 1000))][obs]["rmse"] for b in budgets])
                lo = np.array([arm["by_budget"][str(int(b * 1000))][obs]["ci95"][0] for b in budgets])
                hi = np.array([arm["by_budget"][str(int(b * 1000))][obs]["ci95"][1] for b in budgets])
                bx_s, ys_s, kidx = cubic_spline_xy(budgets, ys, logx=True, logy=True)
                _, lo_s, _ = cubic_spline_xy(budgets, lo, logx=True, logy=True)
                _, hi_s, _ = cubic_spline_xy(budgets, hi, logx=True, logy=True)
                alpha_ci = 0.08 if akey in ("FCS", "sv2RDM") else (0.11 if akey == "Derandomize_Dense_H" else 0.14)
                ax.fill_between(bx_s, lo_s, hi_s, color=acol, alpha=alpha_ci, lw=0, zorder=2)
                zord = {"Derandomize_Dense_Balance": 6.0, "Derandomize_Dense_H": 5.0,
                        "MatchedK_RandHaar": 4.2, "FCS": 3.4, "sv2RDM": 3.2}[akey]
                ax.plot(bx_s, ys_s, color=acol, marker=amk, markevery=kidx, ls=als, lw=alw, ms=ams,
                        markerfacecolor="#FFFFFF", markeredgecolor=acol, markeredgewidth=1.35, label=albl,
                        zorder=zord)

            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xticks([12, 30, 60, 120, 240])
            ax.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
            ax.set_xlim(10.0, 290)
            ax.set_ylim(*ylims)

            if col == 0:
                ax.set_ylabel(obs_lbl, fontsize=FS_TITLE)
            ax.set_xticklabels(["12k", "30k", "60k", "120k", "240k"], fontsize=FS_INNER)
            if row == 0:
                strip_tag(ax, mtag, loc="top-left", fontsize=FS_TITLE, fontweight="normal")
                draw_molecule_3d(ax, m3d, cx=0.82, cy=0.88, scale=0.92, zorder=15)
                if col == 0:
                    d60 = md["arms"]["Derandomize_Dense_Balance"]["by_budget"]["60000"]["F"]["rmse"]
                    ax.annotate(
                        r"$E_F<1.6$ at 60k",
                        xy=(57, d60), xytext=(0.04, 0.05), textcoords="axes fraction",
                        fontsize=7.4, fontweight="bold", color=C_BAL,
                        arrowprops=dict(arrowstyle="-|>,head_length=0.25,head_width=0.12",
                                        color=C_BAL, lw=0.85, connectionstyle="arc3,rad=-0.20"),
                    )
                else:
                    d30 = md["arms"]["Derandomize_Dense_Balance"]["by_budget"]["30000"]["F"]["rmse"]
                    ax.annotate(
                        r"$E_F<1.6$ at 30k",
                        xy=(30, d30), xytext=(0.04, 0.05), textcoords="axes fraction",
                        fontsize=7.4, fontweight="bold", color=C_BAL,
                        arrowprops=dict(arrowstyle="-|>,head_length=0.25,head_width=0.12",
                                        color=C_BAL, lw=0.85, connectionstyle="arc3,rad=-0.16"),
                    )
            else:
                ax.set_xlabel(r"Total shot budget $B$", fontsize=FS_TITLE)
                if col == 0:
                    h240 = md["arms"]["Derandomize_Dense_Balance"]["by_budget"]["240000"]["H"]["rmse"]
                    ax.annotate(
                        r"Both $<1.6$ at 240k",
                        xy=(228, h240), xytext=(0.04, 0.05), textcoords="axes fraction",
                        fontsize=7.4, fontweight="bold", color=C_BAL,
                        arrowprops=dict(arrowstyle="-|>,head_length=0.25,head_width=0.12",
                                        color=C_BAL, lw=0.85, connectionstyle="arc3,rad=0.18"),
                    )
                else:
                    h120 = md["arms"]["Derandomize_Dense_Balance"]["by_budget"]["120000"]["H"]["rmse"]
                    ax.annotate(
                        r"Both $<1.6$ at 120k",
                        xy=(116, h120), xytext=(0.04, 0.05), textcoords="axes fraction",
                        fontsize=7.4, fontweight="bold", color=C_BAL,
                        arrowprops=dict(arrowstyle="-|>,head_length=0.25,head_width=0.12",
                                        color=C_BAL, lw=0.85, connectionstyle="arc3,rad=0.16"),
                    )

            lbl = ["a", "b", "d", "e"][row * 2 + col]
            panel_label(ax, lbl, x=-0.27 if col == 0 else -0.21, y=1.03)

    handles, labels = axes_b[(0, 0)].get_legend_handles_labels()
    # Order row-major for ncol=3: Row 1 = H+F, H, random O(n); Row 2 = FCS, sv2RDM, 95% CI
    h_ord = [handles[4], handles[3], handles[2], handles[1], handles[0],
             Patch(facecolor="#868E96", alpha=0.25, edgecolor="none")]
    l_ord = [labels[4], labels[3], labels[2], labels[1], labels[0], "95% bootstrap CI"]
    fig.legend(h_ord, l_ord, loc="upper center", bbox_to_anchor=(0.50, 0.992),
               ncol=3, frameon=False, handlelength=2.1, columnspacing=1.6,
               labelspacing=0.35, fontsize=FS_INNER)

    # Panel c: Unscaled CO energy-component RMSEs at 120k (5-bar comparison, log scale)
    ax_c = fig.add_subplot(gs_right[0, 0])
    style_ax(ax_c, grid=False)
    comps = [("H", "$E_H$"), ("F", "$E_F$"), ("C", "$E_{\\mathrm{C}}$"), ("ot", "$E_{\\mathrm{ot}}$")]
    x = np.arange(len(comps))
    w = 0.162
    co120 = d1["molecules"]["co"]["arms"]
    ax_c.axhline(1.6, color="#868E96", lw=0.80, ls="--", zorder=1)
    for akey, fc, off in [
        ("Derandomize_Dense_Balance", C_BAL_BAR,   -2.0),
        ("Derandomize_Dense_H",       C_PDFT_L,    -1.0),
        ("MatchedK_RandHaar",         C_RHR_BAR,    0.0),
        ("FCS",                       C_HAAR_BAR,  +1.0),
        ("sv2RDM",                    C_DENSE_BAR, +2.0),
    ]:
        src = lit["equilibrium"]["co"][akey] if akey in ("FCS", "sv2RDM") else co120[akey]
        vals = [src["by_budget"]["120000"][ck]["rmse"] for ck, _ in comps]
        ax_c.bar(x + off * w, vals, width=w * 0.88, facecolor=fc,
                 edgecolor=C_INK, lw=0.60, zorder=3)
    ax_c.set_yscale("log")
    ax_c.set_xticks(x)
    ax_c.set_xticklabels([cl for _, cl in comps], fontsize=FS_INNER)
    ax_c.set_ylabel(r"CO RMSE, 120k (m$E_{\mathrm{h}}$)", fontsize=FS_TITLE)
    ax_c.set_ylim(0.38, 28.0)
    ax_c.text(0.73, 1.88, r"1.6 m$E_{\mathrm{h}}$", fontsize=6.4, color="#555B62",
              ha="center", va="bottom", zorder=6)
    panel_label(ax_c, "c", x=-0.29, y=1.03)

    # Panel f: Pure-Dense 5-Fold Split vs Same-Sample Bias Audit (64 runs)
    ax_f = fig.add_subplot(gs_right[1, 0])
    style_ax(ax_f, grid=False)
    cats = ["C$_2$\n$E_H$", "C$_2$\n$E_F$", "CO\n$E_H$", "CO\n$E_F$"]
    xf = np.arange(len(cats))
    wf = 0.34
    cross_m, cross_se, pool_m, pool_se = [], [], [], []
    for m in ("c2", "co"):
        bc = d1["molecules"][m]["bias_control_120k_dense"]
        for k in ("H", "F"):
            cross_m.append(bc["cross"][f"{k}_bias"])
            cross_se.append(1.96 * bc["cross"][f"{k}_bias_se"])
            pool_m.append(bc["pooled"][f"{k}_bias"])
            pool_se.append(1.96 * bc["pooled"][f"{k}_bias_se"])
    ax_f.axhline(0.0, color=C_INK, lw=0.80, zorder=2)
    ax_f.bar(xf - wf / 2, cross_m, width=wf * 0.88, yerr=cross_se, capsize=2.4,
             error_kw=dict(lw=0.95, ecolor=C_INK), facecolor=C_BAL_BAR,
             edgecolor=C_INK, lw=0.72, label="5-batch split (ours)", zorder=4)
    ax_f.bar(xf + wf / 2, pool_m, width=wf * 0.88, yerr=pool_se, capsize=2.4,
             error_kw=dict(lw=0.95, ecolor=C_RHR), facecolor=C_RHR_L,
             edgecolor=C_INK, lw=0.72, label="Unsplit (>10σ)", zorder=3)
    ax_f.set_xticks(xf)
    ax_f.set_xticklabels(cats, fontsize=FS_INNER)
    ax_f.set_ylabel(r"Signed bias, 64 runs (m$E_{\mathrm{h}}$)", fontsize=FS_TITLE)
    ax_f.set_ylim(-4.25, 1.05)
    ax_f.legend(frameon=False, fontsize=FS_INNER, loc="lower left", handlelength=1.1,
                handletextpad=0.35, labelspacing=0.18)
    panel_label(ax_f, "f", x=-0.29, y=1.03)

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig2_budget_controls_components.{ext}", dpi=320)
    plt.close(fig)
    print("Saved 3-arm pure-dense fig2_budget_controls_components.{pdf,png}")


# =============================================================================
# FIGURE 3: 11-Point N2 Dissociation PES (Balance vs H-only vs Random)
# =============================================================================
def make_fig3() -> None:
    d2 = json.loads((DATA_DIR / "results_02_n2_11pt_pes_eq.json").read_text())
    lit = json.loads((DATA_DIR / "results_literature_fcs_sv2rdm.json").read_text())
    lit_n2 = lit["n2_scan_120k"]
    bonds = np.array(d2["bonds"], dtype=float)
    tags = [f"n2_r{int(round(b * 100)):03d}" for b in bonds]
    geoms = d2["geometries"]

    e_f_ex = np.array([geoms[t]["e_f_exact_ha"] for t in tags])
    e_f_ref = np.array([geoms[t]["e_f_ref_ha"] for t in tags])
    e_f_den = np.array([geoms[t]["e_f_exact_ha"] + 1e-3 * geoms[t]["arms"]["Derandomize_Dense_Balance"]["f_bias"] for t in tags])
    e_f_den_ci = np.array([1.96 * 1e-3 * geoms[t]["arms"]["Derandomize_Dense_Balance"]["f_bias_se"] for t in tags])

    fig = plt.figure(figsize=(TWO_COL_IN, 6.22), facecolor="#FFFFFF")
    gs_outer = fig.add_gridspec(1, 2, width_ratios=[1.02, 1.12], wspace=0.29,
                                left=0.105, right=0.988, top=0.942, bottom=0.092)
    gs_left = gs_outer[0].subgridspec(2, 1, height_ratios=[1.02, 1.08], hspace=0.38)
    gs_right = gs_outer[1].subgridspec(2, 1, height_ratios=[1.02, 1.08], hspace=0.38)

    # Panel a: Total ftPBE PES curve + equilibrium inset
    ax_a = fig.add_subplot(gs_left[0, 0])
    style_ax(ax_a, grid=False)
    b_s, ex_s, kidx_b = cubic_spline_xy(bonds, e_f_ex)
    _, ref_s, _ = cubic_spline_xy(bonds, e_f_ref)
    ax_a.fill_between(b_s, ex_s, ref_s, where=(ref_s >= ex_s),
                      color=C_SP_L, alpha=0.45, lw=0, zorder=1)
    ax_a.plot(b_s, ex_s, color=C_INK, lw=1.85, label="Exact CASCI-RDM ftPBE", zorder=3)
    ax_a.plot(b_s, ref_s, color=C_SP, lw=1.55, ls="--", marker="d", markevery=kidx_b, ms=5.8,
              markerfacecolor="#FFFFFF", markeredgecolor=C_SP, markeredgewidth=1.35,
              label="Classical SP ref. (0 shots)", zorder=2.5)
    ax_a.errorbar(bonds, e_f_den, yerr=e_f_den_ci, fmt="o", color=C_BAL, ms=5.8,
                  markerfacecolor="#FFFFFF", markeredgecolor=C_BAL, markeredgewidth=1.45, lw=1.15, capsize=2.2,
                  label=r"derandomize ($H{+}F$, 120k)", zorder=4)

    ax_a.text(0.14, 0.955, r"$\mathrm{N}_2$ dissociation · CAS(10e,8o)",
              transform=ax_a.transAxes, fontsize=FS_TITLE, fontweight="bold",
              color=C_INK, ha="left", va="top", zorder=15)
    draw_molecule_3d(ax_a, "N2", cx=0.45, cy=0.71, scale=0.88, stretch=True, zorder=14)
    ax_a.annotate(r"SP ref. $+70.9$ m$E_{\mathrm{h}}$",
                  xy=(2.50, e_f_ref[-1]), xytext=(1.34, e_f_ref[-1] + 0.045),
                  fontsize=FS_INNER, fontweight="bold", color=C_SP,
                  arrowprops=dict(arrowstyle="-|>,head_length=0.25,head_width=0.12", color=C_SP, lw=0.85))
    ax_a.set_xlim(0.70, 2.62)
    ax_a.set_ylim(-109.468, -108.800)
    ax_a.set_xlabel(r"Bond length $R$ (Å)", fontsize=FS_TITLE)
    ax_a.set_ylabel(r"MC-PDFT energy $E_F$ ($E_{\mathrm{h}}$)", fontsize=FS_TITLE)
    ax_a.legend(frameon=False, fontsize=FS_INNER, loc="lower right",
                bbox_to_anchor=(1.00, -0.015), handlelength=1.55, labelspacing=0.14)

    e0_eq = float(e_f_ex[np.argmin(np.abs(bonds - 1.10))])
    ax_in = ax_a.inset_axes([0.652, 0.272, 0.324, 0.256])
    ax_in.set_facecolor("#FFFFFF")
    for sp in ("top", "bottom", "left", "right"):
        ax_in.spines[sp].set_linewidth(0.72)
        ax_in.spines[sp].set_color("#5C6670")
    mask_in = (b_s >= 0.95) & (b_s <= 1.30)
    ex_m = 1e3 * (ex_s[mask_in] - e0_eq)
    rf_m = 1e3 * (ref_s[mask_in] - e0_eq)
    ax_in.axhline(0.0, color="#CBD3DC", lw=0.60, ls=":", zorder=0.5)
    ax_in.fill_between(b_s[mask_in], ex_m, rf_m, color=C_SP_L, alpha=0.58, lw=0, zorder=1)
    ax_in.plot(b_s[mask_in], ex_m, color=C_INK, lw=1.45, zorder=3)
    ax_in.plot(b_s[mask_in], rf_m, color=C_SP, lw=1.25, ls="--", zorder=2.5)
    eq_idx = [i for i, bb in enumerate(bonds) if 0.98 <= bb <= 1.27]
    ax_in.plot(bonds[eq_idx], 1e3 * (e_f_ref[eq_idx] - e0_eq), linestyle="none", marker="d", ms=5.0,
               markerfacecolor="#FFFFFF", markeredgecolor=C_SP, markeredgewidth=1.20, zorder=2.8)
    ax_in.errorbar(bonds[eq_idx], 1e3 * (e_f_den[eq_idx] - e0_eq), yerr=1e3 * e_f_den_ci[eq_idx],
                   fmt="o", color=C_BAL, ms=4.8, markerfacecolor="#FFFFFF", markeredgecolor=C_BAL,
                   markeredgewidth=1.30, lw=1.05, capsize=2.0, zorder=4.5)
    ax_in.text(0.52, 0.94, r"$\Delta E$ (m$E_{\mathrm{h}}$)", transform=ax_in.transAxes,
               ha="center", va="top", fontsize=7.0, color=C_MUTED, zorder=6)
    ax_in.annotate(r"SP $-4.4$", xy=(1.10, -4.4), xytext=(1.12, 16.5), ha="center", va="bottom",
                   fontsize=7.0, fontweight="bold", color=C_SP,
                   arrowprops=dict(arrowstyle="-|>,head_length=0.20,head_width=0.10", color=C_SP, lw=0.75),
                   zorder=6)
    ax_in.set_xlim(0.955, 1.295)
    ax_in.set_ylim(-11.5, 52.0)
    ax_in.set_xticks([1.0, 1.1, 1.25])
    ax_in.set_xticklabels(["1.0", "1.1", "1.25"], fontsize=7.0)
    ax_in.set_yticks([0, 40])
    ax_in.set_yticklabels(["0", "40"], fontsize=7.0)
    ax_in.tick_params(direction="out", length=2.2, width=0.65, pad=1.4)

    ax_a.add_patch(Rectangle((0.955, -109.436), 0.340, 0.068, facecolor="none",
                             edgecolor="#6C757D", lw=0.75, ls="--", zorder=6))
    ax_a.annotate("", xy=(1.88, -109.260), xytext=(1.295, -109.380),
                  arrowprops=dict(arrowstyle="-|>,head_length=0.22,head_width=0.11",
                                  color="#6C757D", lw=0.75, ls="--", connectionstyle="arc3,rad=-0.10"),
                  zorder=6)
    panel_label(ax_a, "a", x=-0.26, y=1.03)

    # Panel b: Pointwise E_F RMSE across 11 bond lengths (5-curve, log y-axis)
    ax_b = fig.add_subplot(gs_left[1, 0])
    style_ax(ax_b, grid=False)
    ax_b.axhline(1.6, color="#868E96", lw=0.80, ls="--", zorder=1)
    ax_b.text(2.26, 1.48, r"1.6 m$E_{\mathrm{h}}$", fontsize=FS_INNER, color="#555B62", ha="center", va="top")
    pes_arms = [
        ("sv2RDM",                    "sv2RDM",                  C_DENSE, "v", (0, (4.5, 1.8, 1.2, 1.8)), 1.55, 5.2),
        ("FCS",                       "FCS",                     C_HAAR,  "^", ":",                       1.60, 5.3),
        ("MatchedK_RandHaar",         "random Haar", C_RHR,   "d", "-.",                      1.65, 6.0),
        ("Derandomize_Dense_H",       r"derandomize ($H$)",      C_PDFT,  "s", "--",                      1.70, 5.2),
        ("Derandomize_Dense_Balance", r"derandomize ($H{+}F$)",  C_BAL,   "o", "-",                       2.05, 5.8),
    ]
    for ak, base_lbl, col, mk, ls, lw, ms_v in pes_arms:
        if ak in ("FCS", "sv2RDM"):
            ys = [lit_n2[ak]["geometries"][t]["f_rmse"] for t in tags]
            pool_f = lit_n2[ak]["summary"]["pooled_F_rmse"]
        else:
            ys = [geoms[t]["arms"][ak]["f_rmse"] for t in tags]
            pool_f = d2["summary"][ak]["pooled_F_rmse"]
        bx_s, ys_s, kidx = cubic_spline_xy(bonds, ys, logy=True, ymin=0.05)
        zord = {"Derandomize_Dense_Balance": 6.0, "Derandomize_Dense_H": 5.0,
                "MatchedK_RandHaar": 4.2, "FCS": 3.4, "sv2RDM": 3.2}[ak]
        ax_b.plot(bx_s, ys_s, color=col, marker=mk, markevery=kidx, ls=ls, lw=lw, ms=ms_v,
                  markerfacecolor="#FFFFFF", markeredgecolor=col, markeredgewidth=1.35,
                  label=f"{base_lbl} ({pool_f:.2f})", zorder=zord)
    ax_b.set_yscale("log")
    ax_b.set_xlim(0.70, 2.62)
    ax_b.set_ylim(0.20, 62.0)
    ax_b.set_xlabel(r"Bond length $R$ (Å)", fontsize=FS_TITLE)
    ax_b.set_ylabel(r"Pointwise $E_F$ RMSE (m$E_{\mathrm{h}}$)", fontsize=FS_TITLE)
    hb, lb = ax_b.get_legend_handles_labels()
    ax_b.legend(hb[::-1], lb[::-1], frameon=False, fontsize=7.2, loc="upper right",
                ncol=2, handlelength=1.45, columnspacing=0.65, handletextpad=0.35, labelspacing=0.18)
    panel_label(ax_b, "b", x=-0.26, y=1.03)
    ax_b.text(0.04, 0.045, r"$H{+}F$ 11/11 $< 1.0$ m$E_{\mathrm{h}}$", transform=ax_b.transAxes,
              fontsize=7.6, fontweight="bold", color=C_BAL, va="bottom")

    # Panel c: Relative energy errors Delta E_F(R) (5-curve, log y-axis)
    ax_c = fig.add_subplot(gs_right[0, 0])
    style_ax(ax_c, grid=False)
    ax_c.axhline(1.6, color="#868E96", lw=0.80, ls="--", zorder=1)
    b_ne = bonds[bonds != 1.10]
    for ak, base_lbl, col, mk, ls, lw, ms_v in pes_arms:
        if ak in ("FCS", "sv2RDM"):
            rel = lit_n2[ak]["summary"]["rel_per_R"]
            pool_rel = lit_n2[ak]["summary"]["pooled_rel_F_rmse"]
        else:
            rel = d2["summary"][ak]["rel_per_R"]
            pool_rel = d2["summary"][ak]["pooled_rel_F_rmse"]
        ys = [rel[f"{b:.2f}"]["F_rel_rmse"] for b in b_ne]
        bx_s, ys_s, kidx = cubic_spline_xy(b_ne, ys, logy=True, ymin=0.05)
        zord = {"Derandomize_Dense_Balance": 6.0, "Derandomize_Dense_H": 5.0,
                "MatchedK_RandHaar": 4.2, "FCS": 3.4, "sv2RDM": 3.2}[ak]
        ax_c.plot(bx_s, ys_s, color=col, marker=mk, markevery=kidx, ls=ls, lw=lw, ms=ms_v,
                  markerfacecolor="#FFFFFF", markeredgecolor=col, markeredgewidth=1.35,
                  label=f"{base_lbl} ({pool_rel:.2f})", zorder=zord)
    de_den = d2["summary"]["Derandomize_Dense_Balance"]["De_F_rmse"]
    de_fcs = lit_n2["FCS"]["summary"]["De_F_rmse"]
    de_sv2 = lit_n2["sv2RDM"]["summary"]["De_F_rmse"]
    ax_c.annotate(rf"$D_e$ RMSE $= {de_den:.2f}$ (FCS {de_fcs:.2f}, sv2RDM {de_sv2:.2f})",
                  xy=(2.50, de_den), xytext=(0.76, 0.42),
                  fontsize=7.3, fontweight="bold", color=C_BAL,
                  arrowprops=dict(arrowstyle="-|>,head_length=0.25,head_width=0.12",
                                  color=C_BAL, lw=0.85, connectionstyle="arc3,rad=0.14"))
    ax_c.set_yscale("log")
    ax_c.set_xlim(0.70, 2.62)
    ax_c.set_ylim(0.32, 62.0)
    ax_c.set_xlabel(r"Bond length $R$ (Å) vs $1.10$ Å", fontsize=FS_TITLE)
    ax_c.set_ylabel(r"Relative $\Delta E_F(R)$ RMSE (m$E_{\mathrm{h}}$)", fontsize=FS_TITLE)
    hc, lc = ax_c.get_legend_handles_labels()
    ax_c.legend(hc[::-1], lc[::-1], frameon=False, fontsize=7.2, loc="upper right",
                ncol=2, handlelength=1.45, columnspacing=0.65, handletextpad=0.35, labelspacing=0.18)
    panel_label(ax_c, "c", x=-0.20, y=1.03)

    # Panel d: Per-stream NPE (5-arm KDE ridges for E_F and E_H on linear y-axis)
    ax_d = fig.add_subplot(gs_right[1, 0])
    style_ax(ax_d, grid=False)
    order_npe = [
        ("Derandomize_Dense_Balance", r"$H{+}F$", C_BAL,   C_BAL_L),
        ("Derandomize_Dense_H",       r"$H$",     C_PDFT,  C_PDFT_L),
        ("MatchedK_RandHaar",         "random",   C_RHR,   C_RHR_L),
        ("FCS",                       "FCS",      C_HAAR,  C_HAAR_L),
        ("sv2RDM",                    "sv2RDM",   C_DENSE, C_DENSE_L),
    ]
    pos_F = np.array([0.0, 0.96, 1.94, 2.90, 3.96])
    pos_H = np.array([5.28, 6.24, 7.22, 8.18, 9.24])
    rng = np.random.default_rng(7)

    for pos_arr, key_npe, hdr_txt in [
        (pos_F, "npe_F_streams", r"MC-PDFT $E_F$"),
        (pos_H, "npe_H_streams", r"Hamiltonian $E_H$"),
    ]:
        for j, (ak, _, col, col_l) in enumerate(order_npe):
            if ak in ("FCS", "sv2RDM"):
                vals = np.array(lit_n2[ak]["summary"][key_npe], dtype=float)
            else:
                vals = np.array(d2["summary"][ak][key_npe], dtype=float)
            px = pos_arr[j]
            tip_y = draw_half_violin(ax_d, vals, px, width=0.31, color=col, fill_col=col_l,
                                     horizontal=False, side=+1, zorder=3)
            jit = rng.uniform(-0.20, -0.04, size=len(vals))
            ax_d.scatter(np.full_like(vals, px) + jit, vals, s=14, facecolor="#FFFFFF",
                         edgecolors=col, lw=0.85, alpha=0.88, zorder=4)
            mean_v = float(np.mean(vals))
            lbl_v = f"{mean_v:.1f}" if mean_v >= 10.0 else f"{mean_v:.2f}"
            ax_d.text(px, max(tip_y, float(np.max(vals))) + 0.95, lbl_v,
                      ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=col)
        ax_d.text(np.mean(pos_arr), 46.8, hdr_txt, ha="center", va="top",
                  fontsize=FS_INNER, fontweight="bold", color=C_INK)

    ax_d.axhline(1.6, color="#868E96", lw=0.80, ls="--", zorder=1)
    ax_d.text(9.72, 2.35, r"1.6 m$E_{\mathrm{h}}$", fontsize=7.0, color="#555B62", ha="right", va="bottom")
    ax_d.axvline(4.62, color="#C8D0D8", lw=0.85, ls="--")
    ax_d.set_xticks(list(pos_F) + list(pos_H))
    ax_d.set_xticklabels([l for _, l, _, _ in order_npe] * 2, fontsize=6.7)
    ax_d.set_ylabel(r"Non-parallelity error (NPE, m$E_{\mathrm{h}}$)", fontsize=FS_TITLE)
    ax_d.set_xlim(-0.58, 9.85)
    ax_d.set_ylim(0.0, 48.5)
    panel_label(ax_d, "d", x=-0.20, y=1.03)

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig3_n2_pes.{ext}", dpi=320)
    plt.close(fig)
    print("Saved 3-arm pure-dense fig3_n2_pes.{pdf,png}")


# =============================================================================
# FIGURE 4: Pure-Dense 10-Molecule Scalability (16-24q) & 24q Cr2 Binding
# =============================================================================
def make_fig4() -> None:
    d10 = json.loads((DATA_DIR / "results_10_dense_10mol_24q.json").read_text())
    m10 = d10["molecules"]

    systems = [
        ("n2@1.10",         "N$_2$\n1.10 Å",       "N2",          m10["n2@1.10"]),
        ("co",              "CO\n1.13 Å",          "CO",          m10["co"]),
        ("n2@1.80",         "N$_2$\n1.80 Å",       "N2",          m10["n2@1.80"]),
        ("c2",              "C$_2$\n1.25 Å",       "C2",          m10["c2"]),
        ("h2o2_c1_10e8o",   "H$_2$O$_2$\n$C_1$",   "H2O2",        m10["h2o2_c1_10e8o"]),
        ("c2h3f_c1_8e8o",   "C$_2$H$_3$F\n$C_1$",  "C2H3F",       m10["c2h3f_c1_8e8o"]),
        ("o3_12e10o",       "O$_3$\n$C_{2v}$",      "O3",          m10["o3_12e10o"]),
        ("naph_10e10o",     "Naph.\n$D_{2h}$",      "Naphthalene", m10["naph_10e10o"]),
        ("cr2_r168_12e12o", "Cr$_2$\n1.68 Å",      "Cr2",         m10["cr2_r168_12e12o"]),
        ("cr2_r240_12e12o", "Cr$_2$\n2.40 Å",      "Cr2",         m10["cr2_r240_12e12o"]),
    ]

    fig = plt.figure(figsize=(TWO_COL_IN, 6.40), facecolor="#FFFFFF")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.05], width_ratios=[1.15, 1.05],
                          hspace=0.38, wspace=0.31, left=0.092, right=0.988, top=0.875, bottom=0.138)

    # Panel a: 10-Molecule Pure-Dense O(n) Benchmark (3 grouped bars)
    ax_a = fig.add_subplot(gs[0, :])
    style_ax(ax_a, grid=False)
    x = np.arange(len(systems))
    w = 0.255

    der_fs  = [s[3]["Derandomize_Dense_Balance"]["fs_rmse_F"] for s in systems]
    hon_fs  = [s[3]["Derandomize_Dense_H"]["fs_rmse_F"] for s in systems]
    rhr_b   = [s[3]["Random_Dense_Balance"]["bound_F_med"] for s in systems]
    uhaar_b = [np.sqrt(s[3]["baseline"]["haar_var_F"]) for s in systems]

    ax_a.axhline(1.6, color="#868E96", lw=0.80, ls="--", zorder=1)
    ax_a.text(9.46, 2.50, r"Chemical acc. ($1.6$ m$E_{\mathrm{h}}$)", ha="right", va="bottom",
              fontsize=FS_INNER, fontweight="bold", color="#4F565E")
    ax_a.annotate("", xy=(9.20, 1.62), xytext=(9.20, 2.46),
                  arrowprops=dict(arrowstyle="-|>,head_length=0.22,head_width=0.11", color="#6C757D", lw=0.75))

    y_max_bar = max(max(der_fs), max(hon_fs), max(rhr_b), max(uhaar_b))
    y_top_lim = max(4.38, y_max_bar * 1.28)
    hdr_y = y_top_lim * 0.87
    hdr_h = y_top_lim * 0.125

    ax_a.add_patch(Rectangle((-0.55, hdr_y), 6.05, hdr_h, facecolor="#F5F7FA", edgecolor="#DFE4EC", lw=0.60, zorder=2))
    ax_a.add_patch(Rectangle((5.50, hdr_y), 2.00, hdr_h, facecolor="#F8F6FA", edgecolor="#DFE4EC", lw=0.60, zorder=2))
    ax_a.add_patch(Rectangle((7.50, hdr_y), 2.05, hdr_h, facecolor="#F4F8FB", edgecolor="#DFE4EC", lw=0.60, zorder=2))
    ax_a.axvline(5.5, color="#C8D0D8", lw=0.80, ls="--", zorder=2)
    ax_a.axvline(7.5, color="#C8D0D8", lw=0.80, ls="--", zorder=2)
    ax_a.text(2.50, hdr_y + 0.5 * hdr_h, r"16 qubits ($\mathrm{O}(8)$, $C_1$ $d_{\mathrm{m}}{=}965$)",
              ha="center", va="center", fontsize=FS_INNER, fontweight="bold", color=C_INK, zorder=5)
    ax_a.text(6.50, hdr_y + 0.5 * hdr_h, r"20 qubits ($\mathrm{O}(10)$)",
              ha="center", va="center", fontsize=FS_INNER, fontweight="bold", color=C_INK, zorder=5)
    ax_a.text(8.50, hdr_y + 0.5 * hdr_h, r"24 qubits ($\mathrm{O}(12)$)",
              ha="center", va="center", fontsize=FS_INNER, fontweight="bold", color=C_INK, zorder=5)

    ax_a.bar(x - w, der_fs, width=w * 0.88, facecolor=C_BAL_BAR, edgecolor=C_INK, lw=0.68,
             label=r"derandomize ($H{+}F$) (64-stream)", zorder=4)
    ax_a.bar(x,     hon_fs, width=w * 0.88, facecolor=C_PDFT_L,  edgecolor=C_INK, lw=0.68,
             label=r"derandomize ($H$) (64-stream)", zorder=3.8)
    ax_a.bar(x + w, rhr_b,  width=w * 0.88, facecolor=C_RHR_L,   edgecolor=C_INK, lw=0.68,
             label=r"random Haar (exact bound, matched $K$)", zorder=3)
    for xi, uh in zip(x, uhaar_b):
        ax_a.plot([xi + w - 0.115, xi + w + 0.115], [uh, uh], color=C_HAAR, lw=2.05, zorder=5)

    for xi, (_, _, m3d, _) in enumerate(systems):
        y_top = max(der_fs[xi], hon_fs[xi], rhr_b[xi], uhaar_b[xi])
        y_icon = y_top + 0.38
        if 1.35 < y_icon < 2.02:
            y_icon = 2.12
        if xi == 9:
            y_icon = max(y_top + 0.38, 1.20)
        cy_ax = min(max(y_icon / y_top_lim, 0.28), 0.78)
        cx_ax = (xi + 0.55) / 10.10
        sc_m = 0.29 if m3d == "Naphthalene" else 0.24
        draw_molecule_3d(ax_a, m3d, cx=cx_ax, cy=cy_ax, scale=sc_m, zorder=12)

    ax_a.plot([], [], color=C_HAAR, lw=2.05, label=r"Asymptotic Haar ($K\to\infty$ bound)")
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([s[1] for s in systems], fontsize=FS_INNER)
    ax_a.set_ylabel(r"MC-PDFT $E_F$ RMSE (m$E_{\mathrm{h}}$)", fontsize=FS_TITLE)
    ax_a.set_xlim(-0.55, 9.55)
    ax_a.set_ylim(0, y_top_lim)
    ax_a.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.50, 1.33),
                fontsize=FS_INNER, columnspacing=1.1, handlelength=1.55, labelspacing=0.18)
    panel_label(ax_a, "a", x=-0.08, y=1.02)

    # Panel b: Exact Variance Ratios Across 16-24 Qubits (incl. H-only / Balance E_F penalty)
    ax_b = fig.add_subplot(gs[1, 0])
    style_ax(ax_b, grid=False)
    gain_rd_H = [s[3]["ratios"]["vs_rand_dense_H"] for s in systems]
    gain_rd_F = [s[3]["ratios"]["vs_rand_dense_F"] for s in systems]
    gain_uh_F = [s[3]["ratios"]["vs_haar_F"] for s in systems]
    pen_h_F   = [s[3]["Derandomize_Dense_H"]["var_F"] / s[3]["Derandomize_Dense_Balance"]["var_F"] for s in systems]

    xs_b, grdH_s, kidx_4 = cubic_spline_xy(x, gain_rd_H, logy=True)
    _, grdF_s, _ = cubic_spline_xy(x, gain_rd_F, logy=True)
    _, guhF_s, _ = cubic_spline_xy(x, gain_uh_F, logy=True)
    _, penH_s, _ = cubic_spline_xy(x, pen_h_F,   logy=True)

    ax_b.plot(xs_b, grdH_s, color=C_INK, marker="o", markevery=kidx_4, lw=1.75, ms=5.4,
              markerfacecolor="#FFFFFF", markeredgecolor=C_INK, markeredgewidth=1.35,
              label=r"($H{+}F$) $E_H$ vs random", zorder=4)
    ax_b.plot(xs_b, grdF_s, color=C_BAL, marker="o", markevery=kidx_4, lw=1.95, ms=5.8,
              markerfacecolor="#FFFFFF", markeredgecolor=C_BAL, markeredgewidth=1.45,
              label=r"($H{+}F$) $E_F$ vs random", zorder=4.5)
    ax_b.plot(xs_b, guhF_s, color=C_RHR, marker="d", markevery=kidx_4, ls="-.", lw=1.55, ms=6.0,
              markerfacecolor="#FFFFFF", markeredgecolor=C_RHR, markeredgewidth=1.35,
              label=r"($H{+}F$) $E_F$ vs asymp. Haar", zorder=3.5)
    ax_b.plot(xs_b, penH_s, color=C_PDFT, marker="s", markevery=kidx_4, ls="--", lw=1.80, ms=5.2,
              markerfacecolor="#FFFFFF", markeredgecolor=C_PDFT, markeredgewidth=1.40,
              label=r"($H{+}F$) $E_F$ vs ($H$)", zorder=4.8)

    ax_b.annotate(r"Cr$_2$ $+48\%$", xy=(8.0, pen_h_F[8]), xytext=(5.5, 1.85),
                  fontsize=FS_INNER, fontweight="bold", color=C_PDFT,
                  arrowprops=dict(arrowstyle="-|>,head_length=0.22,head_width=0.11",
                                  color=C_PDFT, lw=0.80, connectionstyle="arc3,rad=-0.12"),
                  zorder=6)
    ax_b.axhline(1.0, color="#868E96", lw=0.80, ls=":")
    ax_b.set_yscale("log")
    max_g = max(max(gain_rd_H), max(gain_rd_F), max(gain_uh_F))
    ax_b.set_ylim(0.85, max(85.0, max_g * 3.0))
    ax_b.set_xticks(x)
    ax_b.set_xticklabels([s[1].replace("\n", " ") for s in systems], rotation=28, ha="right", fontsize=FS_INNER)
    ax_b.set_ylabel(r"Exact variance reduction ($\times$)", fontsize=FS_TITLE)
    ax_b.legend(frameon=False, fontsize=FS_INNER, loc="upper left", ncol=2,
                columnspacing=0.65, handlelength=1.45, labelspacing=0.14)
    panel_label(ax_b, "b", x=-0.18, y=1.02)

    # Panel c: 24-Qubit Cr2 Binding Energy (3-arm: Balance vs H-only vs Random)
    ax_c = fig.add_subplot(gs[1, 1])
    style_ax(ax_c, grid=False)
    exact_de = -9.589275
    dcr_bal = d10["cr2_binding"]["Derandomize_Dense_Balance"]
    dcr_hon = d10["cr2_binding"]["Derandomize_Dense_H"]
    dcr_rnd = d10["cr2_binding"]["Random_Dense_Balance"]

    bal_s = exact_de + np.array(dcr_bal["f_streams"], dtype=float)
    hon_s = exact_de + np.array(dcr_hon["f_streams"], dtype=float)
    sd_rhr = float(dcr_rnd["dF_bound"])
    var_ratio_cr2 = (sd_rhr ** 2) / (dcr_bal["dF_bound"] ** 2)
    h_exc_cr2 = 100.0 * ((dcr_hon["dF_bound"] ** 2) / (dcr_bal["dF_bound"] ** 2) - 1.0)

    ax_c.axvspan(exact_de - 1.6, exact_de + 1.6, color=C_MINT, alpha=0.65, zorder=0)
    ax_c.axvline(exact_de, color=C_INK, lw=1.55, label=r"Exact ($-9.59$ m$E_{\mathrm{h}}$)", zorder=2)
    ax_c.axvline(0.0, color=C_RHR, lw=1.20, ls="--", label=r"Unbound ($\Delta E_F=0$)", zorder=2)

    rng = np.random.default_rng(19)
    # Row 2: derand.-dense-bal.
    draw_half_violin(ax_c, bal_s, 2.0, width=0.40, color=C_BAL, fill_col=C_BAL_L,
                     horizontal=True, side=+1, zorder=3)
    jit1 = rng.uniform(-0.20, -0.05, size=len(bal_s))
    ax_c.scatter(bal_s, np.full_like(bal_s, 2.0) + jit1, s=15, facecolor="#FFFFFF",
                 edgecolor=C_BAL, lw=0.85, alpha=0.85, zorder=5)
    ax_c.text(-5.20, 2.08, f"RMSE {dcr_bal['dF_rmse']:.2f}\n(SD {dcr_bal['dF_bound']:.2f})",
              fontsize=FS_INNER, fontweight="bold", color=C_BAL, va="center", linespacing=1.10)

    # Row 1: derand.-dense-H
    draw_half_violin(ax_c, hon_s, 1.0, width=0.40, color=C_PDFT, fill_col=C_PDFT_L,
                     horizontal=True, side=+1, zorder=3)
    jit2 = rng.uniform(-0.20, -0.05, size=len(hon_s))
    ax_c.scatter(hon_s, np.full_like(hon_s, 1.0) + jit2, s=15, facecolor="#FFFFFF",
                 edgecolor=C_PDFT, lw=0.85, alpha=0.85, zorder=5)
    ax_c.text(-5.20, 1.08, f"RMSE {dcr_hon['dF_rmse']:.2f}\n(SD {dcr_hon['dF_bound']:.2f}, +{h_exc_cr2:.0f}%)",
              fontsize=FS_INNER, fontweight="bold", color=C_PDFT, va="center", linespacing=1.10)

    # Row 0: random-dense-balance exact Gaussian lower bound
    gx = np.linspace(exact_de - 3.0 * sd_rhr, exact_de + 3.0 * sd_rhr, 240)
    gy = np.exp(-0.5 * ((gx - exact_de) / sd_rhr) ** 2)
    gy = 0.40 * gy / gy.max()
    ax_c.fill_between(gx, 0.0, gy, facecolor=C_RHR_L, alpha=0.85, zorder=2.5)
    ax_c.plot(gx, gy, color=C_RHR, lw=1.35, ls="-.", zorder=3.5)
    ax_c.plot([exact_de - sd_rhr, exact_de + sd_rhr], [0.0, 0.0], color=C_RHR, lw=2.5, zorder=4)
    ax_c.scatter([exact_de], [0.0], s=30, facecolor="#FFFFFF", edgecolor=C_RHR, lw=1.30, zorder=5)
    ax_c.text(-5.20, 0.16, f"Exact SD {sd_rhr:.2f}\n({var_ratio_cr2:.1f}× var.)",
              fontsize=FS_INNER, fontweight="bold", color=C_RHR, va="center", linespacing=1.10)

    draw_molecule_3d(ax_c, "Cr2", cx=0.14, cy=0.90, scale=0.72, zorder=15)
    ax_c.text(0.14, 0.77, r"24q $\mathrm{Cr}_2$", transform=ax_c.transAxes,
              ha="center", va="center", fontsize=FS_INNER, color=C_MUTED)
    ax_c.set_yticks([0.0, 1.0, 2.0])
    ax_c.set_yticklabels(["random Haar\n(bound)", r"derandomize" + "\n" + r"($H$, 64 runs)", r"derandomize" + "\n" + r"($H{+}F$, 64 runs)"], fontsize=FS_INNER)
    ax_c.set_xlabel(r"$\mathrm{Cr}_2$ $\Delta E_F$ (m$E_{\mathrm{h}}$)", fontsize=FS_TITLE)
    ax_c.set_xlim(-14.6, 2.05)
    ax_c.set_ylim(-0.48, 3.12)
    ax_c.legend(frameon=False, fontsize=FS_INNER, loc="upper right", bbox_to_anchor=(0.86, 1.00),
                handlelength=1.35, labelspacing=0.14)
    panel_label(ax_c, "c", x=-0.27, y=1.02)

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig4_scalability_10mol_cr2.{ext}", dpi=320)
    plt.close(fig)
    print("Saved 3-arm pure-dense fig4_scalability_10mol_cr2.{pdf,png}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*", default=["2", "3", "4"])
    args = parser.parse_args()
    if "2" in args.only:
        make_fig2()
    if "3" in args.only:
        make_fig3()
    if "4" in args.only:
        make_fig4()
