#!/usr/bin/env python3
"""Generate all 6 main-text hybrid figures + ACS TOC graphic blending our
publication-grade nature_style.py visual polish (4-sided 0.80 pt frames, outward
ticks, luminous vector palette, white-filled markers, 3D molecules, smooth splines,
KDE ridges, hollow-to-saturated bars) with the streamlined narrative clarity and
exact matched-K numbers of the editorial revision.

Outputs (overwriting figures/rev_*.{pdf,png}; originals backed up in figures/gpt_backup/):
  - rev_F1.{pdf,png}
  - rev_F2.{pdf,png}
  - rev_F3_table.{pdf,png}  (and rev_F3_plot.{pdf,png})
  - rev_F4.{pdf,png}
  - rev_F5.{pdf,png}
  - rev_F6.{pdf,png}
  - rev_toc.{pdf,png}
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Patch, Polygon, Rectangle
import numpy as np

R2_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = R2_DIR / "data"
HW_DIR = R2_DIR / "hardware_tianyan176"
FIG_DIR = R2_DIR / "figures"
SCRIPT_DIR = Path(__file__).resolve().parent

sys.path.insert(0, str(SCRIPT_DIR))
from nature_style import (
    C_BAL, C_BAL_BAR, C_BAL_L, C_BAL_M,
    C_DENSE, C_DENSE_BAR, C_DENSE_L,
    C_HAAR, C_HAAR_BAR, C_HAAR_L,
    C_INK, C_MINT, C_MUTED,
    C_PDFT, C_PDFT_BAR, C_PDFT_L,
    C_RHR, C_RHR_BAR, C_RHR_L, C_RHR_M,
    C_SP, C_SP_BAR, C_SP_L,
    FS_INNER, FS_PANEL, FS_TITLE, TWO_COL_IN,
    _lighten, apply_nature_rc, cubic_spline_xy, draw_molecule_3d, panel_label, style_ax,
)

apply_nature_rc()

J_KEY = "Derandomize_Dense_Balance"
H_KEY = "Derandomize_Dense_H"
R_KEY = "MatchedK_RandHaar"


def load_all_data():
    d1 = json.loads((DATA_DIR / "results_01_budget_and_controls_eq.json").read_text())
    d2 = json.loads((DATA_DIR / "results_02_n2_11pt_pes_eq.json").read_text())
    ten = json.loads((DATA_DIR / "results_10_dense_10mol_24q.json").read_text())
    lit = json.loads((DATA_DIR / "results_literature_fcs_sv2rdm.json").read_text())
    matched = json.loads((DATA_DIR / "matched_dense_controls.json").read_text())
    vc = np.load(DATA_DIR / "visual_cache_nature.npz")
    mech = json.loads((DATA_DIR / "fig1b_mechanism_real.json").read_text())
    hw = json.loads((HW_DIR / "report_tianyan176_dense_n2_8q.json").read_text())

    # Inject exact matched-K controls identical to editorial_figures.py
    for mol, run in matched["budget"].items():
        assert run["K"] == d1["molecules"][mol]["arms"][J_KEY]["K"]
        d1["molecules"][mol]["arms"][R_KEY] = run
    for tag, geom in d2["geometries"].items():
        assert matched["scan"][tag]["K"] == geom["arms"][J_KEY]["K"]
        geom["arms"][R_KEY] = matched["scan"][tag]
    return d1, d2, ten, lit, matched, vc, mech, hw


def mix_rgb(hex_col: str, weight: float) -> tuple[float, float, float]:
    """Blend hex_col toward white (weight=1 gives hex_col, weight=0 gives white)."""
    r = int(hex_col[1:3], 16) / 255.0
    g = int(hex_col[3:5], 16) / 255.0
    b = int(hex_col[5:7], 16) / 255.0
    return (1.0 - weight + weight * r, 1.0 - weight + weight * g, 1.0 - weight + weight * b)


def draw_panel_header(fig, x_fig: float, y_fig: float, letter: str, title: str) -> None:
    """Clean Nature-style bold 14pt panel letter + crisp 9.5pt bold title."""
    fig.text(x_fig, y_fig, letter, fontsize=14.0, fontweight="bold", color=C_INK, ha="left", va="baseline")
    fig.text(x_fig + 0.025, y_fig + 0.002, title, fontsize=9.5, fontweight="bold", color=C_INK, ha="left", va="baseline")


# =============================================================================
# FIGURE 1: Pair kernels + 6-node decoupled workflow + |U| & 1-sigma ellipses
# =============================================================================
def make_fig1(d1, vc, mech) -> None:
    fig = plt.figure(figsize=(TWO_COL_IN, 5.25), facecolor="#FFFFFF")

    # Subtle structural hairline dividers (editorial clarity, zero clutter)
    fig.add_artist(Line2D([0.392, 0.392], [0.515, 0.965], color="#DCE2E8", lw=0.80, transform=fig.transFigure))
    fig.add_artist(Line2D([0.015, 0.985], [0.495, 0.495], color="#DCE2E8", lw=0.80, transform=fig.transFigure))

    draw_panel_header(fig, 0.014, 0.945, "a", "Which pairs contribute?")
    draw_panel_header(fig, 0.412, 0.945, "b", "How does the reference guide measurement?")
    draw_panel_header(fig, 0.014, 0.450, "c", "How do the rotations change energy precision?")

    # --- Panel a: Real Coulomb vs On-top pair kernels (16x16, 10 S + 6 T) ---
    for x0, key, base_col, label in [
        (0.024, "G_eh_16", C_BAL,  "Coulomb"),
        (0.208, "G_ot_16", C_PDFT, "On-top"),
    ]:
        ax = fig.add_axes([x0, 0.595, 0.165, 0.275])
        mat = np.abs(vc[key])
        mat = (mat / max(float(mat.max()), 1e-12)) ** 0.55
        img = np.ones((16, 16, 3))
        for i in range(16):
            for j in range(16):
                if (i < 10) == (j < 10):
                    img[i, j] = mix_rgb(base_col, 0.06 + 0.94 * float(mat[i, j]))
                else:
                    img[i, j] = (0.955, 0.963, 0.970)
        ax.imshow(img, interpolation="nearest", aspect="equal")
        # Subtle white gridlines between matrix cells
        ax.set_xticks(np.arange(-0.5, 16, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, 16, 1), minor=True)
        ax.grid(which="minor", color="#FFFFFF", lw=0.45)
        ax.tick_params(which="both", length=0, labelbottom=False, labelleft=False)
        for sp in ax.spines.values():
            sp.set_color(C_INK)
            sp.set_linewidth(0.75)
        ax.axhline(9.5, color=base_col, lw=0.85, ls="--")
        ax.axvline(9.5, color=base_col, lw=0.85, ls="--")
        ax.set_title(label, fontsize=8.8, fontweight="bold", color=base_col, pad=4.0)
        # Clean S / T annotations
        ax.annotate("S", xy=(9.6, 3.2), xytext=(13.2, 3.2), fontsize=8.0, fontweight="bold",
                    color=base_col, va="center", ha="center",
                    arrowprops=dict(arrowstyle="->", color=base_col, lw=0.9, shrinkA=1, shrinkB=1))
        ax.annotate("T", xy=(9.3, 12.6), xytext=(5.5, 12.6), fontsize=8.0, fontweight="bold",
                    color=base_col, va="center", ha="center",
                    arrowprops=dict(arrowstyle="->", color=base_col, lw=0.9, shrinkA=1, shrinkB=1))
        if key == "G_ot_16":
            ax.text(12.5, 12.6, "0", fontsize=12.5, fontweight="bold", color=C_PDFT,
                    ha="center", va="center")

    fig.text(0.026, 0.556, r"$\mathbf{S}$  Symmetric pairs ($^{2}D_0$) · upper left",
             fontsize=7.8, color=C_INK, ha="left", va="center")
    fig.text(0.026, 0.525, r"$\mathbf{T}$  Antisymmetric pairs ($^{2}D_1$) · lower right",
             fontsize=7.8, color=C_INK, ha="left", va="center")

    # --- Panel b: Clean 6-node decoupled workflow with our vector polish ---
    ax_w = fig.add_axes([0.410, 0.515, 0.575, 0.410])
    ax_w.set_xlim(0, 100)
    ax_w.set_ylim(0, 100)
    ax_w.axis("off")

    def draw_card(x, y, w, h, title, sub, col, fill_c):
        ax_w.add_patch(Rectangle((x, y), w, h, facecolor=fill_c, edgecolor=col, lw=0.95, zorder=2))
        ax_w.add_patch(Rectangle((x, y), 1.8, h, facecolor=col, edgecolor="none", zorder=3))
        ax_w.text(x + 0.52 * w, y + 0.65 * h, title, fontsize=8.6, fontweight="bold",
                  color=col, ha="center", va="center", zorder=4)
        ax_w.text(x + 0.52 * w, y + 0.27 * h, sub, fontsize=7.6, color=C_INK,
                  ha="center", va="center", zorder=4)

    def draw_arr(x1, y1, x2, y2, col=C_MUTED):
        ax_w.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=9.5,
                                       color=col, lw=1.15, shrinkA=1.5, shrinkB=1.5, zorder=4))

    cw, ch = 43.0, 23.0
    xL, xR = 2.0, 54.5
    yT, yM, yB = 71.0, 38.5, 6.0

    draw_card(xL, yT, cw, ch, "SP reference", "Gradient and fluctuations", C_PDFT, "#ECF7F3")
    draw_card(xR, yT, cw, ch, "Circuit design", "Choose orbital rotations", C_PDFT, "#ECF7F3")
    draw_card(xL, yM, cw, ch, "Prepared state", "Quantum input", C_BAL, "#EDF5FC")
    draw_card(xR, yM, cw, ch, "Measurement", "Record occupation bits", C_BAL, "#EDF5FC")
    draw_card(xR, yB, cw, ch, "RDM reconstruction", "Fit independent batches", C_MUTED, "#F2F4F7")
    draw_card(xL, yB, cw, ch, "Energy evaluation", "Hamiltonian and MC-PDFT", C_MUTED, "#F2F4F7")

    draw_arr(xL + cw, yT + ch / 2, xR, yT + ch / 2, C_PDFT)
    draw_arr(xR + cw / 2, yT, xR + cw / 2, yM + ch, C_PDFT)
    draw_arr(xL + cw, yM + ch / 2, xR, yM + ch / 2, C_BAL)
    draw_arr(xR + cw / 2, yM, xR + cw / 2, yB + ch, C_BAL)
    draw_arr(xR, yB + ch / 2, xL + cw, yB + ch / 2, C_MUTED)

    # Subtle tag highlighting SP exit (zero feedback into RDM fit)
    ax_w.text(xR + cw / 2 + 2.2, 0.5 * (yT + yM + ch), "rotations\nonly",
              fontsize=6.9, color=C_PDFT, style="italic", ha="left", va="center")

    # --- Panel c-left: Representative |U| heatmaps (Random Haar vs Joint design) ---
    for x0, mkey, base_col, title, sub in [
        (0.032, "haar_median",    C_RHR, "Random Haar",  "delocalized"),
        (0.242, "derand_frame12", C_BAL, "Joint design", "block-localized"),
    ]:
        ax = fig.add_axes([x0, 0.115, 0.175, 0.270])
        U = np.asarray(mech[mkey]["U_abs"], float)
        img = np.ones((8, 8, 3))
        for i in range(8):
            for j in range(8):
                img[i, j] = mix_rgb(base_col, max(0.04, float(U[i, j])))
        ax.imshow(img, interpolation="nearest", aspect="equal")
        ax.set_xticks(np.arange(-0.5, 8, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, 8, 1), minor=True)
        ax.grid(which="minor", color="#FFFFFF", lw=0.70)
        ax.tick_params(which="both", length=0, labelbottom=False, labelleft=False)
        for sp in ax.spines.values():
            sp.set_color(C_INK)
            sp.set_linewidth(0.80)
        ax.axhline(4.5, color=C_INK, lw=0.85, ls="--")
        ax.axvline(4.5, color=C_INK, lw=0.85, ls="--")
        ax.set_title(title, fontsize=9.0, fontweight="bold", color=base_col, pad=4.0)
        ax.set_xlabel(sub, fontsize=7.6, color=C_MUTED, style="italic", labelpad=3.0)

    fig.text(0.224, 0.030, r"Absolute orbital rotation amplitudes $|U|$ (dashed, occ | virt)",
             fontsize=8.0, color=C_INK, ha="center", va="center")

    # --- Panel c-right: 1-sigma linearized error contours (N2 1.10 A, 120k) ---
    ax_e = fig.add_axes([0.555, 0.118, 0.415, 0.275])
    style_ax(ax_e, grid=False)
    ax_e.axhline(0.0, color="#DCE2E8", lw=0.75, zorder=1)
    ax_e.axvline(0.0, color="#DCE2E8", lw=0.75, zorder=1)

    fb = d1["n2_dense_synthesis_trace"]["fig1b_real"]
    theta = np.linspace(0, 2 * np.pi, 240)
    circle = np.vstack([np.cos(theta), np.sin(theta)])
    for col, fc, ls, key, lbl, z in [
        (C_RHR, C_RHR_L, "-.", "cov2x2_rand_dense_K16_med", "Random Haar",  3.0),
        (C_BAL, C_BAL_L, "-",  "cov2x2_derand_dense",       "Joint design", 4.5),
    ]:
        cov = np.asarray(fb[key], float)
        pts = np.linalg.cholesky(cov) @ circle
        ax_e.fill(pts[0], pts[1], facecolor=fc, alpha=0.42, zorder=z - 0.5)
        ax_e.plot(pts[0], pts[1], color=col, lw=1.70, ls=ls, label=lbl, zorder=z)

    ax_e.scatter([0.0], [0.0], s=22, facecolor=C_INK, edgecolor="none", zorder=6)
    ax_e.set_xlim(-4.4, 4.4)
    ax_e.set_ylim(-1.95, 1.95)
    ax_e.set_xticks([-4, -2, 0, 2, 4])
    ax_e.set_yticks([-2, -1, 0, 1, 2])
    ax_e.set_xlabel(r"Hamiltonian error (m$E_{\mathrm{h}}$)", fontsize=9.0)
    ax_e.set_ylabel(r"MC-PDFT error (m$E_{\mathrm{h}}$)", fontsize=9.0)
    ax_e.set_title(r"N$_2$ · 16 settings · 120,000 shots ($1\sigma$)", fontsize=8.8, fontweight="bold", color=C_INK, pad=4.0)
    ax_e.legend(frameon=False, fontsize=7.6, loc="upper left", handlelength=1.8, handletextpad=0.4, labelspacing=0.18)

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"rev_F1.{ext}", dpi=320)
    plt.close(fig)
    print("Saved hybrid rev_F1.{pdf,png}")


# =============================================================================
# FIGURE 2: Budget scans (C2, CO) + 120k full protocols + Split vs Unsplit bias
# =============================================================================
def make_fig2(d1, lit) -> None:
    fig = plt.figure(figsize=(TWO_COL_IN, 5.15), facecolor="#FFFFFF")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.06, 0.96], width_ratios=[1.0, 1.0],
                          hspace=0.45, wspace=0.29, left=0.092, right=0.985, top=0.875, bottom=0.105)

    budgets = np.array(d1["budgets"], dtype=float)
    b_k = budgets / 1000.0  # exact shot budgets in thousands: [12, 30, 60, 120, 240]

    arms_cfg = [
        (R_KEY, "Random Haar",   C_RHR,  C_RHR_L, "d", "-.", 1.55, 5.6, 3.5),
        (H_KEY, "H-only design", C_PDFT, C_PDFT_L, "s", "--", 1.65, 5.0, 4.5),
        (J_KEY, "Joint design",  C_BAL,  C_BAL_L, "o", "-",  2.05, 5.6, 5.5),
    ]

    # Top row: Panels a (C2) and b (CO) on true log-log axes (exact discrete budgets, no spline overshoot)
    for j, (mol, lbl, mol_name, thresh_idx, thresh_val) in enumerate([
        ("c2", r"C$_2$ · 1.25 Å",  "C2", 2, 1.54),
        ("co", r"CO · 1.128 Å",    "CO", 1, 1.35),
    ]):
        ax = fig.add_subplot(gs[0, j])
        style_ax(ax, grid=False)
        ax.axhline(1.6, color="#868E96", lw=0.85, ls="--", zorder=1.2)
        ax.text(12.2, 1.44, r"1.6 m$E_{\mathrm{h}}$", fontsize=7.4, color="#555B62", ha="left", va="top")

        md = d1["molecules"][mol]["arms"]
        for akey, name, col, ci_col, mk, ls, lw, ms, z in arms_cfg:
            rows = [md[akey]["by_budget"][str(int(b))] for b in budgets]
            ys = np.array([r["F"]["rmse"] for r in rows], float)
            lo = np.array([r["F"]["ci95"][0] for r in rows], float)
            hi = np.array([r["F"]["ci95"][1] for r in rows], float)
            ax.fill_between(b_k, lo, hi, color=ci_col, alpha=0.45 if akey == J_KEY else 0.28, lw=0, zorder=z - 1.5)
            ax.plot(b_k, ys, color=col, ls=ls, lw=lw, marker=mk, ms=ms,
                    mfc="#FFFFFF", mec=col, mew=1.45, zorder=z)

        # Crisp threshold callout for first observed crossing < 1.6 mE_h
        tx = b_k[thresh_idx]
        ax.annotate(f"{thresh_val:.2f}", xy=(tx, thresh_val), xytext=(tx * 0.68, 0.56),
                    fontsize=8.2, fontweight="bold", color=C_BAL, ha="center", va="center",
                    arrowprops=dict(arrowstyle="->", color=C_BAL, lw=0.95, shrinkA=2, shrinkB=4))

        # Vector 3D molecule cleanly tucked in top-right whitespace
        draw_molecule_3d(ax, mol_name, cx=0.83, cy=0.84, scale=0.86)

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(0.36, 13.5)
        ax.set_yticks([0.5, 1, 2, 4, 8])
        ax.set_yticklabels(["0.5", "1", "2", "4", "8"])
        ax.set_xticks(b_k)
        ax.set_xticklabels(["12k", "30k", "60k", "120k", "240k"], fontsize=FS_INNER)
        ax.minorticks_off()
        ax.set_xlim(10.2, 285.0)
        ax.set_xlabel("Total shot budget $B$", fontsize=9.2)
        if j == 0:
            ax.set_ylabel(r"MC-PDFT RMSE (m$E_{\mathrm{h}}$)", fontsize=9.4)
        p_ax = ax.get_position()
        draw_panel_header(fig, p_ax.x0 - 0.068 if j == 0 else p_ax.x0 - 0.048, p_ax.y1 + 0.020, "ab"[j], lbl)

    # Global top legend for a, b
    leg_h = [
        Line2D([0], [0], color=C_BAL, lw=2.0, ls="-", marker="o", ms=5.5, mfc="#FFFFFF", mec=C_BAL, mew=1.45, label="Joint design"),
        Line2D([0], [0], color=C_PDFT, lw=1.65, ls="--", marker="s", ms=5.0, mfc="#FFFFFF", mec=C_PDFT, mew=1.40, label="H-only design"),
        Line2D([0], [0], color=C_RHR, lw=1.55, ls="-.", marker="d", ms=5.6, mfc="#FFFFFF", mec=C_RHR, mew=1.40, label="Random Haar"),
        Patch(facecolor="#D0D7DE", edgecolor="none", alpha=0.70, label="95% bootstrap CI"),
    ]
    fig.legend(handles=leg_h, loc="upper center", bbox_to_anchor=(0.52, 0.992),
               ncol=4, frameon=False, fontsize=FS_INNER, columnspacing=1.35, handlelength=2.0)

    # Panel c: Complete protocols at 120,000 shots (Joint vs FCS vs sv2RDM)
    ax_c = fig.add_subplot(gs[1, 0])
    style_ax(ax_c, grid=False)
    ax_c.axhline(1.6, color="#868E96", lw=0.85, ls="--", zorder=1.2)
    xc = np.array([0.0, 1.0])
    wc = 0.235
    for idx_p, (akey, lbl, fc, tcol, off) in enumerate([
        (J_KEY,    "Joint design", C_BAL_BAR,   C_BAL,   -1.0),
        ("FCS",    "FCS",          C_HAAR_BAR,  C_HAAR,   0.0),
        ("sv2RDM", "sv2RDM",       C_DENSE_BAR, C_DENSE, +1.0),
    ]):
        vals = [
            (d1["molecules"][m]["arms"][akey] if akey == J_KEY else lit["equilibrium"][m][akey])["by_budget"]["120000"]["F"]["rmse"]
            for m in ("c2", "co")
        ]
        px = xc + off * wc
        ax_c.bar(px, vals, width=wc * 0.88, facecolor=fc, edgecolor=C_INK, lw=0.70, label=lbl, zorder=3)
        for xv, yv in zip(px, vals):
            ax_c.text(xv, yv + 0.18, f"{yv:.2f}", ha="center", va="bottom",
                      fontsize=7.6, fontweight="bold", color=tcol, zorder=5,
                      bbox=dict(boxstyle="round,pad=0.06", facecolor="#FFFFFF", edgecolor="none", alpha=0.92))

    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([r"C$_2$", "CO"], fontsize=9.0, fontweight="bold")
    ax_c.set_ylabel(r"MC-PDFT RMSE (m$E_{\mathrm{h}}$)", fontsize=9.4)
    ax_c.set_ylim(0.0, 8.8)
    ax_c.set_yticks([0, 2, 4, 6, 8])
    ax_c.set_xlim(-0.55, 1.55)
    ax_c.legend(frameon=False, fontsize=7.6, loc="upper center", ncol=3,
                bbox_to_anchor=(0.50, 1.01), handlelength=1.1, handletextpad=0.35, columnspacing=0.9)
    pc = ax_c.get_position()
    draw_panel_header(fig, pc.x0 - 0.068, pc.y1 + 0.020, "c", "Complete protocols at 120,000 shots")

    # Panel d: Signed mean errors (Split fit vs Unsplit fit, 64 streams)
    ax_d = fig.add_subplot(gs[1, 1])
    style_ax(ax_d, grid=False)
    ax_d.axhline(0.0, color=C_INK, lw=0.80, ls="--", zorder=1.5)
    ax_d.axvline(1.5, color="#D8DEE6", lw=0.90, zorder=1.0)
    xd = np.arange(4, dtype=float)
    for j_m, m in enumerate(("c2", "co")):
        bc = d1["molecules"][m]["bias_control_120k_dense"]
        for h_i, hk in enumerate(("H", "F")):
            pos_x = 2 * j_m + h_i
            for mode, col, mk, dx, lbl in [
                ("cross",  C_BAL, "o", -0.14, "Split fit"   if (j_m == 0 and h_i == 0) else None),
                ("pooled", C_RHR, "d", +0.14, "Unsplit fit" if (j_m == 0 and h_i == 0) else None),
            ]:
                v = bc[mode][f"{hk}_bias"]
                e = 1.96 * bc[mode][f"{hk}_bias_se"]
                ax_d.errorbar([pos_x + dx], [v], yerr=[e], fmt=mk, color=col, mfc="#FFFFFF",
                              mec=col, mew=1.45, ms=5.8 if mk == "d" else 5.5,
                              elinewidth=1.25, capsize=3.0, capthick=1.1, label=lbl, zorder=4)

    ax_d.set_xticks(xd)
    ax_d.set_xticklabels([r"$E_H$", r"$E_F$", r"$E_H$", r"$E_F$"], fontsize=8.4)
    ax_d.text(0.5, -0.22, r"C$_2$", transform=ax_d.get_xaxis_transform(), ha="center", va="top",
              fontsize=8.6, fontweight="bold", color=C_INK)
    ax_d.text(2.5, -0.22, "CO", transform=ax_d.get_xaxis_transform(), ha="center", va="top",
              fontsize=8.6, fontweight="bold", color=C_INK)
    ax_d.set_ylabel(r"Mean error (m$E_{\mathrm{h}}$)", fontsize=9.4)
    ax_d.set_ylim(-3.65, 1.35)
    ax_d.set_yticks([-3, -2, -1, 0, 1])
    ax_d.set_xlim(-0.55, 3.55)
    ax_d.legend(frameon=False, fontsize=7.6, loc="lower right", ncol=2, handletextpad=0.35, columnspacing=0.9)
    pd = ax_d.get_position()
    draw_panel_header(fig, pd.x0 - 0.048, pd.y1 + 0.020, "d", "Does splitting remove weighting bias?")

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"rev_F2.{ext}", dpi=320)
    plt.close(fig)
    print("Saved hybrid rev_F2.{pdf,png}")


# =============================================================================
# FIGURE 3: N2 dissociation PES + SP error/gradient cosine + pointwise RMSE + rich summary
# =============================================================================
def make_fig3(d2, lit, matched) -> None:
    fig = plt.figure(figsize=(TWO_COL_IN, 5.55), facecolor="#FFFFFF")

    bonds = np.array(d2["bonds"], float)
    tags = list(d2["geometries"].keys())
    gg = [d2["geometries"][t] for t in tags]

    # Top row: a (PES curve) and b (stacked SP error + SP-vs-CASCI gradient cosine)
    ax_a = fig.add_axes([0.105, 0.610, 0.375, 0.295])
    style_ax(ax_a, grid=False)
    e_ex = np.array([u["e_f_exact_ha"] for u in gg], float)
    e_sp = np.array([u["e_f_ref_ha"] for u in gg], float)
    e_jt = np.array([u["e_f_exact_ha"] + 1e-3 * u["arms"][J_KEY]["f_bias"] for u in gg], float)
    bx_s, ex_s, kidx = cubic_spline_xy(bonds, e_ex)
    _, sp_s, _ = cubic_spline_xy(bonds, e_sp)
    ax_a.fill_between(bx_s, ex_s, sp_s, color=C_SP_L, alpha=0.55, lw=0, zorder=1.5)
    ax_a.plot(bx_s, ex_s, color=C_INK, lw=1.75, ls="-", label="CASCI", zorder=3.0)
    ax_a.plot(bx_s, sp_s, color=C_SP, lw=1.45, ls="--", marker="v", markevery=kidx, ms=4.8,
              mfc="#FFFFFF", mec=C_SP, mew=1.25, label="SP", zorder=3.5)
    ax_a.scatter(bonds, e_jt, marker="o", s=28, facecolor="#FFFFFF", edgecolor=C_BAL, lw=1.45,
                 label="Joint mean", zorder=5.0)
    draw_molecule_3d(ax_a, "N2", cx=0.56, cy=0.76, scale=0.82)
    ax_a.set_xlim(0.73, 2.57)
    ax_a.set_ylim(-109.46, -108.77)
    ax_a.set_xticks([0.8, 1.2, 1.6, 2.0, 2.5])
    ax_a.set_yticks([-109.4, -109.2, -109.0, -108.8])
    ax_a.set_xlabel(r"Bond length ($\mathrm{\AA}$)", fontsize=9.0)
    ax_a.set_ylabel(r"MC-PDFT energy ($E_{\mathrm{h}}$)", fontsize=9.0)
    ax_a.legend(frameon=False, fontsize=7.6, loc="lower right", handlelength=1.7, handletextpad=0.4, labelspacing=0.18)
    draw_panel_header(fig, 0.014, 0.942, "a", r"N$_2$ dissociation · CAS(10e,8o)")

    # Panel b: Stacked SP signed error (top) and SP-CASCI gradient cosine (bottom)
    ax_b1 = fig.add_axes([0.592, 0.768, 0.388, 0.137])
    ax_b2 = fig.add_axes([0.592, 0.610, 0.388, 0.128], sharex=ax_b1)
    style_ax(ax_b1, grid=False)
    style_ax(ax_b2, grid=False)

    sp_err = np.array([u["ref_err_mEh"]["F"] for u in gg], float)
    cos_sp = np.array([u["cos_g_sp"] for u in gg], float)

    ax_b1.axhline(0.0, color="#868E96", lw=0.75, ls="--", zorder=1)
    ax_b1.fill_between(bonds, 0.0, sp_err, where=sp_err >= 0, color=C_SP_L, alpha=0.45, interpolate=True, zorder=1.5)
    ax_b1.plot(bonds, sp_err, color=C_SP, lw=1.45, ls="--", marker="v", ms=4.5,
               mfc="#FFFFFF", mec=C_SP, mew=1.25, zorder=3.5)
    ax_b1.text(2.48, 56.0, "+70.88", fontsize=7.8, fontweight="bold", color=C_SP, ha="right", va="top")
    ax_b1.set_ylim(-14.0, 86.0)
    ax_b1.set_yticks([0, 40, 80])
    ax_b1.set_ylabel(r"SP err. (m$E_{\mathrm{h}}$)", fontsize=8.0, color=C_SP)
    ax_b1.tick_params(axis="x", labelbottom=False)

    ax_b2.axhspan(0.998, 0.9996, color=C_MINT, alpha=0.55, zorder=0.5)
    ax_b2.plot(bonds, cos_sp, color=C_PDFT, lw=1.50, ls="-", marker="s", ms=4.3,
               mfc="#FFFFFF", mec=C_PDFT, mew=1.25, zorder=3.5)
    ax_b2.set_ylim(0.9978, 0.9997)
    ax_b2.set_yticks([0.998, 0.999])
    ax_b2.set_yticklabels(["0.998", "0.999"])
    ax_b2.set_xticks([0.8, 1.2, 1.6, 2.0, 2.5])
    ax_b2.set_xlim(0.73, 2.57)
    ax_b2.set_xlabel(r"Bond length ($\mathrm{\AA}$)", fontsize=9.0)
    ax_b2.set_ylabel(r"Grad. $\cos$", fontsize=8.0, color=C_PDFT)
    draw_panel_header(fig, 0.500, 0.942, "b", "SP energy error and gradient agreement")

    # Divider + shared legend for all 5 protocols across bottom row
    fig.add_artist(Line2D([0.015, 0.985], [0.520, 0.520], color="#DCE2E8", lw=0.80, transform=fig.transFigure))
    five_arms = [
        (J_KEY,    "Joint design",  C_BAL,   C_BAL_BAR,   "o", "-",  2.00, 5.2, 6.0),
        (H_KEY,    "H-only design", C_PDFT,  C_PDFT_BAR,  "s", "--", 1.55, 4.6, 5.0),
        (R_KEY,    "Random Haar",   C_RHR,   C_RHR_BAR,   "d", "-.", 1.50, 5.2, 4.2),
        ("FCS",    "FCS",           C_HAAR,  C_HAAR_BAR,  "^", ":",  1.40, 4.8, 3.2),
        ("sv2RDM", "sv2RDM",        C_DENSE, C_DENSE_BAR, "v", "--", 1.45, 4.8, 3.6),
    ]
    leg_bot = [
        Line2D([0], [0], color=col, lw=lw, ls=ls, marker=mk, ms=ms, mfc="#FFFFFF", mec=col, mew=1.35, label=lbl)
        for _, lbl, col, _, mk, ls, lw, ms, _ in five_arms
    ]
    fig.legend(handles=leg_bot, loc="center", bbox_to_anchor=(0.50, 0.493),
               ncol=5, frameon=False, fontsize=FS_INNER, columnspacing=1.15, handlelength=1.8, handletextpad=0.38)

    # Panel c (Bottom-left: Pointwise E_F RMSE across all 11 geometries)
    ax_c = fig.add_axes([0.092, 0.095, 0.395, 0.315])
    style_ax(ax_c, grid=False)
    ax_c.axhline(1.6, color="#868E96", lw=0.85, ls="--", zorder=1.2)
    ax_c.text(2.50, 1.72, r"1.6 m$E_{\mathrm{h}}$", fontsize=7.2, color="#555B62", ha="right", va="bottom")

    rows_metrics = []
    for akey, lbl, col, col_b, mk, ls, lw, ms, z in five_arms:
        if akey in (J_KEY, H_KEY, R_KEY):
            z_list = [u["arms"][akey] for u in gg]
        else:
            z_list = [lit["n2_scan_120k"][akey]["geometries"][t] for t in tags]
        ys = np.array([u["f_rmse"] for u in z_list], float)
        V = np.array([u["f_streams"] for u in z_list], float)
        rms = lambda x: float(np.sqrt(np.mean(x * x)))
        rows_metrics.append([rms(V), rms(np.delete(V - V[3], 3, axis=0)), rms(V[-1] - V[3]), float(np.ptp(V, axis=0).mean())])
        ax_c.plot(bonds, ys, color=col, lw=lw, ls=ls, marker=mk, ms=ms,
                  mfc="#FFFFFF", mec=col, mew=1.35, zorder=z)

    assert np.allclose(rows_metrics[2], [matched["summary"]["f"][k] for k in ["pooled", "relative", "endpoint", "npe"]])
    ax_c.text(0.04, 0.08, r"Joint max 0.94 m$E_{\mathrm{h}}$", transform=ax_c.transAxes,
              fontsize=7.6, fontweight="bold", color=C_BAL, ha="left", va="bottom")
    ax_c.set_yscale("log")
    ax_c.set_ylim(0.22, 12.0)
    ax_c.set_yticks([0.3, 0.5, 1, 2, 5, 10])
    ax_c.set_yticklabels(["0.3", "0.5", "1", "2", "5", "10"])
    ax_c.set_xticks([0.8, 1.2, 1.6, 2.0, 2.5])
    ax_c.set_xlim(0.73, 2.57)
    ax_c.set_xlabel(r"Bond length ($\mathrm{\AA}$)", fontsize=9.0)
    ax_c.set_ylabel(r"MC-PDFT RMSE (m$E_{\mathrm{h}}$)", fontsize=9.0)
    draw_panel_header(fig, 0.014, 0.436, "c", "Error at each geometry")

    # Panel d (Bottom-right: Visual horizontal bar-table hybrid showing exact numbers AND visual scale!)
    ax_d = fig.add_axes([0.520, 0.075, 0.468, 0.340])
    ax_d.set_xlim(0.0, 100.0)
    ax_d.set_ylim(-0.35, 5.55)
    ax_d.axis("off")

    col_names = ["Curve", "Relative", "Endpoint", "NPE"]
    col_x = [31.5, 49.0, 66.5, 84.5]
    col_w = 14.5
    col_max = [5.2, 8.8, 7.8, 17.5]
    rows_arr = np.array(rows_metrics)

    # Header rule & column titles
    ax_d.plot([0.0, 99.5], [4.95, 4.95], color=C_INK, lw=0.95)
    ax_d.plot([0.0, 99.5], [0.08, 0.08], color=C_INK, lw=0.95)
    for cx, cn in zip(col_x, col_names):
        ax_d.text(cx + col_w / 2.0, 5.20, cn, fontsize=8.3, fontweight="bold", color=C_INK, ha="center", va="bottom")

    for i, (_, lbl, col, col_b, mk, _, _, _, _) in enumerate(five_arms):
        yc = 4.35 - i * 0.92
        if i == 0:
            ax_d.add_patch(FancyBboxPatch((0.0, yc - 0.37), 99.5, 0.74,
                                          boxstyle="round,pad=0.0,rounding_size=0.14",
                                          facecolor=C_MINT, edgecolor="none", zorder=0.5))
        ax_d.text(1.5, yc, lbl, fontsize=8.3, fontweight="bold", color=col, ha="left", va="center", zorder=3)
        for j in range(4):
            val = rows_metrics[i][j]
            is_best = (val <= np.min(rows_arr[:, j]) + 1e-6)
            # Subtle proportional data bar behind/under each cell
            bw = col_w * min(val / col_max[j], 1.0)
            ax_d.add_patch(Rectangle((col_x[j], yc - 0.31), col_w, 0.14,
                                     facecolor="#EBEEF2", edgecolor="none", zorder=1))
            ax_d.add_patch(Rectangle((col_x[j], yc - 0.31), max(bw, 0.6), 0.14,
                                     facecolor=col_b, edgecolor="none", zorder=2))
            ax_d.text(col_x[j] + col_w / 2.0, yc + 0.08, f"{val:.2f}",
                      fontsize=8.6, fontweight="bold" if is_best else "normal",
                      color=C_INK if not is_best else col, ha="center", va="center", zorder=3)

    draw_panel_header(fig, 0.500, 0.436, "d", r"Accuracy across the curve (m$E_{\mathrm{h}}$)")

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"rev_F3_table.{ext}", dpi=320)
        fig.savefig(FIG_DIR / f"rev_F3_plot.{ext}", dpi=320)
    plt.close(fig)
    print("Saved hybrid rev_F3_table.{pdf,png}")


# =============================================================================
# FIGURE 4: 10-molecule benchmark + gradient cosine vs excess var + Cr2 KDE ridges
# =============================================================================
def make_fig4(ten) -> None:
    fig = plt.figure(figsize=(TWO_COL_IN, 5.05), facecolor="#FFFFFF")
    gs = fig.add_gridspec(2, 1, height_ratios=[1.02, 1.05], hspace=0.48,
                          left=0.088, right=0.985, top=0.922, bottom=0.105)
    gs_bot = gs[1].subgridspec(1, 2, width_ratios=[1.02, 1.06], wspace=0.30)

    # Panel a: 10 benchmarks (Joint vs H-only)
    ax_a = fig.add_subplot(gs[0])
    style_ax(ax_a, grid=False)
    ax_a.axhline(1.6, color="#868E96", lw=0.85, ls="--", zorder=1.2)

    benchmarks = [
        ("n2@1.10",         r"$\mathbf{N_2}$",       r"1.10 Å", "N2"),
        ("co",              r"$\mathbf{CO}$",        r"1.13 Å", "CO"),
        ("n2@1.80",         r"$\mathbf{N_2}$",       r"1.80 Å", "N2"),
        ("c2",              r"$\mathbf{C_2}$",       r"1.25 Å", "C2"),
        ("h2o2_c1_10e8o",   r"$\mathbf{H_2O_2}$",    r"$C_1$",  "H2O2"),
        ("c2h3f_c1_8e8o",   r"$\mathbf{C_2H_3F}$",   r"$C_1$",  "C2H3F"),
        ("o3_12e10o",       r"$\mathbf{O_3}$",       r"$C_{2v}$", "O3"),
        ("naph_10e10o",     r"$\mathbf{Naph.}$",     r"$D_{2h}$", "Naphthalene"),
        ("cr2_r168_12e12o", r"$\mathbf{Cr_2}$",      r"1.68 Å", "Cr2"),
        ("cr2_r240_12e12o", r"$\mathbf{Cr_2}$",      r"2.40 Å", "Cr2"),
    ]
    xa = np.arange(len(benchmarks), dtype=float)
    wa = 0.34
    vj = [ten["molecules"][k][J_KEY]["fs_rmse_F"] for k, _, _, _ in benchmarks]
    vh = [ten["molecules"][k][H_KEY]["fs_rmse_F"] for k, _, _, _ in benchmarks]

    ax_a.bar(xa - wa / 2, vj, width=wa * 0.92, facecolor=C_BAL_BAR, edgecolor=C_INK, lw=0.68, label="Joint design", zorder=3)
    ax_a.bar(xa + wa / 2, vh, width=wa * 0.92, facecolor=C_PDFT_L,  edgecolor=C_INK, lw=0.68, label="H-only design", zorder=3)

    for sep in (3.5, 5.5, 7.5):
        ax_a.axvline(sep, color="#D8DEE6", lw=0.85, ls="--", zorder=1.0)
    y_top_a = 2.34
    for gx, glbl in [(1.5, "16q symm. · 120k"), (4.5, r"16q $C_1$ · 240k"), (6.5, "20q · 240k"), (8.5, "24q · 240k")]:
        ax_a.text(gx, 2.09, glbl, fontsize=7.2, color=C_MUTED, ha="center", va="bottom", style="italic")

    ax_a.set_xticks(xa)
    ax_a.set_xticklabels([f"{m}\n{d}" for _, m, d, _ in benchmarks], fontsize=7.8)
    ax_a.set_ylabel(r"MC-PDFT RMSE (m$E_{\mathrm{h}}$)", fontsize=9.2)
    ax_a.set_ylim(0.0, y_top_a)
    ax_a.set_yticks([0.0, 0.4, 0.8, 1.2, 1.6])
    ax_a.set_xlim(-0.62, 9.62)

    # Vector 3D molecular structures cleanly aligned in gallery strip above 1.6 mE_h
    xlo_a, xhi_a = -0.62, 9.62
    for xi, (_, _, _, m3d) in enumerate(benchmarks):
        cx_ax = (xi - xlo_a) / (xhi_a - xlo_a)
        cy_ax = 1.84 / y_top_a
        sc_m = 0.28 if m3d == "Naphthalene" else (0.24 if m3d in ("C2H3F", "H2O2") else 0.25)
        draw_molecule_3d(ax_a, m3d, cx=cx_ax, cy=cy_ax, scale=sc_m, zorder=12)
    ax_a.legend(frameon=False, fontsize=8.0, loc="upper right", ncol=2,
                bbox_to_anchor=(1.00, 1.20), handlelength=1.2, handletextpad=0.35, columnspacing=1.0)
    pa = ax_a.get_position()
    draw_panel_header(fig, pa.x0 - 0.068, pa.y1 + 0.022, "a", "Observed MC-PDFT errors across 10 benchmark cases")

    # Panel b (Bottom-left: Gradient alignment vs H-only excess variance)
    ax_b = fig.add_subplot(gs_bot[0, 0])
    style_ax(ax_b, grid=False)
    pts_b = [
        ("n2@1.10",         0.752, r"N$_2$ 1.10", (-6, -13), "right"),
        ("co",              0.736, "CO",          (-8, +5),  "right"),
        ("c2",              0.748, r"C$_2$",      (+7, +4),  "left"),
        ("o3_12e10o",       0.480, r"O$_3$",      (-7, +5),  "right"),
        ("n2@1.80",         0.549, r"N$_2$ 1.80", (+7, -2),  "left"),
        ("cr2_r168_12e12o", 0.361, r"Cr$_2$ 1.68", (+7, -1), "left"),
        ("cr2_r240_12e12o", 0.394, r"Cr$_2$ 2.40", (+7, -1), "left"),
    ]
    xs_b = np.array([p[1] for p in pts_b])
    ys_b = np.array([100.0 * (ten["molecules"][p[0]][H_KEY]["var_F"] / ten["molecules"][p[0]][J_KEY]["var_F"] - 1.0) for p in pts_b])

    for (key, gx, lbl, (ox, oy), ha), gy in zip(pts_b, ys_b):
        is_cr = key.startswith("cr2")
        col = C_DENSE if is_cr else C_BAL
        fc = C_DENSE_BAR if is_cr else C_BAL_BAR
        ax_b.scatter([gx], [gy], s=52 if is_cr else 44, facecolor=fc, edgecolor=C_INK, lw=0.80, zorder=4)
        ax_b.annotate(lbl, xy=(gx, gy), xytext=(ox, oy), textcoords="offset points",
                      fontsize=7.8, fontweight="bold" if is_cr else "normal",
                      color=col if is_cr else C_INK, ha=ha, va="center", zorder=5)

    ax_b.set_xlim(0.31, 0.86)
    ax_b.set_ylim(0.0, 56.0)
    ax_b.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8])
    ax_b.set_yticks([0, 10, 20, 30, 40, 50])
    ax_b.set_xlabel("Gradient cosine", fontsize=9.2)
    ax_b.set_ylabel("H-only excess variance (%)", fontsize=9.2)
    pb = ax_b.get_position()
    draw_panel_header(fig, pb.x0 - 0.068, pb.y1 + 0.022, "b", "Gradient alignment and variance")

    # Panel c (Bottom-right: 24q Cr2 binding energy with sleek horizontal KDE ridges + stream dots!)
    ax_c = fig.add_subplot(gs_bot[0, 1])
    style_ax(ax_c, grid=False)
    d_cr = ten["cr2_binding"]
    ref = float(d_cr["exact_dE_F_mEh"])
    ax_c.plot([ref, ref], [-0.02, 2.10], color=C_INK, lw=1.15, ls="--", zorder=2.5)
    ax_c.text(ref, 2.16, f"Ref. {ref:.2f}".replace("-", "−"), fontsize=7.8, fontweight="bold", color=C_INK, ha="center", va="bottom")

    x_grid = np.linspace(-12.8, -6.4, 240)
    for row_i, (akey, lbl, col, fill_c, y0, mk) in enumerate([
        (J_KEY, "Joint\ndesign",  C_BAL,  C_BAL_L,  1.22, "o"),
        (H_KEY, "H-only\ndesign", C_PDFT, C_PDFT_L, 0.24, "s"),
    ]):
        vals = ref + np.asarray(d_cr[akey]["f_streams"], float)
        rmse = float(np.sqrt(np.mean((vals - ref) ** 2)))
        # Gaussian KDE ridge
        bw = 1.06 * float(np.std(vals, ddof=1)) * (len(vals) ** (-0.2))
        dens = np.mean(np.exp(-0.5 * ((x_grid[:, None] - vals[None, :]) / bw) ** 2), axis=1)
        dens = dens / max(float(dens.max()), 1e-12) * 0.58
        ax_c.fill_between(x_grid, y0, y0 + dens, facecolor=fill_c, edgecolor="none", alpha=0.80, zorder=2.0)
        ax_c.plot(x_grid, y0 + dens, color=col, lw=1.55, zorder=3.0)
        # Clean deterministic jittered individual stream dots directly beneath each ridge
        rng = np.random.default_rng(100 + row_i)
        yj = y0 - 0.06 - rng.uniform(0.0, 0.13, len(vals))
        ax_c.scatter(vals, yj, marker=mk, s=11, facecolor="#FFFFFF", edgecolor=col, lw=0.75, alpha=0.85, zorder=3.5)
        ax_c.text(-12.55, y0 + 0.30, lbl, fontsize=8.0, fontweight="bold", color=col, ha="left", va="center")
        ax_c.text(-6.55, y0 + 0.30, f"RMSE\n{rmse:.2f}", fontsize=7.6, fontweight="bold", color=col, ha="right", va="center")

    ax_c.set_xlim(-12.8, -6.3)
    ax_c.set_ylim(-0.02, 2.38)
    ax_c.set_yticks([])
    ax_c.set_xticks([-12, -11, -10, -9, -8, -7])
    ax_c.set_xlabel(r"$E(1.68\ \mathrm{\AA}) - E(2.40\ \mathrm{\AA})$ (m$E_{\mathrm{h}}$)", fontsize=9.2)
    pc = ax_c.get_position()
    draw_panel_header(fig, pc.x0 - 0.032, pc.y1 + 0.022, "c", r"Cr$_2$ · Energy difference at 2 bond lengths")

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"rev_F4.{ext}", dpi=320)
    plt.close(fig)
    print("Saved hybrid rev_F4.{pdf,png}")


# =============================================================================
# FIGURE 5: 3 crisp ablation panels in our nature_style.py aesthetic
# =============================================================================
def make_fig5() -> None:
    fig = plt.figure(figsize=(TWO_COL_IN, 2.95), facecolor="#FFFFFF")
    gs = fig.add_gridspec(1, 3, wspace=0.32, left=0.078, right=0.985, top=0.835, bottom=0.175)

    specs = [
        ("a", "Choice of rotations",
         ["Random Haar", "Pool of 500", "Joint design"],
         [[2.17, 1.27, 0.60], [1.80, 1.11, 0.47], [4.94, 2.55, 1.28]],
         [r"N$_2$", "CO", r"C$_2$"],
         [C_RHR_BAR, C_DENSE_BAR, C_BAL_BAR],
         (0.0, 6.2), [0, 1, 2, 3, 4, 5], r"Variance (m$E_{\mathrm{h}}^2$)", False),
        ("b", "Reference model",
         ["Uniform + RHF", "RHF", "SP"],
         [[0.904 / 0.599, 0.665 / 0.599, 1.0],
          [0.156 / 0.079, 0.161 / 0.079, 1.0],
          [1.964 / 0.665, 0.968 / 0.665, 1.0]],
         [r"N$_2$" + "\n1.10 Å", r"N$_2$" + "\n2.40 Å", r"H$_6$"],
         [C_HAAR_BAR, C_PDFT_BAR, C_BAL_BAR],
         (0.0, 3.65), [0, 1, 2, 3], "Variance relative to SP", True),
        ("c", "Design objective",
         ["Isotropic", "H-only design", "Joint design"],
         [[0.78, 0.69, 0.60], [0.63, 0.55, 0.47], [2.03, 1.44, 1.28]],
         [r"N$_2$", "CO", r"C$_2$"],
         [C_DENSE_BAR, C_PDFT_BAR, C_BAL_BAR],
         (0.0, 2.65), [0.0, 0.5, 1.0, 1.5, 2.0], r"Variance (m$E_{\mathrm{h}}^2$)", False),
    ]

    for idx, (letter, title, leg_lbls, vals, xlbls, cols, ylims, yticks, ylab, has_one) in enumerate(specs):
        ax = fig.add_subplot(gs[0, idx])
        style_ax(ax, grid=False)
        if has_one:
            ax.axhline(1.0, color="#868E96", lw=0.80, ls="--", zorder=1.2)
        xg = np.arange(len(xlbls), dtype=float)
        bw = 0.255
        arr = np.asarray(vals, float)
        for k in range(3):
            px = xg + (k - 1) * bw
            ax.bar(px, arr[:, k], width=bw * 0.90, facecolor=cols[k], edgecolor=C_INK, lw=0.68,
                   label=leg_lbls[k], zorder=3)
        ax.set_xticks(xg)
        ax.set_xticklabels(xlbls, fontsize=8.0)
        ax.set_ylim(*ylims)
        ax.set_yticks(yticks)
        ax.set_xlim(-0.56, 2.56)
        ax.set_ylabel(ylab, fontsize=8.8)
        ax.legend(frameon=False, fontsize=7.4, loc="upper left", handlelength=1.05,
                  handletextpad=0.35, labelspacing=0.16)
        pa = ax.get_position()
        draw_panel_header(fig, pa.x0 - 0.056 if idx == 0 else pa.x0 - 0.052, pa.y1 + 0.048, letter, title)

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"rev_F5.{ext}", dpi=320)
    plt.close(fig)
    print("Saved hybrid rev_F5.{pdf,png}")


# =============================================================================
# FIGURE 6: Tianyan-176 4-panel (a survival+decay, b 4-stage bars, c 5-batch+SE, d waterfall)
# =============================================================================
def make_fig6(hw) -> None:
    fig = plt.figure(figsize=(TWO_COL_IN, 5.25), facecolor="#FFFFFF")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.02, 1.04], width_ratios=[1.0, 1.02],
                          hspace=0.48, wspace=0.28, left=0.088, right=0.985, top=0.865, bottom=0.100)

    arm_d = hw["arms"]["Derandomize_Dense_Balance_eq33k"]
    arm_r = hw["arms"]["Random_Dense_Balance_eq33k"]
    adj_d = arm_d["methods"]["Adaptive_JEM"]
    adj_r = arm_r["methods"]["Adaptive_JEM"]

    # Global top legend
    leg_top = [
        Line2D([0], [0], color=C_BAL, lw=1.8, ls="-", marker="o", ms=5.2, mfc="#FFFFFF", mec=C_BAL, mew=1.40, label="Joint design"),
        Line2D([0], [0], color=C_RHR, lw=1.5, ls="-.", marker="d", ms=5.5, mfc="#FFFFFF", mec=C_RHR, mew=1.35, label="Random Haar"),
        Line2D([0], [0], color="none", marker="*", ms=8.0, mfc="#FFFFFF", mec=C_INK, mew=1.00, label="Shared unrotated (6 CZ)"),
        Line2D([0], [0], color="none", marker="s", ms=5.4, mfc="#8A96A3", mec=C_INK, mew=0.85, label="Arm mean"),
        Patch(facecolor="#D9F1E8", edgecolor=C_PDFT, lw=0.60, label=r"$\pm 1.6$ m$E_{\mathrm{h}}$"),
    ]
    fig.legend(handles=leg_top, loc="upper center", bbox_to_anchor=(0.51, 0.992),
               ncol=5, frameon=False, fontsize=7.4, columnspacing=0.95, handlelength=1.45, handletextpad=0.32)

    # Panel a: Particle-number survival per setting (exact y, horizontal offset only for equal CZ counts)
    ax_a = fig.add_subplot(gs[0, 0])
    style_ax(ax_a, grid=False)

    # Shared unrotated setting (6 CZ)
    s_id = arm_d["surv_rem_per_frame"][0]
    ax_a.scatter([6.0], [s_id], marker="*", s=135, facecolor="#FFFFFF", edgecolor=C_INK, lw=1.2, zorder=6)
    ax_a.text(7.3, s_id - 1.2, f"{s_id:.1f}%", fontsize=7.6, fontweight="bold", color=C_INK, ha="left", va="center")

    def spread_x(cz_list, step=0.52):
        out = np.array(cz_list, float)
        for val in sorted(set(cz_list)):
            idxs = [i for i, v in enumerate(cz_list) if v == val]
            offs = (np.arange(len(idxs)) - 0.5 * (len(idxs) - 1)) * step
            for idx, o in zip(idxs, offs):
                out[idx] = val + o
        return out

    xd = spread_x(arm_d["cz_per_frame"][1:], step=0.46)
    for i, c in enumerate(arm_d["cz_per_frame"][1:]):
        if c == 30:
            xd[i] -= 0.62
    sv_r = arm_r["surv_rem_per_frame"][1:]
    xr = np.full(len(sv_r), 30.8)
    for rank, idx in enumerate(np.argsort(sv_r)):
        xr[idx] = 30.55 + (rank % 2) * 0.72

    ax_a.scatter(xd, arm_d["surv_rem_per_frame"][1:], marker="o", s=38, facecolor="#FFFFFF", edgecolor=C_BAL, lw=1.45, zorder=5)
    ax_a.scatter(xr, sv_r, marker="d", s=42, facecolor="#FFFFFF", edgecolor=C_RHR, lw=1.35, zorder=4.8)

    # Arm mean filled squares (all 11 settings per arm)
    ax_a.scatter([arm_d["cz_mean"]], [arm_d["mean_surv_rem"]], marker="s", s=48, facecolor=C_BAL_BAR, edgecolor=C_INK, lw=0.85, zorder=6.5)
    ax_a.scatter([arm_r["cz_mean"]], [arm_r["mean_surv_rem"]], marker="s", s=48, facecolor=C_RHR_BAR, edgecolor=C_INK, lw=0.85, zorder=6.5)
    ax_a.annotate(f"Mean {arm_d['cz_mean']:.1f} CZ\n({arm_d['mean_surv_rem']:.1f}%)",
                  xy=(arm_d["cz_mean"], arm_d["mean_surv_rem"]), xytext=(12.2, 46.5),
                  fontsize=7.3, fontweight="bold", color=C_BAL, ha="center",
                  arrowprops=dict(arrowstyle="->", color=C_BAL, lw=0.95, shrinkA=1, shrinkB=4))
    ax_a.annotate(f"Mean {arm_r['cz_mean']:.1f} CZ\n({arm_r['mean_surv_rem']:.1f}%)",
                  xy=(arm_r["cz_mean"], arm_r["mean_surv_rem"]), xytext=(24.6, 83.0),
                  fontsize=7.3, fontweight="bold", color=C_RHR, ha="center",
                  arrowprops=dict(arrowstyle="->", color=C_RHR, lw=0.95, shrinkA=1, shrinkB=4))

    ax_a.set_xticks([6, 14, 22, 26, 30])
    ax_a.set_xlim(3.8, 33.0)
    ax_a.set_ylim(34.0, 105.0)
    ax_a.set_yticks([40, 60, 80, 100])
    ax_a.set_xlabel("Compiled CZ gate count", fontsize=9.0)
    ax_a.set_ylabel("Sector survival (%)", fontsize=9.0)
    pa = ax_a.get_position()
    draw_panel_header(fig, pa.x0 - 0.068, pa.y1 + 0.022, "a", "Particle-number survival")

    # Panel b: 4-stage MC-PDFT error after mitigation (progressive bars + error bars)
    ax_b = fig.add_subplot(gs[0, 1])
    style_ax(ax_b, grid=False)
    ax_b.axhspan(-1.6, 1.6, color="#D9F1E8", zorder=0.8)
    ax_b.axhline(0.0, color=C_PDFT, lw=0.75, zorder=1.2)

    stages = ["Raw_Post", "REM_Post", "J_EM_frame", "Adaptive_JEM"]
    stage_lbls = ["Post-sel.\nonly", "Readout\ncorr.", "Fixed\nJ-EM", "Adaptive\nJ-EM"]
    xs_b = np.arange(4, dtype=float)
    bw = 0.34
    for (blk, col, ramp, dx, nudge) in [
        (arm_d, C_BAL, ["#FFFFFF", C_BAL_L, "#7AB4DC", C_BAL_BAR], -0.18, -0.05),
        (arm_r, C_RHR, ["#FFFFFF", C_RHR_L, "#F0A47A", C_RHR_BAR], +0.18, +0.05),
    ]:
        vals = np.array([blk["methods"][st]["dE_F"] for st in stages], float)
        errs = np.array([blk["methods"][st]["se_F"] for st in stages], float)
        px = xs_b + dx
        for k in range(4):
            ax_b.bar(px[k], vals[k], width=bw, facecolor=ramp[k],
                     edgecolor=col if k == 0 else C_INK, lw=0.90 if k == 0 else 0.65, zorder=3)
        ax_b.errorbar(px, vals, yerr=errs, fmt="none", ecolor=C_INK, elinewidth=1.05, capsize=2.4, capthick=0.90, zorder=4.5)
        ax_b.text(px[-1] + nudge, vals[-1] + errs[-1] + 1.1, f"+{vals[-1]:.2f}",
                  ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=col)

    ax_b.set_xticks(xs_b)
    ax_b.set_xticklabels(stage_lbls, fontsize=7.5)
    ax_b.set_xlim(-0.54, 3.56)
    ax_b.set_ylim(-2.2, 38.5)
    ax_b.set_yticks([0, 10, 20, 30])
    ax_b.set_ylabel(r"Signed error (m$E_{\mathrm{h}}$)", fontsize=9.0)
    pb = ax_b.get_position()
    draw_panel_header(fig, pb.x0 - 0.054, pb.y1 + 0.022, "b", "MC-PDFT error after mitigation")

    # Panel c: 5 chronological batch estimates + combined All batches +/- SE column
    ax_c = fig.add_subplot(gs[1, 0])
    style_ax(ax_c, grid=False)
    ax_c.axhspan(-1.6, 1.6, color="#D9F1E8", zorder=0.8)
    ax_c.axhline(0.0, color=C_PDFT, lw=0.75, zorder=1.2)
    ax_c.axvline(5.55, color="#CFD6DE", lw=0.90, ls="--", zorder=1.5)

    bx = np.arange(1, 6, dtype=float)
    md, sd = adj_d["dE_F"], adj_d["se_F"]
    mr, sr = adj_r["dE_F"], adj_r["se_F"]

    ax_c.plot(bx, adj_r["batch_dE_F"], color=C_RHR, lw=1.40, ls="-.", marker="d", ms=5.4,
              mfc="#FFFFFF", mec=C_RHR, mew=1.35, zorder=4.0)
    ax_c.plot(bx, adj_d["batch_dE_F"], color=C_BAL, lw=1.65, ls="-",  marker="o", ms=5.0,
              mfc="#FFFFFF", mec=C_BAL, mew=1.45, zorder=5.0)

    # Combined All batches +/- SE markers on right of divider
    ax_c.errorbar([6.08], [md], yerr=[sd], fmt="o", color=C_BAL, mfc=C_BAL_BAR, mec=C_INK,
                  mew=0.85, ms=5.6, elinewidth=1.25, capsize=3.0, capthick=1.1, zorder=5.5)
    ax_c.errorbar([6.48], [mr], yerr=[sr], fmt="d", color=C_RHR, mfc=C_RHR_BAR, mec=C_INK,
                  mew=0.85, ms=6.0, elinewidth=1.25, capsize=3.0, capthick=1.1, zorder=5.0)
    ax_c.text(6.28, mr + sr + 1.8, f"SE {sr:.2f}", fontsize=7.6, fontweight="bold", color=C_RHR, ha="center", va="bottom")
    ax_c.text(6.28, md - sd - 2.2, f"SE {sd:.2f}", fontsize=7.6, fontweight="bold", color=C_BAL, ha="center", va="top")

    ax_c.set_xticks([1, 2, 3, 4, 5, 6.28])
    ax_c.set_xticklabels(["1", "2", "3", "4", "5", "All\n± SE"], fontsize=7.8)
    ax_c.set_xlim(0.62, 6.95)
    ax_c.set_ylim(-2.2, 31.5)
    ax_c.set_yticks([0, 10, 20, 30])
    ax_c.set_xlabel("Chronological batch", fontsize=9.0)
    ax_c.set_ylabel(r"Signed error (m$E_{\mathrm{h}}$)", fontsize=9.0)
    pc = ax_c.get_position()
    draw_panel_header(fig, pc.x0 - 0.068, pc.y1 + 0.022, "c", "Precision after Adaptive J-EM")

    # Panel d: Waterfall decomposition of residual error (On-top + Classical -> Total)
    ax_d = fig.add_subplot(gs[1, 1])
    style_ax(ax_d, grid=False)
    ax_d.axvline(2.75, color="#DCE2E8", lw=0.85, ls="--", zorder=1.0)

    w_wf = 0.62
    for base_x, blk_m, col, c_part, c_tot, hdr, note in [
        (0.0, adj_d, C_BAL, C_BAL_M, C_BAL_BAR, "Joint design", "balanced"),
        (3.5, adj_r, C_RHR, C_RHR_M, C_RHR_BAR, "Random Haar",  "partial cancellation"),
    ]:
        ot, cl, tot = blk_m["dE_ot"], blk_m["dE_C"], blk_m["dE_F"]
        steps = [
            (0.0, ot,  ot,  c_part),
            (ot,  tot, cl,  c_part),
            (0.0, tot, tot, c_tot),
        ]
        for j_s, (y0, y1, val, fc) in enumerate(steps):
            xp = base_x + j_s
            if j_s < 2:
                ax_d.plot([xp + w_wf / 2, xp + 1.0 - w_wf / 2], [y1, y1], color=C_MUTED, lw=0.85, ls="--", zorder=2)
            ax_d.bar(xp, abs(y1 - y0), bottom=min(y0, y1), width=w_wf, facecolor=fc, edgecolor=C_INK, lw=0.72, zorder=3)
            s_val = f"{val:+.2f}".replace("-", "−")
            if val < 0:
                ax_d.text(xp, min(y0, y1) - 0.85, s_val, fontsize=7.4, fontweight="bold", color=col, ha="center", va="top")
            else:
                ax_d.text(xp, max(y0, y1) + 0.65, s_val, fontsize=7.4, fontweight="bold", color=col, ha="center", va="bottom")
        ax_d.text(base_x + 1.0, 28.4, hdr, fontsize=8.4, fontweight="bold", color=col, ha="center", va="top")
        ax_d.text(base_x + 1.0, 25.6, note, fontsize=7.0, style="italic", color=C_MUTED, ha="center", va="top")

    ax_d.set_xticks([0, 1, 2, 3.5, 4.5, 5.5])
    ax_d.set_xticklabels(["On-top", "Class.", "Total", "On-top", "Class.", "Total"], fontsize=7.4)
    ax_d.set_xlim(-0.62, 6.12)
    ax_d.set_ylim(0.0, 30.2)
    ax_d.set_yticks([0, 5, 10, 15, 20, 25])
    ax_d.set_ylabel(r"Signed error (m$E_{\mathrm{h}}$)", fontsize=9.0)
    pd = ax_d.get_position()
    draw_panel_header(fig, pd.x0 - 0.054, pd.y1 + 0.022, "d", "Contributions to the residual error")

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"rev_F6.{ext}", dpi=320)
    plt.close(fig)
    print("Saved hybrid rev_F6.{pdf,png}")


# =============================================================================
# TOC GRAPHIC: Exact 3.25 x 1.75 in ACS spec, 3-column hybrid in nature_style
# =============================================================================
def make_toc(d2, vc, mech) -> None:
    fig = plt.figure(figsize=(3.25, 1.75), facecolor="#FFFFFF")

    # Column titles
    fig.text(0.175, 0.915, "Joint design", fontsize=8.0, fontweight="bold", color=C_BAL, ha="center", va="center")
    fig.text(0.500, 0.915, "On-top density", fontsize=8.0, fontweight="bold", color=C_PDFT, ha="center", va="center")
    fig.text(0.825, 0.915, "MC-PDFT energies", fontsize=8.0, fontweight="bold", color=C_INK, ha="center", va="center")

    # Column 1: Random vs Joint |U_k|
    fig.text(0.172, 0.775, r"Orbital rotation $|U_k|$", fontsize=6.0, color=C_MUTED, ha="center", va="center")
    for x0, mkey, base_col, hdr, sub in [
        (0.018, "haar_median",    C_RHR, "Random", "delocalized"),
        (0.194, "derand_frame12", C_BAL, "Joint",  "block-local"),
    ]:
        ax = fig.add_axes([x0, 0.300, 0.128, 0.360])
        U = np.asarray(mech[mkey]["U_abs"], float)
        img = np.ones((8, 8, 3))
        for i in range(8):
            for j in range(8):
                img[i, j] = mix_rgb(base_col, max(0.05, float(U[i, j])))
        ax.imshow(img, interpolation="nearest", aspect="equal")
        ax.set_xticks(np.arange(-0.5, 8, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, 8, 1), minor=True)
        ax.grid(which="minor", color="#FFFFFF", lw=0.45)
        ax.tick_params(which="both", length=0, labelbottom=False, labelleft=False)
        ax.axhline(4.5, color=C_INK, lw=0.60, ls="--")
        ax.axvline(4.5, color=C_INK, lw=0.60, ls="--")
        for sp in ax.spines.values():
            sp.set_color(C_INK); sp.set_linewidth(0.75)
        ax.set_title(hdr, fontsize=6.6, fontweight="bold", color=base_col, pad=2.4)
        ax.set_xlabel(sub, fontsize=5.5, color=C_MUTED, labelpad=1.8)

    # Crisp vector arrow between Random and Joint mini-matrices
    fig.add_artist(FancyArrowPatch((0.150, 0.480), (0.191, 0.480),
                                   arrowstyle="-|>", mutation_scale=7.5,
                                   color=C_INK, lw=0.95, transform=fig.transFigure))
    fig.text(0.172, 0.160, "SP guides the rotations", fontsize=6.0, fontweight="bold", color=C_BAL, ha="center", va="center")

    # Column 2: On-top pair kernel (^2D_0 active, ^2D_1 = 0)
    ax2 = fig.add_axes([0.394, 0.270, 0.212, 0.460])
    mat = np.abs(vc["G_ot_16"])
    mat = (mat / max(float(mat.max()), 1e-12)) ** 0.55
    img2 = np.ones((16, 16, 3))
    for i in range(16):
        for j in range(16):
            if i < 10 and j < 10:
                img2[i, j] = mix_rgb(C_PDFT, 0.08 + 0.92 * float(mat[i, j]))
            else:
                img2[i, j] = (0.955, 0.963, 0.970)
    ax2.imshow(img2, interpolation="nearest", aspect="equal")
    ax2.set_xticks(np.arange(-0.5, 16, 1), minor=True)
    ax2.set_yticks(np.arange(-0.5, 16, 1), minor=True)
    ax2.grid(which="minor", color="#FFFFFF", lw=0.35)
    ax2.tick_params(which="both", length=0, labelbottom=False, labelleft=False)
    ax2.add_patch(Rectangle((-0.45, -0.45), 9.9, 9.9, facecolor="none", edgecolor=C_PDFT, lw=1.25, zorder=4))
    ax2.axhline(9.5, color=C_MUTED, lw=0.60, ls="--")
    ax2.axvline(9.5, color=C_MUTED, lw=0.60, ls="--")
    ax2.text(4.6, 4.6, r"$^{2}D_0$", fontsize=7.4, fontweight="bold", color=C_PDFT, ha="center", va="center",
             bbox=dict(boxstyle="round,pad=0.10", facecolor="#FFFFFF", edgecolor="none", alpha=0.84))
    ax2.text(12.6, 12.6, "0", fontsize=8.5, fontweight="bold", color=C_MUTED, ha="center", va="center")
    for sp in ax2.spines.values():
        sp.set_color(C_INK); sp.set_linewidth(0.80)
    ax2.set_title("Spatial pair symmetry", fontsize=6.1, color=C_PDFT, pad=4.0)
    fig.text(0.500, 0.160, "Only symmetric pairs", fontsize=6.0, fontweight="bold", color=C_PDFT, ha="center", va="center")

    # Column 3: N2 dissociation curve (SP vs Joint)
    ax3 = fig.add_axes([0.675, 0.285, 0.295, 0.495])
    bonds = np.array(d2["bonds"], float)
    gg = list(d2["geometries"].values())
    e_ex = np.array([u["e_f_exact_ha"] for u in gg], float)
    e_sp = np.array([u["e_f_ref_ha"] for u in gg], float)
    bx_s, ex_s, _ = cubic_spline_xy(bonds, e_ex)
    _, sp_s, _ = cubic_spline_xy(bonds, e_sp)
    ax3.fill_between(bx_s, ex_s, sp_s, color=C_SP_L, alpha=0.65, lw=0, zorder=1.5)
    ax3.plot(bx_s, sp_s, color=C_SP, lw=1.15, ls="--", zorder=2.5)
    ax3.plot(bx_s, ex_s, color=C_INK, lw=1.25, ls="-", zorder=3.0)
    sel = [0, 2, 4, 6, 8, 10]
    ax3.scatter(bonds[sel], e_ex[sel], s=14, facecolor="#FFFFFF", edgecolor=C_BAL, lw=1.10, zorder=4.5)
    ax3.text(1.75, -108.99, "SP", fontsize=6.6, fontweight="bold", color=C_SP, ha="center")
    ax3.text(2.10, -109.26, "Joint", fontsize=6.6, fontweight="bold", color=C_BAL, ha="center")
    ax3.set_xlim(0.72, 2.58)
    ax3.set_ylim(-109.48, -108.76)
    ax3.set_xticks([]); ax3.set_yticks([])
    for sp in ax3.spines.values():
        sp.set_color(C_INK); sp.set_linewidth(0.80)
    ax3.set_xlabel(r"$R\ (\mathrm{N{\equiv}N})$", fontsize=6.0, labelpad=1.8)
    fig.text(0.825, 0.160, "Fit to measured occupations", fontsize=5.8, fontweight="bold", color=C_INK, ha="center", va="center")

    # Crisp vector block-arrow chevrons between columns (zero font-glyph dependency)
    for cx in (0.356, 0.642):
        arr_poly = Polygon([
            [cx - 0.015, 0.530], [cx - 0.001, 0.530], [cx - 0.001, 0.558],
            [cx + 0.016, 0.502],
            [cx - 0.001, 0.446], [cx - 0.001, 0.474], [cx - 0.015, 0.474],
        ], closed=True, facecolor="#CFD8E2", edgecolor="none", transform=fig.transFigure)
        fig.add_artist(arr_poly)

    # Clean bottom footer strip
    fig.add_artist(Line2D([0.03, 0.97], [0.095, 0.095], color="#DCE2E8", lw=0.60, transform=fig.transFigure))
    fig.text(0.50, 0.045, "16–24q benchmarks (incl. 24q Cr$_2$) · Equal shots · Tianyan-176 QPU",
             fontsize=5.6, color=C_MUTED, ha="center", va="center")

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"rev_toc.{ext}", dpi=400)
    plt.close(fig)
    print("Saved hybrid rev_toc.{pdf,png}")


def main():
    d1, d2, ten, lit, matched, vc, mech, hw = load_all_data()
    make_fig1(d1, vc, mech)
    make_fig2(d1, lit)
    make_fig3(d2, lit, matched)
    make_fig4(ten)
    make_fig5()
    make_fig6(hw)
    make_toc(d2, vc, mech)
    print("ALL 7 HYBRID FIGURES GENERATED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
