#!/usr/bin/env python3
"""Generate Figure 5 (7.48 x 6.28 in) for pure full-depth dense O(n) shadows
including derandomize-dense-H across mechanistic ablations AND 16q noisy channels.
Strict 15/10/8 pt typography, white-filled markers, cubic-spline curves, zero colons (:).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerBase
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import numpy as np


class _MultiColorBarHandle:
    """Marker object for a restrained multi-color filled bar icon in the legend."""
    def __init__(self, colors: list[str], edgecolor: str, lw: float = 0.60):
        self.colors = colors
        self.edgecolor = edgecolor
        self.lw = lw


class _MultiColorBarHandler(HandlerBase):
    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        n = len(orig_handle.colors)
        sw = width / n
        artists = []
        for i, col in enumerate(orig_handle.colors):
            r = Rectangle((xdescent + i * sw, ydescent), sw, height,
                          facecolor=col, edgecolor="none", transform=trans)
            artists.append(r)
        border = Rectangle((xdescent, ydescent), width, height,
                           facecolor="none", edgecolor=orig_handle.edgecolor,
                           lw=orig_handle.lw, transform=trans)
        artists.append(border)
        return artists

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nature_style import (
    C_BAL, C_BAL_BAR, C_HAAR, C_HAAR_BAR, C_INK, C_MUTED,
    C_PDFT, C_PDFT_BAR, C_PDFT_L, C_RBW_L, C_RHR, C_RHR_BAR, C_RHR_L,
    C_SP_BAR, FS_INNER, FS_TITLE, TWO_COL_IN, apply_nature_rc,
    cubic_spline_xy, panel_label, style_ax,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
FIG_DIR = Path(__file__).resolve().parent.parent / "figures"

apply_nature_rc()


def make_fig5() -> None:
    d5 = json.loads((DATA_DIR / "results_05_dense_ablations.json").read_text())
    dv = d5["protocol_variances_mEh2"]
    d_pr = d5["prior_ablation"]
    d_kp = d5["kappa_sweep"]
    d3 = json.loads((DATA_DIR / "results_03_noisy_hardware_eq.json").read_text())
    d4 = json.loads((DATA_DIR / "results_04_wukong_jem_eq.json").read_text())

    fig = plt.figure(figsize=(TWO_COL_IN, 6.28), facecolor="#FFFFFF")
    gs_outer = fig.add_gridspec(2, 1, height_ratios=[1.02, 1.08], hspace=0.40,
                                left=0.088, right=0.935, top=0.942, bottom=0.100)
    gs_top = gs_outer[0].subgridspec(1, 3, width_ratios=[1.28, 0.92, 0.94], wspace=0.42)
    gs_bot = gs_outer[1].subgridspec(1, 2, width_ratios=[1.0, 1.08], wspace=0.32)

    # -------------------------------------------------------------------------
    # Panel a: Pure-Dense O(n) Objective & Synthesis Ablation Across 16q–24q
    # -------------------------------------------------------------------------
    ax_a = fig.add_subplot(gs_top[0, 0])
    style_ax(ax_a, grid=False)
    mols_u = [
        ("n2@1.10_120k", "N$_2$\n1.10 Å"),
        ("co@1.128_120k", "CO\n1.13 Å"),
        ("c2@1.24_120k", "C$_2$\n1.25 Å"),
        ("n2@1.80_120k", "N$_2$\n1.80 Å"),
        ("cr2@1.68_240k", "Cr$_2$\n1.68 Å"),
    ]
    xu = np.arange(len(mols_u))
    wu = 0.20

    arms_u = [
        ("Random_Dense_Balance",   "random Haar",         C_RHR_L,   C_INK, 0.65),
        ("Pool_Selected_Haar_500", "Pool-500 Haar",          C_RBW_L,   C_INK, 0.65),
        ("Derand_Dense_Honly",     r"derandomize ($H$)",     C_PDFT_L,  C_INK, 0.65),
        ("Derand_Dense_Bal",       r"derandomize ($H{+}F$)", C_BAL_BAR, C_INK, 0.65),
    ]
    ax_a.axhline(1.6, color="#868E96", lw=0.80, ls="--", zorder=1)
    for ai, (ak, albl, fc, ec, lw_b) in enumerate(arms_u):
        xs_plot, ys_plot = [], []
        for mi, (mk, _) in enumerate(mols_u):
            if ak in dv[mk]:
                if mk == "cr2@1.68_240k":
                    off_map = {"Random_Dense_Balance": -1.0, "Derand_Dense_Honly": 0.0, "Derand_Dense_Bal": 1.0}
                    xs_plot.append(mi + off_map[ak] * wu)
                else:
                    xs_plot.append(mi + (ai - 1.5) * wu)
                ys_plot.append(np.sqrt(dv[mk][ak]["Var_F"]))
        ax_a.bar(xs_plot, ys_plot, width=wu * 0.90, facecolor=fc,
                 edgecolor=ec, lw=lw_b, label=albl, zorder=3.5)

    ax_a.set_xticks(xu)
    ax_a.set_xticklabels([ml for _, ml in mols_u], fontsize=FS_INNER)
    ax_a.set_ylabel(r"Exact $E_F$ SD (m$E_{\mathrm{h}}$)", fontsize=FS_TITLE)
    max_sd = max(np.sqrt(dv[mk]["Random_Dense_Balance"]["Var_F"]) for mk, _ in mols_u)
    ax_a.set_ylim(0, max(3.05, max_sd * 1.40))
    ax_a.legend(frameon=False, fontsize=FS_INNER, loc="upper right", handlelength=1.05,
                handletextpad=0.35, labelspacing=0.14)
    panel_label(ax_a, "a", x=-0.28, y=1.02)

    # -------------------------------------------------------------------------
    # Panel b: Pure-Dense 3-Way Classical Reference Ablation (SP = 1)
    # -------------------------------------------------------------------------
    ax_b = fig.add_subplot(gs_top[0, 1])
    style_ax(ax_b, grid=False)
    arms_p = [
        ("Smix_RHFg", r"$S_{\mathrm{mix}}$" + "\ncov"),
        ("RHF",       "RHF\nref."),
        ("SP_full",   "Poly.\nSP"),
    ]
    x8 = np.arange(len(arms_p))
    w8 = 0.255
    for mi, (mk, mlbl, mcol) in enumerate([
        ("n2_1.10", r"$\mathrm{N}_2$ 1.10 Å", C_BAL_BAR),
        ("n2_2.40", r"$\mathrm{N}_2$ 2.40 Å", C_PDFT_BAR),
        ("h6",      r"$\mathrm{H}_6$",        C_SP_BAR),
    ]):
        base_f = d_pr[mk]["SP_full"]["var_F"]
        vals = [d_pr[mk][ak]["var_F"] / base_f for ak, _ in arms_p]
        ax_b.bar(x8 + (mi - 1) * w8, vals, width=w8 * 0.88, facecolor=mcol,
                 edgecolor=C_INK, lw=0.65, label=mlbl, zorder=3)
    ax_b.axhline(1.0, color="#868E96", lw=0.80, ls="--", zorder=2)
    r_rhf = d_pr["n2_2.40"]["RHF"]["var_F"] / d_pr["n2_2.40"]["SP_full"]["var_F"]
    y_bmax = max(
        d_pr[mk][ak]["var_F"] / d_pr[mk]["SP_full"]["var_F"]
        for mk in ("n2_1.10", "n2_2.40", "h6") for ak, _ in arms_p
    )
    ax_b.annotate(f"RHF {r_rhf:.1f}×\nvs SP",
                  xy=(1.00, r_rhf), xytext=(1.35, min(y_bmax * 0.92, r_rhf + 0.65)),
                  fontsize=FS_INNER, fontweight="bold", color=C_PDFT,
                  arrowprops=dict(arrowstyle="-|>,head_length=0.22,head_width=0.11",
                                  color=C_PDFT, lw=0.80, connectionstyle="arc3,rad=-0.14"))
    ax_b.set_xticks(x8)
    ax_b.set_xticklabels([l for _, l in arms_p], fontsize=FS_INNER)
    ax_b.set_ylabel(r"Rel. $E_F$ var. (SP $=1$)", fontsize=FS_TITLE)
    ax_b.set_ylim(0, max(3.25, y_bmax * 1.38))
    ax_b.legend(frameon=False, fontsize=FS_INNER, loc="upper right", handlelength=1.0,
                handletextpad=0.35, labelspacing=0.14)
    panel_label(ax_b, "b", x=-0.34, y=1.02)

    # -------------------------------------------------------------------------
    # Panel c: Pure-Dense kappa Regularization Plateau
    # -------------------------------------------------------------------------
    ax_c = fig.add_subplot(gs_top[0, 2])
    style_ax(ax_c, grid=False, right_ticks=False)
    kappas = ["0.002", "0.005", "0.010", "0.020"]
    kx = np.arange(len(kappas))
    n2_sum  = [d_kp["n2_1.10"][k]["var_H"] + d_kp["n2_1.10"][k]["var_F"] for k in kappas]
    h2o_sum = [d_kp["h2o"][k]["var_H"] + d_kp["h2o"][k]["var_F"] for k in kappas]
    n2_2r   = [d_kp["n2_1.10"][k]["tot_2rdm"] / 1e3 for k in kappas]

    ax_c.axvline(1.0, color="#C8D0D8", lw=0.95, ls="--", zorder=1)
    kx_s, n2s_s, kidx_c = cubic_spline_xy(kx, n2_sum, ymin=0.05)
    _, h2os_s, _ = cubic_spline_xy(kx, h2o_sum, ymin=0.05)
    l1 = ax_c.plot(kx_s, n2s_s, color=C_BAL, marker="o", markevery=kidx_c, lw=1.85, ms=6.0,
                   markerfacecolor="#FFFFFF", markeredgecolor=C_BAL, markeredgewidth=1.45,
                   label=r"$\mathrm{N}_2$ $\sigma_H^2{+}\sigma_F^2$", zorder=4)
    l2 = ax_c.plot(kx_s, h2os_s, color=C_PDFT, marker="s", markevery=kidx_c, lw=1.70, ms=5.6,
                   markerfacecolor="#FFFFFF", markeredgecolor=C_PDFT, markeredgewidth=1.45,
                   label=r"$\mathrm{H}_2\mathrm{O}$ $\sigma_H^2{+}\sigma_F^2$", zorder=4)
    ax_c.set_xticks(kx)
    ax_c.set_xticklabels(["0.002", "0.005", "0.01", "0.02"], fontsize=FS_INNER)
    ax_c.set_xlabel(r"Stabilizer $\kappa$", fontsize=FS_TITLE, labelpad=2.5)
    ax_c.set_ylabel(r"Energy var. (m$E_{\mathrm{h}}^2$)", color=C_BAL, fontsize=FS_TITLE)
    ax_c.set_ylim(0, max(4.85, max(n2_sum) * 1.75))
    ax_c.set_xlim(-0.38, 3.38)

    ax_c2 = ax_c.twinx()
    for sp in ("top", "left", "bottom"):
        ax_c2.spines[sp].set_visible(False)
    ax_c2.spines["right"].set_visible(True)
    ax_c2.spines["right"].set_linewidth(0.80)
    ax_c2.spines["right"].set_color(C_RHR)
    ax_c2.tick_params(axis="y", direction="out", colors=C_RHR, labelsize=FS_INNER, width=0.78, length=3.2)
    _, n2_2r_s, _ = cubic_spline_xy(kx, n2_2r, ymin=0.05)
    l3 = ax_c2.plot(kx_s, n2_2r_s, color=C_RHR, marker="^", markevery=kidx_c, ls="--", lw=1.65, ms=6.0,
                    markerfacecolor="#FFFFFF", markeredgecolor=C_RHR, markeredgewidth=1.45,
                    label=r"2-RDM ($\times 10^3$)", zorder=3)
    ax_c2.set_ylabel(r"2-RDM ($\times 10^3$)", color=C_RHR, fontsize=FS_TITLE, labelpad=3.0)
    ax_c2.set_ylim(0, max(3.65, max(n2_2r) * 1.45))

    lines = l1 + l2 + l3
    ax_c.legend(lines, [ln.get_label() for ln in lines], frameon=False,
                fontsize=FS_INNER, loc="upper right", handlelength=1.4, labelspacing=0.14)
    panel_label(ax_c, "c", x=-0.34, y=1.02)

    # -------------------------------------------------------------------------
    # Panel d: 1D Two-Qubit Depolarizing Noise Sweep on N2 (3 protocols)
    # -------------------------------------------------------------------------
    ax_d = fig.add_subplot(gs_bot[0, 0])
    style_ax(ax_d, grid=False)
    p_grid = [float(k) for k in d3["p_cz_grid"]]
    p_pct = np.array(p_grid) * 1e3
    pa_n2 = d3["molecules"]["n2"]["part_a_2q_depol"]

    ax_d.axhline(1.6, color="#868E96", lw=0.80, ls="--", zorder=1)
    ax_d.text(9.85, 2.5, r"1.6 m$E_{\mathrm{h}}$", fontsize=FS_INNER, color="#555B62",
              ha="right", va="bottom")

    for akey, lbl, col, mk, ls, lw, ms_l in [
        ("MatchedK_RandHaar_1D",         "random Haar (107 CZ)",  C_RHR,  "d", "-.", 1.75, 6.6),
        ("Derandomize_Dense_H_1D",       r"derandomize ($H$, 87 CZ)",         C_PDFT, "s", "--", 1.85, 5.4),
        ("Derandomize_Dense_Balance_1D", r"derandomize ($H{+}F$, 88 CZ)",     C_BAL,  "o", "-",  2.05, 6.0),
    ]:
        y_n2 = [pa_n2[f"{p:.4f}"][akey]["f_rmse"] for p in p_grid]
        px_s, yn2_s, kidx_d = cubic_spline_xy(p_pct, y_n2, logy=False, ymin=0.05)
        ax_d.plot(px_s, yn2_s, color=col, marker=mk, markevery=kidx_d, ls=ls, lw=lw, ms=ms_l,
                  markerfacecolor="#FFFFFF", markeredgecolor=col, markeredgewidth=1.45, label=lbl,
                  zorder=5 if akey == "Derandomize_Dense_Balance_1D" else (4.2 if akey == "Derandomize_Dense_H_1D" else 3.5))

    ax_d.set_ylim(0.0, 58.0)
    ax_d.set_xlim(-0.40, 10.45)
    ax_d.set_xlabel(r"1D depolarizing rate $p_{\mathrm{CZ}}$ ($\times 10^{-3}$)", fontsize=FS_TITLE)
    ax_d.set_ylabel(r"Post-selected $\mathrm{N}_2$ $E_F$ RMSE (m$E_{\mathrm{h}}$)", fontsize=FS_TITLE)
    ax_d.legend(frameon=False, fontsize=FS_INNER, loc="upper left", handlelength=1.5, labelspacing=0.16)
    panel_label(ax_d, "d", x=-0.22, y=1.02)

    # -------------------------------------------------------------------------
    # Panel e: Calibrated Origin Wukong-180-2 (3 core protocols)
    # -------------------------------------------------------------------------
    ax_e = fig.add_subplot(gs_bot[0, 1])
    style_ax(ax_e, grid=False)
    pb_n2 = d4["molecules"]["n2"]
    scales = [f"{s:.2f}" for s in d3["wukong_scales"]]
    xd = np.arange(len(scales))
    wd = 0.245

    ax_e.axhline(1.6, color="#868E96", lw=0.80, ls="--", zorder=1)

    for off, akey, col_t, col_b in [
        (-1.0, "Derandomize_Dense_Balance_1D", C_BAL,  C_BAL_BAR),
        ( 0.0, "Derandomize_Dense_H_1D",       C_PDFT, C_PDFT_L),
        (+1.0, "MatchedK_RandHaar_1D",         C_RHR,  C_RHR_BAR),
    ]:
        rem_vals = [pb_n2[sc][akey]["REM_Post"]["f_rmse"] for sc in scales]
        jem_vals = [pb_n2[sc][akey]["REM_Post_AJEM"]["f_rmse"] for sc in scales]
        gate_jem = [pb_n2[sc][akey]["GateOnly_Post_AJEM"]["f_rmse"] for sc in scales]
        pos = xd + off * wd

        ax_e.bar(pos, rem_vals, width=wd * 0.88, facecolor="none",
                 edgecolor=C_INK, lw=0.90, zorder=4)
        ax_e.bar(pos, jem_vals, width=wd * 0.72, facecolor=col_b,
                 edgecolor=C_INK, lw=0.60, zorder=3.5)
        ax_e.scatter(pos, gate_jem, marker="o", s=34, facecolor="#FFFFFF",
                     edgecolor=col_t, lw=1.45, zorder=6)

    ax_e.set_yscale("log")
    ax_e.set_ylim(0.55, 290)
    ax_e.set_xlim(-0.54, 2.54)
    ax_e.set_xticks(xd)
    ax_e.set_xticklabels([
        "0.20× gate\n(+1× readout)",
        "0.50× gate\n(+1× readout)",
        "1.00× gate\n(+1× readout)",
    ], fontsize=7.6)
    ax_e.set_ylabel(r"Wukong-180-2 $\mathrm{N}_2$ $E_F$ RMSE (m$E_{\mathrm{h}}$)", fontsize=FS_TITLE)

    proto_handles = [
        Patch(facecolor=C_BAL_BAR, edgecolor=C_INK, lw=0.60, label=r"derandomize ($H{+}F$, 88 CZ)"),
        Patch(facecolor=C_PDFT_L,  edgecolor=C_INK, lw=0.60, label=r"derandomize ($H$, 87 CZ)"),
        Patch(facecolor=C_RHR_BAR, edgecolor=C_INK, lw=0.60, label="random Haar (107 CZ)"),
    ]
    stage_handles = [
        Patch(facecolor="none", edgecolor=C_INK, lw=0.90),
        _MultiColorBarHandle([C_BAL_BAR, C_PDFT_L, C_RHR_BAR], C_INK, lw=0.60),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#FFFFFF",
               markeredgecolor=C_INK, markeredgewidth=1.15, markersize=5.2),
    ]
    stage_labels = ["REM + Post", "REM + Adapt. J-EM", "Adapt. J-EM (ideal readout)"]

    leg_proto = ax_e.legend(
        handles=proto_handles, frameon=False, fontsize=6.9,
        loc="upper left", bbox_to_anchor=(-0.020, 1.015),
        handlelength=0.90, handletextpad=0.25, labelspacing=0.16,
    )
    ax_e.add_artist(leg_proto)
    ax_e.legend(
        handles=stage_handles, labels=stage_labels,
        handler_map={_MultiColorBarHandle: _MultiColorBarHandler()},
        frameon=False, fontsize=6.9,
        loc="upper right", bbox_to_anchor=(1.020, 1.015),
        handlelength=0.95, handletextpad=0.25, labelspacing=0.16,
    )
    panel_label(ax_e, "e", x=-0.22, y=1.02)

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig5_mechanisms_and_noise.{ext}", dpi=320)
    plt.close(fig)
    print("Saved 4-arm pure-dense fig5_mechanisms_and_noise.{pdf,png}")


if __name__ == "__main__":
    make_fig5()
