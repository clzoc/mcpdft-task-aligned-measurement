#!/usr/bin/env python3
"""Generate Figure 6 (7.48 x 6.45 in, 2+3 five-panel hardware forensics layout) for
the O(4) 8-qubit Tianyan-176 superconducting processor benchmark (23 circuits,
78,000 total shots, B=33,000 matched equal shots/arm, K=11, zero-SWAP 2x4 H-ladder
Q8-Q14-Q20-Q13 / Q15-Q21-Q26-Q32) with Adaptive Two-Rail J-EM, harmonized to the
exact Figure 5 palette and marker grammar:
  - Spin rails (Panel a): emerald-teal (alpha) & orchid-lavender (beta) from Fig. 5b
    to avoid color collision with benchmark arms.
  - Benchmark arms (Panels b-e): cobalt blue circles/solid (derandomize (H+F)) vs
    vermilion/coral diamonds/dash-dot (random Haar), matching Figs. 2, 3, and 5d-e.
  - Strict vertical alignment of panel labels 'a' and 'c' and Panel a / c left edges.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyBboxPatch, Patch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nature_style import (
    C_BAL, C_BAL_BAR, C_BAL_L, C_INK, C_MINT,
    C_PDFT, C_PDFT_BAR, C_PDFT_L,
    C_RHR, C_RHR_BAR, C_RHR_L,
    C_SP, C_SP_BAR, C_SP_L,
    FS_INNER, FS_PANEL, FS_TITLE, TWO_COL_IN, apply_nature_rc, panel_label, style_ax,
)

R2_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = R2_DIR / "data"
HW_DIR = R2_DIR / "hardware_tianyan176"
FIG_DIR = R2_DIR / "figures"

apply_nature_rc()


def draw_full_66q_dense_chip(ax, vc) -> None:
    """Draw the complete 66-qubit Tianyan-176 lattice using Fig. 5b rail colors
    (emerald-teal alpha rail, orchid-lavender beta rail) so spin rails never collide
    with the blue/coral benchmark arm palette."""
    style_ax(ax, grid=False, top_ticks=False, right_ticks=False)
    ax.set_xticks([])
    ax.set_yticks([])

    raw_xy = vc["q_coords"]
    edges = vc["edges"]
    xy = np.column_stack([-raw_xy[:, 1], 0.54 * raw_xy[:, 0]])

    ax.add_patch(FancyBboxPatch((-0.50, -0.38), 11.00, 6.72,
                                boxstyle="round,pad=0.0,rounding_size=0.35",
                                facecolor="#F2F4F7", edgecolor="#DFE3E8", lw=0.70, zorder=0.5))

    alpha_qs = [8, 14, 20, 13]
    beta_qs  = [15, 21, 26, 32]
    rail_a_edges = {(8, 14), (14, 20), (20, 13)}
    rail_b_edges = {(15, 21), (21, 26), (26, 32)}
    prep_rungs   = {(14, 21), (20, 26)}

    for q_seq, fill_c, edge_c in [
        (alpha_qs, C_PDFT_L, C_PDFT),
        (beta_qs,  C_SP_L,   C_SP),
    ]:
        pts = xy[q_seq]
        ax.plot(pts[:, 0], pts[:, 1], color=edge_c, lw=19.2,
                solid_capstyle="round", solid_joinstyle="round", zorder=1.1)
        ax.plot(pts[:, 0], pts[:, 1], color=fill_c, lw=17.4,
                solid_capstyle="round", solid_joinstyle="round", zorder=1.2)

    for q1f, q2f, err, dis in edges:
        q1, q2 = int(q1f), int(q2f)
        pair = (q1, q2) if (q1, q2) in (rail_a_edges | rail_b_edges | prep_rungs) else (q2, q1)
        p1, p2 = xy[q1], xy[q2]
        if pair in rail_a_edges:
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=C_PDFT, lw=2.6, zorder=3.5)
        elif pair in rail_b_edges:
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=C_SP, lw=2.6, zorder=3.5)
        elif pair in prep_rungs:
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=C_INK, lw=2.2, zorder=3.4)
        else:
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color="#D8DEE6", lw=0.90, zorder=1.8)

    for qid in range(66):
        px, py = xy[qid]
        if qid in alpha_qs:
            ax.add_patch(Circle((px, py), 0.34, facecolor=C_PDFT_BAR, edgecolor=C_INK, lw=0.72, zorder=5))
            ax.text(px, py, f"{qid}", ha="center", va="center", fontsize=FS_INNER,
                    fontweight="bold", color="#FFFFFF", zorder=6)
        elif qid in beta_qs:
            ax.add_patch(Circle((px, py), 0.34, facecolor=C_SP_BAR, edgecolor=C_INK, lw=0.72, zorder=5))
            ax.text(px, py, f"{qid}", ha="center", va="center", fontsize=FS_INNER,
                    fontweight="bold", color="#FFFFFF", zorder=6)
        else:
            ax.add_patch(Circle((px, py), 0.175, facecolor="#CFD5DE", edgecolor="none", zorder=3))

    ax.text(5.00, 6.95, r"Tianyan-176 (66q · 0-SWAP $2{\times}4$ H-ladder)",
            ha="center", va="center", fontsize=FS_INNER, fontweight="bold", color=C_INK, zorder=5)
    ax.text(5.00, -0.92, r"Mean rail CZ $0.97\%$ · $T_2 \geq 11.0\,\mu$s · RO $2.8\%$",
            ha="center", va="center", fontsize=FS_INNER, color="#4F565E", zorder=5)

    ax.scatter([-0.25], [-1.72], s=38, facecolor=C_PDFT_BAR, edgecolor=C_INK, lw=0.65, zorder=6)
    ax.text(0.12, -1.72, r"$\alpha$ rail (8,14,20,13)", fontsize=FS_INNER, va="center", color=C_PDFT, fontweight="bold")
    ax.scatter([5.15], [-1.72], s=38, facecolor=C_SP_BAR, edgecolor=C_INK, lw=0.65, zorder=6)
    ax.text(5.52, -1.72, r"$\beta$ rail (15,21,26,32)", fontsize=FS_INNER, va="center", color=C_SP, fontweight="bold")

    ax.set_xlim(-1.05, 11.05)
    ax.set_ylim(-2.45, 7.65)
    ax.set_aspect("equal", adjustable="box")
    ax.set_anchor("W")


def draw_panel_b_depth(ax, arm_d, arm_r) -> None:
    """Depth-resolved REM (2,2) survival vs compiled CZ count + unobstructed lower-left rail inset."""
    style_ax(ax, grid=False)
    mixed_floor = 100.0 * (36.0 / 256.0)
    ax.axhline(mixed_floor, color="#868E96", lw=0.80, ls="--", zorder=1)
    ax.text(24.6, mixed_floor + 1.5, "Mixed floor (14.1%)", ha="center", va="bottom",
            fontsize=FS_INNER - 0.6, color="#555B62", style="italic")

    # Exponential decay guide fitted to all 21 distinct executed circuits
    cz_all = np.array(arm_d["cz_per_frame"] + arm_r["cz_per_frame"][1:], dtype=float)
    sv_all = np.array(arm_d["surv_rem_per_frame"] + arm_r["surv_rem_per_frame"][1:], dtype=float)
    y_norm = np.clip((sv_all - mixed_floor) / (100.0 - mixed_floor), 0.05, 0.999)
    slope, intercept = np.polyfit(cz_all, np.log(y_norm), 1)
    x_grid = np.linspace(5.2, 31.8, 120)
    y_fit = mixed_floor + (100.0 - mixed_floor) * np.exp(intercept + slope * x_grid)
    ax.plot(x_grid, np.minimum(y_fit, 100.0), color="#9AA5B1", lw=1.10, ls=":", zorder=1.8)

    # Subtle Fig. 5 mint highlight for shallower zero-angle pruning band (12-27.5 CZ)
    ax.axvspan(11.8, 27.5, color=C_MINT, alpha=0.80, zorder=0.5)
    ax.text(19.65, 102.0, "Zero-angle pruning\n(shallower 14–26 CZ)",
            ha="center", va="top", fontsize=FS_INNER - 0.5, color=C_BAL, fontweight="bold")

    # Shared 6-CZ identity star
    s_id = arm_d["surv_rem_per_frame"][0]
    ax.scatter([6.0], [s_id], marker="*", s=140, facecolor="#FFFFFF", edgecolor=C_INK, lw=1.2, zorder=6)
    ax.text(6.9, s_id - 4.8, f"{s_id:.1f}%", ha="left", va="top",
            fontsize=FS_INNER - 0.4, color=C_INK, fontweight="bold")

    def spread_x(cz_list, step=0.60):
        out = np.array(cz_list, dtype=float)
        for val in sorted(set(cz_list)):
            idxs = [i for i, v in enumerate(cz_list) if v == val]
            offs = (np.arange(len(idxs)) - 0.5 * (len(idxs) - 1)) * step
            for idx, o in zip(idxs, offs):
                out[idx] = val + o
        return out

    cz_d_rot = arm_d["cz_per_frame"][1:]
    sv_d_rot = arm_d["surv_rem_per_frame"][1:]
    xd = spread_x(cz_d_rot, step=0.60)
    for i, c in enumerate(cz_d_rot):
        if c == 30:
            xd[i] -= 0.50

    cz_r_rot = arm_r["cz_per_frame"][1:]
    sv_r_rot = arm_r["surv_rem_per_frame"][1:]
    order_r = np.argsort(sv_r_rot)
    xr = np.full(len(cz_r_rot), 30.8)
    for rank, idx in enumerate(order_r):
        xr[idx] = 30.45 + (rank % 2) * 0.85

    # Match Fig. 5d marker grammar: circles for derandomize (H+F), narrow diamonds for random Haar
    ax.scatter(xd, sv_d_rot, marker="o", s=38, facecolor="#FFFFFF", edgecolor=C_BAL, lw=1.45, zorder=5)
    ax.scatter(xr, sv_r_rot, marker="d", s=44, facecolor="#FFFFFF", edgecolor=C_RHR, lw=1.35, zorder=4.8)

    # Arm mean filled squares (distinct from circles and diamonds)
    ax.scatter([arm_d["cz_mean"]], [arm_d["mean_surv_rem"]], marker="s", s=48,
               facecolor=C_BAL_BAR, edgecolor=C_INK, lw=0.85, zorder=6.5)
    ax.scatter([arm_r["cz_mean"]], [arm_r["mean_surv_rem"]], marker="s", s=48,
               facecolor=C_RHR_BAR, edgecolor=C_INK, lw=0.85, zorder=6.5)

    ax.annotate(f"Mean {arm_d['cz_mean']:.1f} CZ\n({arm_d['mean_surv_rem']:.1f}%)",
                xy=(arm_d["cz_mean"], arm_d["mean_surv_rem"]), xytext=(24.8, 79.5),
                fontsize=FS_INNER - 0.6, fontweight="bold", color=C_BAL, ha="center",
                arrowprops=dict(arrowstyle="->", color=C_BAL, lw=0.95, shrinkA=1, shrinkB=4))
    ax.annotate(f"Mean {arm_r['cz_mean']:.1f} CZ\n({arm_r['mean_surv_rem']:.1f}%)",
                xy=(arm_r["cz_mean"], arm_r["mean_surv_rem"]), xytext=(26.6, 26.8),
                fontsize=FS_INNER - 0.6, fontweight="bold", color=C_RHR, ha="center",
                arrowprops=dict(arrowstyle="->", color=C_RHR, lw=0.95, shrinkA=1, shrinkB=4))
    ax.text(30.9, 64.5, "10/10 at\n30 CZ", ha="center", va="bottom",
            fontsize=6.7, color=C_RHR, style="italic")

    ax.set_xticks([6, 14, 22, 26, 30])
    ax.set_xlim(3.8, 33.2)
    ax.set_ylim(8.0, 108.0)
    ax.set_xlabel("Compiled circuit depth (total CZ gates)", fontsize=FS_TITLE)
    ax.set_ylabel(r"REM $(2,2)$ survival (%)", fontsize=FS_TITLE)

    # Unobstructed lower-left inset: Two-Rail Asymmetry (alpha, beta, joint)
    ax_in = ax.inset_axes([0.09, 0.16, 0.42, 0.36])
    style_ax(ax_in, grid=False, top_ticks=False, right_ticks=False)
    ax_in.set_facecolor("#FFFFFF")
    cats = [r"$\alpha$", r"$\beta$", r"$(2,2)$"]
    vd = [arm_d["mean_surv_rem_alpha"], arm_d["mean_surv_rem_beta"], arm_d["mean_surv_rem"]]
    vr = [arm_r["mean_surv_rem_alpha"], arm_r["mean_surv_rem_beta"], arm_r["mean_surv_rem"]]
    xi = np.arange(3)
    wi = 0.35
    ax_in.bar(xi - wi / 2, vd, width=wi, facecolor=C_BAL_BAR, edgecolor=C_INK, lw=0.55, zorder=3)
    ax_in.bar(xi + wi / 2, vr, width=wi, facecolor=C_RHR_BAR, edgecolor=C_INK, lw=0.55, zorder=3)
    for k in range(3):
        ax_in.text(xi[k] - wi / 2, vd[k] + 2.2, f"{vd[k]:.0f}", ha="center", va="bottom",
                   fontsize=6.3, fontweight="bold", color=C_BAL)
        ax_in.text(xi[k] + wi / 2, vr[k] + 2.2, f"{vr[k]:.0f}", ha="center", va="bottom",
                   fontsize=6.3, color=C_RHR)
    ax_in.set_xticks(xi)
    ax_in.set_xticklabels(cats, fontsize=6.8)
    # Subtle color cue linking alpha/beta tick labels to Panel a's rail colors
    for lbl, lc in zip(ax_in.get_xticklabels(), [C_PDFT, C_SP, C_INK]):
        lbl.set_color(lc)
        lbl.set_fontweight("bold")
    ax_in.set_yticks([50, 80])
    ax_in.tick_params(axis="y", labelsize=6.3, pad=1.5)
    ax_in.tick_params(axis="x", pad=1.5)
    ax_in.set_ylim(38.0, 96.0)
    ax_in.set_title("Rail REM surv. (%)", fontsize=6.8, fontweight="bold", color=C_INK, pad=2.0)


def make_fig6_dense() -> None:
    vc = np.load(DATA_DIR / "visual_cache_nature.npz")
    rep = json.loads((HW_DIR / "report_tianyan176_dense_n2_8q.json").read_text())

    arm_d = rep["arms"]["Derandomize_Dense_Balance_eq33k"]
    arm_r = rep["arms"]["Random_Dense_Balance_eq33k"]
    rot_d = [c for c in arm_d["cz_per_frame"][1:]]
    rot_r = [c for c in arm_r["cz_per_frame"][1:]]
    d_rng = f"{min(rot_d)}–{max(rot_d)} CZ" if min(rot_d) != max(rot_d) else f"{min(rot_d)} CZ"
    r_rng = f"{min(rot_r)}–{max(rot_r)} CZ" if min(rot_r) != max(rot_r) else f"{min(rot_r)} CZ"
    arms_order = [
        (arm_d, C_BAL, C_BAL_BAR),
        (arm_r, C_RHR, C_RHR_BAR),
    ]

    fig = plt.figure(figsize=(TWO_COL_IN, 6.45), facecolor="#FFFFFF")
    gs_outer = fig.add_gridspec(2, 1, height_ratios=[1.02, 1.12], hspace=0.40,
                                left=0.090, right=0.985, top=0.900, bottom=0.085)
    gs_top = gs_outer[0].subgridspec(1, 2, width_ratios=[1.05, 1.05], wspace=0.22)
    # Slightly tighten Panel c (left half) while giving d & e comfortable breathing room
    gs_bot = gs_outer[1].subgridspec(1, 2, width_ratios=[2.14, 1.12], wspace=0.31)
    gs_cd = gs_bot[0, 0].subgridspec(1, 2, width_ratios=[1.16, 0.98], wspace=0.10)

    # Panel a & b
    ax_a = fig.add_subplot(gs_top[0, 0])
    draw_full_66q_dense_chip(ax_a, vc)

    ax_b = fig.add_subplot(gs_top[0, 1])
    draw_panel_b_depth(ax_b, arm_d, arm_r)
    panel_label(ax_b, "b", x=-0.22, y=1.03)

    # Panel c: 4-stage mitigation ladder matching Fig. 5e's clean hollow-to-saturated palette
    gs_c = gs_cd[0, 0].subgridspec(2, 1, hspace=0.18, height_ratios=[1.02, 1.0])
    ax_ch = fig.add_subplot(gs_c[0, 0])
    ax_cf = fig.add_subplot(gs_c[1, 0], sharex=ax_ch)

    stages = ["Raw_Post", "REM_Post", "J_EM_frame", "Adaptive_JEM"]
    stage_lbls = ["Raw\n+Post", "REM\n+Post", "REM\n+J-EM", "Adapt.\nJ-EM"]
    xs = np.arange(len(stages), dtype=float)
    bw = 0.35
    # Crisp 4-step progression: white-hollow -> Fig. 5 pastel -> mid -> Fig. 5e saturated fill
    ramps = [
        (-0.185, ["#FFFFFF", C_BAL_L, "#7AB4DC", C_BAL_BAR], C_BAL, -0.08),
        (+0.185, ["#FFFFFF", C_RHR_L, "#F0A47A", C_RHR_BAR], C_RHR, +0.05),
    ]

    for ax_s, kv, ke, tag, ylims, yticks, pad in [
        (ax_ch, "dE_H", "se_H", r"$\Delta E_H$", (0.0, 168.0), [0, 50, 100, 150], 4.8),
        (ax_cf, "dE_F", "se_F", r"$\Delta E_F$", (0.0, 41.0),  [0, 10, 20, 30, 40], 1.4),
    ]:
        style_ax(ax_s, grid=False)
        for (blk, col, _), (dx, ramp, tcol, x_nudge) in zip(arms_order, ramps):
            vals = np.array([blk["methods"][st][kv] for st in stages], dtype=float)
            errs = np.array([blk["methods"][st][ke] for st in stages], dtype=float)
            px = xs + dx
            for k in range(len(stages)):
                ec = col if k == 0 else C_INK
                lw_b = 0.90 if k == 0 else 0.65
                ax_s.bar(px[k], vals[k], width=bw, facecolor=ramp[k], edgecolor=ec, lw=lw_b, zorder=3)
            ax_s.errorbar(px, vals, yerr=errs, fmt="none", ecolor=C_INK, elinewidth=1.0, capsize=2.1, capthick=0.85, zorder=4.5)
            ax_s.text(px[-1] + x_nudge, vals[-1] + errs[-1] + pad, f"{vals[-1]:+.1f}",
                      ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=tcol)
        ax_s.text(0.97, 0.92, tag, transform=ax_s.transAxes, ha="right", va="top",
                  fontsize=FS_INNER, fontweight="bold", color=C_INK)
        ax_s.set_ylim(*ylims)
        ax_s.set_yticks(yticks)
        ax_s.set_xlim(-0.52, 3.56)

    ax_ch.tick_params(axis="x", labelbottom=False)
    ax_cf.set_xticks(xs)
    ax_cf.set_xticklabels(stage_lbls, fontsize=7.0)
    pos_h, pos_f = ax_ch.get_position(), ax_cf.get_position()
    fig.text(0.018, 0.5 * (pos_f.y0 + pos_h.y1), r"QPU error $\Delta E \pm \mathrm{SE}$ (m$E_{\mathrm{h}}$)",
             ha="center", va="center", rotation=90, fontsize=FS_TITLE, color=C_INK)

    # Exact pixel-locked vertical alignment of panel letters 'a' and 'c'
    pos_a = ax_a.get_position()
    x_ac = 0.014
    fig.text(x_ac, pos_a.y1 + 0.012, "a", fontsize=FS_PANEL, fontweight="bold",
             color=C_INK, ha="left", va="bottom")
    fig.text(x_ac, pos_h.y1 + 0.010, "c", fontsize=FS_PANEL, fontweight="bold",
             color=C_INK, ha="left", va="bottom")

    # Panel d: Chronological 5-batch Adaptive J-EM trajectories (matching Fig. 5d line/marker style)
    gs_d = gs_cd[0, 1].subgridspec(2, 1, hspace=0.18, height_ratios=[1.02, 1.0])
    ax_dh = fig.add_subplot(gs_d[0, 0])
    ax_df = fig.add_subplot(gs_d[1, 0], sharex=ax_dh)
    bx = np.arange(1, 6, dtype=float)

    adj_d = arm_d["methods"]["Adaptive_JEM"]
    adj_r = arm_r["methods"]["Adaptive_JEM"]
    var_h_ratio = (adj_r["se_H"] / adj_d["se_H"]) ** 2
    var_f_ratio = (adj_r["se_F"] / adj_d["se_F"]) ** 2

    for ax_s, bd, br, md, mr, sd, sr, ylims, yticks, vratio, se_tag in [
        (ax_dh, np.asarray(adj_d["batch_dE_H"], float), np.asarray(adj_r["batch_dE_H"], float),
         adj_d["dE_H"], adj_r["dE_H"], adj_d["se_H"], adj_r["se_H"],
         (0.0, 168.0), [0, 50, 100, 150], f"{var_h_ratio:.1f}× var.",
         rf"$\mathrm{{SE}}_H$ {adj_d['se_H']:.2f} vs {adj_r['se_H']:.1f}"),
        (ax_df, np.asarray(adj_d["batch_dE_F"], float), np.asarray(adj_r["batch_dE_F"], float),
         adj_d["dE_F"], adj_r["dE_F"], adj_d["se_F"], adj_r["se_F"],
         (0.0, 41.0), [0, 10, 20, 30, 40], f"{var_f_ratio:.1f}× var.",
         rf"$\mathrm{{SE}}_F$ {adj_d['se_F']:.2f} vs {adj_r['se_F']:.2f}"),
    ]:
        style_ax(ax_s, grid=False)
        ax_s.axhspan(mr - sr, mr + sr, color=C_RHR_L, alpha=0.45, zorder=1)
        ax_s.axhspan(md - sd, md + sd, color=C_BAL_L, alpha=0.65, zorder=1.5)
        ax_s.axhline(mr, color=C_RHR, lw=0.80, ls="-.", alpha=0.70, zorder=2)
        ax_s.axhline(md, color=C_BAL, lw=0.95, ls="-", alpha=0.82, zorder=2.5)
        ax_s.plot(bx, br, color=C_RHR, lw=1.35, ls="-.", marker="d", ms=5.0,
                  mfc="#FFFFFF", mec=C_RHR, mew=1.25, zorder=4)
        ax_s.plot(bx, bd, color=C_BAL, lw=1.50, ls="-", marker="o", ms=4.6,
                  mfc="#FFFFFF", mec=C_BAL, mew=1.35, zorder=5)
        ax_s.text(0.04, 0.94, f"{se_tag}\n({vratio})", transform=ax_s.transAxes,
                  ha="left", va="top", fontsize=6.9, fontweight="bold", color=C_BAL,
                  bbox=dict(boxstyle="round,pad=0.14", facecolor="#FFFFFF", edgecolor="none", alpha=0.85))
        ax_s.set_ylim(*ylims)
        ax_s.set_yticks(yticks)
        ax_s.tick_params(axis="y", labelleft=False)
        ax_s.set_xlim(0.65, 5.35)

    ax_dh.tick_params(axis="x", labelbottom=False)
    ax_df.set_xticks(bx)
    ax_df.set_xticklabels([f"{i}" for i in range(1, 6)], fontsize=FS_INNER)
    ax_df.set_xlabel("Chronological batch", fontsize=FS_TITLE)
    panel_label(ax_dh, "d", x=-0.10, y=1.05)

    # Panel e: Adaptive J-EM component balance (top) & 2-RDM Frobenius error progression (bottom)
    gs_e = gs_bot[0, 1].subgridspec(2, 1, hspace=0.40, height_ratios=[1.08, 0.94])
    ax_ec = fig.add_subplot(gs_e[0, 0])
    ax_er = fig.add_subplot(gs_e[1, 0])

    style_ax(ax_ec, grid=False)
    ax_ec.axhline(0.0, color=C_INK, lw=0.75, zorder=1.5)
    xc = np.arange(3, dtype=float)
    wc = 0.35
    cd = [adj_d["dE_C"], adj_d["dE_ot"], adj_d["dE_F"]]
    cr = [adj_r["dE_C"], adj_r["dE_ot"], adj_r["dE_F"]]
    ax_ec.bar(xc - wc / 2, cd, width=wc, facecolor=C_BAL_BAR, edgecolor=C_INK, lw=0.68, zorder=3)
    ax_ec.bar(xc + wc / 2, cr, width=wc, facecolor=C_RHR_BAR, edgecolor=C_INK, lw=0.68, zorder=3)
    for k in range(3):
        nudge_d = -0.09 if k == 2 else 0.0
        nudge_r = +0.07 if k == 2 else 0.0
        ax_ec.text(xc[k] - wc / 2 + nudge_d, cd[k] + 0.9, f"{cd[k]:+.1f}", ha="center", va="bottom",
                   fontsize=6.8, fontweight="bold", color=C_BAL)
        va_r = "bottom" if cr[k] >= 0 else "top"
        off_r = 0.9 if cr[k] >= 0 else -1.1
        ax_ec.text(xc[k] + wc / 2 + nudge_r, cr[k] + off_r, f"{cr[k]:+.1f}", ha="center", va=va_r,
                   fontsize=6.8, fontweight="bold", color=C_RHR)
    ax_ec.set_xticks(xc)
    ax_ec.set_xticklabels([r"$\Delta E_{\mathrm{C}}$", r"$\Delta E_{\mathrm{ot}}$", r"$\Delta E_F$"], fontsize=FS_INNER)
    ax_ec.set_ylabel(r"Error (m$E_{\mathrm{h}}$)", fontsize=8.5)
    ax_ec.set_ylim(-7.5, 29.0)
    ax_ec.set_yticks([0, 10, 20])
    ax_ec.set_xlim(-0.55, 2.62)
    ax_ec.text(0.03, 0.94, "Balanced vs.\ncancellation", transform=ax_ec.transAxes,
               ha="left", va="top", fontsize=6.8, color="#4F565E", style="italic")

    style_ax(ax_er, grid=False)
    ed = [arm_d["methods"][st]["err_D2"] for st in stages]
    er = [arm_r["methods"][st]["err_D2"] for st in stages]
    ax_er.plot(xs, er, color=C_RHR, lw=1.45, ls="-.", marker="d", ms=5.0, mfc="#FFFFFF", mec=C_RHR, mew=1.3, zorder=4)
    ax_er.plot(xs, ed, color=C_BAL, lw=1.60, ls="-",  marker="o", ms=4.8, mfc="#FFFFFF", mec=C_BAL, mew=1.4, zorder=5)
    ax_er.text(0.0, er[0] + 0.034, f"{er[0]:.2f}", ha="center", va="bottom", fontsize=6.8, color=C_RHR)
    ax_er.text(0.0, ed[0] - 0.042, f"{ed[0]:.2f}", ha="center", va="top", fontsize=6.8, color=C_BAL)
    ax_er.text(3.0, er[-1] + 0.034, f"{er[-1]:.2f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=C_RHR)
    ax_er.text(3.0, ed[-1] - 0.038, f"{ed[-1]:.2f}", ha="center", va="top", fontsize=7.2, fontweight="bold", color=C_BAL)
    ax_er.set_xticks(xs)
    ax_er.set_xticklabels(["Raw", "REM", "J-EM", "Adapt."], fontsize=7.2)
    ax_er.set_ylabel(r"2-RDM $e_\Gamma$", fontsize=8.5)
    ax_er.set_ylim(0.24, 0.77)
    ax_er.set_yticks([0.3, 0.5, 0.7])
    ax_er.set_xlim(-0.42, 3.45)
    panel_label(ax_ec, "e", x=-0.30, y=1.06)

    # Global top legend matching Fig. 5d-e symbols & colors
    leg_handles = [
        Patch(facecolor=C_BAL_BAR, edgecolor=C_INK, lw=0.68, label=rf"derandomize ($H{{+}}F$, {d_rng})"),
        Patch(facecolor=C_RHR_BAR, edgecolor=C_INK, lw=0.68, label=f"random Haar ({r_rng})"),
        Line2D([0], [0], marker="*", color="none", mfc="#FFFFFF", mec=C_INK, ms=8.5, mew=1.0, label="Identity (6 CZ)"),
        Line2D([0], [0], marker="s", color="none", mfc="#868E96", mec=C_INK, ms=5.5, mew=0.8, label="Arm mean"),
    ]
    fig.legend(handles=leg_handles, loc="upper center", bbox_to_anchor=(0.51, 0.992),
               ncol=4, frameon=False, fontsize=FS_INNER, columnspacing=1.2, handletextpad=0.45)

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig6_tianyan176_qpu.{ext}", dpi=320)
    plt.close(fig)
    print("Saved Fig-5-harmonized 5-panel fig6_tianyan176_qpu.{pdf,png}!")


if __name__ == "__main__":
    make_fig6_dense()
