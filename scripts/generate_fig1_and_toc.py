#!/usr/bin/env python3
"""Generate Figure 1 (7.48 x 7.75 in) and ACS TOC Graphic (3.25 x 1.75 in)
for pure full-depth dense O(n) derandomized shadows in 2026 reference style:
  - Strict 15 pt panel letters, 10 pt level-1 titles, 8 pt internal text
  - Panel a: 4-stage pure-dense O(n) workflow (SP reference -> Algorithm 1 synthesis -> Dense O(n) QPU -> Multi-fold WLS + J-EM)
  - Panel b: Mechanistic + real N2 data explanation of WHY task-aligned derandomization outperforms random O(n) shadows
      * Top-left: Conceptual Fisher-information concentration in R^{d_m}
      * Top-right: Real N2 (120k shots) exact 1-sigma covariance ellipses in (Delta E_H, Delta E_F) plane
      * Bottom: Real N2 per-circuit task information scores g_W(f_k)/g_bar_Haar (500 random Haar vs Algorithm 1 synthesized circuits)
  - Panel c: 4x4 2-RDM spin-block structure (^2D_0 + ^2D_1), PySCF sensitivity matrices, and measurable subspace splitting
  - Gagliardi-Mazziotti (^2D_0, ^2D_1), explicit partial derivatives, zero colons (:), zero half-depth brick-wall content.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse, FancyBboxPatch, Polygon, Rectangle
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nature_style import (
    ATOM_COL, C_BAL, C_BAL_BAR, C_BAL_L, C_FRAME, C_INK, C_MINT, C_MUTED,
    C_PDFT, C_PDFT_BAR, C_PDFT_L, C_RBW, C_RBW_L, C_RHR, C_RHR_BAR,
    C_RHR_L, C_SP, FS_INNER, FS_PANEL, FS_TITLE, TWO_COL_IN, _lighten, apply_nature_rc,
    cubic_spline_xy,
)

R2_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = R2_DIR / "data"
FIG_DIR = R2_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)

apply_nature_rc()

CMAP_MAT_OT = mcolors.LinearSegmentedColormap.from_list(
    "mat_ot_2607", ["#F2F3F5", "#CBECE0", "#36AE85", "#026C4E"]
)
CMAP_MAT_EH = mcolors.LinearSegmentedColormap.from_list(
    "mat_eh_2607", ["#F2F3F5", "#CFE4F7", "#3288BD", "#0B3D70"]
)
CMAP_U_DER = mcolors.LinearSegmentedColormap.from_list(
    "u_der_2607", ["#FFFFFF", "#D4E8FA", "#3B8EC2", "#0B3D70"]
)
CMAP_U_HAAR = mcolors.LinearSegmentedColormap.from_list(
    "u_haar_2607", ["#FFFFFF", "#FDE0C2", "#EE944A", "#C44600"]
)
CMAP_PI = mcolors.LinearSegmentedColormap.from_list(
    "pi_den_2607", ["#FFFFFF", "#EDF5FC", "#9CC8EA", "#2B7BBA", "#0E4270"]
)


def draw_flat_atom_data(ax, cx: float, cy: float, rx: float, ry: float, col: str, zorder: float = 10) -> None:
    ax.add_patch(Ellipse((cx, cy), 2.0 * rx, 2.0 * ry, facecolor=col,
                         edgecolor=C_INK, lw=0.65, zorder=zorder))
    ax.add_patch(Ellipse((cx - 0.24 * rx, cy + 0.24 * ry), 0.72 * rx, 0.54 * ry, angle=-25,
                         facecolor=_lighten(col, 0.48), edgecolor="none", alpha=0.75, zorder=zorder + 0.2))


def draw_readout_meter(ax, cx: float, cy: float, w: float = 0.50, h: float = 0.44,
                       accent: bool = False, zorder: float = 9) -> None:
    fc = "#FFFFFF" if not accent else C_PDFT_L
    ec = C_INK if not accent else C_PDFT
    lw = 0.78 if not accent else 1.05
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                                boxstyle="round,pad=0.0,rounding_size=0.05",
                                facecolor=fc, edgecolor=ec, lw=lw, zorder=zorder))
    th = np.linspace(0.18 * np.pi, 0.82 * np.pi, 24)
    ay = cy - 0.12 * h
    ax.plot(cx + 0.34 * w * np.cos(th), ay + 0.34 * h * np.sin(th), color=C_INK, lw=0.75, zorder=zorder + 1)
    ax.plot([cx, cx + 0.22 * w], [ay, cy + 0.22 * h], color=C_INK, lw=0.85, zorder=zorder + 1.2)


def draw_tapered_chevron(ax, x0: float, x1: float, yc: float, h: float = 0.44, col: str = "#D5DBE3") -> None:
    xm = x0 + 0.58 * (x1 - x0)
    pts = [
        [x0, yc - 0.24 * h], [xm, yc - 0.24 * h], [xm, yc - 0.50 * h],
        [x1, yc],
        [xm, yc + 0.50 * h], [xm, yc + 0.24 * h], [x0, yc + 0.24 * h],
    ]
    ax.add_patch(Polygon(pts, closed=True, facecolor=col, edgecolor="none", zorder=2))


def draw_timeline_bar(ax, x0: float, x1: float, y: float, title: str, col: str) -> None:
    ax.plot([x0, x1], [y, y], color=col, lw=1.15, zorder=4)
    for xx in (x0, x1):
        ax.plot([xx, xx], [y - 0.065, y + 0.065], color=col, lw=1.15, zorder=4)
    ax.text(0.5 * (x0 + x1), y, f" {title} ", ha="center", va="center",
            fontsize=FS_TITLE, fontweight="bold", color=col,
            bbox=dict(facecolor="#FFFFFF", edgecolor="none", pad=0.35), zorder=5)


def draw_sp_geminal_box(ax, x0: float, y0: float, w: float, h: float, idx: int) -> None:
    """Draw one soft-mint Separated-Pair geminal tile matching user's derandom.afdesign."""
    ax.add_patch(FancyBboxPatch((x0, y0), w, h,
                                boxstyle="round,pad=0.0,rounding_size=0.08",
                                facecolor="#D7F2E1", edgecolor=C_INK, lw=0.78, zorder=4))
    y_vir = y0 + 0.72 * h
    y_occ = y0 + 0.28 * h
    ax.text(x0 + 0.045, y_vir, rf"$v_{idx}$", ha="left", va="center", fontsize=FS_INNER,
            color=C_INK, style="italic", zorder=6)
    ax.text(x0 + 0.045, y_occ, rf"$o_{idx}$", ha="left", va="center", fontsize=FS_INNER,
            color=C_INK, style="italic", zorder=6)
    x_l1, x_r1 = x0 + 0.34 * w, x0 + 0.58 * w
    x_l2, x_r2 = x0 + 0.67 * w, x0 + 0.91 * w
    for xl, xr in ((x_l1, x_r1), (x_l2, x_r2)):
        ax.plot([xl, xr], [y_vir, y_vir], color=C_INK, lw=1.10, zorder=5)
        ax.plot([xl, xr], [y_occ, y_occ], color=C_INK, lw=1.10, zorder=5)
    xc1, xc2 = 0.5 * (x_l1 + x_r1), 0.5 * (x_l2 + x_r2)
    # Compute data radii from physical inches so each electron marker is a true 1:1 circle
    fig = ax.figure
    pos = ax.get_position()
    x_in_per_u = fig.get_figwidth() * pos.width / (ax.get_xlim()[1] - ax.get_xlim()[0])
    y_in_per_u = fig.get_figheight() * pos.height / (ax.get_ylim()[1] - ax.get_ylim()[0])
    r_phys = 0.048  # inches
    r_x, r_y = r_phys / x_in_per_u, r_phys / y_in_per_u
    ax.add_patch(Ellipse((xc1, y_occ), 2 * r_x, 2 * r_y, facecolor="#FFFFFF", edgecolor=C_INK, lw=0.72, zorder=6))
    ax.annotate("", xy=(xc1, y_occ + 0.26 * h), xytext=(xc1, y_occ - 0.16 * h),
                arrowprops=dict(arrowstyle="-|>,head_length=0.22,head_width=0.13", color=C_BAL, lw=1.15), zorder=7)
    ax.add_patch(Ellipse((xc2, y_occ), 2 * r_x, 2 * r_y, facecolor="#FFFFFF", edgecolor=C_INK, lw=0.72, zorder=6))
    ax.annotate("", xy=(xc2, y_occ - 0.26 * h), xytext=(xc2, y_occ + 0.16 * h),
                arrowprops=dict(arrowstyle="-|>,head_length=0.22,head_width=0.13", color=C_RHR, lw=1.15), zorder=7)


def style_ptm_matrix(ax) -> None:
    for g in np.arange(0.5, 15.5, 1.0):
        lw = 0.85 if abs(g - 9.5) < 0.1 else 0.32
        col = "#7F8894" if abs(g - 9.5) < 0.1 else "#FFFFFF"
        ax.axhline(g, color=col, lw=lw, zorder=2)
        ax.axvline(g, color=col, lw=lw, zorder=2)
    for sp in ("top", "bottom", "left", "right"):
        ax.spines[sp].set_linewidth(0.80)
        ax.spines[sp].set_color(C_FRAME)


def add_cov_ellipse(ax, cov2x2: np.ndarray, scale: float = 1.0, **patch_kw) -> tuple[float, float]:
    """Plot exact covariance contour (x^T Sigma^{-1} x = scale^2) centered at (0,0)."""
    vals, vecs = np.linalg.eigh(cov2x2)
    order = vals.argsort()[::-1]
    vals, vecs = np.maximum(vals[order], 1e-12), vecs[:, order]
    angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
    width, height = 2.0 * scale * np.sqrt(vals[0]), 2.0 * scale * np.sqrt(vals[1])
    ell = Ellipse((0.0, 0.0), width=width, height=height, angle=angle, **patch_kw)
    ax.add_patch(ell)
    return float(np.sqrt(cov2x2[0, 0])), float(np.sqrt(cov2x2[1, 1]))


def make_fig1() -> None:
    vc = np.load(DATA_DIR / "visual_cache_nature.npz")
    G_ot = np.abs(vc["G_ot_16"])
    G_eh = np.abs(vc["G_eh_16"])
    d1_eq = json.loads((DATA_DIR / "results_01_budget_and_controls_eq.json").read_text())
    tr = d1_eq["n2_dense_synthesis_trace"]
    fb = tr["fig1b_real"]

    fig = plt.figure(figsize=(TWO_COL_IN, 7.75), facecolor="#FFFFFF")

    # =========================================================================
    # PANEL a: Top 4-Stage Pure-Dense O(n) Workflow Panorama
    # =========================================================================
    ax_a = fig.add_axes([0.006, 0.595, 0.988, 0.398])
    ax_a.set_xlim(0.0, 10.0)
    ax_a.set_ylim(0.0, 3.08)
    ax_a.axis("off")

    ax_a.text(0.02, 2.98, "a", fontsize=FS_PANEL, fontweight="bold", color=C_INK, va="top", ha="left")

    draw_timeline_bar(ax_a, 0.30, 3.08, 2.86, "1  SP Reference", C_BAL)
    draw_timeline_bar(ax_a, 3.42, 5.54, 2.86, "2  Derandomization", C_BAL)
    draw_timeline_bar(ax_a, 5.82, 7.68, 2.86, r"3  $\mathrm{O}(n)$ Circuits", C_PDFT)
    draw_timeline_bar(ax_a, 7.94, 9.96, 2.86, "4  Fit & J-EM", C_INK)

    draw_tapered_chevron(ax_a, 3.12, 3.38, 1.48, h=0.46)
    draw_tapered_chevron(ax_a, 5.59, 5.85, 1.48, h=0.46)
    draw_tapered_chevron(ax_a, 7.67, 7.92, 1.48, h=0.46)

    # --- Stage 1: User's SP Geminal + zeta(R)=sqrt(1-R) ---
    ax_a.text(1.72, 2.55, r"Separated-pair $|\psi_{\mathrm{SP}}\rangle$ ($\mathcal{O}(n^3)$–$\mathcal{O}(n^4)$)",
              ha="center", va="center", fontsize=FS_INNER, fontweight="bold", color=C_INK)
    bx_w, bx_h = 0.78, 0.72
    for gi, bx in enumerate([0.22, 1.33, 2.44], start=1):
        draw_sp_geminal_box(ax_a, bx, 1.66, bx_w, bx_h, gi)
    for tx in (1.165, 2.275):
        ax_a.text(tx, 2.02, r"$\otimes$", ha="center", va="center", fontsize=FS_TITLE,
                  fontweight="bold", color=C_INK, zorder=6)

    ax_sp = fig.add_axes([0.072, 0.646, 0.224, 0.132])
    R_grid = np.linspace(0.0, 1.0, 300)
    zeta_grid = np.sqrt(np.clip(1.0 - R_grid, 0.0, 1.0))
    ax_sp.plot(R_grid, zeta_grid, color=C_INK, lw=1.75, zorder=3)
    r_sp, r_cas = 0.69, 0.75
    z_sp, z_cas = np.sqrt(1.0 - r_sp), np.sqrt(1.0 - r_cas)
    ax_sp.scatter([1.0], [0.0], marker="s", s=54, facecolor="#FFFFFF", edgecolor=C_RHR, lw=1.45, zorder=5, clip_on=False)
    ax_sp.scatter([r_sp], [z_sp], marker="^", s=66, facecolor="#FFFFFF", edgecolor=C_RBW, lw=1.45, zorder=6)
    ax_sp.scatter([r_cas], [z_cas], marker="*", s=115, facecolor="#FFFFFF", edgecolor=C_SP, lw=1.25, zorder=7)
    ax_sp.text(0.84, 0.08, "RHF", fontsize=FS_INNER, fontweight="bold", color=C_RHR, ha="right", va="bottom")
    ax_sp.text(0.58, 0.72, "SP", fontsize=FS_INNER, fontweight="bold", color="#9A6200", ha="right", va="bottom")
    ax_sp.text(0.81, 0.65, "CASCI", fontsize=FS_INNER, fontweight="bold", color=C_SP, ha="left", va="bottom")
    ax_sp.set_xlim(0.0, 1.10)
    ax_sp.set_ylim(-0.05, 1.14)
    ax_sp.set_xticks([0.0, 0.5, 1.0])
    ax_sp.set_xticklabels(["0", "0.5", "1"], fontsize=FS_INNER)
    ax_sp.set_yticks([0.0, 1.0])
    ax_sp.set_yticklabels(["0", "1"], fontsize=FS_INNER)
    ax_sp.set_xlabel(r"On-top ratio $R = 4\Pi/\rho^2$", fontsize=FS_INNER, labelpad=1.8)
    ax_sp.set_ylabel("Spin polarization\n" + r"$\zeta = \sqrt{1-R}$", fontsize=FS_INNER,
                     labelpad=2.0, linespacing=1.08)
    for sp in ("top", "right"):
        ax_sp.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax_sp.spines[sp].set_linewidth(0.80)
        ax_sp.spines[sp].set_color(C_FRAME)
    ax_sp.tick_params(direction="out", length=3.0, width=0.75, pad=2.0)

    # --- Stage 2: Genuine N2 Pure-Dense O(8) Synthesis Convergence & 2% Pruning ---
    ax_w = fig.add_axes([0.398, 0.725, 0.155, 0.168])
    for sp in ("top", "right"):
        ax_w.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax_w.spines[sp].set_linewidth(0.80)
        ax_w.spines[sp].set_color(C_FRAME)
    cg = tr["cg_trace"]
    its = np.array([row["iter"] for row in cg], dtype=float)
    vh_cg = np.array([row["eq_var_H"] for row in cg], dtype=float)
    vf_cg = np.array([row["eq_var_F"] for row in cg], dtype=float)
    x_pr = float(its[-1]) + 4.0
    vh_pr = float(tr["post_prune"]["eq_var_H"])
    vf_pr = float(tr["post_prune"]["eq_var_F"])
    its_s, vh_s, _ = cubic_spline_xy(its, vh_cg, logy=True, n_per_seg=14)
    _, vf_s, _ = cubic_spline_xy(its, vf_cg, logy=True, n_per_seg=14)
    sel = [0, 3, 7, 13, len(its) - 1]
    ax_w.plot(its_s, vh_s, color=C_BAL, lw=1.45, ls="--", zorder=3)
    ax_w.scatter(its[sel], vh_cg[sel], marker="s", s=22, facecolor="#FFFFFF", edgecolor=C_BAL, lw=1.15, zorder=4)
    ax_w.plot([its[-1], x_pr], [vh_cg[-1], vh_pr], color=C_BAL, lw=1.10, ls=":", zorder=3)
    ax_w.scatter([x_pr], [vh_pr], marker="*", s=74, facecolor="#FFFFFF", edgecolor=C_BAL, lw=1.10, zorder=5)

    ax_w.plot(its_s, vf_s, color=C_PDFT, lw=1.75, zorder=3.5)
    ax_w.scatter(its[sel], vf_cg[sel], marker="o", s=25, facecolor="#FFFFFF", edgecolor=C_PDFT, lw=1.25, zorder=4.5)
    ax_w.plot([its[-1], x_pr], [vf_cg[-1], vf_pr], color=C_PDFT, lw=1.20, ls=":", zorder=3.5)
    ax_w.scatter([x_pr], [vf_pr], marker="*", s=84, facecolor="#FFFFFF", edgecolor=C_PDFT, lw=1.20, zorder=5.5)

    ax_w.set_yscale("log")
    ax_w.set_xlim(-1.2, x_pr + 2.8)
    ax_w.set_ylim(0.30, 12.5)
    ax_w.set_xticks([0, 10, x_pr])
    ax_w.set_xticklabels(["0", "10", "Prune"], fontsize=FS_INNER)
    ax_w.set_yticks([0.5, 1, 2, 5, 10])
    ax_w.set_yticklabels(["0.5", "1", "2", "5", "10"], fontsize=FS_INNER)
    ax_w.tick_params(length=2.8, width=0.75, pad=2.0, direction="out", top=False, right=False)
    ax_w.set_ylabel(r"Var (m$E_{\mathrm{h}}^2$)", fontsize=FS_INNER, labelpad=1.0)
    ax_w.text(0.98, 0.96, r"$E_H$ ($4.0\times\downarrow$)", transform=ax_w.transAxes,
              ha="right", va="top", fontsize=FS_INNER, fontweight="bold", color=C_BAL)
    ax_w.text(0.98, 0.03, r"$E_F$ ($2.7\times\downarrow$)", transform=ax_w.transAxes,
              ha="right", va="bottom", fontsize=FS_INNER, fontweight="bold", color=C_PDFT)

    ax_a.text(4.50, 0.62,
              r"Align $\partial E_H/\partial\mathbf{x}_{\mathrm{m}}$ & $\partial E_F/\partial\mathbf{x}_{\mathrm{m}}$"
              + "\n" + r"$\mathrm{O}(n)$ set $\mathcal{U}$ · equal shots",
              ha="center", va="center", fontsize=FS_INNER, color=C_MUTED, linespacing=1.32)

    # --- Stage 3: Stacked General Dense O(n) Orbital-Rotation Deck ---
    for sh_i, (dx, dy, bg_s, ec_s) in enumerate([
        (0.20, 0.16, "#EDF5FC", "#8BB8DF"),
        (0.10, 0.08, "#F6FAFD", "#6B9EC7"),
        (0.00, 0.00, "#FFFFFF", C_FRAME),
    ]):
        ax_a.add_patch(Rectangle((5.92 + dx, 1.32 + dy), 1.48, 1.12,
                                 facecolor=bg_s, edgecolor=ec_s, lw=0.78, zorder=3 + sh_i))
    yw_s = [2.25, 1.99, 1.73, 1.47]
    for yw in yw_s:
        ax_a.plot([6.00, 7.12], [yw, yw], color=C_INK, lw=0.85, zorder=6.2)
        draw_readout_meter(ax_a, 7.23, yw, w=0.20, h=0.17, zorder=7)
    # Full-depth Clements O(n) Givens mesh (4 alternating layers across 4 modes)
    for gx, gy1, gy2, gc in [
        (6.16, yw_s[0], yw_s[1], C_BAL_BAR),
        (6.16, yw_s[2], yw_s[3], C_BAL_BAR),
        (6.42, yw_s[1], yw_s[2], C_PDFT_BAR),
        (6.68, yw_s[0], yw_s[1], C_BAL_BAR),
        (6.68, yw_s[2], yw_s[3], C_BAL_BAR),
        (6.94, yw_s[1], yw_s[2], C_PDFT_BAR),
    ]:
        ax_a.plot([gx, gx], [gy2, gy1], color=gc, lw=1.45, zorder=6.5)
        for gyy in (gy1, gy2):
            pts_m = [[gx, gyy + 0.062], [gx + 0.062, gyy], [gx, gyy - 0.062], [gx - 0.062, gyy]]
            ax_a.add_patch(Polygon(pts_m, closed=True, facecolor=gc, edgecolor=C_INK, lw=0.45, zorder=7))

    ax_a.text(6.77, 0.96, "10110 · 11001 · 01101",
              ha="center", va="center", fontsize=FS_INNER, family="monospace", color=C_INK,
              bbox=dict(boxstyle="round,pad=0.18,rounding_size=0.06", facecolor="#F6F8FA",
                        edgecolor="#C8D0D8", lw=0.60), zorder=6)
    ax_a.text(6.77, 0.42,
              r"$U_k^\alpha = U_k^\beta \in \mathrm{O}(n)$ · local Givens" + "\n" + r"$K$ circuits · equal shots",
              ha="center", va="center", fontsize=FS_INNER, color=C_MUTED, linespacing=1.30)

    # --- Stage 4: Multi-Fold Split WLS + J-EM + Result Box ---
    fold_x0 = 8.00
    fold_lbls = [r"$1$", r"$2$", r"$j$", r"$\cdots$", r"$N_{\mathrm{b}}$"]
    for fi, flbl in enumerate(fold_lbls):
        is_eval = (fi == 2)
        if fi == 3:
            ax_a.text(fold_x0 + fi * 0.39 + 0.17, 2.22, flbl, ha="center", va="center",
                      fontsize=FS_INNER, fontweight="bold", color=C_MUTED, zorder=6)
            continue
        fc = C_BAL_BAR if is_eval else C_BAL_L
        tc = "#FFFFFF" if is_eval else C_INK
        ax_a.add_patch(FancyBboxPatch((fold_x0 + fi * 0.39, 2.04), 0.34, 0.36,
                                      boxstyle="round,pad=0.0,rounding_size=0.05",
                                      facecolor=fc, edgecolor=C_INK, lw=0.68, zorder=5))
        ax_a.text(fold_x0 + fi * 0.39 + 0.17, 2.22, flbl, ha="center", va="center",
                  fontsize=FS_INNER, fontweight="bold", color=tc, zorder=6)
    ax_a.text(8.96, 2.55, r"Multi-batch weighted fit ($S_{\mathrm{mix}}$)", ha="center", va="center",
              fontsize=FS_INNER, fontweight="bold", color=C_BAL)

    ax_a.add_patch(FancyBboxPatch((8.02, 1.48), 1.88, 0.38,
                                  boxstyle="round,pad=0.0,rounding_size=0.06",
                                  facecolor=C_RBW_L, edgecolor=C_INK, lw=0.68, zorder=5))
    ax_a.text(8.96, 1.67, "+ Adaptive J-EM", ha="center", va="center",
              fontsize=FS_INNER, fontweight="bold", color="#8A5700", zorder=6)

    ax_a.annotate("", xy=(8.96, 1.24), xytext=(8.96, 1.45),
                  arrowprops=dict(arrowstyle="-|>,head_length=0.22,head_width=0.12", color=C_INK, lw=0.90))

    ax_a.add_patch(Rectangle((8.02, 0.62), 1.88, 0.60, facecolor="#FFFFFF", edgecolor=C_FRAME, lw=0.82, zorder=5))
    ax_a.text(8.96, 1.04, r"$\widehat{E}_H \pm \mathrm{SE}$", ha="center", va="center",
              fontsize=FS_INNER, fontweight="bold", color=C_BAL, zorder=6)
    ax_a.plot([8.14, 9.78], [0.91, 0.91], color="#DDE3EA", lw=0.65, zorder=5.5)
    ax_a.text(8.96, 0.76, r"$\widehat{E}_F \pm \mathrm{SE}$", ha="center", va="center",
              fontsize=FS_INNER, fontweight="bold", color=C_PDFT, zorder=6)

    ax_a.text(8.96, 0.30, "Unbiased 2-RDM fit",
              ha="center", va="center", fontsize=FS_INNER, color=C_MUTED)

    ax_a.plot([0.04, 9.96], [0.03, 0.03], color="#DCE2EA", lw=0.78)

    # =========================================================================
    # PANEL c (Bottom-Right): Random Haar O(n) vs. derandomized O(n)
    #   Row 1: Real N2 O(8) rotation matrices |U^T| + per-orbital Var(n_a) bars
    #   Row 2: Real Fisher precision in R^{d_m} (left) + N2 1-sigma ellipse (right)
    # =========================================================================
    mech = json.loads((DATA_DIR / "fig1b_mechanism_real.json").read_text())
    h_fr = mech["haar_median"]
    d_fr = mech["derand_frame12"]
    n_occ = int(mech["n_occ"])

    dx_mech = 0.472  # shifted from x=0.008 (left) to x=0.480 (right)
    ax_b_hdr = fig.add_axes([0.008 + dx_mech, 0.010, 0.514, 0.574])
    ax_b_hdr.set_xlim(0.0, 10.0)
    ax_b_hdr.set_ylim(0.0, 10.0)
    ax_b_hdr.axis("off")

    ax_b_hdr.text(0.02, 9.90, "c", fontsize=FS_PANEL, fontweight="bold", color=C_INK, va="top", ha="left")
    ax_b_hdr.text(0.76, 9.75, r"Random Haar $\mathrm{O}(n)$ vs. derandomized $\mathrm{O}(n)$",
                  fontsize=FS_TITLE, fontweight="bold", color=C_INK, va="top", ha="left")

    def draw_u_and_noise(x_mat: float, y_mat: float, w_mat: float, h_mat: float,
                         U_abs: np.ndarray, var_n: np.ndarray, cmap, bar_col: str,
                         title_txt: str, title_col: str, foot_txt: str, show_ylabel: bool) -> None:
        # 8x8 orbital-rotation magnitude heatmap |U^T| (row = measured orb a, col = MO p)
        ax_u = fig.add_axes([x_mat, y_mat, w_mat, h_mat])
        ax_u.imshow(U_abs, cmap=cmap, vmin=0.0, vmax=1.0, aspect="equal", interpolation="nearest")
        for g in np.arange(0.5, 7.5, 1.0):
            if abs(g - (n_occ - 0.5)) < 0.1:
                ax_u.axvline(g, color=C_INK, lw=0.85, ls="--", zorder=3)
                ax_u.axhline(g, color=C_INK, lw=0.85, ls="--", zorder=3)
            else:
                ax_u.axvline(g, color="#E4E9EF", lw=0.35, zorder=2)
                ax_u.axhline(g, color="#E4E9EF", lw=0.35, zorder=2)
        ax_u.set_xticks([2.0, 6.0])
        ax_u.set_xticklabels(["occ", "virt"], fontsize=FS_INNER)
        ax_u.set_yticks([2.0, 6.0] if show_ylabel else [])
        if show_ylabel:
            ax_u.set_yticklabels(["occ", "virt"], fontsize=FS_INNER)
            ax_u.set_ylabel("Meas. orb.", fontsize=FS_INNER, labelpad=1.5)
        ax_u.tick_params(length=0, pad=2.0)
        for sp in ("top", "bottom", "left", "right"):
            ax_u.spines[sp].set_linewidth(0.80)
            ax_u.spines[sp].set_color(C_FRAME)

        # Inline per-orbital shot-variance bars Var(n_a) aligned 1-to-1 with rows 0..7
        ax_v = fig.add_axes([x_mat + w_mat + 0.006, y_mat, 0.056, h_mat])
        yy = np.arange(8)
        ax_v.barh(yy, var_n, height=0.68, color=bar_col, edgecolor=C_INK, lw=0.45, zorder=3)
        ax_v.axvline(0.25, color="#8A94A0", lw=0.75, ls=":", zorder=2)
        ax_v.axhline(n_occ - 0.5, color=C_INK, lw=0.75, ls="--", alpha=0.65, zorder=2)
        ax_v.set_xlim(0.0, 0.285)
        ax_v.set_ylim(7.5, -0.5)
        ax_v.set_yticks([])
        ax_v.set_xticks([0.0, 0.25])
        ax_v.set_xticklabels(["0", ".25"], fontsize=FS_INNER)
        ax_v.tick_params(length=2.2, width=0.65, pad=1.5)
        for sp in ("top", "right"):
            ax_v.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax_v.spines[sp].set_linewidth(0.75)
            ax_v.spines[sp].set_color(C_FRAME)

        # Panel titles & footers in ax_b_hdr normalized coordinates
        cx_block = (x_mat + 0.5 * (w_mat + 0.062) - (0.008 + dx_mech)) / 0.514 * 10.0
        cx_bar = (x_mat + w_mat + 0.034 - (0.008 + dx_mech)) / 0.514 * 10.0
        y_top_hdr = (y_mat + h_mat - 0.010) / 0.574 * 10.0
        y_bot_hdr = (y_mat - 0.010) / 0.574 * 10.0
        ax_b_hdr.text(cx_block - 0.42, y_top_hdr + 0.34, title_txt, ha="center", va="bottom",
                      fontsize=FS_INNER, fontweight="bold", color=title_col)
        ax_b_hdr.text(cx_bar, y_top_hdr + 0.08, r"$\mathrm{Var}(n_a)$", ha="center", va="bottom",
                      fontsize=FS_INNER, color=C_MUTED)
        ax_b_hdr.text(cx_block, y_bot_hdr - 0.40, foot_txt, ha="center", va="top",
                      fontsize=FS_INNER, color=C_MUTED)

    draw_u_and_noise(
        x_mat=0.046 + dx_mech, y_mat=0.358, w_mat=0.146, h_mat=0.146,
        U_abs=np.asarray(h_fr["U_abs"]), var_n=np.asarray(h_fr["var"]),
        cmap=CMAP_U_HAAR, bar_col=C_RHR_BAR,
        title_txt=r"Random Haar $U \in \mathrm{O}(8)$", title_col=C_RHR,
        foot_txt=rf"Delocalized · $\sum\mathrm{{Var}}(n_a)$ = {h_fr['sum_var']:.2f}",
        show_ylabel=True,
    )
    draw_u_and_noise(
        x_mat=0.290 + dx_mech, y_mat=0.358, w_mat=0.146, h_mat=0.146,
        U_abs=np.asarray(d_fr["U_abs"]), var_n=np.asarray(d_fr["var"]),
        cmap=CMAP_U_DER, bar_col=C_BAL_BAR,
        title_txt=r"Derandomized $U_k \in \mathrm{O}(8)$", title_col=C_BAL,
        foot_txt=rf"Block-local · $\sum\mathrm{{Var}}(n_a)$ = {d_fr['sum_var']:.2f}",
        show_ylabel=False,
    )

    # Subtle separator arrow between Random Haar and Derandomized matrices
    ax_b_hdr.annotate("", xy=(5.40, 7.33), xytext=(4.86, 7.33),
                      arrowprops=dict(arrowstyle="-|>,head_length=0.24,head_width=0.13", color=C_INK, lw=1.05))

    # --- Bottom-left sub-panel of c: REAL Directional Fisher Precision in R^{d_m} ---
    ax_bp = fig.add_axes([0.058 + dx_mech, 0.098, 0.192, 0.168])
    p_r = np.asarray(mech["prec_rand"], dtype=float)
    p_d = np.asarray(mech["prec_der"], dtype=float)
    xpos = np.arange(3)
    bw = 0.34
    ax_bp.bar(xpos - bw / 2, p_r, width=bw, color=C_RHR_BAR, edgecolor=C_INK, lw=0.65,
              label="random", zorder=3)
    ax_bp.bar(xpos + bw / 2, p_d, width=bw, color=C_BAL_BAR, edgecolor=C_INK, lw=0.65,
              label="derandomize", zorder=3)
    for xi, vr, vd in zip(xpos, p_r, p_d):
        ax_bp.text(xi + bw / 2, vd + 0.9, f"{vd / vr:.1f}×", ha="center", va="bottom",
                   fontsize=FS_INNER, fontweight="bold", color=C_BAL)
    ax_bp.set_xticks(xpos)
    ax_bp.set_xticklabels([r"$\frac{\partial E_H}{\partial\mathbf{x}_{\mathrm{m}}}$",
                           r"$\frac{\partial E_F}{\partial\mathbf{x}_{\mathrm{m}}}$",
                           "Other\n169"], fontsize=FS_INNER)
    ax_bp.set_ylim(0.0, 36.5)
    ax_bp.set_yticks([0, 10, 20, 30])
    ax_bp.set_ylabel(r"Precision $1/(u^T M^{-1} u)$", fontsize=FS_INNER, labelpad=1.5)
    ax_bp.tick_params(labelsize=FS_INNER, direction="out", length=2.6, width=0.75, pad=2.2)
    ax_bp.legend(frameon=False, fontsize=FS_INNER, loc="upper right",
                 handlelength=1.0, handletextpad=0.35, borderaxespad=0.1, labelspacing=0.22)
    for sp in ("top", "right"):
        ax_bp.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax_bp.spines[sp].set_linewidth(0.80)
        ax_bp.spines[sp].set_color(C_FRAME)
    ax_b_hdr.text(2.60, 4.90, r"Directional Fisher precision ($\mathbb{R}^{d_{\mathrm{m}}}$)",
                  ha="center", va="center", fontsize=FS_INNER, fontweight="bold", color=C_INK)

    # --- Bottom-right sub-panel of c: REAL N2 (120k) Exact 1-sigma Confidence Ellipses ---
    ax_be = fig.add_axes([0.322 + dx_mech, 0.098, 0.184, 0.168])
    cov_rand = np.asarray(fb["cov2x2_rand_dense"], dtype=float)
    cov_der = np.asarray(fb["cov2x2_derand_dense"], dtype=float)

    ax_be.axhspan(-1.6, 1.6, facecolor=C_MINT, alpha=0.50, zorder=0)
    ax_be.axhline(0.0, color="#CBD3DC", lw=0.65, zorder=1)
    ax_be.axvline(0.0, color="#CBD3DC", lw=0.65, zorder=1)

    sigH_r, sigF_r = add_cov_ellipse(
        ax_be, cov_rand, scale=1.0,
        facecolor=C_RHR_L, edgecolor=C_RHR, lw=1.40, ls="--", alpha=0.58, zorder=2
    )
    sigH_d, sigF_d = add_cov_ellipse(
        ax_be, cov_der, scale=1.0,
        facecolor=C_BAL_L, edgecolor=C_BAL, lw=1.75, ls="-", alpha=0.88, zorder=4
    )
    ax_be.scatter([0.0], [0.0], s=20, facecolor="#FFFFFF", edgecolor=C_INK, lw=1.0, zorder=5)

    r_H = (sigH_r / sigH_d) ** 2
    r_F = (sigF_r / sigF_d) ** 2
    ax_be.text(0.04, 0.96, "random Haar", transform=ax_be.transAxes,
               fontsize=FS_INNER, fontweight="bold", color=C_RHR, ha="left", va="top")
    ax_be.text(0.96, 0.05, rf"derandomize ({r_H:.1f}$\times$/{r_F:.1f}$\times$)", transform=ax_be.transAxes,
               fontsize=FS_INNER, fontweight="bold", color=C_BAL, ha="right", va="bottom")
    ax_be.text(0.97, 0.96, r"$\pm 1.6$", transform=ax_be.transAxes,
               fontsize=FS_INNER, color="#026C4E", ha="right", va="top")

    ax_be.set_xlim(-4.2, 4.2)
    ax_be.set_ylim(-2.15, 2.15)
    ax_be.set_xticks([-3, 0, 3])
    ax_be.set_yticks([-1.6, 0, 1.6])
    ax_be.set_yticklabels(["−1.6", "0", "+1.6"], fontsize=FS_INNER)
    ax_be.tick_params(labelsize=FS_INNER, direction="out", length=2.6, width=0.75, pad=2.0)
    ax_be.set_xlabel(r"$\Delta E_H$ (m$E_{\mathrm{h}}$)", fontsize=FS_INNER, labelpad=1.5)
    ax_be.set_ylabel(r"$\Delta E_F$ (m$E_{\mathrm{h}}$)", fontsize=FS_INNER, labelpad=1.0)
    for sp in ("top", "right"):
        ax_be.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax_be.spines[sp].set_linewidth(0.80)
        ax_be.spines[sp].set_color(C_FRAME)

    ax_b_hdr.text(7.92, 4.90, r"$\mathrm{N}_2$ $1\sigma$ ellipse (120k shots)",
                  ha="center", va="center", fontsize=FS_INNER, fontweight="bold", color=C_INK)

    # Bottom takeaway strip of Panel b (aligned with Panel c bullets)
    ax_b_hdr.text(0.16, 0.24,
                  r"• Block-local $U_k$ suppresses spectator variance & focuses precision onto $E_H, E_F$",
                  fontsize=FS_INNER, color=C_MUTED, va="center")

    # =========================================================================
    # PANEL b (Bottom-Left): 4x4 2-RDM Spin-Block Matrix + Sensitivity + Sector
    # =========================================================================
    dx_spin = -0.534  # shifted from x=0.542 (right) to x=0.008 (left)
    ax_c_hdr = fig.add_axes([0.542 + dx_spin, 0.010, 0.452, 0.574])
    ax_c_hdr.set_xlim(0, 10)
    ax_c_hdr.set_ylim(0, 10)
    ax_c_hdr.axis("off")

    ax_c_hdr.text(0.02, 9.90, "b", fontsize=FS_PANEL, fontweight="bold", color=C_INK, va="top", ha="left")
    ax_c_hdr.text(0.82, 9.75, r"2-RDM spin blocks ($^2D_0 \oplus {}^2D_1$) & sensitivity",
                  fontsize=FS_TITLE, fontweight="bold", color=C_INK, va="top", ha="left")

    ax_sb = fig.add_axes([0.586 + dx_spin, 0.365, 0.168, 0.162])
    ax_sb.set_xlim(0, 4)
    ax_sb.set_ylim(0, 4)
    ax_sb.invert_yaxis()
    ax_sb.set_aspect("equal")

    for r in range(4):
        for c in range(4):
            if (r, c) == (0, 0):
                ax_sb.add_patch(Rectangle((c, r), 1, 1, facecolor=C_BAL_BAR, edgecolor=C_INK, lw=0.85, zorder=3))
                ax_sb.text(c + 0.5, r + 0.5, "aa", ha="center", va="center", fontsize=FS_INNER,
                           fontweight="bold", color="#FFFFFF", zorder=5)
            elif (r, c) == (3, 3):
                ax_sb.add_patch(Rectangle((c, r), 1, 1, facecolor=C_RHR_BAR, edgecolor=C_INK, lw=0.85, zorder=3))
                ax_sb.text(c + 0.5, r + 0.5, "bb", ha="center", va="center", fontsize=FS_INNER,
                           fontweight="bold", color="#FFFFFF", zorder=5)
            elif (r, c) == (1, 1):
                ax_sb.add_patch(Rectangle((c, r), 1, 1, facecolor=C_PDFT_BAR, edgecolor=C_INK, lw=0.95, zorder=4))
                ax_sb.text(c + 0.5, r + 0.5, "ab", ha="center", va="center", fontsize=FS_INNER,
                           fontweight="bold", color="#FFFFFF", zorder=5)
            elif (r, c) in ((1, 2), (2, 1), (2, 2)):
                ax_sb.add_patch(Rectangle((c + 0.04, r + 0.04), 0.92, 0.92, facecolor=C_PDFT_L,
                                          edgecolor=C_PDFT, lw=0.85, ls="--", zorder=3))
                sgn = "−" if (r, c) in ((1, 2), (2, 1)) else "+"
                ax_sb.text(c + 0.5, r + 0.5, sgn, ha="center", va="center", fontsize=FS_INNER,
                           fontweight="bold", color="#026C4E", zorder=5)
            else:
                ax_sb.add_patch(Rectangle((c, r), 1, 1, facecolor="#F6F2E4", edgecolor="#D8D2BE", lw=0.55, zorder=2))
                ax_sb.text(c + 0.5, r + 0.5, "0", ha="center", va="center", fontsize=FS_INNER,
                           color="#9A9480", zorder=4)

    for (x0a, y0a, x1a, y1a) in [
        (1.86, 1.50, 2.24, 1.50),
        (1.50, 1.86, 1.50, 2.24),
        (1.80, 1.80, 2.18, 2.18),
    ]:
        ax_sb.annotate("", xy=(x1a, y1a), xytext=(x0a, y0a),
                       arrowprops=dict(arrowstyle="-|>,head_length=0.22,head_width=0.12",
                                       color="#026C4E", lw=0.95), zorder=6)

    for sp in ("top", "bottom", "left", "right"):
        ax_sb.spines[sp].set_linewidth(0.85)
        ax_sb.spines[sp].set_color(C_FRAME)
    ax_sb.set_xticks([0.5, 1.5, 2.5, 3.5])
    ax_sb.set_xticklabels([r"$\alpha\alpha$", r"$\alpha\beta$", r"$\beta\alpha$", r"$\beta\beta$"], fontsize=FS_INNER)
    ax_sb.set_yticks([0.5, 1.5, 2.5, 3.5])
    ax_sb.set_yticklabels([r"$\alpha\alpha$", r"$\alpha\beta$", r"$\beta\alpha$", r"$\beta\beta$"], fontsize=FS_INNER)
    ax_sb.xaxis.tick_top()
    ax_sb.tick_params(length=0, pad=2.5)

    ly0 = 8.62
    ax_c_hdr.add_patch(Rectangle((4.88, ly0 - 0.22), 0.46, 0.42,
                                 facecolor=C_BAL_BAR, edgecolor=C_INK, lw=0.78))
    ax_c_hdr.text(5.44, ly0 - 0.01, "aa,", ha="left", va="center", fontsize=FS_INNER, color=C_INK)
    ax_c_hdr.add_patch(Rectangle((5.98, ly0 - 0.22), 0.46, 0.42,
                                 facecolor=C_RHR_BAR, edgecolor=C_INK, lw=0.78))
    ax_c_hdr.text(6.54, ly0 - 0.01, r"bb $= {}^2D_1$ ($M_s{=}\pm 1$)", ha="left", va="center",
                  fontsize=FS_INNER, color=C_INK)
    leg_items = [
        (7.92, C_PDFT_BAR, C_INK,  "-",  r"ab $\to {}^2D_0 \oplus {}^2D_1$ ($M_s{=}0$)"),
        (7.22, C_PDFT_L,   C_PDFT, "--", r"3 mixed blocks (from ab)"),
        (6.52, "#F6F2E4",  "#B0A890", "-", r"10 zero blocks ($\Delta M_s \neq 0$)"),
    ]
    for ly, fc_l, ec_l, ls_l, txt_l in leg_items:
        ax_c_hdr.add_patch(Rectangle((4.88, ly - 0.22), 0.46, 0.42,
                                     facecolor=fc_l, edgecolor=ec_l, lw=0.78, ls=ls_l))
        ax_c_hdr.text(5.48, ly - 0.01, txt_l, ha="left", va="center", fontsize=FS_INNER, color=C_INK)

    ax_m1 = fig.add_axes([0.586 + dx_spin, 0.148, 0.165, 0.160])
    m1_val = np.power(G_ot / np.max(G_ot), 0.55)
    ax_m1.imshow(m1_val, cmap=CMAP_MAT_OT, vmin=0, vmax=1.0, aspect="equal")
    style_ptm_matrix(ax_m1)
    ax_m1.add_patch(Rectangle((-0.47, -0.47), 9.94, 9.94, fill=False, edgecolor=C_PDFT, lw=1.25, zorder=4))
    ax_m1.set_xticks([4.5, 12.5])
    ax_m1.set_xticklabels([r"$^2D_0$", r"$^2D_1$"], fontsize=FS_INNER)
    ax_m1.set_yticks([4.5, 12.5])
    ax_m1.set_yticklabels([r"$^2D_0$", r"$^2D_1$"], fontsize=FS_INNER)
    ax_m1.tick_params(length=0, pad=2.5)
    ax_m1.set_title(r"On-top $|\partial\Pi/\partial({}^2D)|$", fontsize=FS_INNER, pad=3.5, fontweight="bold", color=C_PDFT)
    ax_m1.text(12.5, 12.5, "0", ha="center", va="center", fontsize=FS_TITLE, fontweight="bold", color="#7F8894", zorder=5)
    ax_m1.text(4.5, 12.8, "100%\nin $^2D_0$", ha="center", va="center", fontsize=FS_INNER,
               fontweight="bold", color=C_PDFT, zorder=5, linespacing=1.05)

    ax_m2 = fig.add_axes([0.778 + dx_spin, 0.148, 0.165, 0.160])
    m2_val = np.power(G_eh / np.max(G_eh), 0.55)
    im2 = ax_m2.imshow(m2_val, cmap=CMAP_MAT_EH, vmin=0, vmax=1.0, aspect="equal")
    style_ptm_matrix(ax_m2)
    ax_m2.add_patch(Rectangle((-0.47, -0.47), 9.94, 9.94, fill=False, edgecolor=C_BAL, lw=0.90, zorder=4))
    ax_m2.add_patch(Rectangle((9.53, 9.53), 5.94, 5.94, fill=False, edgecolor=C_RHR, lw=1.25, zorder=4))
    ax_m2.set_xticks([4.5, 12.5])
    ax_m2.set_xticklabels([r"$^2D_0$", r"$^2D_1$"], fontsize=FS_INNER)
    ax_m2.set_yticks([])
    ax_m2.tick_params(length=0, pad=2.5)
    ax_m2.set_title(r"2-body $|\partial E_H/\partial({}^2D)|$", fontsize=FS_INNER, pad=3.5, fontweight="bold", color=C_BAL)
    ax_m2.text(4.5, 12.8, "60–85%\nin $^2D_1$", ha="center", va="center", fontsize=FS_INNER,
               fontweight="bold", color=C_RHR, zorder=5, linespacing=1.05)

    ax_cb = fig.add_axes([0.953 + dx_spin, 0.152, 0.013, 0.152])
    cb = fig.colorbar(im2, cax=ax_cb, ticks=[0, 1])
    cb.ax.set_yticklabels(["0", "1"], fontsize=FS_INNER)
    cb.ax.tick_params(length=2.2, pad=1.8, direction="out")
    cb.outline.set_linewidth(0.75)
    cb.outline.set_edgecolor(C_FRAME)

    ax_c_hdr.add_patch(Rectangle((0.22, 1.15), 7.20, 0.72, facecolor=C_BAL_L, edgecolor=C_INK, lw=0.78))
    ax_c_hdr.text(3.82, 1.51, r"Measurable $\mathbb{R}^{d_{\mathrm{m}}}$ ($U^\alpha{=}U^\beta \in \mathrm{O}(n)$)",
                  ha="center", va="center", fontsize=FS_INNER, fontweight="bold", color="#094A75")
    ax_c_hdr.add_patch(Rectangle((7.42, 1.15), 2.38, 0.72, facecolor="#F2F3F5", edgecolor=C_INK, lw=0.78, hatch="///"))
    ax_c_hdr.text(8.61, 1.51, r"$\mathcal{N}$ ($\Lambda^4$)", ha="center", va="center",
                  fontsize=FS_INNER, fontweight="bold", color=C_INK,
                  bbox=dict(facecolor="#FFFFFF", edgecolor="none", pad=0.14, alpha=0.92))

    ax_c_hdr.text(0.22, 0.72,
                  r"• Exact invariance on $\mathcal{N}$ · direct $^2D_0$ readout ($^2D_1$-free)",
                  fontsize=FS_INNER, color=C_INK, va="center")
    ax_c_hdr.text(0.22, 0.22,
                  r"• $\cos(\partial E_H/\partial\mathbf{x}_{\mathrm{m}},\partial E_F/\partial\mathbf{x}_{\mathrm{m}})$ drops $0.75\to 0.36$",
                  fontsize=FS_INNER, color=C_MUTED, va="center")

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig1_workflow_circuit.{ext}", dpi=320, bbox_inches=None)
    plt.close(fig)
    print("Saved redesigned pure-dense fig1_workflow_circuit.{pdf,png}")


def make_toc() -> None:
    """Generate exact 3.25 in x 1.75 in ACS TOC Graphic for pure full-depth O(n) shadows."""
    vc = np.load(DATA_DIR / "visual_cache_nature.npz")
    G_ot = np.abs(vc["G_ot_16"])
    mech = json.loads((DATA_DIR / "fig1b_mechanism_real.json").read_text())
    U_haar = np.asarray(mech["haar_median"]["U_abs"])
    U_der = np.asarray(mech["derand_frame12"]["U_abs"])
    n_occ = int(mech["n_occ"])

    d2 = json.loads((DATA_DIR / "results_02_n2_11pt_pes_eq.json").read_text())
    bonds = np.array(d2["bonds"], dtype=float)
    tags = [f"n2_r{int(round(b * 100)):03d}" for b in bonds]
    geoms = d2["geometries"]
    e_ex = np.array([geoms[t]["e_f_exact_ha"] for t in tags])
    e_sp = np.array([geoms[t]["e_f_ref_ha"] for t in tags])
    e_den = np.array([geoms[t]["e_f_exact_ha"] + 1e-3 * geoms[t]["arms"]["Derandomize_Dense_Balance"]["f_bias"] for t in tags])

    fig = plt.figure(figsize=(3.25, 1.75), facecolor="#FFFFFF")
    ax_bg = fig.add_axes([0, 0, 1, 1])
    ax_bg.set_xlim(0, 3.25)
    ax_bg.set_ylim(0, 1.75)
    ax_bg.axis("off")

    # Uniform top column headers
    ax_bg.text(0.58, 1.60, r"Derandomized $\mathrm{O}(n)$", ha="center", va="center",
               fontsize=6.7, fontweight="bold", color=C_BAL)
    ax_bg.text(1.62, 1.60, r"$^2D_0$ align + J-EM", ha="center", va="center",
               fontsize=6.7, fontweight="bold", color=C_PDFT)
    ax_bg.text(2.67, 1.60, r"Unbiased MC-PDFT", ha="center", va="center",
               fontsize=6.7, fontweight="bold", color=C_INK)

    # Chevrons centered on common visual horizon y = 0.87
    draw_tapered_chevron(ax_bg, 1.13, 1.25, 0.87, h=0.22)
    draw_tapered_chevron(ax_bg, 1.99, 2.11, 0.87, h=0.22)

    # =========================================================================
    # COLUMN 1 (Redesigned): Side-by-side real 8x8 orbital-rotation |U_k| heatmaps
    # =========================================================================
    def draw_mini_u(x_in: float, y_in: float, sz_in: float, U_mat: np.ndarray,
                    cmap, title: str, tcol: str, sub: str) -> None:
        ax_u = fig.add_axes([x_in / 3.25, y_in / 1.75, sz_in / 3.25, sz_in / 1.75])
        ax_u.imshow(U_mat, cmap=cmap, vmin=0.0, vmax=1.0, aspect="equal", interpolation="nearest")
        for g in np.arange(0.5, 7.5, 1.0):
            if abs(g - (n_occ - 0.5)) < 0.1:
                ax_u.axvline(g, color=C_INK, lw=0.65, ls="--", zorder=3)
                ax_u.axhline(g, color=C_INK, lw=0.65, ls="--", zorder=3)
            else:
                ax_u.axvline(g, color="#EAEFF4", lw=0.22, zorder=2)
                ax_u.axhline(g, color="#EAEFF4", lw=0.22, zorder=2)
        ax_u.set_xticks([])
        ax_u.set_yticks([])
        for sp in ("top", "bottom", "left", "right"):
            ax_u.spines[sp].set_linewidth(0.60)
            ax_u.spines[sp].set_color(C_FRAME)
        cx = x_in + 0.5 * sz_in
        ax_bg.text(cx, y_in + sz_in + 0.055, title, ha="center", va="bottom",
                   fontsize=5.5, fontweight="bold", color=tcol)
        ax_bg.text(cx, y_in - 0.055, sub, ha="center", va="top",
                   fontsize=5.0, color=C_MUTED)

    sz_u = 0.45
    y_u = 0.64
    draw_mini_u(0.06, y_u, sz_u, U_haar, CMAP_U_HAAR, "Random", C_RHR, "delocalized")
    draw_mini_u(0.65, y_u, sz_u, U_der,  CMAP_U_DER,  "Ours",   C_BAL, "block-local")
    ax_bg.annotate("", xy=(0.635, y_u + 0.5 * sz_u), xytext=(0.525, y_u + 0.5 * sz_u),
                   arrowprops=dict(arrowstyle="-|>,head_length=0.16,head_width=0.09", color=C_INK, lw=0.85))
    ax_bg.text(0.58, 1.37, r"Orbital rotation $|U_k|$", ha="center", va="center",
               fontsize=5.3, color=C_MUTED)
    ax_bg.text(0.58, 0.28, r"Block-local $\mathrm{O}(n)$ · $2\times$ lower var.",
               ha="center", va="center", fontsize=5.2, fontweight="bold", color=C_BAL)

    # =========================================================================
    # COLUMN 2: ^2D_0 Sensitivity Matrix (aligned to same visual horizon)
    # =========================================================================
    sz_m = 0.68
    ax_m = fig.add_axes([1.28 / 3.25, 0.52 / 1.75, sz_m / 3.25, sz_m / 1.75])
    ax_m.imshow(np.power(G_ot / np.max(G_ot), 0.55), cmap=CMAP_MAT_OT, vmin=0, vmax=1.0)
    style_ptm_matrix(ax_m)
    ax_m.add_patch(Rectangle((-0.47, -0.47), 9.94, 9.94, fill=False, edgecolor=C_PDFT, lw=0.95, zorder=4))
    ax_m.text(4.5, 4.5, r"$^2D_0$", ha="center", va="center", fontsize=6.2, fontweight="bold", color="#025940",
              bbox=dict(facecolor="#FFFFFF", edgecolor="none", alpha=0.82, pad=0.1), zorder=5)
    ax_m.text(12.5, 12.5, "0", ha="center", va="center", fontsize=6.4, fontweight="bold", color="#7F8894", zorder=5)
    ax_m.set_xticks([])
    ax_m.set_yticks([])
    ax_bg.text(1.62, 1.33, r"100% $\Pi(\mathbf{r})\in {}^2D_0$", ha="center", va="center",
               fontsize=5.5, fontweight="bold", color=C_PDFT)
    ax_bg.text(1.62, 0.28, "Multi-batch fit + J-EM", ha="center", va="center",
               fontsize=5.3, fontweight="bold", color=C_SP)

    # =========================================================================
    # COLUMN 3: Dissociation PES Curve (aligned to same visual horizon)
    # =========================================================================
    ax_r = fig.add_axes([2.17 / 3.25, 0.52 / 1.75, 0.99 / 3.25, 0.78 / 1.75])
    b_s, e_ex_s, _ = cubic_spline_xy(bonds, e_ex, n_per_seg=20)
    _, e_sp_s, _ = cubic_spline_xy(bonds, e_sp, n_per_seg=20)
    ax_r.plot(b_s, e_ex_s, color=C_INK, lw=1.20)
    ax_r.plot(b_s, e_sp_s, color=C_SP, lw=1.00, ls="--")
    ax_r.scatter(bonds[::2], e_den[::2], s=18, facecolor="#FFFFFF", edgecolor=C_BAL, lw=1.05, zorder=5)
    ax_r.text(1.64, e_sp[-1] - 0.015, "SP", fontsize=5.3, color=C_SP, fontweight="bold")
    ax_r.text(2.02, e_ex[-1] - 0.14, "Ours", fontsize=5.5, color=C_BAL, fontweight="bold")
    ax_r.set_xticks([])
    ax_r.set_yticks([])
    ax_r.set_xlabel(r"$R$ ($\mathrm{N\equiv N}$)", fontsize=5.4, labelpad=1.5)
    for sp in ("top", "bottom", "left", "right"):
        ax_r.spines[sp].set_linewidth(0.58)
    ax_bg.text(2.67, 0.28, r"10/10 $<1.6$ m$E_{\mathrm{h}}$ · $2.8$–$9.1\times$ var.$\downarrow$",
               ha="center", va="center", fontsize=5.0, fontweight="bold", color=C_PDFT)

    ax_bg.plot([0.06, 3.19], [0.15, 0.15], color="#E2E8F0", lw=0.55)
    ax_bg.text(1.625, 0.065,
               "16–24q benchmarks (incl. 24q Cr$_2$) · Equal shots · Tianyan-176 QPU",
               ha="center", va="center", fontsize=4.8, color=C_MUTED)

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"toc_graphic.{ext}", dpi=350, bbox_inches=None)
    plt.close(fig)
    print("Saved redesigned pure-dense toc_graphic.{pdf,png}")


if __name__ == "__main__":
    make_fig1()
    make_toc()
