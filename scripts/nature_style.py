#!/usr/bin/env python3
"""2026 Reference Visual Styling Engine (1:1 print scale, 7.48 in = 190 mm double-column).

Calibrated to the exact vector RGB palettes and axis geometry of the two 2026 reference papers
(arXiv:2607.01473v1 and arXiv:2610.16046v1) with strict publication typography:
  - Panel letters (a, b, c, ...): 15 pt bold
  - Level-1 titles & axis titles: 10 pt
  - All internal text (ticks, legends, annotations, matrix/gate labels): 8 pt
  - Proportionally enlarged markers, error bars, and crisp 0.80 pt frames
"""
from __future__ import annotations

import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse, FancyBboxPatch, Polygon, Rectangle
import numpy as np

# Exact 2026 Reference Curve & Bar Palette (arXiv:2607.01473 + arXiv:2610.16046)
C_BAL      = "#0173B2"   # Vivid cobalt blue (curves, markers, primary text)
C_BAL_BAR  = "#3288BD"   # Luminous cobalt-sky bar fill
C_BAL_M    = "#5BA3D0"
C_BAL_L    = "#CFE4F7"   # Soft sky-blue pastel

C_PDFT     = "#029E73"   # Vivid emerald-teal (curves, markers)
C_PDFT_BAR = "#36AE85"   # Luminous jade-sage bar fill
C_PDFT_M   = "#5CC4A1"
C_PDFT_L   = "#CBECE0"   # Soft sage-mint pastel

C_RHR      = "#D55E00"   # Vivid vermilion (curves, markers)
C_RHR_BAR  = "#E57A44"   # Coral-salmon bar fill
C_RHR_M    = "#EC9566"
C_RHR_L    = "#FAD9C4"   # Soft peach pastel

C_RBW      = "#D98A00"   # Warm amber-gold (curves, markers)
C_RBW_BAR  = "#ECC046"   # Signature warm gold bar fill
C_RBW_M    = "#F2CB5E"
C_RBW_L    = "#FDF0C2"   # Soft butter-gold pastel

C_HAAR     = "#7A8088"   # Cool neutral slate-grey
C_HAAR_BAR = "#A4AAB2"
C_HAAR_L   = "#E4E7EC"

C_DENSE     = "#5E4FA2"   # Rich indigo-violet for derandomize-dense-balance
C_DENSE_BAR = "#7E6BC4"
C_DENSE_L   = "#E0D9F5"

C_SP       = "#9C5990"   # Orchid-lavender tuned for crisp contrast on white
C_SP_BAR   = "#C484B8"
C_SP_L     = "#F2DCEF"

C_INK      = "#231F20"   # Vector print charcoal-black
C_MUTED    = "#4F565E"   # Secondary label grey
C_FRAME    = "#231F20"   # 4-sided 0.80 pt axis border
C_GRID     = "#F1F3F5"   # Optional ultra-faint guide
C_STRIP    = "#F5F7FA"   # Subtle header strip
C_MINT     = "#EEF5FC"   # Delicate pastel highlight

# Clean 2026 flat-vector atom palette
ATOM_COL = {
    "N":  "#4A90D9",
    "C":  "#7C858E",
    "O":  "#E56B52",
    "H":  "#F4F6F9",
    "F":  "#36AE85",
    "Cr": "#6E8FAD",
}

# Exact 1:1 sn-jnl double-column \textwidth = 190 mm = 7.48 in
TWO_COL_IN = 7.48

# Strict publication font-size hierarchy (exact 1:1 physical pt in PDF)
FS_PANEL = 15.0   # Panel letters a, b, c, ...
FS_TITLE = 10.0   # Level-1 titles, stage headers, axis labels
FS_INNER = 8.0    # All internal text: ticks, legends, annotations, labels


def apply_nature_rc() -> None:
    """Configure Matplotlib to exact 15/10/8 pt hierarchy and outward ticks."""
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "stixsans",
        "font.size": FS_INNER,
        "axes.titlesize": FS_TITLE,
        "axes.titleweight": "bold",
        "axes.labelsize": FS_TITLE,
        "axes.labelpad": 3.5,
        "axes.labelcolor": C_INK,
        "text.color": C_INK,
        "xtick.labelsize": FS_INNER,
        "ytick.labelsize": FS_INNER,
        "xtick.color": C_INK,
        "ytick.color": C_INK,
        "xtick.major.pad": 3.0,
        "ytick.major.pad": 3.0,
        "legend.fontsize": FS_INNER,
        "axes.linewidth": 0.80,
        "axes.edgecolor": C_FRAME,
        "xtick.major.width": 0.78,
        "ytick.major.width": 0.78,
        "xtick.minor.width": 0.55,
        "ytick.minor.width": 0.55,
        "xtick.major.size": 3.4,
        "ytick.major.size": 3.4,
        "xtick.minor.size": 1.8,
        "ytick.minor.size": 1.8,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.top": False,
        "ytick.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
    })


def style_ax(ax, grid: bool = False, top_ticks: bool = False, right_ticks: bool = False) -> None:
    """Apply 4-sided 0.80 pt #231F20 frame, outward bottom/left ticks, pure white interior."""
    for sp in ("top", "bottom", "left", "right"):
        ax.spines[sp].set_visible(True)
        ax.spines[sp].set_linewidth(0.80)
        ax.spines[sp].set_color(C_FRAME)
    ax.tick_params(which="both", direction="out", top=top_ticks, right=right_ticks)
    ax.set_facecolor("#FFFFFF")
    if grid:
        ax.grid(True, which="major", color=C_GRID, lw=0.55, ls="-", zorder=0)
        ax.set_axisbelow(True)
    else:
        ax.grid(False)


def panel_label(ax, letter: str, x: float = -0.15, y: float = 1.02, inside: bool = False) -> None:
    """Place crisp 15 pt bold lowercase panel label ('a', 'b', 'c', ...)."""
    if inside:
        ax.text(0.032, 0.96, letter, transform=ax.transAxes, fontsize=FS_PANEL,
                fontweight="bold", color=C_INK, va="top", ha="left", zorder=20)
    else:
        ax.text(x, y, letter, transform=ax.transAxes, fontsize=FS_PANEL,
                fontweight="bold", color=C_INK, va="bottom", ha="left", clip_on=False)


def strip_tag(ax, text: str, loc: str = "top-left", bg: str = "#FFFFFF",
              fontsize: float = FS_TITLE, fontweight: str = "normal") -> None:
    """Clean frameless in-panel title tag (10 pt level-1 title by default)."""
    x = 0.038 if "left" in loc else 0.962
    ha = "left" if "left" in loc else "right"
    y = 0.955 if "top" in loc else 0.055
    va = "top" if "top" in loc else "bottom"
    ax.text(
        x, y, text.strip(), transform=ax.transAxes, fontsize=fontsize, fontweight=fontweight,
        color=C_INK, ha=ha, va=va, zorder=15,
        bbox=dict(boxstyle="square,pad=0.10", facecolor=bg, edgecolor="none", alpha=0.90),
    )


def _lighten(hex_col: str, amt: float) -> tuple[float, float, float]:
    rgb = np.array(mcolors.to_rgb(hex_col))
    if amt >= 0:
        return tuple(np.clip(rgb + (1.0 - rgb) * amt, 0, 1))
    return tuple(np.clip(rgb * (1.0 + amt), 0, 1))


def draw_3d_atom_axes(ax, cx: float, cy: float, rx: float, ry: float, base_col: str,
                      zorder: float = 14) -> None:
    """Render a crisp 2026 flat-vector atom disc with subtle inner highlight."""
    tr = ax.transAxes
    ax.add_patch(Ellipse((cx, cy), 2.0 * rx, 2.0 * ry, facecolor=base_col,
                         edgecolor=C_INK, lw=0.65, transform=tr, zorder=zorder, clip_on=False))
    ax.add_patch(Ellipse((cx - 0.24 * rx, cy + 0.24 * ry), 0.72 * rx, 0.56 * ry, angle=-25,
                         facecolor=_lighten(base_col, 0.48), edgecolor="none", alpha=0.75,
                         transform=tr, zorder=zorder + 0.2, clip_on=False))


def draw_3d_bond_axes(ax, x1: float, y1: float, x2: float, y2: float,
                      order: int = 1, r_ref: float = 0.025, aspect: float = 1.0,
                      zorder: float = 13) -> None:
    """Render crisp flat-vector covalent bond lines in transAxes."""
    tr = ax.transAxes
    dx, dy = x2 - x1, (y2 - y1) / max(aspect, 1e-6)
    L = np.hypot(dx, dy)
    if L < 1e-9:
        return
    nx, ny = -dy / L, (dx / L) * aspect
    if order == 1:
        offs, lw = [0.0], 1.35
    elif order == 2:
        offs, lw = [-0.23 * r_ref, +0.23 * r_ref], 1.00
    elif order == 3:
        offs, lw = [-0.36 * r_ref, 0.0, +0.36 * r_ref], 0.85
    else:
        offs, lw = [-0.42 * r_ref, -0.14 * r_ref, +0.14 * r_ref, +0.42 * r_ref], 0.75

    for off in offs:
        ax.plot([x1 + nx * off, x2 + nx * off], [y1 + ny * off, y2 + ny * off],
                color=C_INK, lw=lw, solid_capstyle="round",
                transform=tr, zorder=zorder, clip_on=False)


def draw_molecule_3d(ax, mol_name: str, cx: float, cy: float, scale: float = 1.0,
                     aspect: float | None = None, stretch: bool = False, zorder: float = 14) -> None:
    """Draw clean 2026 flat-vector ball-and-stick / aromatic-ring molecule icon."""
    fig = ax.figure
    pos = ax.get_position()
    fw, fh = fig.get_size_inches()
    aspect = (fw * pos.width) / max(fh * pos.height, 1e-6)
    tr = ax.transAxes
    s = scale

    if mol_name == "Naphthalene":
        r_ring = 0.044 * s
        dx_ring = r_ring * np.sqrt(3.0) * 0.5
        for side in (-1, +1):
            x0 = cx + side * dx_ring
            verts = []
            for k in range(6):
                ang = np.deg2rad(30 + 60 * k)
                verts.append([x0 + r_ring * np.cos(ang), cy + r_ring * np.sin(ang) * aspect])
            ax.add_patch(Polygon(verts, closed=True, facecolor="#F4F7FA",
                                 edgecolor=C_INK, lw=0.85, transform=tr,
                                 zorder=zorder, clip_on=False))
            ax.add_patch(Ellipse((x0, cy), 0.96 * r_ring, 0.96 * r_ring * aspect,
                                 facecolor="none", edgecolor=C_BAL, lw=0.68, ls="-",
                                 transform=tr, zorder=zorder + 0.3, clip_on=False))
        return

    if mol_name == "N2":
        atoms = [(-0.048, 0.0, "N", 0.92), (+0.048, 0.0, "N", 0.92)]
        bonds = [(0, 1, 3)]
    elif mol_name == "CO":
        atoms = [(-0.048, 0.0, "C", 0.94), (+0.048, 0.0, "O", 0.90)]
        bonds = [(0, 1, 3)]
    elif mol_name == "C2":
        atoms = [(-0.046, 0.0, "C", 0.92), (+0.046, 0.0, "C", 0.92)]
        bonds = [(0, 1, 2)]
    elif mol_name == "Cr2":
        atoms = [(-0.052, 0.0, "Cr", 1.04), (+0.052, 0.0, "Cr", 1.04)]
        bonds = [(0, 1, 4)]
    elif mol_name == "O3":
        atoms = [(-0.048, -0.015, "O", 0.86), (0.0, +0.020, "O", 0.88), (+0.048, -0.015, "O", 0.86)]
        bonds = [(0, 1, 2), (1, 2, 1)]
    elif mol_name == "H2O2":
        atoms = [(-0.034, -0.007, "O", 0.86), (+0.034, +0.007, "O", 0.86),
                 (-0.064, +0.024, "H", 0.56), (+0.064, -0.024, "H", 0.56)]
        bonds = [(0, 1, 1), (0, 2, 1), (1, 3, 1)]
    elif mol_name == "C2H3F":
        atoms = [(-0.032, -0.004, "C", 0.84), (+0.028, +0.004, "C", 0.84),
                 (+0.070, -0.020, "F", 0.82), (-0.068, +0.020, "H", 0.52),
                 (-0.064, -0.026, "H", 0.52), (+0.055, +0.029, "H", 0.52)]
        bonds = [(0, 1, 2), (1, 2, 1), (0, 3, 1), (0, 4, 1), (1, 5, 1)]
    else:
        atoms = [(-0.048, 0.0, "N", 0.92), (+0.048, 0.0, "N", 0.92)]
        bonds = [(0, 1, 3)]

    r_base = 0.026 * s
    pts = [(cx + dx * s, cy + dy * s * aspect, el, rs) for dx, dy, el, rs in atoms]
    for i, j, order in bonds:
        draw_3d_bond_axes(ax, pts[i][0], pts[i][1], pts[j][0], pts[j][1],
                          order=order, r_ref=r_base, aspect=aspect, zorder=zorder)
    for px, py, el, rs in pts:
        rx = r_base * rs
        ry = rx * aspect
        draw_3d_atom_axes(ax, px, py, rx, ry, ATOM_COL.get(el, C_BAL_BAR), zorder=zorder + 0.5)

    if stretch and len(pts) >= 2:
        rx = r_base * pts[0][3]
        for sx, ex in [(pts[0][0] - rx - 0.012, pts[0][0] - rx - 0.068),
                       (pts[-1][0] + rx + 0.012, pts[-1][0] + rx + 0.068)]:
            ax.annotate("", xy=(ex, cy), xytext=(sx, cy), xycoords=tr, textcoords=tr,
                        arrowprops=dict(arrowstyle="-|>,head_length=0.26,head_width=0.14",
                                        color=C_INK, lw=0.85), zorder=zorder + 1.5)


def draw_half_violin(ax, vals: np.ndarray, pos: float, width: float = 0.36,
                     color: str = C_BAL, fill_col: str = C_BAL_L,
                     horizontal: bool = False, side: int = +1, zorder: int = 3) -> float:
    """Draw smooth filled KDE ridge + IQR + matched enlarged median marker; return upper grid tip."""
    vals = np.asarray(vals, dtype=float)
    vmin, vmax = float(np.min(vals)), float(np.max(vals))
    span = max(vmax - vmin, 1e-6)
    grid = np.linspace(max(0.0, vmin - 0.14 * span) if not horizontal else vmin - 0.16 * span,
                       vmax + 0.14 * span, 100)
    bw = max(0.26 * float(np.std(vals)), 0.075 * span)
    dens = np.mean(np.exp(-0.5 * ((grid[:, None] - vals[None, :]) / bw) ** 2), axis=1)
    dens = dens / max(float(np.max(dens)), 1e-12) * width

    q25, q50, q75 = np.percentile(vals, [25, 50, 75])
    if not horizontal:
        ax.plot([pos, pos], [grid[0], grid[-1]], color="#D0D5DD", lw=0.65, zorder=zorder - 0.5)
        ax.fill_betweenx(grid, pos, pos + side * dens, facecolor=color, alpha=0.25,
                         edgecolor="none", zorder=zorder)
        ax.plot(pos + side * dens, grid, color=color, lw=1.25, zorder=zorder + 0.5)
        ax.plot([pos, pos], [q25, q75], color=color, lw=2.1, solid_capstyle="round", zorder=zorder + 2)
        ax.scatter([pos], [q50], s=32, facecolor="#FFFFFF", edgecolor=color, lw=1.35, zorder=zorder + 3)
    else:
        ax.plot([grid[0], grid[-1]], [pos, pos], color="#D0D5DD", lw=0.65, zorder=zorder - 0.5)
        ax.fill_between(grid, pos, pos + side * dens, facecolor=color, alpha=0.25,
                        edgecolor="none", zorder=zorder)
        ax.plot(grid, pos + side * dens, color=color, lw=1.25, zorder=zorder + 0.5)
        ax.plot([q25, q75], [pos, pos], color=color, lw=2.1, solid_capstyle="round", zorder=zorder + 2)
        ax.scatter([q50], [pos], s=34, facecolor="#FFFFFF", edgecolor=color, lw=1.35, zorder=zorder + 3)
    return float(grid[-1])


def cubic_spline_xy(x, y, *, logx: bool = False, logy: bool = False,
                    n_per_seg: int = 24, bc_type: str = "natural",
                    ymin: float | None = None):
    """Exact-knot natural cubic spline returning (x_dense, y_dense, knot_indices).

    Performs C^2 cubic spline interpolation in display space (log10 when logx/logy=True)
    so the smooth curve passes identically through every measured knot and
    ax.plot(xs, ys, ..., marker=m, markevery=kidx) places markers strictly on real data.
    """
    from scipy.interpolate import CubicSpline
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    if len(x_arr) < 3:
        return x_arr, y_arr, list(range(len(x_arr)))
    tx = np.log10(x_arr) if logx else x_arr
    ty = np.log10(y_arr) if logy else y_arr
    cs = CubicSpline(tx, ty, bc_type=bc_type)
    segs = [np.linspace(tx[i], tx[i + 1], n_per_seg, endpoint=False) for i in range(len(tx) - 1)]
    segs.append(np.array([tx[-1]]))
    tx_d = np.concatenate(segs)
    kidx = [i * n_per_seg for i in range(len(tx))]
    ty_d = cs(tx_d)
    x_d = (10.0 ** tx_d) if logx else tx_d
    y_d = (10.0 ** ty_d) if logy else ty_d
    if ymin is not None:
        y_d = np.maximum(y_d, ymin)
    return x_d, y_d, kidx
