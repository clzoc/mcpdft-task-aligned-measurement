#!/usr/bin/env python3
"""Generate Figure 6 (7.48 x 6.35 in) at strict 15/10/8 pt typography,
enlarged matching markers, and zero colons (:).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Patch, Polygon
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nature_style import (
    C_BAL, C_BAL_BAR, C_BAL_L, C_INK,
    C_RBW, C_RBW_BAR, C_RBW_L, C_RHR, C_RHR_BAR, C_RHR_L,
    FS_INNER, FS_TITLE, TWO_COL_IN, apply_nature_rc, panel_label, style_ax,
)

R2_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = R2_DIR / "data"
HW_DIR = R2_DIR / "hardware_tianyan176"
FIG_DIR = R2_DIR / "figures"

apply_nature_rc()


def inv_ro(p_emp: np.ndarray, p01: list[float], p10: list[float]) -> np.ndarray:
    arr = p_emp.reshape([2] * 8)
    for q in range(8):
        M = np.array([[1.0 - p01[q], p10[q]], [p01[q], 1.0 - p10[q]]], dtype=float)
        arr = np.moveaxis(np.tensordot(np.linalg.inv(M), arr, axes=([1], [q])), 0, q)
    return arr.reshape(256)


def load_per_circuit_survivals(man: dict, raw_list: list, rep: dict) -> dict[str, list[tuple[str, int, float]]]:
    qs = man["phys_qubits"]
    by_id = {str(it.get("experimentTaskId", it.get("queryId", ""))): it for it in raw_list}
    p01 = [x / 100.0 for x in rep["live_ro_p01"]]
    p10 = [x / 100.0 for x in rep["live_ro_p10"]]
    idx_22 = [b for b in range(256) if bin(b >> 4).count("1") == 2 and bin(b & 15).count("1") == 2]

    surv_by_name = {}
    for c in man["circuits"]:
        if c["arm"] == "cal":
            continue
        rs = by_id[str(c["query_id"])]["resultStatus"]
        hdr = [f"Q{q}" for q in rs[0]]
        col_idx = [hdr.index(pq) for pq in qs]
        arr = np.asarray(rs[1:3001], dtype=np.int32)[:, col_idx]
        weights = 1 << np.arange(7, -1, -1, dtype=np.int32)
        ints = arr @ weights
        p = np.bincount(ints, minlength=256).astype(float) / float(len(ints))
        pm = inv_ro(p, p01, p10)
        surv_by_name[c["name"]] = (c["cz"], 100.0 * float(pm[idx_22].sum()))

    out = {"Balanced_BW": [], "MatchedK_RandBW": [], "MatchedK_RandHaar": []}
    for k in range(9):
        nm = f"Balanced_BW_f{k:02d}"
        out["Balanced_BW"].append((nm, *surv_by_name[nm]))
        for arm in ("MatchedK_RandBW", "MatchedK_RandHaar"):
            nm2 = "shared_identity" if k == 0 else f"{arm}_f{k:02d}"
            out[arm].append((nm2, *surv_by_name[nm2]))
    return out


def draw_full_66q_tianyan_chip(ax, vc) -> None:
    """Draw the complete 66-qubit, 110-coupler Tianyan-176 lattice at 15/10/8 pt, zero colons."""
    style_ax(ax, grid=False, top_ticks=False, right_ticks=False)
    ax.set_xticks([])
    ax.set_yticks([])

    raw_xy = vc["q_coords"]
    q_dis = vc["q_disabled"].astype(bool)
    edges = vc["edges"]

    xy = np.column_stack([-raw_xy[:, 1], 0.54 * raw_xy[:, 0]])

    ax.add_patch(FancyBboxPatch((-0.50, -0.38), 11.00, 6.72,
                                boxstyle="round,pad=0.0,rounding_size=0.35",
                                facecolor="#F2F4F7", edgecolor="#DFE3E8", lw=0.70, zorder=0.5))

    alpha_qs = [21, 26, 32, 37]
    beta_qs  = [14, 20, 25, 31]
    rail_a_edges = {(21, 26), (26, 32), (32, 37)}
    rail_b_edges = {(14, 20), (20, 25), (25, 31)}
    prep_rungs   = {(26, 20), (32, 25)}
    idle_rungs   = {(21, 14), (37, 31)}

    def _expanded_quad(q_ids, pad=0.36):
        pts = xy[q_ids]
        ctr = pts.mean(axis=0)
        vecs = pts - ctr
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        return pts + vecs / np.maximum(norms, 1e-6) * pad

    ax.add_patch(Polygon(_expanded_quad([21, 26, 20, 14], pad=0.36), closed=True,
                         facecolor="#CFE4F7", edgecolor=C_BAL, lw=1.05, zorder=1.2))
    ax.add_patch(Polygon(_expanded_quad([32, 37, 31, 25], pad=0.36), closed=True,
                         facecolor="#FAD9C4", edgecolor=C_RHR, lw=1.05, ls="--", zorder=1.2))

    for q1f, q2f, err, dis in edges:
        q1, q2 = int(q1f), int(q2f)
        pair = (q1, q2) if (q1, q2) in (rail_a_edges | rail_b_edges | prep_rungs | idle_rungs) else (q2, q1)
        p1, p2 = xy[q1], xy[q2]
        if pair in rail_a_edges:
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=C_BAL, lw=2.6, zorder=3.5)
        elif pair in rail_b_edges:
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=C_RHR, lw=2.6, zorder=3.5)
        elif pair in prep_rungs:
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=C_INK, lw=2.2, zorder=3.4)
        elif pair in idle_rungs:
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color="#7F8894", lw=1.15, ls=":", zorder=3.0)
        elif dis > 0.5 or np.isnan(err):
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color="#E6E9EF", lw=0.60, ls=":", zorder=1.5)
        else:
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color="#D8DEE6", lw=0.90, zorder=1.8)

    for qid in range(66):
        px, py = xy[qid]
        if qid in alpha_qs:
            ax.add_patch(Circle((px, py), 0.34, facecolor=C_BAL_BAR, edgecolor=C_INK, lw=0.72, zorder=5))
            ax.text(px, py, f"{qid}", ha="center", va="center", fontsize=FS_INNER,
                    fontweight="bold", color="#FFFFFF", zorder=6)
        elif qid in beta_qs:
            ax.add_patch(Circle((px, py), 0.34, facecolor=C_RHR_BAR, edgecolor=C_INK, lw=0.72, zorder=5))
            ax.text(px, py, f"{qid}", ha="center", va="center", fontsize=FS_INNER,
                    fontweight="bold", color="#FFFFFF", zorder=6)
        elif q_dis[qid]:
            ax.add_patch(Circle((px, py), 0.21, facecolor="#FFFFFF", edgecolor="#A8B2BF",
                                lw=0.68, ls="--", zorder=3))
            ax.text(px, py, "×", ha="center", va="center", fontsize=FS_INNER, color="#7F8894", zorder=4)
        else:
            ax.add_patch(Circle((px, py), 0.175, facecolor="#CFD5DE", edgecolor="none", zorder=3))

    ax.text(0.50, 0.962, r"$\mathtt{tianyan176}$ (66q · 0-SWAP $2{\times}4$)",
            transform=ax.transAxes, ha="center", va="top", fontsize=FS_INNER,
            fontweight="bold", color=C_INK, zorder=5)

    ax.annotate("Left 87.8%\n(CZ 0.66–0.96%)",
                xy=(3.15, 3.30), xytext=(-0.55, 4.95),
                fontsize=FS_INNER, fontweight="bold", color=C_BAL,
                bbox=dict(boxstyle="round,pad=0.14,rounding_size=0.08", facecolor="#FFFFFF",
                          edgecolor=C_BAL, lw=0.68, alpha=0.96),
                arrowprops=dict(arrowstyle="-|>,head_length=0.22,head_width=0.11",
                                color=C_BAL, lw=0.80, connectionstyle="arc3,rad=0.12"), zorder=8)
    ax.annotate(r"Right 29.3% ($T_2{=}7.1\,\mu$s)",
                xy=(5.40, 1.25), xytext=(4.35, -0.95),
                fontsize=FS_INNER, fontweight="bold", color=C_RHR,
                bbox=dict(boxstyle="round,pad=0.14,rounding_size=0.08", facecolor="#FFFFFF",
                          edgecolor=C_RHR, lw=0.68, alpha=0.96),
                arrowprops=dict(arrowstyle="-|>,head_length=0.22,head_width=0.11",
                                color=C_RHR, lw=0.80, connectionstyle="arc3,rad=-0.12"), zorder=8)

    ax.scatter([-0.45], [-0.95], s=38, facecolor=C_BAL_BAR, edgecolor=C_INK, lw=0.65, zorder=6)
    ax.text(-0.08, -0.95, r"$\alpha$ rail", fontsize=FS_INNER, va="center", color=C_BAL, fontweight="bold")
    ax.scatter([1.85], [-0.95], s=38, facecolor=C_RHR_BAR, edgecolor=C_INK, lw=0.65, zorder=6)
    ax.text(2.22, -0.95, r"$\beta$ rail", fontsize=FS_INNER, va="center", color=C_RHR, fontweight="bold")

    ax.set_xlim(-1.05, 11.10)
    ax.set_ylim(-1.65, 7.65)
    ax.set_aspect("equal", adjustable="datalim")
    panel_label(ax, "a", x=-0.18, y=1.02)


def make_fig6() -> None:
    vc = np.load(DATA_DIR / "visual_cache_nature.npz")
    man = json.loads((HW_DIR / "manifest_n2_8q.json").read_text())
    raw_list = json.loads((HW_DIR / "raw_results_n2_8q.json").read_text())
    rep = json.loads((HW_DIR / "report_tianyan176_n2_8q.json").read_text())
    pp = json.loads((HW_DIR / "report_tianyan176_postproc.json").read_text())
    per_circ = load_per_circuit_survivals(man, raw_list, rep)

    fig = plt.figure(figsize=(TWO_COL_IN, 6.35), facecolor="#FFFFFF")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.12, 1.0], height_ratios=[1.05, 1.06],
                          hspace=0.37, wspace=0.31, left=0.095, right=0.988, top=0.892, bottom=0.095)

    arms_order = [
        ("Balanced_BW_eq27k",       "Balanced_BW",       "derand.-shallow\n(16.7 CZ)", r"derandomize-shallow ($H{+}F$) (16.7 CZ)", C_BAL, C_BAL_BAR, C_BAL_L),
        ("MatchedK_RandBW_eq27k",   "MatchedK_RandBW",   "rand.-shallow\n(16.7 CZ)",   "random-shallow (16.7 CZ)",                  C_RBW, C_RBW_BAR, C_RBW_L),
        ("MatchedK_RandHaar_eq27k", "MatchedK_RandHaar", "rand.-dense\n(27.3 CZ)",     "random-dense (27.3 CZ, 2×)",                C_RHR, C_RHR_BAR, C_RHR_L),
    ]

    ax_a = fig.add_subplot(gs[0, 0])
    draw_full_66q_tianyan_chip(ax_a, vc)

    # Panel b: Per-Circuit REM (2,2) Particle-Number Survival
    ax_b = fig.add_subplot(gs[0, 1])
    style_ax(ax_b, grid=False)
    mixed_floor = 100.0 * (36.0 / 256.0)
    ax_b.axhline(mixed_floor, color="#868E96", lw=0.80, ls="--", zorder=1)
    ax_b.text(0.52, mixed_floor - 0.85, "Mixed floor (14.1%)", ha="center", va="top",
              fontsize=FS_INNER, color="#555B62", style="italic")

    xa = np.arange(3)
    bar_w = 0.48
    jitter = np.linspace(-0.14, 0.14, 9)
    legend_handles = []
    for i, (rkey, pkey, lbl, full_lbl, col, col_b, col_l) in enumerate(arms_order):
        mean_rem = rep["arms"][rkey]["mean_surv_rem"]
        mean_raw = rep["arms"][rkey]["mean_surv_raw"]
        ax_b.bar(i, mean_rem, width=bar_w, facecolor=col_l, edgecolor=C_INK, lw=0.75, zorder=2.5)
        legend_handles.append(Patch(facecolor=col_b, edgecolor=C_INK, lw=0.68, label=full_lbl))
        ax_b.scatter([i], [mean_raw], marker="d", s=44, facecolor="#FFFFFF", edgecolor=C_INK, lw=1.25,
                     zorder=5, label="Raw mean" if i == 0 else None)
        pts = per_circ[pkey]
        for j, (nm, cz, sv) in enumerate(pts):
            is_id = (nm == "shared_identity")
            ax_b.scatter([i + jitter[j]], [sv], marker="*" if is_id else "o",
                         s=105 if is_id else 32, facecolor="#FFFFFF", edgecolor=col,
                         lw=1.15 if is_id else 1.35, alpha=0.98, zorder=4)
        tcol = "#9A6200" if col == C_RBW else col
        ax_b.text(i, max(p[2] for p in pts) + 1.2, f"{mean_rem:.1f}%", ha="center", va="bottom",
                  fontsize=FS_INNER, fontweight="bold", color=tcol)

    ax_b.scatter([], [], marker="*", s=88, facecolor="#FFFFFF", edgecolor=C_INK, lw=1.05, label="Identity (6 CZ)")
    ax_b.scatter([], [], marker="o", s=30, facecolor="#FFFFFF", edgecolor=C_INK, lw=1.25, label="Rotated frame")
    ax_b.set_xticks(xa)
    ax_b.set_xticklabels([l for _, _, l, _, _, _, _ in arms_order], fontsize=FS_INNER)
    ax_b.set_ylabel(r"REM $(2,2)$ survival (%)", fontsize=FS_TITLE)
    ax_b.set_ylim(7.5, 45.0)
    ax_b.set_xlim(-0.55, 2.55)
    ax_b.legend(frameon=False, fontsize=FS_INNER, loc="upper right", handletextpad=0.35, labelspacing=0.16)
    panel_label(ax_b, "b", x=-0.24, y=1.02)

    # Panel c: Signed Real-QPU Energy Errors (ZERO colons!)
    ax_c = fig.add_subplot(gs[1, 0])
    style_ax(ax_c, grid=False)
    ax_c.axhline(0.0, color=C_INK, lw=0.80, zorder=1.5)

    xb = np.array([0.0, 1.05])
    offsets = [-0.25, 0.0, 0.25]
    for off, (rkey, _, _, _, col, _, _) in zip(offsets, arms_order):
        m_rem = pp[rkey]["methods"]["REM_Post"]
        m_jem = pp[rkey]["methods"]["J_EM_mean"]
        rem_vals = [m_rem["dE_H"], m_rem["dE_F"]]
        jem_vals = [m_jem["dE_H"], m_jem["dE_F"]]
        jem_errs = [m_jem["se_H"], m_jem["se_F"]]
        pos = xb + off
        for px, rv, jv in zip(pos, rem_vals, jem_vals):
            ax_c.annotate("", xy=(px, jv), xytext=(px, rv),
                          arrowprops=dict(arrowstyle="-|>,head_length=0.26,head_width=0.13",
                                          color=col, lw=1.15, alpha=0.68, shrinkA=4.5, shrinkB=5.5), zorder=2)
        ax_c.scatter(pos, rem_vals, marker="o", s=46, facecolors="#FFFFFF", edgecolors=col, lw=1.30, zorder=4)
        ax_c.errorbar(pos, jem_vals, yerr=jem_errs, fmt="s", ms=6.2, color=col,
                      markerfacecolor="#FFFFFF", markeredgecolor=col, markeredgewidth=1.65,
                      ecolor=col, elinewidth=1.25, capsize=2.8, capthick=1.05, zorder=5)

    ax_c.text(-0.25, 148, "+135", ha="center", va="bottom", fontsize=FS_INNER, color=C_BAL)
    ax_c.text(-0.25, -18, "+9.0", ha="center", va="top", fontsize=FS_INNER, fontweight="bold", color=C_BAL)
    ax_c.text(0.00, 212, "+198", ha="center", va="bottom", fontsize=FS_INNER, color="#9A6200")
    ax_c.text(0.25, 244, "+230", ha="center", va="bottom", fontsize=FS_INNER, color=C_RHR)

    ax_c.text(0.80, 70, "+56.2", ha="center", va="bottom", fontsize=FS_INNER, color=C_BAL)
    ax_c.text(0.80, -16, "+4.2", ha="center", va="top", fontsize=FS_INNER, fontweight="bold", color=C_BAL)
    ax_c.text(1.30, -84, "−58.4", ha="center", va="top", fontsize=FS_INNER, fontweight="bold", color=C_RHR)

    ax_c.annotate("J-EM\n$15\\times$ ($\\Delta E_H$), $13\\times$ ($\\Delta E_F$)\n$e_\\Gamma$ $1.33\\to 0.95$",
                  xy=(0.74, 14), xytext=(0.40, 122),
                  fontsize=FS_INNER, fontweight="bold", color=C_BAL,
                  arrowprops=dict(arrowstyle="-|>,head_length=0.24,head_width=0.12",
                                  color=C_BAL, lw=0.85, connectionstyle="arc3,rad=0.14"))

    ax_c.scatter([], [], marker="o", s=40, facecolors="#FFFFFF", edgecolors=C_INK, lw=1.25, label="REM+Post")
    ax_c.scatter([], [], marker="s", s=42, facecolors="#FFFFFF", edgecolors=C_INK, lw=1.60, label="REM+J-EM")
    ax_c.legend(frameon=False, fontsize=FS_INNER, loc="upper right", handletextpad=0.35, labelspacing=0.16)
    ax_c.set_xticks(xb)
    ax_c.set_xticklabels([r"Hamiltonian $\Delta E_H$", r"MC-PDFT $\Delta E_F$"], fontsize=FS_INNER)
    ax_c.set_ylabel(r"QPU error $\Delta E \pm \mathrm{SE}$ (m$E_{\mathrm{h}}$)", fontsize=FS_TITLE)
    ax_c.set_ylim(-115, 310)
    ax_c.set_xlim(-0.48, 1.56)
    panel_label(ax_c, "c", x=-0.22, y=1.02)

    # Panel d: Chronological 5-Fold Precision
    ax_d = fig.add_subplot(gs[1, 1])
    style_ax(ax_d, grid=False)
    ax_d.axhline(1.6, color="#868E96", lw=0.80, ls="--", zorder=1)
    ax_d.text(0.50, 1.32, r"1.6 m$E_{\mathrm{h}}$", ha="center", va="top",
              fontsize=FS_INNER, color="#555B62")

    xc = np.array([0.0, 1.0])
    wc = 0.25
    for off, (rkey, _, _, _, col, col_b, _) in zip([-1.0, 0.0, 1.0], arms_order):
        m_rem = pp[rkey]["methods"]["REM_Post"]
        m_jem = pp[rkey]["methods"]["J_EM_mean"]
        vals_j = [m_jem["se_F"], m_jem["se_H"]]
        vals_r = [m_rem["se_F"], m_rem["se_H"]]
        pos = xc + off * wc
        ax_d.bar(pos, vals_j, width=wc * 0.88, facecolor=col_b,
                 edgecolor=C_INK, lw=0.72, zorder=3.5)
        ax_d.scatter(pos, vals_r, marker="d", s=40, facecolor="#FFFFFF", edgecolor=C_INK, lw=0.90, zorder=5)
        tcol = "#9A6200" if col == C_RBW else col
        for px, vv in zip(pos, vals_j):
            ax_d.text(px, vv * 1.22, f"{vv:.2f}" if vv < 10 else f"{vv:.1f}",
                      ha="center", va="bottom", fontsize=FS_INNER, fontweight="bold", color=tcol)

    ax_d.annotate(r"$258\times$ var.",
                  xy=(0.0, 38.0), xytext=(-0.44, 150),
                  fontsize=FS_INNER, fontweight="bold", color="#9A6200",
                  arrowprops=dict(arrowstyle="-|>,head_length=0.24,head_width=0.12",
                                  color="#9A6200", lw=0.82, connectionstyle="arc3,rad=-0.10"))
    ax_d.annotate(r"$49\times$ var.",
                  xy=(0.25, 16.5), xytext=(0.28, 52.0),
                  fontsize=FS_INNER, fontweight="bold", color=C_RHR,
                  arrowprops=dict(arrowstyle="-|>,head_length=0.24,head_width=0.12",
                                  color=C_RHR, lw=0.82, connectionstyle="arc3,rad=0.12"))

    ax_d.scatter([], [], marker="d", s=40, facecolor="#FFFFFF", edgecolor=C_INK, lw=0.90, label="Pre-J-EM SE")
    ax_d.legend(frameon=False, fontsize=FS_INNER, loc="upper right", handletextpad=0.35)
    ax_d.set_yscale("log")
    ax_d.set_ylim(0.68, 620)
    ax_d.set_xlim(-0.50, 1.50)
    ax_d.set_xticks(xc)
    ax_d.set_xticklabels([r"MC-PDFT $\mathrm{SE}_F$", r"Hamiltonian $\mathrm{SE}_H$"], fontsize=FS_INNER)
    ax_d.set_ylabel(r"5-fold SE (m$E_{\mathrm{h}}$)", fontsize=FS_TITLE)
    panel_label(ax_d, "d", x=-0.24, y=1.02)

    fig.legend(legend_handles, [x[3] for x in arms_order],
               loc="upper center", bbox_to_anchor=(0.52, 0.992), ncol=3,
               frameon=False, fontsize=FS_INNER, columnspacing=1.2, handlelength=1.4)

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig6_tianyan176_qpu.{ext}", dpi=320)
    plt.close(fig)
    print("Saved 15/10/8 pt fig6_tianyan176_qpu.{pdf,png}")


if __name__ == "__main__":
    make_fig6()
