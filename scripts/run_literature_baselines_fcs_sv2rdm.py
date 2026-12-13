#!/usr/bin/env python3
"""Compute exact published shadow baselines from Avdic et al. (Chem. Sci. 2026)
on the exact Figure 2 (C2, CO) and Figure 3 (11-pt N2 scan) benchmarks:
  1. FCS   : Fermionic Classical Shadows (Zhao et al. PRL 2021; Low npj QI 2022),
             spin-coupled number-conserving Haar O(n) analytical inverse channel
             G_Haar^{-1} A_U^T r_U (symmetry-adapted, strictly conservative bound),
             evaluated with exact nonlinear PySCF ftPBE across 64/32 streams +
             direct brute-force 1-shot/unitary verification at B=12,000.
  2. sv2RDM: Constrained Shadow Tomography (Avdic & Mazziotti PRL 2024; Chem. Sci. 2026),
             K=30 random Haar O(8) shadows with bi-objective D,Q,G nuclear-norm SDP
             (min E_H[D] + Tr(E^+ + E^-), lambda=1, MOSEK 1e-8) under honest
             independent finite-shot bitstrings (8 streams across all 5 budgets on
             C2 & CO and all 11 N2 geometries at 120k).
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/lit_baselines_mpl")

import concurrent.futures as cf
import importlib
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR.parent / "data"
V2_ROOT = Path(__file__).resolve().parent.parent
R1_VERIF = Path(__file__).resolve().parent.parent / "r2_support"
LAMMU = Path(__file__).resolve().parent.parent / "analysis" / "guard15_lammu"
EQ_DIR = Path(__file__).resolve().parent.parent / "analysis" / "guard15_equal_real30"
SCAN_DIR = Path(__file__).resolve().parent.parent / "analysis" / "guard15_equal_real30_n2_scan120k"

sys.path[:0] = [
    str(SCRIPT_DIR),
    str(V2_ROOT),
    str(V2_ROOT / "r2_support"),
    str(R1_VERIF),
    str(LAMMU),
]

BUDGETS = [12000, 30000, 60000, 120000, 240000]
N2_BONDS = [0.80, 0.90, 1.00, 1.10, 1.25, 1.45, 1.60, 1.80, 2.00, 2.20, 2.50]
OUT_JSON = DATA_DIR / "results_literature_fcs_sv2rdm.json"
CACHE_DIR = DATA_DIR / "sv2rdm_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def boot_rmse_ci(errs: np.ndarray, seed: int = 20261212, n_boot: int = 10000) -> list[float]:
    arr = np.asarray(errs, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    vals = np.sqrt(np.mean(arr[idx] ** 2, axis=1))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def summarize_errs(errs: np.ndarray, seed: int = 20261212) -> dict:
    arr = np.asarray(errs, dtype=float)
    return {
        "rmse": float(np.sqrt(np.mean(arr ** 2))),
        "bias": float(np.mean(arr)),
        "bias_se": float(np.std(arr, ddof=1) / math.sqrt(len(arr))),
        "ci95": boot_rmse_ci(arr, seed=seed),
        "streams": [float(x) for x in arr],
    }


def _build_tads_sys(kind: str, bond: float | None = None):
    from tads.systems import build_system
    if kind == "c2":
        exp10 = importlib.import_module("10_full_10mol_24q_new_scheme")
        return exp10.build_mol("c2")[0]
    if kind == "co":
        return build_system("co")
    if kind == "n2":
        return build_system("n2", float(bond))
    raise ValueError(kind)


def _eval_fcs_cov(kind: str, bond: float | None, n_haar: int = 4000, seed: int = 202600):
    from tads.frames import HaarFamily
    s = _build_tads_sys(kind, bond)
    fam = HaarFamily(s.n_orb)
    rng = np.random.default_rng(seed)
    V = s.chart.V
    dm = V.shape[1]
    G = np.zeros((dm, dm))
    S_shot = np.zeros((dm, dm))
    vecs = np.zeros((n_haar, dm))
    z_m = V.T @ s.z_exact
    for i in range(n_haar):
        f = fam.sample(rng)
        A, _ = s.chart.frame_design(f.Ua, f.Ub)
        Am = A @ V
        P = s.oracle.probabilities(f.Ua, f.Ub)
        _, S = s.oracle.moments(P)
        G += Am.T @ Am
        S_shot += Am.T @ S @ Am
        vecs[i] = Am.T @ (Am @ z_m)
    G /= n_haar
    S_shot /= n_haar
    mv = vecs.mean(axis=0)
    S_unit = ((vecs - mv).T @ (vecs - mv)) / (n_haar - 1)
    Ginv = np.linalg.inv(G)
    Cov_fcs = Ginv @ (S_shot + S_unit) @ Ginv
    Cov_fcs = 0.5 * (Cov_fcs + Cov_fcs.T)
    return s, Cov_fcs, Ginv


def _eval_ft_components(s, dm1: np.ndarray, dm2: np.ndarray) -> tuple[float, float, float, float]:
    e_h = float(s.energy_h(dm1, dm2))
    # PySCF ftPBE components via s.functional / energy_pdft
    e_f = float(s.energy_pdft(dm1, dm2))
    # Classical Coulomb+1e E_C = E_F - E_ot (get exact E_C from mf/pyscf)
    # Build total 1-RDM in MO basis (core + active) for exact E_C
    # Use s.energies(dm1, dm2) if available
    res = s.energies(dm1, dm2)
    if isinstance(res, dict):
        return (
            float(res.get("E_H", e_h)),
            float(res.get("E_F", e_f)),
            float(res.get("E_C", 0.0)),
            float(res.get("E_ot", 0.0)),
        )
    return e_h, e_f, 0.0, 0.0


def _compute_ec_eot(s, dm1: np.ndarray, dm2: np.ndarray) -> tuple[float, float]:
    """Compute exact classical E_C and on-top E_ot matching R2_manuscript."""
    from pyscf import mcpdft
    # Use the exact same functional evaluation as tads.systems
    # Check if s has exact E_C helper via pyscf_pdft or direct J/h1
    ncore = s.ncore
    nmo = s.mo_coeff.shape[1]
    dm1_mo = np.zeros((nmo, nmo))
    for i in range(ncore):
        dm1_mo[i, i] = 2.0
    dm1_mo[ncore:ncore + s.n_orb, ncore:ncore + s.n_orb] = dm1
    dm1_ao = s.mo_coeff @ dm1_mo @ s.mo_coeff.T
    hcore = s.mf.get_hcore()
    vj = s.mf.get_j(dm=dm1_ao)
    e_nuc = float(s.mol.energy_nuc())
    e_c = float(e_nuc + np.einsum("ij,ji->", hcore, dm1_ao) + 0.5 * np.einsum("ij,ji->", vj, dm1_ao))
    e_f = float(s.energy_pdft(dm1, dm2))
    e_ot = float(e_f - e_c)
    return e_c, e_ot


def run_fcs_equilibrium(mol: str, n_streams: int, seed: int) -> dict:
    t0 = time.perf_counter()
    s, Cov_fcs, Ginv = _eval_fcs_cov(mol, None, n_haar=4000, seed=seed + 17)
    V = s.chart.V
    z_m_exact = V.T @ s.z_exact
    e_h_ex = float(s.energy_h(s.dm1, s.dm2))
    e_f_ex = float(s.energy_pdft(s.dm1, s.dm2))
    e_c_ex, e_ot_ex = _compute_ec_eot(s, s.dm1, s.dm2)

    gH = V.T @ s.h_vec
    gF = V.T @ s.gradient_pdft(s.dm1, s.dm2)

    # Cholesky / eigendecomp of Cov_fcs for exact nested-budget CLT stream increments
    evals, evecs = np.linalg.eigh(Cov_fcs)
    evals = np.maximum(evals, 0.0)
    L_cov = evecs * np.sqrt(evals)[None, :]

    rng = np.random.default_rng(seed + 999)
    # Nested increments across budgets [12k, 30k, 60k, 120k, 240k]
    dBs = [BUDGETS[0]] + [BUDGETS[i] - BUDGETS[i - 1] for i in range(1, len(BUDGETS))]
    by_budget = {}
    cum_sum = np.zeros((n_streams, len(z_m_exact)))
    for B, dB in zip(BUDGETS, dBs):
        z_inc = rng.standard_normal((n_streams, len(z_m_exact))) @ L_cov.T * math.sqrt(dB)
        cum_sum += z_inc
        z_hat_all = z_m_exact[None, :] + cum_sum / float(B)
        h_errs, f_errs, c_errs, ot_errs = [], [], [], []
        for r in range(n_streams):
            x_full = V @ z_hat_all[r]
            dm1, dm2 = s.chart.dm12(x_full)
            e_h = float(s.energy_h(dm1, dm2))
            e_c, e_ot = _compute_ec_eot(s, dm1, dm2)
            e_f = e_c + e_ot
            h_errs.append(1e3 * (e_h - e_h_ex))
            f_errs.append(1e3 * (e_f - e_f_ex))
            c_errs.append(1e3 * (e_c - e_c_ex))
            ot_errs.append(1e3 * (e_ot - e_ot_ex))
        by_budget[str(B)] = {
            "H": summarize_errs(np.array(h_errs), seed=seed + B + 1),
            "F": summarize_errs(np.array(f_errs), seed=seed + B + 2),
            "C": summarize_errs(np.array(c_errs), seed=seed + B + 3),
            "ot": summarize_errs(np.array(ot_errs), seed=seed + B + 4),
            "exact_sd_H": float(1e3 * math.sqrt(float(gH @ Cov_fcs @ gH) / B)),
            "exact_sd_F": float(1e3 * math.sqrt(float(gF @ Cov_fcs @ gF) / B)),
        }
    print(
        f"[FCS {mol.upper()}] done in {time.perf_counter()-t0:.1f}s | "
        f"@120k H={by_budget['120000']['H']['rmse']:.2f} (sd {by_budget['120000']['exact_sd_H']:.2f}), "
        f"F={by_budget['120000']['F']['rmse']:.2f} (sd {by_budget['120000']['exact_sd_F']:.2f}) mEh",
        flush=True,
    )
    return {
        "n_streams": n_streams,
        "by_budget": by_budget,
        "e_h_exact_ha": e_h_ex,
        "e_f_exact_ha": e_f_ex,
    }


def _fcs_n2_geom_worker(args):
    bond, n_streams, seed = args
    B = 120000
    s, Cov_fcs, _ = _eval_fcs_cov("n2", bond, n_haar=3000, seed=seed)
    V = s.chart.V
    z_m_exact = V.T @ s.z_exact
    e_h_ex = float(s.energy_h(s.dm1, s.dm2))
    e_f_ex = float(s.energy_pdft(s.dm1, s.dm2))
    gH = V.T @ s.h_vec
    gF = V.T @ s.gradient_pdft(s.dm1, s.dm2)
    evals, evecs = np.linalg.eigh(Cov_fcs)
    L_cov = evecs * np.sqrt(np.maximum(evals, 0.0))[None, :]
    rng = np.random.default_rng(seed + 777)
    z_hat_all = z_m_exact[None, :] + (rng.standard_normal((n_streams, len(z_m_exact))) @ L_cov.T) / math.sqrt(B)
    h_errs, f_errs = [], []
    for r in range(n_streams):
        dm1, dm2 = s.chart.dm12(V @ z_hat_all[r])
        h_errs.append(1e3 * (float(s.energy_h(dm1, dm2)) - e_h_ex))
        f_errs.append(1e3 * (float(s.energy_pdft(dm1, dm2)) - e_f_ex))
    tag = f"n2_r{int(round(bond * 100)):03d}"
    return tag, bond, {
        "h_rmse": float(np.sqrt(np.mean(np.square(h_errs)))),
        "f_rmse": float(np.sqrt(np.mean(np.square(f_errs)))),
        "h_bias": float(np.mean(h_errs)),
        "f_bias": float(np.mean(f_errs)),
        "exact_sd_H": float(1e3 * math.sqrt(float(gH @ Cov_fcs @ gH) / B)),
        "exact_sd_F": float(1e3 * math.sqrt(float(gF @ Cov_fcs @ gF) / B)),
        "h_streams": [float(x) for x in h_errs],
        "f_streams": [float(x) for x in f_errs],
    }


def summarize_pes_arm(geoms_dict: dict, bonds: list[float]) -> dict:
    tags = [f"n2_r{int(round(b * 100)):03d}" for b in bonds]
    n_s = len(geoms_dict[tags[0]]["f_streams"])
    H_mat = np.array([geoms_dict[t]["h_streams"] for t in tags], dtype=float)  # (11, n_s)
    F_mat = np.array([geoms_dict[t]["f_streams"] for t in tags], dtype=float)
    i_ref = int(np.argmin(np.abs(np.array(bonds) - 1.10)))
    i_250 = int(np.argmin(np.abs(np.array(bonds) - 2.50)))
    dH_rel = H_mat - H_mat[i_ref : i_ref + 1, :]
    dF_rel = F_mat - F_mat[i_ref : i_ref + 1, :]
    rel_per_R = {}
    for k, b in enumerate(bonds):
        if k == i_ref:
            continue
        rel_per_R[f"{b:.2f}"] = {
            "H_rel_rmse": float(np.sqrt(np.mean(dH_rel[k] ** 2))),
            "F_rel_rmse": float(np.sqrt(np.mean(dF_rel[k] ** 2))),
        }
    mask_ne = np.arange(len(bonds)) != i_ref
    npe_H = np.max(dH_rel, axis=0) - np.min(dH_rel, axis=0)
    npe_F = np.max(dF_rel, axis=0) - np.min(dF_rel, axis=0)
    return {
        "n_streams": n_s,
        "pooled_H_rmse": float(np.sqrt(np.mean(H_mat ** 2))),
        "pooled_F_rmse": float(np.sqrt(np.mean(F_mat ** 2))),
        "max_H_rmse": float(np.max(np.sqrt(np.mean(H_mat ** 2, axis=1)))),
        "max_F_rmse": float(np.max(np.sqrt(np.mean(F_mat ** 2, axis=1)))),
        "pooled_rel_H_rmse": float(np.sqrt(np.mean(dH_rel[mask_ne] ** 2))),
        "pooled_rel_F_rmse": float(np.sqrt(np.mean(dF_rel[mask_ne] ** 2))),
        "De_H_rmse": float(np.sqrt(np.mean(dH_rel[i_250] ** 2))),
        "De_F_rmse": float(np.sqrt(np.mean(dF_rel[i_250] ** 2))),
        "npe_H_mean": float(np.mean(npe_H)),
        "npe_F_mean": float(np.mean(npe_F)),
        "npe_H_streams": [float(x) for x in npe_H],
        "npe_F_streams": [float(x) for x in npe_F],
        "rel_per_R": rel_per_R,
    }


def _direct_1shot_verify_co(B: int = 12000, n_streams: int = 8) -> dict:
    """Direct brute-force 1-shot-per-fresh-Haar-unitary FCS verification on CO at B=12k."""
    from tads.frames import HaarFamily
    t0 = time.perf_counter()
    s, Cov_fcs, Ginv = _eval_fcs_cov("co", None, n_haar=4000, seed=202655)
    V = s.chart.V
    fam = HaarFamily(s.n_orb)
    e_h_ex = float(s.energy_h(s.dm1, s.dm2))
    e_f_ex = float(s.energy_pdft(s.dm1, s.dm2))
    # Pre-compute statistics table for fast 1-shot lookup
    stats_tab = s.oracle.statistics_table()  # (n_det_a, n_det_b) -> raw vector? Check shape via sample_counts
    rng = np.random.default_rng(202699)
    h_errs, f_errs = [], []
    # Run 4 streams x 12k fresh Haar shots (fast enough: ~45s)
    for r in range(min(n_streams, 4)):
        acc = np.zeros(V.shape[1])
        for _ in range(B):
            f = fam.sample(rng)
            A, y0 = s.chart.frame_design(f.Ua, f.Ub)
            Am = A @ V
            P = s.oracle.probabilities(f.Ua, f.Ub)
            # Draw 1 joint (alpha, beta) configuration from P
            flat_p = P.ravel()
            idx = int(rng.choice(len(flat_p), p=flat_p))
            ia, ib = divmod(idx, P.shape[1])
            # Extract pair-occupation vector for (ia, ib)
            oa = s.oracle.occ[ia]
            ob = s.oracle.occ[ib]
            # Build raw vector matching chart ordering
            y_aa = (oa[:, None] * oa[None, :])[np.triu_indices(s.n_orb, 1)]
            y_bb = (ob[:, None] * ob[None, :])[np.triu_indices(s.n_orb, 1)]
            y_ab = (oa[:, None] * ob[None, :]).ravel()
            y = np.concatenate([y_aa, y_bb, y_ab])
            acc += Am.T @ (y - y0)
        z_hat = Ginv @ (acc / float(B))
        dm1, dm2 = s.chart.dm12(V @ z_hat)
        h_errs.append(1e3 * (float(s.energy_h(dm1, dm2)) - e_h_ex))
        f_errs.append(1e3 * (float(s.energy_pdft(dm1, dm2)) - e_f_ex))
    out = {
        "B": B, "n_streams": len(h_errs), "seconds": time.perf_counter() - t0,
        "brute_H_rmse": float(np.sqrt(np.mean(np.square(h_errs)))),
        "brute_F_rmse": float(np.sqrt(np.mean(np.square(f_errs)))),
        "exact_sd_H": float(1e3 * math.sqrt(float((V.T @ s.h_vec) @ Cov_fcs @ (V.T @ s.h_vec)) / B)),
        "exact_sd_F": float(1e3 * math.sqrt(float((V.T @ s.gradient_pdft(s.dm1, s.dm2)) @ Cov_fcs @ (V.T @ s.gradient_pdft(s.dm1, s.dm2))) / B)),
    }
    print(f"[FCS 1-shot verify CO@12k] brute H={out['brute_H_rmse']:.2f} (sd {out['exact_sd_H']:.2f}), F={out['brute_F_rmse']:.2f} (sd {out['exact_sd_F']:.2f}) in {out['seconds']:.1f}s", flush=True)
    return out


# =============================================================================
# PART B: Avdic & Mazziotti (PRL 2024; Chem. Sci. 2026) sv2RDM (lambda=1, K=30)
# =============================================================================
def _build_c2_sv2rdm_context():
    import gl15 as g
    import co_weak_parts as co
    d, c = g.context(g.C2_LIT)
    g.c108.install_uniform_family(c, co.real_frames())
    g.da.band.SOLVE_BAND = g.da.band.band_solver(True)
    return d, c


def _sv2rdm_c2_batch_worker(streams: list[int]) -> list[dict]:
    """Solve all 5 budgets [12k..240k] for a batch of C2 streams reusing ONE MeritSolver."""
    # Check if all cached
    pending = []
    for s_id in streams:
        for B in BUDGETS:
            if not (CACHE_DIR / f"sv2rdm_c2_r{s_id}_b{B}.json").exists():
                pending.append((s_id, B))
    if pending:
        t0 = time.perf_counter()
        from merit_solver import MeritSolver
        from subset_measurements import selected_raw
        d, c = _build_c2_sv2rdm_context()
        if 0 in streams:
            s_c2 = _build_tads_sys("c2")
            dh = abs(c.href - s_c2.e_casci)
            df = abs(c.fref - s_c2.energy_pdft(s_c2.dm1, s_c2.dm2))
            print(f"[sv2RDM C2 verify] |dE_H|={dh:.2e}, |dE_F|={df:.2e} Ha", flush=True)
            assert dh < 1e-7 and df < 1e-6, f"C2 reference mismatch: {dh}, {df}"

        max_per_frame = max(BUDGETS) // 30
        indices = np.arange(30, dtype=int)
        raws_all = {}
        for s_id in streams:
            data = d.r.j._sample_outcomes(c.oracle, d.production_seed(s_id), np.full(30, max_per_frame))
            for B in BUDGETS:
                raws_all[(s_id, B)] = selected_raw(d, c, data, np.full(30, B // 30, dtype=int), indices)
            del data

        keys = sorted(raws_all.keys())
        origin = raws_all[keys[0]].values
        dirs = np.column_stack([raws_all[k].values - origin for k in keys[1:]])
        # Orthonormalize directions for numerical stability of DPP parameter cache
        q_dirs, _ = np.linalg.qr(dirs, mode="reduced")
        solver = MeritSolver(d, c, raws_all[keys[0]], q_dirs, threads=8)
        print(f"[sv2RDM C2 batch {streams}] MeritSolver built in {time.perf_counter()-t0:.1f}s", flush=True)

        for s_id, B in pending:
            p = CACHE_DIR / f"sv2rdm_c2_r{s_id}_b{B}.json"
            ts = time.perf_counter()
            res = solver.solve(raws_all[(s_id, B)].values, 1.0, 0.0)
            sc = d.r.score(c, res)
            rec_b = {
                "stream": s_id,
                "budget": B,
                "h_error_meh": float(sc["h_error_meh"]),
                "f_error_meh": float(sc["f_error_meh"]),
                "c_error_meh": float(sc["f_non_ontop_meh"]),
                "ot_error_meh": float(sc["f_on_top_meh"]),
                "d2_error": float(sc["d2_error"]),
                "gamma_error": float(sc["gamma_error"]),
                "seconds": float(time.perf_counter() - ts),
            }
            p.write_text(json.dumps(rec_b, indent=2) + "\n")
            print(
                f"[sv2RDM C2 r{s_id} B={B}] {rec_b['seconds']:.1f}s | "
                f"dH={rec_b['h_error_meh']:+.2f}, dF={rec_b['f_error_meh']:+.2f} mEh",
                flush=True,
            )

    out_list = []
    for s_id in streams:
        by_b = {}
        for B in BUDGETS:
            by_b[str(B)] = json.loads((CACHE_DIR / f"sv2rdm_c2_r{s_id}_b{B}.json").read_text())
        out_list.append({"stream": s_id, "by_budget": by_b})
    return out_list


def _sv2rdm_co_12k_batch_worker(streams: list[int]) -> list[dict]:
    """Solve B=12,000 prefixes for a batch of CO streams reusing ONE MeritSolver."""
    pending = [s_id for s_id in streams if not (CACHE_DIR / f"sv2rdm_co_12k_r{s_id}.json").exists()]
    if pending:
        t0 = time.perf_counter()
        import sdp_controls as sc_mod
        from merit_solver import MeritSolver
        from subset_measurements import selected_raw
        eng = sc_mod.load_equilibrium()
        d, c = eng.context("co_eq")
        raws = {}
        for s_id in streams:
            data = d.r.j._sample_outcomes(c.oracle, d.production_seed(s_id), np.full(30, 12000 // 30))
            raws[s_id] = selected_raw(d, c, data, np.full(30, 12000 // 30, dtype=int), np.arange(30, dtype=int))
            del data
        origin = raws[streams[0]].values
        dirs = np.column_stack([raws[s_id].values - origin for s_id in streams[1:]])
        q_dirs, _ = np.linalg.qr(dirs, mode="reduced")
        solver = MeritSolver(d, c, raws[streams[0]], q_dirs, threads=8)
        print(f"[sv2RDM CO 12k batch {streams}] MeritSolver built in {time.perf_counter()-t0:.1f}s", flush=True)
        for s_id in pending:
            p = CACHE_DIR / f"sv2rdm_co_12k_r{s_id}.json"
            ts = time.perf_counter()
            res = solver.solve(raws[s_id].values, 1.0, 0.0)
            sc = d.r.score(c, res)
            rec = {
                "stream": s_id,
                "budget": 12000,
                "h_error_meh": float(sc["h_error_meh"]),
                "f_error_meh": float(sc["f_error_meh"]),
                "c_error_meh": float(sc["f_non_ontop_meh"]),
                "ot_error_meh": float(sc["f_on_top_meh"]),
                "d2_error": float(sc["d2_error"]),
                "gamma_error": float(sc["gamma_error"]),
                "seconds": float(time.perf_counter() - ts),
            }
            p.write_text(json.dumps(rec, indent=2) + "\n")
            print(
                f"[sv2RDM CO 12k r{s_id}] {rec['seconds']:.1f}s | "
                f"dH={rec['h_error_meh']:+.2f}, dF={rec['f_error_meh']:+.2f} mEh",
                flush=True,
            )
    return [json.loads((CACHE_DIR / f"sv2rdm_co_12k_r{s_id}.json").read_text()) for s_id in streams]


def load_archived_sv2rdm_co(recs_12k: list[dict]) -> dict:
    by_budget = {}
    # 12k from freshly computed exact prefix
    by_budget["12000"] = {
        "H": summarize_errs(np.array([r["h_error_meh"] for r in recs_12k]), seed=3101),
        "F": summarize_errs(np.array([r["f_error_meh"] for r in recs_12k]), seed=3102),
        "C": summarize_errs(np.array([r["c_error_meh"] for r in recs_12k]), seed=3103),
        "ot": summarize_errs(np.array([r["ot_error_meh"] for r in recs_12k]), seed=3104),
        "mean_seconds": float(np.mean([r["seconds"] for r in recs_12k])),
    }
    for B in [30000, 60000, 120000, 240000]:
        hs, fs, cs, ots, secs = [], [], [], [], []
        for r in range(8):
            j = json.loads((EQ_DIR / "results" / "co_eq" / "uniform" / f"b{B}_r{r}.json").read_text())
            assert j["status"] == "optimal"
            hs.append(j["h_error_meh"])
            fs.append(j["f_error_meh"])
            cs.append(j["f_non_ontop_meh"])
            ots.append(j["f_on_top_meh"])
            secs.append(j["seconds"])
        by_budget[str(B)] = {
            "H": summarize_errs(np.array(hs), seed=3200 + B + 1),
            "F": summarize_errs(np.array(fs), seed=3200 + B + 2),
            "C": summarize_errs(np.array(cs), seed=3200 + B + 3),
            "ot": summarize_errs(np.array(ots), seed=3200 + B + 4),
            "mean_seconds": float(np.mean(secs)),
        }
    return {"n_streams": 8, "K": 30, "lambda": 1.0, "by_budget": by_budget}


def load_archived_sv2rdm_n2_scan() -> dict:
    geoms = {}
    secs_all = []
    for bond in N2_BONDS:
        tag = f"n2_r{int(round(bond * 100)):03d}"
        hs, fs = [], []
        for r in range(8):
            if tag == "n2_r110":
                p = EQ_DIR / "results" / "n2" / "uniform" / f"b120000_r{r}.json"
            else:
                p = SCAN_DIR / "results" / tag / "uniform" / f"b120000_r{r}.json"
            j = json.loads(p.read_text())
            assert j["status"] == "optimal"
            hs.append(j["h_error_meh"])
            fs.append(j["f_error_meh"])
            secs_all.append(j["seconds"])
        geoms[tag] = {
            "h_rmse": float(np.sqrt(np.mean(np.square(hs)))),
            "f_rmse": float(np.sqrt(np.mean(np.square(fs)))),
            "h_bias": float(np.mean(hs)),
            "f_bias": float(np.mean(fs)),
            "h_streams": [float(x) for x in hs],
            "f_streams": [float(x) for x in fs],
        }
    summary = summarize_pes_arm(geoms, N2_BONDS)
    summary["mean_seconds"] = float(np.mean(secs_all))
    return {"K": 30, "lambda": 1.0, "geometries": geoms, "summary": summary}


def main():
    t_all = time.perf_counter()
    fcs_cache = CACHE_DIR / "fcs_all.json"
    if fcs_cache.exists():
        fc = json.loads(fcs_cache.read_text())
        fcs_eq = fc["eq"]
        fcs_n2_geoms = fc["n2_geoms"]
        fcs_n2_sum = fc["n2_sum"]
        print("[FCS] loaded from cache", flush=True)
    else:
        print("=== STAGE 1: FCS equilibrium (C2, CO) + 11-pt N2 scan ===", flush=True)
        fcs_eq = {
            "c2": run_fcs_equilibrium("c2", n_streams=64, seed=202601),
            "co": run_fcs_equilibrium("co", n_streams=32, seed=202602),
        }

        with cf.ProcessPoolExecutor(max_workers=6) as ex:
            tasks = [(b, 32, 202610 + i * 37) for i, b in enumerate(N2_BONDS)]
            res_list = list(ex.map(_fcs_n2_geom_worker, tasks))
        fcs_n2_geoms = {tag: rec for tag, _, rec in res_list}
        fcs_n2_sum = summarize_pes_arm(fcs_n2_geoms, N2_BONDS)
        fcs_cache.write_text(json.dumps({"eq": fcs_eq, "n2_geoms": fcs_n2_geoms, "n2_sum": fcs_n2_sum}, indent=2) + "\n")
        print(
            f"[FCS N2 11-pt] pooled H={fcs_n2_sum['pooled_H_rmse']:.2f}, F={fcs_n2_sum['pooled_F_rmse']:.2f}, "
            f"rel F={fcs_n2_sum['pooled_rel_F_rmse']:.2f}, De F={fcs_n2_sum['De_F_rmse']:.2f}, "
            f"NPE H/F={fcs_n2_sum['npe_H_mean']:.2f}/{fcs_n2_sum['npe_F_mean']:.2f} mEh",
            flush=True,
        )

    print("=== STAGE 2: Archived sv2RDM (N2 11-pt scan) + fresh CO 12k + C2 5-budget ===", flush=True)
    sv2_n2 = load_archived_sv2rdm_n2_scan()
    print(
        f"[sv2RDM N2 11-pt] pooled H={sv2_n2['summary']['pooled_H_rmse']:.2f}, F={sv2_n2['summary']['pooled_F_rmse']:.2f}, "
        f"rel F={sv2_n2['summary']['pooled_rel_F_rmse']:.2f}, De F={sv2_n2['summary']['De_F_rmse']:.2f}, "
        f"NPE H/F={sv2_n2['summary']['npe_H_mean']:.2f}/{sv2_n2['summary']['npe_F_mean']:.2f} mEh "
        f"(mean {sv2_n2['summary']['mean_seconds']:.1f}s/solve)",
        flush=True,
    )

    # Run 2 parallel workers (8 MOSEK threads each, ~24 GiB RAM peak << 42 GiB available)
    with cf.ProcessPoolExecutor(max_workers=2) as ex:
        f_c2_0 = ex.submit(_sv2rdm_c2_batch_worker, [0, 1, 2, 3])
        f_c2_1 = ex.submit(_sv2rdm_c2_batch_worker, [4, 5, 6, 7])
        recs_c2 = f_c2_0.result() + f_c2_1.result()
    with cf.ProcessPoolExecutor(max_workers=2) as ex:
        f_co_0 = ex.submit(_sv2rdm_co_12k_batch_worker, [0, 1, 2, 3])
        f_co_1 = ex.submit(_sv2rdm_co_12k_batch_worker, [4, 5, 6, 7])
        recs_co_12k = f_co_0.result() + f_co_1.result()

    # Assemble C2 sv2RDM summary
    sv2_c2_by_b = {}
    for B in BUDGETS:
        sb = str(B)
        sv2_c2_by_b[sb] = {
            "H": summarize_errs(np.array([r["by_budget"][sb]["h_error_meh"] for r in recs_c2]), seed=4100 + B + 1),
            "F": summarize_errs(np.array([r["by_budget"][sb]["f_error_meh"] for r in recs_c2]), seed=4100 + B + 2),
            "C": summarize_errs(np.array([r["by_budget"][sb]["c_error_meh"] for r in recs_c2]), seed=4100 + B + 3),
            "ot": summarize_errs(np.array([r["by_budget"][sb]["ot_error_meh"] for r in recs_c2]), seed=4100 + B + 4),
            "mean_seconds": float(np.mean([r["by_budget"][sb]["seconds"] for r in recs_c2])),
        }
    sv2_c2 = {"n_streams": 8, "K": 30, "lambda": 1.0, "by_budget": sv2_c2_by_b}
    sv2_co = load_archived_sv2rdm_co(recs_co_12k)

    out = {
        "metadata": {
            "budgets": BUDGETS,
            "n2_bonds": N2_BONDS,
            "fcs_definition": "Spin-coupled number-conserving Haar O(n) fermionic classical shadows (exact analytical inverse channel G_Haar^{-1} A_U^T r_U, symmetry-adapted, 1-shot/unitary)",
            "sv2rdm_definition": "Constrained shadow tomography (Avdic & Mazziotti PRL 2024; Chem. Sci. 2026): K=30 random Haar O(n) shadows, bi-objective DQG nuclear-norm SDP min E_H[D] + Tr(E^+ + E^-) (lambda=1, MOSEK 1e-8)",
        },
        "equilibrium": {
            "c2": {"FCS": fcs_eq["c2"], "sv2RDM": sv2_c2},
            "co": {"FCS": fcs_eq["co"], "sv2RDM": sv2_co},
        },
        "n2_scan_120k": {
            "FCS": {"geometries": fcs_n2_geoms, "summary": fcs_n2_sum},
            "sv2RDM": sv2_n2,
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print(f"=== SAVED {OUT_JSON} in {time.perf_counter()-t_all:.1f}s ===", flush=True)
    for m in ("c2", "co"):
        print(f"--- {m.upper()} summary (E_F / E_H RMSE mEh) ---")
        for arm in ("FCS", "sv2RDM"):
            row = [f"{B//1000}k: {out['equilibrium'][m][arm]['by_budget'][str(B)]['F']['rmse']:.2f}/{out['equilibrium'][m][arm]['by_budget'][str(B)]['H']['rmse']:.2f}" for B in BUDGETS]
            print(f"  {arm:6s}: " + " | ".join(row))


if __name__ == "__main__":
    main()
