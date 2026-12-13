#!/usr/bin/env python3
"""Benchmark 04 (Option A Upgrade): Adaptive Two-Rail Johnson-Semigroup Error Mitigation (Adaptive J-EM)
across ALL 4 dense O(n) protocols on 16-qubit calibrated Origin Wukong-180-2 (N2 1.10 A & CO 1.128 A,
scales 0.20x / 0.50x / 1.00x, B=120,000 equal shots, 32 paired streams, 5-fold cross-fitting).

Updates `data/results_04_wukong_jem_eq.json` in place by adding:
  - `GateOnly_Post_AJEM` (32-stream 120k RMSE/bias/SD + mean gamma_hat)
  - `REM_Post_AJEM`      (32-stream 120k REM-lin RMSE/bias/SD + mean gamma_hat)
  - `GateOnly_inf`       (exact infinite-shot GateOnly bias: Post, JEM_2rail, AJEM, gamma_hat)
while preserving all existing keys (`GateOnly_Post`, `GateOnly_Post_JEM`, `REM_Post`, `REM_Post_JEM`) untouched!
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import json
import math
import multiprocessing as mp
import pickle
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR.parent / "data"
HW_DIR = SCRIPT_DIR.parent / "hardware_tianyan176"
V2_ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(SCRIPT_DIR), str(HW_DIR), str(V2_ROOT)]

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import brentq, minimize_scalar

import run_03_noisy_hardware as r03
import run_04_jem_wukong as r04
from mitigate_postproc_tianyan176 import johnson_eigenvalues, q_from_survival
from tads.design import Design
from tads.estimator import Acquisition, split_shots
from tads.frames import identity_frame
from tads.systems import build_system

N_WORKERS = 8
BUDGET = 120_000
N_STREAMS = 32
N_FOLDS = 5
WUKONG_SCALES = (0.20, 0.50, 1.00)

# Verified 16-qubit bit layout for ci_to_statevector_16q: high byte = beta, low byte = alpha
MASK_B_16 = np.array([bin(i >> 8).count("1") == 5 for i in range(65536)])
MASK_A_16 = np.array([bin(i & 0xFF).count("1") == 5 for i in range(65536)])


def to_eq(des: Design) -> Design:
    K = len(des.frames)
    return Design(des.frames, np.full(K, 1.0 / K), eta=0.0, n_defensive=0)


def build_16q_centered_ops(oracle, acq: Acquisition, n_orb: int, n_a: int):
    """Exact O(n^2) Johnson-block projection matrices (r_u, C1, C2, C11) for every frame k."""
    strs = oracle._strs
    m_s = len(strs)
    bits_s = np.array([[(int(st) >> b) & 1 for b in range(n_orb)] for st in strs], dtype=float)
    u0 = np.full((m_s, 1), 1.0 / math.sqrt(m_s))
    P0 = u0 @ u0.T
    X1 = bits_s - (n_a / float(n_orb))
    U1, s1v, _ = np.linalg.svd(X1, full_matrices=False)
    U1 = U1[:, s1v > 1e-10]
    P1 = U1 @ U1.T
    X2 = np.column_stack([bits_s[:, i] * bits_s[:, j] for i in range(n_orb) for j in range(i + 1, n_orb)])
    X2 = X2 - P0 @ X2 - P1 @ X2
    U2, s2v, _ = np.linalg.svd(X2, full_matrices=False)
    U2 = U2[:, s2v > 1e-10]

    sub_bases = {
        "00": [np.outer(u0[:, 0], u0[:, 0])],
        "10": [np.outer(U1[:, i], u0[:, 0]) for i in range(U1.shape[1])],
        "01": [np.outer(u0[:, 0], U1[:, j]) for j in range(U1.shape[1])],
        "20": [np.outer(U2[:, i], u0[:, 0]) for i in range(U2.shape[1])],
        "02": [np.outer(u0[:, 0], U2[:, j]) for j in range(U2.shape[1])],
        "11": [np.outer(U1[:, i], U1[:, j]) for i in range(U1.shape[1]) for j in range(U1.shape[1])],
    }
    blocks_mu = {bk: np.array([oracle.moments(B)[0] for B in bl]) for bk, bl in sub_bases.items()}
    ru_list, Cs_list = [], []
    for (_, qmat, A, y0, _) in acq.items:
        r_u = ((blocks_mu["00"][0] / m_s) - y0) @ qmat
        R1 = np.vstack([blocks_mu["10"] @ qmat, blocks_mu["01"] @ qmat])
        R2 = np.vstack([blocks_mu["20"] @ qmat, blocks_mu["02"] @ qmat])
        R11 = blocks_mu["11"] @ qmat
        Rall = np.vstack([R1, R2, R11])
        Ginv = np.linalg.pinv(Rall.T @ Rall)
        ru_list.append(r_u)
        Cs_list.append(((Ginv @ (R1.T @ R1)).T, (Ginv @ (R2.T @ R2)).T, (Ginv @ (R11.T @ R11)).T))
    return ru_list, Cs_list


def eigs_two_rail_semi(sa: float, sb: float, n: int, k: int, g: float, use_jem: bool = True) -> tuple[float, float, float]:
    kappa = 2.0 * (n - 1.0) / float(n)
    sac = float(np.clip(sa, 0.15, 1.0))
    sbc = float(np.clip(sb, 0.15, 1.0))
    if use_jem:
        qa = q_from_survival(sac * sac, n, k, q_cap=0.30)
        qb = q_from_survival(sbc * sbc, n, k, q_cap=0.30)
        _, j1a, j2a = johnson_eigenvalues(n, k, qa)
        _, j1b, j2b = johnson_eigenvalues(n, k, qb)
    else:
        j1a = j1b = j2a = j2b = 1.0
    l1a = max(j1a * (sac ** g), 0.10)
    l1b = max(j1b * (sbc ** g), 0.10)
    l2a = max(j2a * (sac ** (kappa * g)), 0.10)
    l2b = max(j2b * (sbc ** (kappa * g)), 0.10)
    return 0.5 * (l1a + l1b), 0.5 * (l2a + l2b), l1a * l1b


def min_eig_DS(ch, z_full: np.ndarray) -> float:
    DS, _ = ch.unpack(ch.x0 + ch.lift @ z_full)
    return float(np.min(np.linalg.eigvalsh(0.5 * (DS + DS.T))))


def calibrate_adaptive_gamma(
    ch, A1_l, A2_l, A11_l, ru_l, u1_l, u2_l, u11_l, r_ho, W_ho, sa_ho, sb_ho,
    n: int, k_e: int, use_jem: bool = True, g_max: float = 0.60,
) -> tuple[float, float, float]:
    """Vectorized fast 1D calibration (mathematically identical to machine precision, ~15x faster!)."""
    K = len(A1_l)
    dm = A1_l[0].shape[1]
    kappa = 2.0 * (n - 1.0) / float(n)

    # Precompute base J-EM eigenvalues & W @ A_blk ONCE per fold!
    sac = np.clip(np.asarray(sa_ho, float), 0.15, 1.0)
    sbc = np.clip(np.asarray(sb_ho, float), 0.15, 1.0)
    j1a = np.ones(K); j1b = np.ones(K); j2a = np.ones(K); j2b = np.ones(K)
    if use_jem:
        for k in range(K):
            qa = q_from_survival(float(sac[k] * sac[k]), n, k_e, q_cap=0.30)
            qb = q_from_survival(float(sbc[k] * sbc[k]), n, k_e, q_cap=0.30)
            _, j1a[k], j2a[k] = johnson_eigenvalues(n, k_e, qa)
            _, j1b[k], j2b[k] = johnson_eigenvalues(n, k_e, qb)

    WA1 = [W @ A1 for W, A1 in zip(W_ho, A1_l)]
    WA2 = [W @ A2 for W, A2 in zip(W_ho, A2_l)]
    WA11 = [W @ A11 for W, A11 in zip(W_ho, A11_l)]
    rc_l = [r - ru for r, ru in zip(r_ho, ru_l)]

    # Stack across K (all frames have identical p_dim = n^2 - n - 1!)
    p_dims = [a.shape[0] for a in A1_l]
    same_p = (len(set(p_dims)) == 1)
    if same_p:
        S_A1 = np.stack(A1_l); S_A2 = np.stack(A2_l); S_A11 = np.stack(A11_l)
        S_WA1 = np.stack(WA1); S_WA2 = np.stack(WA2); S_WA11 = np.stack(WA11)
        S_rc = np.stack(rc_l); S_u1 = np.stack(u1_l); S_u2 = np.stack(u2_l); S_u11 = np.stack(u11_l)
        S_W = np.stack(W_ho)

    def solve_and_q(g: float):
        l1a = np.maximum(j1a * (sac ** g), 0.10)
        l1b = np.maximum(j1b * (sbc ** g), 0.10)
        l2a = np.maximum(j2a * (sac ** (kappa * g)), 0.10)
        l2b = np.maximum(j2b * (sbc ** (kappa * g)), 0.10)
        c1 = 0.5 * (l1a + l1b)
        c2 = 0.5 * (l2a + l2b)
        c11 = l1a * l1b
        if same_p:
            c1v = c1[:, None, None]; c2v = c2[:, None, None]; c11v = c11[:, None, None]
            At = c1v * S_A1 + c2v * S_A2 + c11v * S_A11
            WAt = c1v * S_WA1 + c2v * S_WA2 + c11v * S_WA11
            yk = S_rc + c1[:, None] * S_u1 + c2[:, None] * S_u2 + c11[:, None] * S_u11
            At2 = At.reshape(-1, dm)
            WAt2 = WAt.reshape(-1, dm)
            H = At2.T @ WAt2
            rhs = WAt2.T @ yk.reshape(-1)
            th = cho_solve(cho_factor(0.5 * (H + H.T), lower=True, check_finite=False), rhs, check_finite=False)
            res = yk - (At2 @ th).reshape(K, -1)
            qval = float(np.einsum("ki,kij,kj->", res, S_W, res))
            return th, qval
        H = np.zeros((dm, dm)); rhs = np.zeros(dm)
        At_list, yk_list = [], []
        for k in range(K):
            At_k = c1[k] * A1_l[k] + c2[k] * A2_l[k] + c11[k] * A11_l[k]
            WAt_k = c1[k] * WA1[k] + c2[k] * WA2[k] + c11[k] * WA11[k]
            yk_k = rc_l[k] + c1[k] * u1_l[k] + c2[k] * u2_l[k] + c11[k] * u11_l[k]
            H += At_k.T @ WAt_k; rhs += WAt_k.T @ yk_k
            At_list.append(At_k); yk_list.append(yk_k)
        th = cho_solve(cho_factor(0.5 * (H + H.T), lower=True, check_finite=False), rhs, check_finite=False)
        qval = sum(float((yk - At @ th) @ (W @ (yk - At @ th))) for yk, At, W in zip(yk_list, At_list, W_ho))
        return th, qval

    grid = np.array([0.0, 0.015, 0.04, 0.08, 0.15, 0.30, g_max])
    qvals = [solve_and_q(float(x))[1] for x in grid]
    idx = int(np.argmin(qvals))
    lo = float(grid[max(idx - 1, 0)]); hi = float(grid[min(idx + 1, len(grid) - 1)])
    res = minimize_scalar(lambda x: solve_and_q(float(x))[1], bounds=(lo, hi), method="bounded", options={"xatol": 8e-4})
    g_fwd = float(res.x) if res.fun <= qvals[idx] else float(grid[idx])

    def eig_fn(g: float) -> float:
        th, _ = solve_and_q(g)
        return min_eig_DS(ch, ch.V @ th)

    g_bnd = 0.0
    if eig_fn(0.0) > 0.0:
        g_lo = 0.0
        for gt in (0.04, 0.10, 0.20, 0.35, g_max):
            if eig_fn(float(gt)) <= 0.0:
                g_bnd = float(brentq(eig_fn, g_lo, float(gt), xtol=8e-4))
                break
            g_lo = float(gt)
        else:
            g_bnd = g_max

    return max(g_fwd, g_bnd), g_fwd, g_bnd


_CTX: dict = {}


def _stream_worker_ajem(s_idx: int):
    ctx = _CTX
    s, acq, ch, oracle, idx_mat, n_orb, n_a = (
        ctx["s"], ctx["acq"], ctx["ch"], ctx["oracle"], ctx["idx_mat"], ctx["n_orb"], ctx["n_a"],
    )
    A1_l, A2_l, A11_l, ru_l, u1_l, u2_l, u11_l, tgt_l, n0_l = (
        ctx["A1_l"], ctx["A2_l"], ctx["A11_l"], ctx["ru_l"],
        ctx["u1_l"], ctx["u2_l"], ctx["u11_l"], ctx["tgt_l"], ctx["n0_l"],
    )
    nz_idx_g, nz_p_g = ctx["nz_idx_g"], ctx["nz_p_g"]
    nz_idx_r, nz_p_r, ro_e = ctx["nz_idx_r"], ctx["nz_p_r"], ctx["ro_e"]
    shots_per_frame, seed, e_h_ex, e_f_ex = ctx["shots_per_frame"], ctx["seed"], ctx["e_h_ex"], ctx["e_f_ex"]
    K = len(acq.items)
    dm = A1_l[0].shape[1]

    def run_cross_ajem(m_l, cov_l, nf_l, sa_f, sb_f):
        folds = np.zeros((N_FOLDS, dm))
        gs = []
        for j in range(N_FOLDS):
            ho = [m for m in range(N_FOLDS) if m != j]
            W_ho, W_ev, r_ho, sa_ho, sb_ho = [], [], [], [], []
            for k_i in range(K):
                nf_k = nf_l[k_i]
                nt = float(sum(nf_k[m] for m in ho))
                S_ho = sum(nf_k[m] * cov_l[k_i][m] for m in ho) / max(nt, 1.0)
                S_shr = (nt * S_ho + n0_l[k_i] * tgt_l[k_i]) / (nt + n0_l[k_i])
                S_inv = np.linalg.inv(0.5 * (S_shr + S_shr.T))
                W_ho.append(nt * S_inv)
                W_ev.append(float(nf_k[j]) * S_inv)
                r_ho.append(sum(nf_k[m] * m_l[k_i][m] for m in ho) / max(nt, 1.0))
                sa_ho.append(float(sa_f[k_i, ho].mean()))
                sb_ho.append(float(sb_f[k_i, ho].mean()))
            gh, _, _ = calibrate_adaptive_gamma(
                ch, A1_l, A2_l, A11_l, ru_l, u1_l, u2_l, u11_l,
                r_ho, W_ho, sa_ho, sb_ho, n_orb, n_a, use_jem=True,
            )
            gs.append(gh)
            H = np.zeros((dm, dm)); rhs = np.zeros(dm)
            for k_i in range(K):
                l1, l2, l11 = eigs_two_rail_semi(sa_ho[k_i], sb_ho[k_i], n_orb, n_a, gh, use_jem=True)
                At = l1 * A1_l[k_i] + l2 * A2_l[k_i] + l11 * A11_l[k_i]
                yk = (m_l[k_i][j] - ru_l[k_i]) + l1 * u1_l[k_i] + l2 * u2_l[k_i] + l11 * u11_l[k_i]
                WAt = W_ev[k_i] @ At
                H += At.T @ WAt; rhs += WAt.T @ yk
            folds[j] = cho_solve(cho_factor(0.5 * (H + H.T), lower=True, check_finite=False), rhs, check_finite=False)
        eh, ef = s.energies(ch.V @ folds.mean(axis=0))
        return 1e3 * (eh - e_h_ex), 1e3 * (ef - e_f_ex), float(np.mean(gs))

    # 1. GateOnly + Adaptive J-EM (sample full 16q histogram to get exact marginal sa, sb!)
    rng_g = np.random.default_rng(seed + 1009 * s_idx)
    mg_l, covg_l, nfg_l = [], [], []
    sag_f = np.zeros((K, N_FOLDS)); sbg_f = np.zeros((K, N_FOLDS))
    for k_i, ((_, qmat, _, y0, _), ix_nz, p_nz, n_raw) in enumerate(zip(acq.items, nz_idx_g, nz_p_g, shots_per_frame)):
        p_dim = qmat.shape[1]
        m_arr = np.zeros((N_FOLDS, p_dim)); c_arr = np.zeros((N_FOLDS, p_dim, p_dim)); nf_arr = np.zeros(N_FOLDS)
        nrf = split_shots(int(n_raw), N_FOLDS, offset=k_i)
        for f in range(N_FOLDS):
            nf = int(nrf[f])
            cnt_nz = rng_g.multinomial(nf, p_nz)
            p_emp = np.zeros(65536, dtype=np.float64); p_emp[ix_nz] = cnt_nz / float(nf)
            sag_f[k_i, f] = float(p_emp[MASK_A_16].sum())
            sbg_f[k_i, f] = float(p_emp[MASK_B_16].sum())
            p_sec = p_emp[idx_mat]; mass = float(p_sec.sum())
            if mass > 1e-8:
                pf = p_sec / mass
                mu, sig = oracle.moments(pf)
                m_arr[f] = qmat.T @ (mu - y0)
                c_arr[f] = qmat.T @ sig @ qmat
                nf_arr[f] = max(1.0, float(round(nf * mass)))
        mg_l.append(m_arr); covg_l.append(c_arr); nfg_l.append(nf_arr)
    gh_e, gf_e, gg = run_cross_ajem(mg_l, covg_l, nfg_l, sag_f, sbg_f)

    # 2. REM-lin + Adaptive J-EM (exact paired seed as Benchmark 04!)
    rng_r = np.random.default_rng(seed + 1009 * s_idx)
    mr_l, covr_l, nfr_l = [], [], []
    sar_f = np.zeros((K, N_FOLDS)); sbr_f = np.zeros((K, N_FOLDS))
    for k_i, ((_, qmat, _, y0, _), ix_nz, p_nz, ro_eff, n_raw) in enumerate(zip(acq.items, nz_idx_r, nz_p_r, ro_e, shots_per_frame)):
        p_dim = qmat.shape[1]
        m_arr = np.zeros((N_FOLDS, p_dim)); c_arr = np.zeros((N_FOLDS, p_dim, p_dim)); nf_arr = np.zeros(N_FOLDS)
        nrf = split_shots(int(n_raw), N_FOLDS, offset=k_i)
        for f in range(N_FOLDS):
            nf = int(nrf[f])
            cnt_nz = rng_r.multinomial(nf, p_nz)
            p_emp = np.zeros(65536, dtype=np.float64); p_emp[ix_nz] = cnt_nz / float(nf)
            p_inv = r03.readout_invert_linear_signed(p_emp, ro_eff)
            sar_f[k_i, f] = float(p_inv[MASK_A_16].sum())
            sbr_f[k_i, f] = float(p_inv[MASK_B_16].sum())
            p_sec = p_inv[idx_mat]; mass = float(p_sec.sum())
            if mass > 1e-8:
                pf = p_sec / mass
                mu, _ = oracle.moments(pf)
                m_arr[f] = qmat.T @ (mu - y0)
                p_pos = np.maximum(p_sec, 0.0); sp = float(p_pos.sum())
                if sp > 1e-12:
                    _, sig = oracle.moments(p_pos / sp)
                    c_arr[f] = qmat.T @ sig @ qmat
                nf_arr[f] = max(1.0, float(round(nf * min(max(mass, 0.0), 1.0))))
        mr_l.append(m_arr); covr_l.append(c_arr); nfr_l.append(nf_arr)
    rh_e, rf_e, rg = run_cross_ajem(mr_l, covr_l, nfr_l, sar_f, sbr_f)

    return gh_e, gf_e, gg, rh_e, rf_e, rg


def main() -> None:
    t0 = time.perf_counter()
    d04_path = DATA_DIR / "results_04_wukong_jem_eq.json"
    d04 = json.loads(d04_path.read_text())
    des_bal = pickle.loads((DATA_DIR / "designs_dense_balance.pkl").read_bytes())["bench01"]
    des_hon = pickle.loads((DATA_DIR / "designs_dense_Honly.pkl").read_bytes())["bench01"]
    des_base = pickle.loads((DATA_DIR / "designs_n2_co.pkl").read_bytes())
    wk_model = r03.load_model()

    for mol in ("n2", "co"):
        print(f"\n==================== 16Q WUKONG ADAPTIVE J-EM: {mol.upper()} ====================", flush=True)
        s = build_system(mol)
        ch, oracle = s.chart, s.oracle
        n_orb, n_a = ch.n_orb, s.n_alpha
        e_h_ex = float(s.e_casci); e_f_ex = float(s.energy_pdft(s.dm1, s.dm2))
        strs = oracle._strs
        order = des_bal[mol]["chain_order"]
        psi0, idx_mat = r03.ci_to_statevector_16q(s.ci, strs)
        s0, Ub0, Vta0, _ = r03.singlet_schmidt(psi0)
        psi_bw = r03.permute_statevector_spin_order(psi0, order)
        sb, Ubb, Vtab, _ = r03.singlet_schmidt(psi_bw)

        u30_old = des_base[mol]["Uniform_Haar_30"]
        des_h30_I = Design([identity_frame(n_orb)] + list(u30_old.frames[1:]), np.full(30, 1.0 / 30), eta=0.0, n_defensive=0)
        arms_cfg = [
            ("Derandomize_Dense_Balance_1D", des_bal[mol]["design"], "bw_1d"),
            ("Derandomize_Dense_H_1D",       des_hon[mol]["design"], "bw_1d"),
            ("MatchedK_RandHaar_1D",         to_eq(des_base[mol]["MatchedK_RandHaar"]), "haar_1d"),
            ("Uniform_Haar_30_1D",           des_h30_I, "haar_1d"),
        ]

        # Precompute acquisitions & exact Johnson block-projected design matrices ONCE per arm
        precomp = {}
        for aname, des, arch in arms_cfg:
            acq = Acquisition(ch, des, target="uniform")
            ru_l, Cs_l = build_16q_centered_ops(oracle, acq, n_orb, n_a)
            A_l = [it[2] for it in acq.items]
            A1_l = [Cs[0] @ A for Cs, A in zip(Cs_l, A_l)]
            A2_l = [Cs[1] @ A for Cs, A in zip(Cs_l, A_l)]
            A11_l = [Cs[2] @ A for Cs, A in zip(Cs_l, A_l)]
            u1_l = [Cs[0] @ ru for Cs, ru in zip(Cs_l, ru_l)]
            u2_l = [Cs[1] @ ru for Cs, ru in zip(Cs_l, ru_l)]
            u11_l = [Cs[2] @ ru for Cs, ru in zip(Cs_l, ru_l)]
            precomp[aname] = (
                acq, A1_l, A2_l, A11_l, ru_l, u1_l, u2_l, u11_l,
                [it[4] for it in acq.items],
                [acq._default_n0(it[1].shape[1]) for it in acq.items],
            )

        for sc in WUKONG_SCALES:
            sc_key = f"{sc:.2f}"
            print(f"\n  [{mol.upper()} | Wukong {sc_key}x]", flush=True)
            for aname, des, arch in arms_cfg:
                ts = time.perf_counter()
                acq, A1_l, A2_l, A11_l, ru_l, u1_l, u2_l, u11_l, tgt_l, n0_l = precomp[aname]
                tasks = [
                    (
                        fi, arch,
                        (fr.layers_a, fr.layers_b, bool(fr.coupled)) if arch == "bw_1d" else (fr.Ua, fr.Ub, bool(fr.coupled)),
                        sc, wk_model, order, s0, Ub0, Vta0, sb, Ubb, Vtab,
                    )
                    for fi, fr in enumerate(des.frames)
                ]
                with mp.get_context("fork").Pool(N_WORKERS) as pool:
                    res = sorted(pool.map(r03._worker_wukong, tasks), key=lambda x: x[0])
                p_g = [r[1] for r in res]; p_r = [r[2] for r in res]; ro_e = [r[3] for r in res]

                # 1. Exact Infinite-Shot GateOnly Bias (Post, 2Rail-JEM, Adaptive J-EM)
                r_inf, W_inf, sa_inf, sb_inf = [], [], [], []
                for k_i, (_, qmat, A, y0, target) in enumerate(acq.items):
                    pg = p_g[k_i]
                    sa = float(pg[MASK_A_16].sum()); sb_ = float(pg[MASK_B_16].sum()); sab = float(pg[idx_mat].sum())
                    sa_inf.append(sa); sb_inf.append(sb_)
                    mu, _ = oracle.moments(pg[idx_mat] / sab)
                    r_inf.append(qmat.T @ (mu - y0)); W_inf.append(sab * np.linalg.inv(target))

                def eval_inf(g_val: float, ujb: bool):
                    dm = A1_l[0].shape[1]; H = np.zeros((dm, dm)); rhs = np.zeros(dm)
                    for A1, A2, A11, ru, u1, u2, u11, r, W, sa, sb_ in zip(A1_l, A2_l, A11_l, ru_l, u1_l, u2_l, u11_l, r_inf, W_inf, sa_inf, sb_inf):
                        l1, l2, l11 = eigs_two_rail_semi(sa, sb_, n_orb, n_a, g_val, use_jem=ujb)
                        At = l1 * A1 + l2 * A2 + l11 * A11
                        yk = (r - ru) + l1 * u1 + l2 * u2 + l11 * u11
                        H += At.T @ W @ At; rhs += At.T @ W @ yk
                    eh, ef = s.energies(ch.V @ np.linalg.solve(H, rhs))
                    return round(1e3 * (eh - e_h_ex), 2), round(1e3 * (ef - e_f_ex), 2)

                gh_inf, gf_inf, gb_inf = calibrate_adaptive_gamma(
                    ch, A1_l, A2_l, A11_l, ru_l, u1_l, u2_l, u11_l, r_inf, W_inf, sa_inf, sb_inf, n_orb, n_a, use_jem=True,
                )
                inf_post = eval_inf(0.0, False)
                inf_jem2 = eval_inf(0.0, True)
                inf_ajem = eval_inf(gh_inf, True)

                # 2. 32-stream 120k finite-shot GateOnly & REM-lin Adaptive J-EM
                nz_idx_g = [np.flatnonzero(p > 0.0) for p in p_g]
                nz_p_g = [p[ix] / p[ix].sum() for p, ix in zip(p_g, nz_idx_g)]
                nz_idx_r = [np.flatnonzero(p > 0.0) for p in p_r]
                nz_p_r = [p[ix] / p[ix].sum() for p, ix in zip(p_r, nz_idx_r)]

                _CTX.clear()
                _CTX.update(dict(
                    s=s, acq=acq, ch=ch, oracle=oracle, idx_mat=idx_mat, n_orb=n_orb, n_a=n_a,
                    A1_l=A1_l, A2_l=A2_l, A11_l=A11_l, ru_l=ru_l, u1_l=u1_l, u2_l=u2_l, u11_l=u11_l,
                    tgt_l=tgt_l, n0_l=n0_l,
                    nz_idx_g=nz_idx_g, nz_p_g=nz_p_g, nz_idx_r=nz_idx_r, nz_p_r=nz_p_r, ro_e=ro_e,
                    shots_per_frame=des.shots(BUDGET), seed=20261208, e_h_ex=e_h_ex, e_f_ex=e_f_ex,
                ))
                with mp.get_context("fork").Pool(N_WORKERS) as pool:
                    rows = pool.map(_stream_worker_ajem, list(range(N_STREAMS)))
                cols = list(zip(*rows))

                entry = d04["molecules"][mol][sc_key][aname]
                entry["GateOnly_inf"] = dict(
                    Post_H=inf_post[0], Post_F=inf_post[1],
                    JEM2_H=inf_jem2[0], JEM2_F=inf_jem2[1],
                    AJEM_H=inf_ajem[0], AJEM_F=inf_ajem[1],
                    gamma_hat=round(gh_inf, 4), gamma_fwd=round(gf_inf, 4), gamma_bnd=round(gb_inf, 4),
                )
                entry["GateOnly_Post_AJEM"] = {**r04.summarize(cols[0], cols[1]), "gamma_hat": round(float(np.mean(cols[2])), 4)}
                entry["REM_Post_AJEM"] = {**r04.summarize(cols[3], cols[4]), "gamma_hat": round(float(np.mean(cols[5])), 4)}
                d04_path.write_text(json.dumps(d04, indent=2) + "\n", encoding="utf-8")

                gj, ga = entry["GateOnly_Post_JEM"], entry["GateOnly_Post_AJEM"]
                rj, ra = entry["REM_Post_JEM"], entry["REM_Post_AJEM"]
                print(
                    f"    {aname:28s} | inf F {inf_post[1]:+5.2f}->{inf_jem2[1]:+5.2f}->{inf_ajem[1]:+5.2f} (g={gh_inf:.3f}) | "
                    f"Gate120k F {gj['f_rmse']:5.2f}->{ga['f_rmse']:5.2f} | "
                    f"REM120k H/F {rj['h_rmse']:5.2f}/{rj['f_rmse']:5.2f} -> {ra['h_rmse']:5.2f}/{ra['f_rmse']:5.2f} "
                    f"(g={ra['gamma_hat']:.3f}) [{time.perf_counter()-ts:.1f}s]",
                    flush=True,
                )

    print(f"\nALL DONE in {time.perf_counter()-t0:.1f}s! Updated {d04_path}", flush=True)


if __name__ == "__main__":
    main()
