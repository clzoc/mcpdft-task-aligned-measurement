#!/usr/bin/env python3
"""Fetch finished results from tianyan176 for the 23-circuit pure-dense O(4) 8-qubit N2 CAS(4e,4o)
experiment (ZERO re-submission!) and run:
  - Live asymmetric unclipped readout calibration (cal_00000000 & cal_11111111, 6,000 shots each)
  - Chronological 5-fold cross-fitted S_mix WLS under equal shots (B = 33,000 = 11 x 3,000/arm)
  - Raw+Post, REM+Post, REM+J-EM (arm-mean and per-frame Johnson-scheme inversion), and SV+DQG
  - Full comparison between derandomize-dense-balance (K=11) and random-dense-balance (K=11).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
sys.dont_write_bytecode = True

HW_DIR = Path(__file__).resolve().parent
SCRIPT_DIR = HW_DIR.parent / "scripts"
V2_ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [
    str(HW_DIR),
    str(SCRIPT_DIR),
    str(V2_ROOT),
    str(V2_ROOT / "r2_support"),
    str(V2_ROOT / "r2_support"),
]

import cvxpy as cp
import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.stats import t as student_t
from cqlib.quantum_platform import TianYanPlatform

from tads import systems as tads_sys
from tads.design import Design
from tads.estimator import Acquisition, FrameRecord, cross_fitted_gls, split_shots
from tads.frames import Frame
from prepare_and_submit_n2_8q import precompute_pair_matrix_for_order, resolve_login_key, simulate_qcis_sv
from fetch_and_analyze_n2_8q import extract_shot_indices, invert_ro_unclipped
from mitigate_postproc_tianyan176 import johnson_eigenvalues, q_from_survival


def build_dqg_projector(s):
    ch, V = s.chart, s.chart.V
    n = s.n_orb
    d_full = ch.dim

    def build_reduced_dqg(z: np.ndarray) -> dict[str, np.ndarray]:
        dm1, _ = ch.dm12(z)
        DS, DT = ch.unpack(ch.x0 + ch.lift @ z)
        P_ab = ch.S @ DS @ ch.S.T + ch.A @ DT @ ch.A.T
        P_aa = 2.0 * (ch.A @ DT @ ch.A.T)
        D1a = 0.5 * dm1
        I = np.eye(n)
        Q_ab = np.zeros((n * n, n * n))
        G_aaaa = np.zeros((n * n, n * n))
        G_aabb = np.zeros((n * n, n * n))
        for p in range(n):
            for r in range(n):
                pr = p * n + r
                for q in range(n):
                    for s_ in range(n):
                        Q_ab[pr, q * n + s_] = (
                            I[p, q] * I[r, s_] - I[p, q] * D1a[s_, r] - I[r, s_] * D1a[q, p] + P_ab[q * n + s_, p * n + r]
                        )
        for p in range(n):
            for q in range(n):
                pq = p * n + q
                for r in range(n):
                    for s_ in range(n):
                        G_aaaa[pq, r * n + s_] = I[q, s_] * D1a[p, r] + P_aa[p * n + s_, q * n + r]
                        G_aabb[pq, r * n + s_] = P_ab[p * n + s_, q * n + r]
        return dict(
            D1=D1a, H1=I - D1a, DS=DS, DT=DT,
            QS=ch.S.T @ Q_ab @ ch.S, QT=ch.A.T @ Q_ab @ ch.A,
            Gp=G_aaaa + G_aabb, Gm=G_aaaa - G_aabb,
        )

    b0 = build_reduced_dqg(np.zeros(d_full))
    B_aff = {k: (b0[k], []) for k in b0}
    for i in range(d_full):
        ei = np.zeros(d_full)
        ei[i] = 1.0
        bi = build_reduced_dqg(ei)
        for k in b0:
            B_aff[k][1].append(bi[k] - b0[k])

    def project_dqg(zeta_hat: np.ndarray, W_metric: np.ndarray) -> np.ndarray:
        z_var = cp.Variable(d_full)
        diff = (V.T @ z_var) - zeta_hat
        Wm = 0.5 * (W_metric + W_metric.T)
        w_eig, U_eig = np.linalg.eigh(Wm)
        w_eig = np.maximum(w_eig, 1e-10 * float(np.max(w_eig))) / float(np.max(w_eig))
        L_half = U_eig * np.sqrt(w_eig)[None, :]
        cons = [
            B_aff[k][0] + sum(z_var[i] * B_aff[k][1][i] for i in range(d_full)) >> 0
            for k in ("D1", "H1", "DS", "DT", "QS", "QT", "Gp", "Gm")
        ]
        prob = cp.Problem(cp.Minimize(cp.sum_squares(L_half.T @ diff)), cons)
        prob.solve(solver=cp.CLARABEL, tol_gap_abs=1e-7, tol_gap_rel=1e-7, tol_feas=1e-7)
        assert prob.status in ("optimal", "optimal_inaccurate"), f"Unexpected CLARABEL status: {prob.status}"
        return V.T @ z_var.value

    return project_dqg


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=HW_DIR / "manifest_dense_n2_8q.json")
    parser.add_argument("--status-only", action="store_true")
    parser.add_argument("--from-cache", action="store_true")
    args = parser.parse_args()

    meta = json.loads(args.manifest.read_text(encoding="utf-8"))
    qids = meta["all_query_ids"]
    phys_qubits = meta["phys_qubits"]
    raw_path = HW_DIR / "raw_results_dense_n2_8q.json"

    if args.from_cache and raw_path.exists():
        lst = json.loads(raw_path.read_text(encoding="utf-8"))
        by_id = {str(item.get("experimentTaskId", item.get("queryId", ""))): item for item in lst}
        print(f"Loaded {len(lst)} cached raw tasks from {raw_path}")
    else:
        key = resolve_login_key()
        p = TianYanPlatform(login_key=key, machine_name=meta["machine"])
        res = p._send_request(path=p.QUERY_EXP_PATH, data={"query_ids": qids}, method="POST")
        lst = res.get("data", {}).get("experimentResultModelList", [])
        by_id = {str(item.get("experimentTaskId", item.get("queryId", ""))): item for item in lst}
        n_with_shots = 0
        status_counts: dict[str, int] = {}
        failed_msgs: list[str] = []
        for q in qids:
            it = by_id.get(str(q))
            if not it:
                status_counts["pending"] = status_counts.get("pending", 0) + 1
                continue
            st = str(it.get("runStatus", it.get("status", "unknown")))
            status_counts[st] = status_counts.get(st, 0) + 1
            if extract_shot_indices(it, phys_qubits) is not None:
                n_with_shots += 1
            elif st == "3":
                failed_msgs.append(f"{q}: {it.get('msg', 'failed')}")
        print(
            f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Tianyan-176 dense status: {len(lst)}/{len(qids)} returned, "
            f"{n_with_shots}/{len(qids)} have raw shot data | statuses={status_counts}",
            flush=True,
        )
        if failed_msgs:
            print("  FAILED TASKS:", failed_msgs[:5], flush=True)
        if args.status_only or n_with_shots < len(qids):
            if n_with_shots < len(qids):
                print("Still queued/running on tianyan176. Re-run later (0 shots consumed).", flush=True)
            return
        raw_path.write_text(json.dumps(lst, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Saved raw shot results ({len(lst)} tasks) to {raw_path}", flush=True)

    # Parse all 23 shot arrays
    circ_by_name = {c["name"]: c for c in meta["circuits"]}
    shots_by_name = {}
    for c in meta["circuits"]:
        it = by_id[str(c["query_id"])]
        arr = extract_shot_indices(it, phys_qubits)
        assert arr is not None, f"Missing shots for {c['name']}"
        shots_by_name[c["name"]] = arr

    # Live readout calibration
    s0 = shots_by_name["cal_00000000"]
    s1 = shots_by_name["cal_11111111"]
    p01 = [float(np.mean((s0 >> (7 - q)) & 1)) for q in range(8)]
    p10 = [float(np.mean(1 - ((s1 >> (7 - q)) & 1))) for q in range(8)]
    print("\n=== Live Empirical Readout Calibration (6,000 shots each) ===")
    for q, pq in enumerate(phys_qubits):
        print(f"  logical {q} ({pq}): p(1|0)={100*p01[q]:.2f}%, p(0|1)={100*p10[q]:.2f}%")

    # Rebuild exact molecular system & prepared state reference
    tads_sys.PRESETS["n2_18_44"] = ("N 0 0 -0.90; N 0 0 0.90", "cc-pvdz", "D2h", 4, 4, None)
    s = tads_sys.build_system("n2_18_44")
    ch, V = s.chart, s.chart.V
    n, k_elec = 4, 2
    dm = V.shape[1]
    order = meta["chain_order"]
    valid, Y = precompute_pair_matrix_for_order(order)
    Y_val = Y[valid]
    K = int(meta["K"])
    S_mix = (math.comb(n, k_elec) ** 2) / (2.0 ** (2 * n))  # 36/256
    Q = 5
    t_crit = float(student_t.ppf(0.975, Q - 1))

    st2 = [b for b in range(16) if bin(b).count("1") == 2]
    ham_mat = np.array([[bin(a ^ b).count("1") for b in st2] for a in st2], dtype=int)
    bits8 = np.array([[(idx >> (7 - q)) & 1 for q in range(8)] for idx in range(256)], dtype=int)
    valid_a = (bits8[:, :4].sum(axis=1) == 2)
    valid_b = (bits8[:, 4:].sum(axis=1) == 2)
    A_anti = (ham_mat == 4).astype(float)
    J6 = np.ones((6, 6)) / 6.0
    P0_8 = J6
    P1_8 = 0.5 * (np.eye(6) - A_anti)
    P2_8 = 0.5 * (np.eye(6) + A_anti) - J6
    kappa_8 = 2.0 * (n - 1.0) / float(n)  # 1.5

    def eigs_two_rail_semi(sa: float, sb: float, g: float, use_jem: bool = True) -> tuple[float, float, float]:
        sac = float(np.clip(sa, 0.15, 1.0))
        sbc = float(np.clip(sb, 0.15, 1.0))
        if use_jem:
            qa = q_from_survival(sac * sac, n, k_elec, q_cap=0.30)
            qb = q_from_survival(sbc * sbc, n, k_elec, q_cap=0.30)
            _, j1a, j2a = johnson_eigenvalues(n, k_elec, qa)
            _, j1b, j2b = johnson_eigenvalues(n, k_elec, qb)
        else:
            j1a = j1b = j2a = j2b = 1.0
        l1a = max(j1a * (sac ** g), 0.10)
        l1b = max(j1b * (sbc ** g), 0.10)
        l2a = max(j2a * (sac ** (kappa_8 * g)), 0.10)
        l2b = max(j2b * (sbc ** (kappa_8 * g)), 0.10)
        return 0.5 * (l1a + l1b), 0.5 * (l2a + l2b), l1a * l1b

    def build_centered_ops_8(R_val: np.ndarray):
        p_dim = R_val.shape[1]
        r_u = R_val.mean(axis=0)
        Rc = (R_val - r_u[None, :]).reshape(6, 6, p_dim)
        Rc_m = Rc.reshape(36, p_dim)
        B1 = (np.einsum("ia,abc,bm->imc", P1_8, Rc, P0_8) + np.einsum("ia,abc,bm->imc", P0_8, Rc, P1_8)).reshape(36, p_dim)
        B2 = (np.einsum("ia,abc,bm->imc", P2_8, Rc, P0_8) + np.einsum("ia,abc,bm->imc", P0_8, Rc, P2_8)).reshape(36, p_dim)
        B11 = np.einsum("ia,abc,bm->imc", P1_8, Rc, P1_8).reshape(36, p_dim)
        Gi = np.linalg.pinv(Rc_m.T @ Rc_m)
        return r_u, ((Gi @ (Rc_m.T @ B1)).T, (Gi @ (Rc_m.T @ B2)).T, (Gi @ (Rc_m.T @ B11)).T)

    def min_eig_DS(z_full: np.ndarray) -> float:
        DS, _ = ch.unpack(ch.x0 + ch.lift @ z_full)
        return float(np.min(np.linalg.eigvalsh(0.5 * (DS + DS.T))))

    def calibrate_adaptive_gamma(A_l, ru_l, Cs_l, r_ho, W_ho, sa_ho, sb_ho, use_jem: bool = True, g_max: float = 0.90):
        def solve_th(g: float) -> np.ndarray:
            H = np.zeros((dm, dm))
            rhs = np.zeros(dm)
            for A, ru, (C1, C2, C11), r, W, sa, sb in zip(A_l, ru_l, Cs_l, r_ho, W_ho, sa_ho, sb_ho):
                l1, l2, l11 = eigs_two_rail_semi(sa, sb, g, use_jem=use_jem)
                L = l1 * C1 + l2 * C2 + l11 * C11
                At = L @ A
                yk = (r - ru) + L @ ru
                WAt = W @ At
                H += At.T @ WAt
                rhs += WAt.T @ yk
            return np.linalg.solve(H, rhs)

        def q_fwd(g: float) -> float:
            th = solve_th(g)
            val = 0.0
            for A, ru, (C1, C2, C11), r, W, sa, sb in zip(A_l, ru_l, Cs_l, r_ho, W_ho, sa_ho, sb_ho):
                l1, l2, l11 = eigs_two_rail_semi(sa, sb, g, use_jem=use_jem)
                L = l1 * C1 + l2 * C2 + l11 * C11
                d = r - (ru + L @ (A @ th - ru))
                val += float(d @ (W @ d))
            return val

        grid = np.linspace(0.0, g_max, 19)
        qvals = [q_fwd(float(x)) for x in grid]
        idx = int(np.argmin(qvals))
        lo, hi = float(grid[max(idx - 1, 0)]), float(grid[min(idx + 1, len(grid) - 1)])
        res = minimize_scalar(q_fwd, bounds=(lo, hi), method="bounded", options={"xatol": 5e-4})
        g_fwd = float(res.x) if res.fun <= qvals[idx] else float(grid[idx])

        def eig_fn(g: float) -> float:
            return min_eig_DS(V @ solve_th(g))

        g_bnd = 0.0
        if eig_fn(0.0) > 0.0:
            g_lo = 0.0
            for gt in np.linspace(0.05, g_max, 18):
                if eig_fn(float(gt)) <= 0.0:
                    g_bnd = float(brentq(eig_fn, g_lo, float(gt), xtol=5e-4))
                    break
                g_lo = float(gt)
            else:
                g_bnd = g_max
        return max(g_fwd, g_bnd), g_fwd, g_bnd

    def johnson_T_inv(q: float) -> np.ndarray:
        if q <= 1e-12:
            return np.eye(len(st2))
        T = (q ** ham_mat) * ((1.0 - q) ** (n - ham_mat))
        return np.linalg.inv(T / T[0].sum())

    def get_arm_items(arm_name: str):
        frames, s_arrs, circs = [], [], []
        c0 = circ_by_name["shared_identity"]
        Ua0 = np.asarray(c0["Ua"], float)
        frames.append(Frame(Ua0, Ua0, True))
        # Take first 3,000 chronological shots of shared_identity for strict equal B/K = 3,000!
        s_arrs.append(shots_by_name["shared_identity"][:3000])
        circs.append(c0)
        for k in range(1, K):
            c = circ_by_name[f"{arm_name}_f{k:02d}"]
            Ua = np.asarray(c["Ua"], float)
            frames.append(Frame(Ua, Ua, True))
            s_arrs.append(shots_by_name[c["name"]][:3000])
            circs.append(c)
        return frames, s_arrs, circs

    # Exact prepared state RDMs from noiseless QCIS statevector simulation (for evaluation ONLY)
    frames_d, _, circs_d = get_arm_items("Derandomize_Dense_Balance")
    acq_ref = Acquisition(ch, Design(frames_d, np.full(K, 1.0 / K), eta=0.0, n_defensive=0), target="uniform")
    As, rs_t = [], []
    for k, (frame, qmat, A, y0, target) in enumerate(acq_ref.items):
        p_id = np.abs(simulate_qcis_sv(circs_d[k]["qcis"], phys_qubits)) ** 2
        As.append(A)
        rs_t.append(p_id[valid] @ ((Y_val - y0[None, :]) @ qmat))
    zeta_true = np.linalg.lstsq(np.vstack(As), np.concatenate(rs_t), rcond=None)[0]
    dm1_true, dm2_true = ch.dm12(V @ zeta_true)

    def energy_comps(z: np.ndarray):
        eh, ef = s.energies(z)
        dm1, dm2 = ch.dm12(z)
        ec = float(s.e_core + np.einsum("pq,pq->", s.h1, dm1) + 0.5 * np.einsum("pqrs,pq,rs->", s.eri, dm1, dm1))
        return eh, ef, ec, ef - ec, dm1, dm2

    eh_t, ef_t, ec_t, eot_t, _, _ = energy_comps(V @ zeta_true)
    project_dqg = build_dqg_projector(s)

    def analyze_arm(arm_name: str, use_all_id: bool = False) -> dict:
        frames, s_arrs, circs = get_arm_items(arm_name)
        if use_all_id:
            s_arrs[0] = shots_by_name["shared_identity"]
        cz_list = [int(c["cz"]) for c in circs]
        acq = Acquisition(ch, Design(frames, np.full(K, 1.0 / K), eta=0.0, n_defensive=0), target="uniform")

        s22_raw = np.zeros((K, Q))
        s22_rem = np.zeros((K, Q))
        sa_rem = np.zeros((K, Q))
        sb_rem = np.zeros((K, Q))
        for k, sk in enumerate(s_arrs):
            nf = split_shots(len(sk), Q, k)
            pos = 0
            for j in range(Q):
                nj = int(nf[j])
                fs = sk[pos : pos + nj]
                pos += nj
                p_emp = np.bincount(fs, minlength=256).astype(float) / nj
                s22_raw[k, j] = float(p_emp[valid].sum())
                pm = invert_ro_unclipped(p_emp, p01, p10)
                s22_rem[k, j] = float(pm[valid].sum())
                sa_rem[k, j] = float(pm[valid_a].sum())
                sb_rem[k, j] = float(pm[valid_b].sum())

        out = {
            "B": int(sum(len(a) for a in s_arrs)),
            "K": K,
            "cz_mean": round(float(np.mean(cz_list)), 2),
            "cz_per_frame": cz_list,
            "surv_raw_per_frame": [round(100.0 * float(x), 2) for x in s22_raw.mean(axis=1)],
            "surv_rem_per_frame": [round(100.0 * float(x), 2) for x in s22_rem.mean(axis=1)],
            "surv_rem_alpha_per_frame": [round(100.0 * float(x), 2) for x in sa_rem.mean(axis=1)],
            "surv_rem_beta_per_frame": [round(100.0 * float(x), 2) for x in sb_rem.mean(axis=1)],
            "mean_surv_raw": round(100.0 * float(s22_raw.mean()), 2),
            "mean_surv_rem": round(100.0 * float(s22_rem.mean()), 2),
            "mean_surv_rem_alpha": round(100.0 * float(sa_rem.mean()), 2),
            "mean_surv_rem_beta": round(100.0 * float(sb_rem.mean()), 2),
            "methods": {},
        }

        # Precompute raw REM moments/covariances & centered block operators for Adaptive J-EM
        A_rem, ru_rem, Cs_rem, nf_rem, m_rem, cov_rem, tgt_rem, n0_rem = [], [], [], [], [], [], [], []
        for k, ((frame, qmat, A, y0, target), sk) in enumerate(zip(acq.items, s_arrs)):
            nf = split_shots(len(sk), Q, k)
            p_dim = qmat.shape[1]
            R_val = (Y_val - y0[None, :]) @ qmat
            ru_k, Cs_k = build_centered_ops_8(R_val)
            m_arr = np.zeros((Q, p_dim))
            c_arr = np.zeros((Q, p_dim, p_dim))
            nf_arr = np.zeros(Q)
            pos = 0
            for j in range(Q):
                nj = int(nf[j])
                fs = sk[pos : pos + nj]
                pos += nj
                pm = invert_ro_unclipped(np.bincount(fs, minlength=256).astype(float) / nj, p01, p10)
                w_v = pm[valid]
                mv = float(w_v.sum())
                pv = w_v / mv if mv > 1e-6 else np.full(36, 1.0 / 36.0)
                w_pos = np.maximum(w_v, 0.0)
                pp = w_pos / w_pos.sum() if w_pos.sum() > 1e-9 else np.full(36, 1.0 / 36.0)
                dR = R_val - (pp @ R_val)[None, :]
                m_arr[j] = pv @ R_val
                c_arr[j] = (dR.T * pp[None, :]) @ dR
                nf_arr[j] = max(nj * max(mv, 0.1), 1.0)
            A_rem.append(A); ru_rem.append(ru_k); Cs_rem.append(Cs_k); nf_rem.append(nf_arr)
            m_rem.append(m_arr); cov_rem.append(c_arr); tgt_rem.append(target); n0_rem.append(acq._default_n0(p_dim))

        # Run Adaptive J-EM (Option A: two-rail J-EM base + self-calibrated in-sector Johnson semigroup, ZERO SDP!)
        for mname, use_jbase in (("Adaptive_JEM", True), ("Adaptive_Semigrp", False)):
            folds = np.zeros((Q, dm))
            gs, gfs, gbs = [], [], []
            for j in range(Q):
                ho = [m for m in range(Q) if m != j]
                W_ho, W_ev, r_ho, sa_ho, sb_ho = [], [], [], [], []
                for idx_k in range(K):
                    nf_k = nf_rem[idx_k]
                    nt = float(sum(nf_k[m] for m in ho))
                    S_ho = sum(nf_k[m] * cov_rem[idx_k][m] for m in ho) / max(nt, 1.0)
                    S_shr = (nt * S_ho + n0_rem[idx_k] * tgt_rem[idx_k]) / (nt + n0_rem[idx_k])
                    S_inv = np.linalg.inv(0.5 * (S_shr + S_shr.T))
                    W_ho.append(nt * S_inv)
                    W_ev.append(float(nf_k[j]) * S_inv)
                    r_ho.append(sum(nf_k[m] * m_rem[idx_k][m] for m in ho) / max(nt, 1.0))
                    sa_ho.append(float(sa_rem[idx_k, ho].mean()))
                    sb_ho.append(float(sb_rem[idx_k, ho].mean()))
                gh, gf, gb = calibrate_adaptive_gamma(A_rem, ru_rem, Cs_rem, r_ho, W_ho, sa_ho, sb_ho, use_jem=use_jbase)
                gs.append(gh); gfs.append(gf); gbs.append(gb)
                H = np.zeros((dm, dm)); rhs = np.zeros(dm)
                for idx_k in range(K):
                    l1, l2, l11 = eigs_two_rail_semi(sa_ho[idx_k], sb_ho[idx_k], gh, use_jem=use_jbase)
                    C1, C2, C11 = Cs_rem[idx_k]
                    L = l1 * C1 + l2 * C2 + l11 * C11
                    At = L @ A_rem[idx_k]
                    yk = (m_rem[idx_k][j] - ru_rem[idx_k]) + L @ ru_rem[idx_k]
                    WAt = W_ev[idx_k] @ At
                    H += At.T @ WAt
                    rhs += WAt.T @ yk
                folds[j] = np.linalg.solve(H, rhs)
            zf = folds.mean(axis=0)
            eh, ef, ec, eot, dm1, dm2 = energy_comps(V @ zf)
            batch_dh, batch_df = [], []
            for j in range(Q):
                eh_j, ef_j, _, _, _, _ = energy_comps(V @ folds[j])
                batch_dh.append(round(1e3 * (eh_j - eh_t), 2))
                batch_df.append(round(1e3 * (ef_j - ef_t), 2))
            loo_h, loo_f = [], []
            for j in range(Q):
                zl = (Q * zf - folds[j]) / (Q - 1)
                hl, fl, _, _, _, _ = energy_comps(V @ zl)
                loo_h.append(hl); loo_f.append(fl)
            se_h = float(np.sqrt((Q - 1) / Q * np.sum((np.array(loo_h) - np.mean(loo_h)) ** 2)))
            se_f = float(np.sqrt((Q - 1) / Q * np.sum((np.array(loo_f) - np.mean(loo_f)) ** 2)))
            out["methods"][mname] = dict(
                E_H=float(eh), E_F=float(ef),
                dE_H=round(1e3 * (eh - eh_t), 2),
                se_H=round(1e3 * se_h, 2),
                ci95_H=round(1e3 * t_crit * se_h, 2),
                dE_F=round(1e3 * (ef - ef_t), 2),
                se_F=round(1e3 * se_f, 2),
                ci95_F=round(1e3 * t_crit * se_f, 2),
                batch_dE_H=batch_dh,
                batch_dE_F=batch_df,
                dE_C=round(1e3 * (ec - ec_t), 2),
                dE_ot=round(1e3 * (eot - eot_t), 2),
                err_D1=round(float(np.linalg.norm(dm1 - dm1_true)), 3),
                err_D2=round(float(np.linalg.norm(dm2 - dm2_true)), 3),
                gamma_hat_mean=round(float(np.mean(gs)), 4),
                gamma_fwd_mean=round(float(np.mean(gfs)), 4),
                gamma_bnd_mean=round(float(np.mean(gbs)), 4),
            )

        for mname in ("Raw_Post", "REM_Post", "J_EM_mean", "J_EM_frame", "SV_frame_DQG", "SV_mean_DQG"):
            recs, A_l, nf_l, c_l, t_l, n0_l = [], [], [], [], [], []
            q_used = []
            for k, ((frame, qmat, A, y0, target), sk) in enumerate(zip(acq.items, s_arrs)):
                nf = split_shots(len(sk), Q, k)
                p_dim = qmat.shape[1]
                R_val = (Y_val - y0[None, :]) @ qmat
                r_u = (np.ones(len(Y_val)) / len(Y_val)) @ R_val
                m_arr = np.zeros((Q, p_dim))
                c_arr = np.zeros((Q, p_dim, p_dim))
                nf_arr = np.zeros(Q)
                pos = 0
                for j in range(Q):
                    nj = int(nf[j])
                    fs = sk[pos : pos + nj]
                    pos += nj
                    p_emp = np.bincount(fs, minlength=256).astype(float) / nj
                    if mname == "Raw_Post":
                        w_v = p_emp[valid]
                        mv = float(w_v.sum())
                        pv = w_v / mv if mv > 1e-6 else np.full(36, 1.0 / 36.0)
                        dR = R_val - (pv @ R_val)[None, :]
                        m_arr[j] = pv @ R_val
                        c_arr[j] = (dR.T * pv[None, :]) @ dR
                        nf_arr[j] = max(nj * max(mv, 0.05), 1.0)
                        continue
                    pm = invert_ro_unclipped(p_emp, p01, p10)
                    w_v = pm[valid]
                    mv = float(w_v.sum())
                    pv = w_v / mv if mv > 1e-6 else np.full(36, 1.0 / 36.0)
                    w_pos = np.maximum(w_v, 0.0)
                    pp = w_pos / w_pos.sum() if w_pos.sum() > 1e-9 else np.full(36, 1.0 / 36.0)
                    dR = R_val - (pp @ R_val)[None, :]
                    cov_j = (dR.T * pp[None, :]) @ dR
                    ho = [m for m in range(Q) if m != j]
                    if mname == "REM_Post":
                        m_arr[j] = pv @ R_val
                        c_arr[j] = cov_j
                    elif mname in ("J_EM_mean", "J_EM_frame"):
                        sv_ho = float(np.mean(s22_rem[:, ho])) if mname == "J_EM_mean" else float(np.mean(s22_rem[k, ho]))
                        qh = q_from_survival(sv_ho, n, k_elec, q_cap=0.30)
                        q_used.append(qh)
                        Tinv = johnson_T_inv(qh)
                        p_corr = (Tinv @ pv.reshape(6, 6) @ Tinv.T).ravel()
                        m_arr[j] = p_corr @ R_val
                        _, l1, l2 = johnson_eigenvalues(n, k_elec, qh)
                        c_arr[j] = cov_j / max(min(l1, l2) ** 4, 0.05)
                    else:
                        sv_ho = float(np.mean(s22_rem[k, ho])) if mname == "SV_frame_DQG" else float(np.mean(s22_rem[:, ho]))
                        alpha = float(np.clip((sv_ho - S_mix) / (max(sv_ho, 1e-6) * (1.0 - S_mix)), 0.15, 1.0))
                        m_arr[j] = r_u + ((pv @ R_val) - r_u) / alpha
                        c_arr[j] = cov_j / (alpha ** 2)
                    nf_arr[j] = max(nj * max(mv, 0.1), 1.0)
                n0 = acq._default_n0(p_dim)
                recs.append(FrameRecord(A, nf_arr, m_arr, c_arr, target, n0))
                A_l.append(A); nf_l.append(nf_arr); c_l.append(c_arr); t_l.append(target); n0_l.append(n0)

            est = cross_fitted_gls(recs)
            use_dqg = mname.endswith("_DQG")
            M_gls = None
            if use_dqg:
                M_sum = np.zeros((dm, dm))
                for A, nf_, cv, tgt, n0 in zip(A_l, nf_l, c_l, t_l, n0_l):
                    for j in range(Q):
                        nt = float(np.sum(nf_)) - float(nf_[j])
                        S_ho = sum(nf_[m] * cv[m] for m in range(Q) if m != j) / max(nt, 1.0)
                        S_shr = (nt * S_ho + n0 * tgt) / (nt + n0)
                        M_sum += float(nf_[j]) * (A.T @ np.linalg.inv(0.5 * (S_shr + S_shr.T)) @ A)
                M_gls = M_sum / Q

            fn = (lambda z: project_dqg(z, M_gls)) if use_dqg else (lambda z: z)
            zf = fn(est.zeta)
            eh, ef, ec, eot, dm1, dm2 = energy_comps(V @ zf)
            loo_h, loo_f = [], []
            for j in range(Q):
                zl = fn((Q * est.zeta - est.folds[j]) / (Q - 1))
                hl, fl, _, _, _, _ = energy_comps(V @ zl)
                loo_h.append(hl); loo_f.append(fl)
            se_h = float(np.sqrt((Q - 1) / Q * np.sum((np.array(loo_h) - np.mean(loo_h)) ** 2)))
            se_f = float(np.sqrt((Q - 1) / Q * np.sum((np.array(loo_f) - np.mean(loo_f)) ** 2)))
            out["methods"][mname] = dict(
                E_H=float(eh), E_F=float(ef),
                dE_H=round(1e3 * (eh - eh_t), 2),
                se_H=round(1e3 * se_h, 2),
                ci95_H=round(1e3 * t_crit * se_h, 2),
                dE_F=round(1e3 * (ef - ef_t), 2),
                se_F=round(1e3 * se_f, 2),
                ci95_F=round(1e3 * t_crit * se_f, 2),
                dE_C=round(1e3 * (ec - ec_t), 2),
                dE_ot=round(1e3 * (eot - eot_t), 2),
                err_D1=round(float(np.linalg.norm(dm1 - dm1_true)), 3),
                err_D2=round(float(np.linalg.norm(dm2 - dm2_true)), 3),
                q_hat_mean=round(float(np.mean(q_used)), 4) if q_used else None,
            )
        return out

    report = dict(
        machine=meta["machine"],
        calibration_time=meta.get("calibration_time"),
        submitted_at=meta.get("submitted_at"),
        phys_qubits=phys_qubits,
        K=K,
        B_arm_eq=33000,
        eH_true=eh_t,
        eF_true=ef_t,
        eC_true=ec_t,
        eOt_true=eot_t,
        live_ro_p01=[round(100.0 * x, 2) for x in p01],
        live_ro_p10=[round(100.0 * x, 2) for x in p10],
        exact_var_mEh2=meta["exact_var_mEh2"],
        arms=dict(
            Derandomize_Dense_Balance_eq33k=analyze_arm("Derandomize_Dense_Balance", use_all_id=False),
            Random_Dense_Balance_eq33k=analyze_arm("Random_Dense_Balance", use_all_id=False),
        ),
    )

    out_path = HW_DIR / "report_tianyan176_dense_n2_8q.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== REAL TIANYAN-176 PURE-DENSE O(4) 8-QUBIT N2 RESULTS (saved to {out_path}) ===")
    for arm, blk in report["arms"].items():
        print(f"\n  [{arm}] B={blk['B']}, CZ={blk['cz_mean']}, surv raw/REM={blk['mean_surv_raw']:.2f}% / {blk['mean_surv_rem']:.2f}%")
        for mn, r in blk["methods"].items():
            print(
                f"    {mn:14s}: dE_H={r['dE_H']:+7.2f}±{r['se_H']:5.2f} | "
                f"dE_F={r['dE_F']:+7.2f}±{r['se_F']:5.2f} | "
                f"dE_C={r['dE_C']:+6.2f} dE_ot={r['dE_ot']:+6.2f} | dD1={r['err_D1']:.3f} dD2={r['err_D2']:.3f}"
            )


if __name__ == "__main__":
    main()
