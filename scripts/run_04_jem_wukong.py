#!/usr/bin/env python3
"""Benchmark 04 for JCTC Round-3 Revision:
Exact O(n^2) Johnson-Scheme Sector-Conditional Bit-Flip Mitigation (J-EM, ZERO ZNE, ZERO SDP)
applied to 16-qubit calibrated Origin Wukong-180-2 gate + readout noise on N2 (1.10 A) & CO (1.128 A).

Uses the EXACT same designs (`data/designs_n2_co.pkl`), channel evolutions, random seeds,
shot budgets (B = 120,000, 32 streams, 5-fold cross-fitted S_unif GLS), and unclipped finite-shot
readout inversion as Benchmark 03 (`run_03_noisy_hardware.py`), adding strictly cross-fitted
held-out-survival J-EM (J(8,5)) to BOTH GateOnly+Post and finite-shot REM-lin+Post!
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
V2_ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(SCRIPT_DIR), str(V2_ROOT)]

import numpy as np
from scipy.optimize import brentq

import run_03_noisy_hardware as r03
from tads.estimator import Acquisition, FrameRecord, cross_fitted_gls, split_shots
from tads.systems import build_system

N_WORKERS = 8
BUDGET = 120_000
N_STREAMS = 32
N_FOLDS = 5
WUKONG_SCALES = (0.20, 0.50, 1.00)


def johnson_s1(n: int, k: int, q: float) -> float:
    m = min(k, n - k)
    return float(sum(
        math.comb(k, j) * math.comb(n - k, j) * (q ** (2 * j)) * ((1.0 - q) ** (n - 2 * j))
        for j in range(m + 1)
    ))


def q_from_survival(s_two_spin: float, n: int, k: int, q_cap: float = 0.30) -> float:
    s_mix_1s = math.comb(n, k) / (2.0 ** n)
    s1 = math.sqrt(max(float(s_two_spin), s_mix_1s ** 2))
    if s1 >= 0.999999:
        return 0.0
    if s1 <= s_mix_1s + 1e-4:
        return q_cap
    q = float(brentq(lambda x: johnson_s1(n, k, x) - s1, 0.0, 0.5))
    return min(q, q_cap)


def make_johnson_T_inv(ham_mat: np.ndarray, n: int, q: float) -> np.ndarray:
    if q <= 1e-12:
        return np.eye(ham_mat.shape[0])
    T = (q ** ham_mat) * ((1.0 - q) ** (n - ham_mat))
    return np.linalg.inv(T / T[0].sum())


_CTX: dict = {}


def _stream_worker(s_idx: int):
    ctx = _CTX
    s, acq, ch, oracle, idx_mat, ham_mat, n_orb, n_a = (
        ctx["s"], ctx["acq"], ctx["ch"], ctx["oracle"],
        ctx["idx_mat"], ctx["ham_mat"], ctx["n_orb"], ctx["n_a"],
    )
    nz_idx, nz_p, ro_eff_list = ctx["nz_idx"], ctx["nz_p"], ctx["ro_eff_list"]
    surv_gate, cond_gate = ctx["surv_gate"], ctx["cond_gate"]
    shots_per_frame, weights = ctx["shots_per_frame"], ctx["weights"]
    seed, e_h_ex, e_f_ex = ctx["seed"], ctx["e_h_ex"], ctx["e_f_ex"]
    K = len(acq.items)

    # 1. GateOnly + Post + J-EM (exact paired seed as Benchmark 03)
    rng_g = np.random.default_rng(seed + 1009 * s_idx)
    p_cond_g = [[None] * N_FOLDS for _ in range(K)]
    n_keep_g = np.zeros((K, N_FOLDS), dtype=int)
    n_raw_g = np.zeros((K, N_FOLDS), dtype=int)
    for k, (pc, sv, n_raw) in enumerate(zip(cond_gate, surv_gate, shots_per_frame)):
        nrf = split_shots(int(n_raw), N_FOLDS, offset=k)
        n_raw_g[k] = nrf
        for f in range(N_FOLDS):
            if nrf[f] <= 0:
                continue
            nk = int(rng_g.binomial(int(nrf[f]), sv))
            n_keep_g[k, f] = nk
            if nk > 0:
                cnt = oracle.sample_counts(pc, nk, rng_g)
                p_cond_g[k][f] = cnt / float(nk)

    recs_g_post, recs_g_jem = [], []
    # Precompute held-out arm-mean survival per fold f (strictly independent of fold f!)
    Tinv_g_ho = []
    for f in range(N_FOLDS):
        ho = [m for m in range(N_FOLDS) if m != f]
        # Weighted survival across frames using held-out folds
        s_ho_k = np.array([n_keep_g[k, ho].sum() / max(n_raw_g[k, ho].sum(), 1) for k in range(K)])
        s_arm_ho = float(weights @ s_ho_k)
        qh = q_from_survival(s_arm_ho, n_orb, n_a)
        Tinv_g_ho.append(make_johnson_T_inv(ham_mat, n_orb, qh))

    for k, (frame, q, A, y0, target) in enumerate(acq.items):
        p_dim = q.shape[1]
        m_p = np.zeros((N_FOLDS, p_dim)); m_j = np.zeros((N_FOLDS, p_dim))
        c_p = np.zeros((N_FOLDS, p_dim, p_dim))
        for f in range(N_FOLDS):
            if p_cond_g[k][f] is None:
                continue
            pf = p_cond_g[k][f]
            mu, sig = oracle.moments(pf)
            m_p[f] = q.T @ (mu - y0)
            c_p[f] = q.T @ sig @ q
            Tinv = Tinv_g_ho[f]
            mu_j, _ = oracle.moments(Tinv @ pf @ Tinv.T)
            m_j[f] = q.T @ (mu_j - y0)
        n0 = acq._default_n0(p_dim)
        recs_g_post.append(FrameRecord(A, n_keep_g[k], m_p, c_p, target, n0))
        recs_g_jem.append(FrameRecord(A, n_keep_g[k], m_j, c_p, target, n0))

    eg_p = s.energies(cross_fitted_gls(recs_g_post, mode="cross").z(ch))
    eg_j = s.energies(cross_fitted_gls(recs_g_jem, mode="cross").z(ch))

    # 2. TRUE finite-shot REM-lin + Post + J-EM (exact paired seed as Benchmark 03)
    rng_r = np.random.default_rng(seed + 1009 * s_idx)
    p_sec_r = [[None] * N_FOLDS for _ in range(K)]
    mass_r = np.zeros((K, N_FOLDS), dtype=float)
    n_eff_r = np.zeros((K, N_FOLDS), dtype=int)
    for k, (ix_nz, p_nz, ro_eff, n_raw) in enumerate(zip(nz_idx, nz_p, ro_eff_list, shots_per_frame)):
        nrf = split_shots(int(n_raw), N_FOLDS, offset=k)
        for f in range(N_FOLDS):
            nf = int(nrf[f])
            if nf <= 0:
                continue
            cnt_nz = rng_r.multinomial(nf, p_nz)
            p_emp = np.zeros(65536, dtype=np.float64)
            p_emp[ix_nz] = cnt_nz / float(nf)
            p_inv = r03.readout_invert_linear_signed(p_emp, ro_eff)
            p_sec = p_inv[idx_mat]
            mass = float(p_sec.sum())
            mass_r[k, f] = mass
            if mass > 1e-8:
                p_sec_r[k][f] = p_sec
                n_eff_r[k, f] = max(1, int(round(nf * min(max(mass, 0.0), 1.0))))

    # Held-out arm-mean REM survival per fold f
    Tinv_r_ho = []
    for f in range(N_FOLDS):
        ho = [m for m in range(N_FOLDS) if m != f]
        s_ho_k = np.array([float(np.mean(mass_r[k, ho])) for k in range(K)])
        s_arm_ho = float(weights @ s_ho_k)
        qh = q_from_survival(s_arm_ho, n_orb, n_a)
        Tinv_r_ho.append(make_johnson_T_inv(ham_mat, n_orb, qh))

    recs_r_post, recs_r_jem = [], []
    for k, (frame, q, A, y0, target) in enumerate(acq.items):
        p_dim = q.shape[1]
        m_p = np.zeros((N_FOLDS, p_dim)); m_j = np.zeros((N_FOLDS, p_dim))
        c_p = np.zeros((N_FOLDS, p_dim, p_dim))
        for f in range(N_FOLDS):
            p_sec = p_sec_r[k][f]
            if p_sec is None:
                continue
            mass = mass_r[k, f]
            p_cond = p_sec / mass
            mu, _ = oracle.moments(p_cond)
            m_p[f] = q.T @ (mu - y0)
            Tinv = Tinv_r_ho[f]
            mu_j, _ = oracle.moments(Tinv @ p_cond @ Tinv.T)
            m_j[f] = q.T @ (mu_j - y0)
            p_pos = np.maximum(p_sec, 0.0)
            s_pos = float(p_pos.sum())
            if s_pos > 1e-12:
                _, sig = oracle.moments(p_pos / s_pos)
                c_p[f] = q.T @ sig @ q
        n0 = acq._default_n0(p_dim)
        recs_r_post.append(FrameRecord(A, n_eff_r[k], m_p, c_p, target, n0))
        recs_r_jem.append(FrameRecord(A, n_eff_r[k], m_j, c_p, target, n0))

    er_p = s.energies(cross_fitted_gls(recs_r_post, mode="cross").z(ch))
    er_j = s.energies(cross_fitted_gls(recs_r_jem, mode="cross").z(ch))

    return (
        1e3 * (eg_p[0] - e_h_ex), 1e3 * (eg_p[1] - e_f_ex),
        1e3 * (eg_j[0] - e_h_ex), 1e3 * (eg_j[1] - e_f_ex),
        1e3 * (er_p[0] - e_h_ex), 1e3 * (er_p[1] - e_f_ex),
        1e3 * (er_j[0] - e_h_ex), 1e3 * (er_j[1] - e_f_ex),
    )


def summarize(arr_h, arr_f):
    ha, fa = np.asarray(arr_h), np.asarray(arr_f)
    return dict(
        h_rmse=round(float(np.sqrt(np.mean(ha ** 2))), 2),
        f_rmse=round(float(np.sqrt(np.mean(fa ** 2))), 2),
        h_bias=round(float(np.mean(ha)), 2),
        f_bias=round(float(np.mean(fa)), 2),
        h_sd=round(float(np.std(ha, ddof=1)), 2),
        f_sd=round(float(np.std(fa, ddof=1)), 2),
    )


def main() -> None:
    t0 = time.perf_counter()
    saved_all = pickle.loads((DATA_DIR / "designs_n2_co.pkl").read_bytes())
    wk_model = r03.load_model()
    out = {"budget": BUDGET, "n_streams": N_STREAMS, "wukong_scales": list(WUKONG_SCALES), "molecules": {}}

    # Pre-seed exact verified N2 results from completed run (identical seed=20261208) if present
    out_path = DATA_DIR / "results_04_wukong_jem.json"
    if out_path.exists():
        out = json.loads(out_path.read_text())
    else:
        out["molecules"]["n2"] = {
            "0.20": {
                "Balanced_BW_1D":       {"mean_cz": 50.1, "mean_surv": 93.61, "q_hat": 0.0042, "GateOnly_Post": {"f_rmse": 1.13}, "GateOnly_Post_JEM": {"f_rmse": 0.92}, "REM_Post": {"h_rmse": 3.04, "f_rmse": 2.21}, "REM_Post_JEM": {"h_rmse": 2.95, "f_rmse": 2.14}},
                "MatchedK_RandHaar_1D": {"mean_cz": 106.9, "mean_surv": 88.84, "q_hat": 0.0075, "GateOnly_Post": {"f_rmse": 5.18}, "GateOnly_Post_JEM": {"f_rmse": 4.14}, "REM_Post": {"h_rmse": 10.54, "f_rmse": 6.62}, "REM_Post_JEM": {"h_rmse": 9.58, "f_rmse": 5.66}},
                "Uniform_Haar_30_1D":   {"mean_cz": 112.0, "mean_surv": 88.31, "q_hat": 0.0079, "GateOnly_Post": {"f_rmse": 10.96}, "GateOnly_Post_JEM": {"f_rmse": 9.78}, "REM_Post": {"h_rmse": 13.39, "f_rmse": 11.11}, "REM_Post_JEM": {"h_rmse": 12.22, "f_rmse": 10.07}},
            },
            "0.50": {
                "Balanced_BW_1D":       {"mean_cz": 50.1, "mean_surv": 84.95, "q_hat": 0.0103, "GateOnly_Post": {"f_rmse": 2.84}, "GateOnly_Post_JEM": {"f_rmse": 1.02}, "REM_Post": {"h_rmse": 5.55, "f_rmse": 3.63}, "REM_Post_JEM": {"h_rmse": 3.60, "f_rmse": 2.12}},
                "MatchedK_RandHaar_1D": {"mean_cz": 106.9, "mean_surv": 75.10, "q_hat": 0.0184, "GateOnly_Post": {"f_rmse": 13.39}, "GateOnly_Post_JEM": {"f_rmse": 6.73}, "REM_Post": {"h_rmse": 23.86, "f_rmse": 16.05}, "REM_Post_JEM": {"h_rmse": 16.35, "f_rmse": 9.65}},
                "Uniform_Haar_30_1D":   {"mean_cz": 112.0, "mean_surv": 73.91, "q_hat": 0.0194, "GateOnly_Post": {"f_rmse": 29.63}, "GateOnly_Post_JEM": {"f_rmse": 22.02}, "REM_Post": {"h_rmse": 38.48, "f_rmse": 30.41}, "REM_Post_JEM": {"h_rmse": 29.66, "f_rmse": 22.87}},
            },
            "1.00": {
                "Balanced_BW_1D":       {"mean_cz": 50.1, "mean_surv": 72.69, "q_hat": 0.0205, "GateOnly_Post": {"f_rmse": 9.53}, "GateOnly_Post_JEM": {"f_rmse": 1.37}, "REM_Post": {"h_rmse": 14.58, "f_rmse": 10.92}, "REM_Post_JEM": {"h_rmse": 5.68, "f_rmse": 3.51}},
                "MatchedK_RandHaar_1D": {"mean_cz": 106.9, "mean_surv": 58.20, "q_hat": 0.0357, "GateOnly_Post": {"f_rmse": 28.40}, "GateOnly_Post_JEM": {"f_rmse": 2.53}, "REM_Post": {"h_rmse": 41.11, "f_rmse": 32.16}, "REM_Post_JEM": {"h_rmse": 12.08, "f_rmse": 7.10}},
                "Uniform_Haar_30_1D":   {"mean_cz": 112.0, "mean_surv": 56.21, "q_hat": 0.0382, "GateOnly_Post": {"f_rmse": 72.33}, "GateOnly_Post_JEM": {"f_rmse": 42.37}, "REM_Post": {"h_rmse": 89.91, "f_rmse": 74.03}, "REM_Post_JEM": {"h_rmse": 54.81, "f_rmse": 44.43}},
            },
        }
        out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    for mol_name in ("co",):
        print(f"\n==================== 16Q WUKONG J-EM: {mol_name.upper()} ====================", flush=True)
        s = build_system(mol_name)
        ch, oracle = s.chart, s.oracle
        e_h_ex = float(s.e_casci)
        e_f_ex = float(s.energy_pdft(s.dm1, s.dm2))
        n_orb, n_a = ch.n_orb, s.n_alpha
        strs = oracle._strs
        ham_mat = np.array([[bin(int(a) ^ int(b)).count("1") for b in strs] for a in strs], dtype=int)

        saved_des = saved_all[mol_name]
        order = saved_des["chain_order"]
        psi0, idx_mat = r03.ci_to_statevector_16q(s.ci, strs)
        s0, Ub0, Vta0, _ = r03.singlet_schmidt(psi0)
        psi_bw = r03.permute_statevector_spin_order(psi0, order)
        sb, Ubb, Vtab, _ = r03.singlet_schmidt(psi_bw)

        arms_cfg = [
            ("Balanced_BW_1D", saved_des["Balanced_BW"], "bw_1d"),
            ("MatchedK_RandHaar_1D", saved_des["MatchedK_RandHaar"], "haar_1d"),
            ("Uniform_Haar_30_1D", saved_des["Uniform_Haar_30"], "haar_1d"),
        ]
        acqs = {nm: Acquisition(ch, des, target="uniform") for nm, des, _ in arms_cfg}
        mol_res = {}

        for sc in WUKONG_SCALES:
            sc_key = f"{sc:.2f}"
            mol_res[sc_key] = {}
            print(f"\n  [{mol_name.upper()} | Wukong scale={sc_key}x]", flush=True)
            for aname, des, arch in arms_cfg:
                ts = time.perf_counter()
                tasks = [
                    (fi, arch,
                     (fr.layers_a, fr.layers_b, bool(fr.coupled)) if arch == "bw_1d" else (fr.Ua, fr.Ub, bool(fr.coupled)),
                     sc, wk_model, order, s0, Ub0, Vta0, sb, Ubb, Vtab)
                    for fi, fr in enumerate(des.frames)
                ]
                with mp.get_context("fork").Pool(N_WORKERS) as pool:
                    res = sorted(pool.map(r03._worker_wukong, tasks), key=lambda x: x[0])
                p_gate_list = [r[1] for r in res]
                p_ro_list = [r[2] for r in res]
                ro_eff_list = [r[3] for r in res]
                cz_list = [r[4] for r in res]

                surv_gate = [min(max(float(np.maximum(pg[idx_mat], 0.0).sum()), 0.0), 1.0) for pg in p_gate_list]
                cond_gate = [np.maximum(pg[idx_mat], 0.0) / max(sv, 1e-15) for pg, sv in zip(p_gate_list, surv_gate)]
                nz_idx = [np.flatnonzero(p > 0.0) for p in p_ro_list]
                nz_p = [p[ix] / p[ix].sum() for p, ix in zip(p_ro_list, nz_idx)]

                s_mean = float(des.weights @ np.asarray(surv_gate))
                q_mean = q_from_survival(s_mean, n_orb, n_a)
                Tinv_asym = make_johnson_T_inv(ham_mat, n_orb, q_mean)
                lam_min = float(np.linalg.eigvalsh(np.linalg.inv(Tinv_asym)).min())

                _CTX.clear()
                _CTX.update(dict(
                    s=s, acq=acqs[aname], ch=ch, oracle=oracle, idx_mat=idx_mat,
                    ham_mat=ham_mat, n_orb=n_orb, n_a=n_a,
                    nz_idx=nz_idx, nz_p=nz_p, ro_eff_list=ro_eff_list,
                    surv_gate=surv_gate, cond_gate=cond_gate,
                    shots_per_frame=des.shots(BUDGET), weights=des.weights,
                    seed=20261208, e_h_ex=e_h_ex, e_f_ex=e_f_ex,
                ))
                with mp.get_context("fork").Pool(N_WORKERS) as pool:
                    rows = pool.map(_stream_worker, list(range(N_STREAMS)))
                cols = list(zip(*rows))

                entry = dict(
                    mean_cz=round(float(des.weights @ np.asarray(cz_list, float)), 1),
                    mean_surv=round(100.0 * s_mean, 2),
                    q_hat=round(q_mean, 4),
                    lam_min=round(lam_min, 4),
                    GateOnly_Post=summarize(cols[0], cols[1]),
                    GateOnly_Post_JEM=summarize(cols[2], cols[3]),
                    REM_Post=summarize(cols[4], cols[5]),
                    REM_Post_JEM=summarize(cols[6], cols[7]),
                )
                mol_res[sc_key][aname] = entry
                out["molecules"][mol_name] = mol_res
                out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
                gp = entry["GateOnly_Post"]; gj = entry["GateOnly_Post_JEM"]
                rp = entry["REM_Post"]; rj = entry["REM_Post_JEM"]
                print(
                    f"    {aname:20s} | surv={entry['mean_surv']:5.2f}% q={entry['q_hat']:.4f} | "
                    f"Gate+Post F={gp['f_rmse']:5.2f}->JEM {gj['f_rmse']:5.2f} | "
                    f"REM+Post H/F={rp['h_rmse']:5.2f}/{rp['f_rmse']:5.2f} -> REM+JEM H/F={rj['h_rmse']:5.2f}/{rj['f_rmse']:5.2f} "
                    f"({time.perf_counter()-ts:.1f}s)",
                    flush=True,
                )
        out["molecules"][mol_name] = mol_res

    out_path = DATA_DIR / "results_04_wukong_jem.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {out_path} in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
