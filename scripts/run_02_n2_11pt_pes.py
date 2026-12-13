#!/usr/bin/env python3
"""Benchmark 02 for JCTC Round-3 Revision:
Full 11-Point N2 Triple-Bond Dissociation PES (0.80 -> 2.50 A) under the unified new scheme:
  - Strictly polynomial Separated-Pair (SP) reference (max_structures=0)
  - 100% pure half-depth brick-wall circuits (L=4, 0 Haar defensive frames, 0 FSWAPs)
  - 2-RDM-regularized energy objective (kappa=0.005, 2% backward pruning)
  - Prior-free 5-fold cross-fitted GLS (S_unif, n0=5p) applied identically to ALL arms:
      1. Balanced_BW
      2. PDFT_only_BW
      3. MatchedK_RandHaar ([I] + (K-1) dense Haar, 112 CZ)
      4. Uniform_Haar_1000 (1000 dense Haar, asymptotic shadow baseline)

Reports for all 11 bond lengths (B=120,000 shots, 32 independent streams):
  - Pointwise RMSE & bias for E_H and E_F (+ exact GLS bounds & SP reference errors)
  - Relative energies Delta E(R) = E(R) - E(1.10 A) pointwise RMSE & bias (R1 Major 3)
  - Dissociation energy D_e = E(2.50 A) - E(1.10 A) RMSE & bias
  - Per-stream Non-Parallelity Error (NPE = max_R err - min_R err) distribution (R1 Major 3)
  - 95% Student-t4 coverage across all 11 x 32 = 352 realizations.
  - Saves synthesized Balanced_BW designs for all 11 geometries -> data/designs_n2_pes.pkl
    so Benchmark 03 can also run the 11-point Wukong noisy PES scan directly!
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import importlib.util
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
DATA_DIR.mkdir(exist_ok=True)
V2_ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [
    str(SCRIPT_DIR),
    str(V2_ROOT),
    str(V2_ROOT / "r2_support"),
    str(V2_ROOT / "r2_support"),
]

import numpy as np
from scipy.stats import t as student_t

from tads.design import Design, DesignModel, haar_design, task_variances
from tads.estimator import Acquisition, cross_fitted_gls
from tads.frames import Frame, HaarFamily, LayeredFamily, frame_gate_count
from tads.reference import perfect_pairing_reference
from tads.systems import build_system

import pure_bw_solver as solver
assert solver.N_JOBS == 8

BONDS = (0.80, 0.90, 1.00, 1.10, 1.25, 1.45, 1.60, 1.80, 2.00, 2.20, 2.50)
BUDGET = 120_000
N_STREAMS = 32
KAPPA = 0.005


def make_balanced_W(tasks_ref, V, kappa=KAPPA):
    dm = V.shape[1]
    h_m = tasks_ref[0] @ V
    g_m = tasks_ref[1] @ V
    hn = h_m / np.linalg.norm(h_m)
    gn = g_m / np.linalg.norm(g_m)
    return np.column_stack([hn, gn]), kappa * 2.0 / dm


def make_pdft_W(tasks_ref, V, kappa=KAPPA):
    dm = V.shape[1]
    g_m = tasks_ref[1] @ V
    return g_m[:, None], kappa * float(g_m @ g_m) / dm


_EVAL_CTX = {}


def _eval_one_stream(args):
    seed_i, budget = args
    s, acq, ch, V, h_meas, e_h_ex, e_f_ex, t_crit = (
        _EVAL_CTX["s"], _EVAL_CTX["acq"], _EVAL_CTX["ch"], _EVAL_CTX["V"],
        _EVAL_CTX["h_meas"], _EVAL_CTX["e_h_ex"], _EVAL_CTX["e_f_ex"], _EVAL_CTX["t_crit"]
    )
    rng = np.random.default_rng(seed_i)
    est = cross_fitted_gls(acq.simulate(s.oracle, budget, rng))
    eh, ef = s.energies(est.z(ch))
    _, se_h = est.linear(h_meas)
    _, ef_jk, se_f = est.jackknife(lambda zeta: s.energies(V @ zeta)[1])
    dh, df, dfj = 1e3 * (eh - e_h_ex), 1e3 * (ef - e_f_ex), 1e3 * (ef_jk - e_f_ex)
    return dh, df, dfj, 1e3 * se_h, 1e3 * se_f, abs(dh) <= t_crit * 1e3 * se_h, abs(dfj) <= t_crit * 1e3 * se_f


def eval_arm(s, des, tasks_ex, order, seed):
    ch, V = s.chart, s.chart.V
    h_meas = tasks_ex[0] @ V
    e_h_ex = float(s.e_casci)
    e_f_ex = float(s.energy_pdft(s.dm1, s.dm2))
    cz = np.array([frame_gate_count(f, s.n_orb, order)["cz_linear"] for f in des.frames], dtype=float)
    bnd = 1e3 * np.sqrt(task_variances(ch, des.frames, des.weights, s.oracle, tasks_ex) / BUDGET)
    acq = Acquisition(ch, des, target="uniform")
    t_crit = float(student_t.ppf(0.975, 4))

    # Precompute oracle probabilities once before forking!
    acq._probabilities[id(s.oracle)] = [s.oracle.probabilities(f.Ua, f.Ub) for f, *_ in acq.items]
    _EVAL_CTX.update(dict(s=s, acq=acq, ch=ch, V=V, h_meas=h_meas, e_h_ex=e_h_ex, e_f_ex=e_f_ex, t_crit=t_crit))
    jobs = [(seed + 1009 * i, BUDGET) for i in range(N_STREAMS)]
    if len(des.frames) >= 100:
        with mp.get_context("fork").Pool(solver.N_JOBS) as pool:
            rows = pool.map(_eval_one_stream, jobs)
    else:
        rows = [_eval_one_stream(j) for j in jobs]
    h_errs, f_errs, f_jk_errs, bar_h, bar_f, cov_h, cov_f = map(list, zip(*rows))

    ha, fa = np.array(h_errs), np.array(f_errs)
    return dict(
        K=len(des.frames),
        cz_mean=float(des.weights @ cz),
        cz_max=int(cz.max()),
        bound_H=float(bnd[0]),
        bound_F=float(bnd[1]),
        h_rmse=float(np.sqrt(np.mean(ha ** 2))),
        f_rmse=float(np.sqrt(np.mean(fa ** 2))),
        h_bias=float(np.mean(ha)),
        f_bias=float(np.mean(fa)),
        h_bias_se=float(np.std(ha, ddof=1) / math.sqrt(N_STREAMS)),
        f_bias_se=float(np.std(fa, ddof=1) / math.sqrt(N_STREAMS)),
        mean_se_H=float(np.mean(bar_h)),
        mean_se_F=float(np.mean(bar_f)),
        cov95_H=float(np.mean(cov_h)),
        cov95_F=float(np.mean(cov_f)),
        h_streams=[float(x) for x in ha],
        f_streams=[float(x) for x in fa],
    )


def main():
    t0 = time.time()
    print("=== BENCHMARK 02: 11-POINT N2 PES (NEW PURE HALF-DEPTH BW, S_unif, 120k, 32 streams) ===", flush=True)
    geoms = {}
    pes_designs = {}
    for idx, bond in enumerate(BONDS):
        tg = time.time()
        tag = f"n2_r{int(round(bond * 100)):03d}"
        s = build_system("n2", bond_length=bond, orbitals="rhf", otxc="ftPBE", grid_level=1)
        ch, V = s.chart, s.chart.V
        t_sp0 = time.perf_counter()
        ref = perfect_pairing_reference(s.h1, s.eri, s.n_alpha, s.e_core, max_structures=0)
        t_sp_ms = 1e3 * (time.perf_counter() - t_sp0)

        e_h_ex = float(s.e_casci)
        e_f_ex = float(s.energy_pdft(s.dm1, s.dm2))
        e_h_ref = float(ref.energy)
        e_f_ref = float(s.energy_pdft(ref.dm1, ref.dm2))

        tasks_ref = np.vstack([s.h_vec, s.gradient_pdft(ref.dm1, ref.dm2)])
        tasks_ex = np.vstack([s.h_vec, s.gradient_pdft(s.dm1, s.dm2)])
        g_ref, g_ex = tasks_ref[1] @ V, tasks_ex[1] @ V
        cos_g = float(g_ref @ g_ex / (np.linalg.norm(g_ref) * np.linalg.norm(g_ex)))

        mdl = DesignModel(ch, ref, None, tasks_ref, eps=0.05)
        order = ref.chain_order(s.n_orb)
        fam_bw = LayeredFamily.brickwall(s.n_orb, order)
        fam_hr = HaarFamily(s.n_orb, order)

        cfg_small = dict(delta=0.06, max_iter=35, n_init=24, n_rand=192, n_ref=6,
                         steps=(math.pi / 4, math.pi / 8, math.pi / 16, math.pi / 32, math.pi / 64), use_stage2=True)
        U_bal, a_bal = make_balanced_W(tasks_ref, V)
        des_bal = solver.synthesize_pure_bw(mdl, fam_bw, U_bal, a_bal, seed=0, **cfg_small)

        U_pdft, a_pdft = make_pdft_W(tasks_ref, V)
        des_pdft = solver.synthesize_pure_bw(mdl, fam_bw, U_pdft, a_pdft, seed=0, **cfg_small)

        K_bal = len(des_bal.frames)
        # Median-seed Matched-K RandHaar ([I] + K-1 Haar) out of 5 seeds
        rh_cands = []
        for sd in range(5):
            rng_h = np.random.default_rng(5000 + 100 * idx + sd)
            fr = [Frame(np.eye(s.n_orb), np.eye(s.n_orb), True)] + [fam_hr.sample(rng_h) for _ in range(K_bal - 1)]
            d = Design(fr, np.full(K_bal, 1.0 / K_bal), eta=0.0, n_defensive=0)
            vf = float(1e6 * task_variances(ch, d.frames, d.weights, s.oracle, tasks_ex)[1] / BUDGET)
            rh_cands.append((vf, d))
        rh_cands.sort(key=lambda x: x[0])
        des_rh = rh_cands[2][1]
        des_h1000 = haar_design(s.n_orb, 1000, seed=0, coupled=True)

        seed_g = 20261208 + int(round(bond * 1000))
        arms = {
            "Balanced_BW": eval_arm(s, des_bal, tasks_ex, order, seed_g + 1),
            "PDFT_only_BW": eval_arm(s, des_pdft, tasks_ex, order, seed_g + 2),
            "MatchedK_RandHaar": eval_arm(s, des_rh, tasks_ex, order, seed_g + 3),
            "Uniform_Haar_1000": eval_arm(s, des_h1000, tasks_ex, order, seed_g + 4),
        }
        pes_designs[tag] = dict(bond=bond, chain_order=list(order), Balanced_BW=des_bal, Uniform_Haar_30=haar_design(s.n_orb, 30, seed=0, coupled=True))

        geoms[tag] = dict(
            tag=tag,
            bond_angstrom=bond,
            e_h_exact_ha=e_h_ex,
            e_f_exact_ha=e_f_ex,
            e_h_ref_ha=e_h_ref,
            e_f_ref_ha=e_f_ref,
            ref_err_mEh=dict(H=1e3 * (e_h_ref - e_h_ex), F=1e3 * (e_f_ref - e_f_ex)),
            cos_g_sp=cos_g,
            sp_ms=round(t_sp_ms, 2),
            synth_bal_s=round(des_bal.seconds, 1),
            eff_bound_bal=float(des_bal.efficiency_bound),
            total_s=round(time.time() - tg, 1),
            arms=arms,
        )
        ba, pa, ha = arms["Balanced_BW"], arms["PDFT_only_BW"], arms["Uniform_Haar_1000"]
        print(
            f"  [R={bond:4.2f}A] K={ba['K']:2d} CZ={ba['cz_mean']:4.1f} | "
            f"Bal H/F={ba['h_rmse']:4.2f}/{ba['f_rmse']:4.2f} (bnd {ba['bound_H']:4.2f}/{ba['bound_F']:4.2f}) | "
            f"PDFT F={pa['f_rmse']:4.2f} | Haar1000 H/F={ha['h_rmse']:5.2f}/{ha['f_rmse']:4.2f} | "
            f"SP err H/F={1e3*(e_h_ref-e_h_ex):+6.1f}/{1e3*(e_f_ref-e_f_ex):+5.1f} | {geoms[tag]['total_s']:.0f}s",
            flush=True,
        )

    # Scan-wide pooled RMSE, Relative energies E(R)-E(1.10), D_e, per-stream NPE
    ordered = [f"n2_r{int(round(b * 100)):03d}" for b in BONDS]
    idx_eq = BONDS.index(1.10)   # 3
    idx_far = BONDS.index(2.50)  # 10
    summary = {}
    for arm_name in ("Balanced_BW", "PDFT_only_BW", "MatchedK_RandHaar", "Uniform_Haar_1000"):
        H_mat = np.array([geoms[t]["arms"][arm_name]["h_streams"] for t in ordered])  # (11, 32)
        F_mat = np.array([geoms[t]["arms"][arm_name]["f_streams"] for t in ordered])  # (11, 32)
        bH = np.array([geoms[t]["arms"][arm_name]["bound_H"] for t in ordered])
        bF = np.array([geoms[t]["arms"][arm_name]["bound_F"] for t in ordered])
        # Relative errors Delta E(R) - Delta E(1.10 A)
        H_rel = H_mat - H_mat[idx_eq : idx_eq + 1, :]
        F_rel = F_mat - F_mat[idx_eq : idx_eq + 1, :]
        # Per-stream NPE
        npe_H = np.max(H_mat, axis=0) - np.min(H_mat, axis=0)
        npe_F = np.max(F_mat, axis=0) - np.min(F_mat, axis=0)
        # D_e = E(2.50) - E(1.10)
        de_H = H_mat[idx_far] - H_mat[idx_eq]
        de_F = F_mat[idx_far] - F_mat[idx_eq]

        rel_per_R = {}
        for i_b, b in enumerate(BONDS):
            rel_per_R[f"{b:.2f}"] = dict(
                H_rel_rmse=float(np.sqrt(np.mean(H_rel[i_b] ** 2))),
                H_rel_bias=float(np.mean(H_rel[i_b])),
                F_rel_rmse=float(np.sqrt(np.mean(F_rel[i_b] ** 2))),
                F_rel_bias=float(np.mean(F_rel[i_b])),
            )

        summary[arm_name] = dict(
            pooled_H_rmse=float(np.sqrt(np.mean(H_mat ** 2))),
            pooled_F_rmse=float(np.sqrt(np.mean(F_mat ** 2))),
            pooled_H_bound=float(np.sqrt(np.mean(bH ** 2))),
            pooled_F_bound=float(np.sqrt(np.mean(bF ** 2))),
            max_pointwise_H_rmse=float(max(geoms[t]["arms"][arm_name]["h_rmse"] for t in ordered)),
            max_pointwise_F_rmse=float(max(geoms[t]["arms"][arm_name]["f_rmse"] for t in ordered)),
            pooled_rel_H_rmse=float(np.sqrt(np.mean(np.delete(H_rel, idx_eq, axis=0) ** 2))),
            pooled_rel_F_rmse=float(np.sqrt(np.mean(np.delete(F_rel, idx_eq, axis=0) ** 2))),
            mean_NPE_H=float(np.mean(npe_H)),
            median_NPE_H=float(np.median(npe_H)),
            sd_NPE_H=float(np.std(npe_H, ddof=1)),
            mean_NPE_F=float(np.mean(npe_F)),
            median_NPE_F=float(np.median(npe_F)),
            sd_NPE_F=float(np.std(npe_F, ddof=1)),
            npe_H_streams=[float(x) for x in npe_H],
            npe_F_streams=[float(x) for x in npe_F],
            De_H_rmse=float(np.sqrt(np.mean(de_H ** 2))),
            De_H_bias=float(np.mean(de_H)),
            De_F_rmse=float(np.sqrt(np.mean(de_F ** 2))),
            De_F_bias=float(np.mean(de_F)),
            cov95_H=float(np.mean([geoms[t]["arms"][arm_name]["cov95_H"] for t in ordered])),
            cov95_F=float(np.mean([geoms[t]["arms"][arm_name]["cov95_F"] for t in ordered])),
            mean_K=float(np.mean([geoms[t]["arms"][arm_name]["K"] for t in ordered])),
            mean_cz=float(np.mean([geoms[t]["arms"][arm_name]["cz_mean"] for t in ordered])),
            rel_per_R=rel_per_R,
        )

    out = dict(
        bonds=list(BONDS),
        budget=BUDGET,
        n_streams=N_STREAMS,
        kappa=KAPPA,
        geometries=geoms,
        summary=summary,
        total_sec=round(time.time() - t0, 1),
    )
    (DATA_DIR / "results_02_n2_11pt_pes.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    with open(DATA_DIR / "designs_n2_pes.pkl", "wb") as f:
        pickle.dump(pes_designs, f)

    print("\n=== SUMMARY (11-point N2 PES, 120k shots, 32 streams) ===")
    for k, s in summary.items():
        print(
            f"  {k:18s} | pooled H/F={s['pooled_H_rmse']:.2f}/{s['pooled_F_rmse']:.2f} "
            f"(max {s['max_pointwise_H_rmse']:.2f}/{s['max_pointwise_F_rmse']:.2f}) | "
            f"rel H/F={s['pooled_rel_H_rmse']:.2f}/{s['pooled_rel_F_rmse']:.2f} | "
            f"NPE H/F={s['mean_NPE_H']:.2f}/{s['mean_NPE_F']:.2f} | "
            f"D_e H/F={s['De_H_rmse']:.2f}/{s['De_F_rmse']:.2f} | CZ={s['mean_cz']:.1f}",
            flush=True,
        )
    print(f"DONE Benchmark 02 in {out['total_sec']}s", flush=True)


if __name__ == "__main__":
    main()
