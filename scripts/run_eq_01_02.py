#!/usr/bin/env python3
"""Equal-shot (n_k = B/K) re-evaluation of Benchmarks 01 and 02 for JCTC Round-3 Revision.

- Benchmark 01: N2 (1.10 A) & CO (1.128 A) across B in {12k, 30k, 60k, 120k, 240k} (32 streams each),
  all arms using EQUAL shot counts per synthesized circuit (w_k = 1/K) and identical S_mix 5-fold WLS.
  Also records exact N2 synthesis & 2%-pruning trajectory (L_Bal vs K and equal-shot Var_F vs K) for Fig. 1a.
- Benchmark 02: Full 11-point N2 PES (0.80 -> 2.50 A, B = 120k, 32 streams), all arms with equal shots (1/K).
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

from tads.design import Design, DesignModel, haar_design, information, task_variances
from tads.estimator import Acquisition, cross_fitted_gls
from tads.frames import Frame, HaarFamily, LayeredFamily, frame_gate_count
from tads.reference import perfect_pairing_reference
from tads.systems import build_system

import pure_bw_solver as solver
import run_01_budget_and_controls as r01
import run_02_n2_11pt_pes as r02

KAPPA = 0.005
BUDGETS = (12_000, 30_000, 60_000, 120_000, 240_000)
N_STREAMS = 32
BONDS = (0.80, 0.90, 1.00, 1.10, 1.25, 1.45, 1.60, 1.80, 2.00, 2.20, 2.50)


def to_eq(des: Design) -> Design:
    K = len(des.frames)
    return Design(
        des.frames,
        np.full(K, 1.0 / K),
        criterion=des.criterion,
        efficiency_bound=des.efficiency_bound,
        eta=0.0,
        n_defensive=0,
        converged=des.converged,
        n_evaluations=des.n_evaluations,
        seconds=des.seconds,
    )


def trace_n2_synthesis(s, ref, mdl, tasks_ref, tasks_ex, fam_bw, seed=0):
    """Record genuine column-generation & 2%-pruning trajectory on N2 (1.10 A) for Fig. 1a Stage 2."""
    ch, V = s.chart, s.chart.V
    U_r, alpha = solver.make_balanced_W(tasks_ref, V, KAPPA)
    dm = U_r.shape[0]
    rng = np.random.default_rng(seed)

    f0 = fam_bw.sample(rng, snap=0.0)
    id_bw = fam_bw.with_angles(f0, np.zeros_like(fam_bw.angles(f0)))
    frames = [id_bw] + [fam_bw.sample(rng, snap=0.0) for _ in range(23)]
    factors = [mdl.factor(f) for f in frames]
    for _ in range(128):
        ev = np.linalg.eigvalsh(information(factors, np.ones(len(factors))))
        if ev[0] > 1e-11 * ev[-1]:
            break
        nf = fam_bw.sample(rng, snap=0.0)
        frames.append(nf)
        factors.append(mdl.factor(nf))
    J = np.array([L.T @ L for L in factors])
    v = None

    cfg_steps = (math.pi / 4, math.pi / 8, math.pi / 16, math.pi / 32, math.pi / 64)
    solver._CTX["mdl"] = mdl
    solver._CTX["fam"] = fam_bw

    cg_trace = []
    with mp.get_context("fork").Pool(solver.N_JOBS) as pool:
        for it in range(35):
            v, phi, Q = solver.optimal_weights_W(J, U_r, alpha, v, tol=2e-2, max_iter=150)
            keep = v > 1e-6
            if not keep.all() and keep.any():
                v_k = v[keep] / v[keep].sum()
                if np.linalg.eigvalsh((v_k @ J[keep].reshape(int(keep.sum()), -1)).reshape(dm, dm))[0] > 1e-13:
                    frames = [f for f, k in zip(frames, keep) if k]
                    J = J[keep]
                    v, phi, Q = solver.optimal_weights_W(J, U_r, alpha, v_k, tol=2e-2, max_iter=150)

            eq_w = np.full(len(frames), 1.0 / len(frames))
            v_eq_ex = 1e6 * task_variances(ch, frames, eq_w, s.oracle, tasks_ex) / 120_000
            cg_trace.append(dict(
                iter=it,
                K=len(frames),
                phi_aux=float(phi),
                eq_var_H=float(v_eq_ex[0]),
                eq_var_F=float(v_eq_ex[1]),
            ))

            cands = ([fam_bw.sample(rng, snap=0.5) for _ in range(96)] +
                     [fam_bw.sample(rng, snap=0.0) for _ in range(96)])
            chunks = [cands[i::solver.N_JOBS] for i in range(solver.N_JOBS)]
            sc_chunks = pool.map(solver._sens_batch, [(c, Q) for c in chunks])
            scores = np.empty(len(cands))
            for i, sc_c in enumerate(sc_chunks):
                scores[i::solver.N_JOBS] = sc_c
            top_idx = np.argsort(scores)[::-1][:6]
            best = pool.map(solver._refine_one, [(cands[i], float(scores[i]), Q, cfg_steps, 2) for i in top_idx])
            best.sort(key=lambda x: -x[1])
            new_frames = [b[0] for b in best if b[1] > 1.06 * phi][:4]
            if not new_frames:
                cur_s = J.reshape(len(J), -1) @ Q.ravel()
                top_cur = np.argsort(cur_s)[::-1][:min(len(frames), 8)]
                ref_cur = pool.map(solver._refine_one, [(frames[i], float(cur_s[i]), Q, cfg_steps, 2) for i in top_cur])
                ref_cur.sort(key=lambda x: -x[1])
                new_frames = [b[0] for b in ref_cur if b[1] > 1.06 * phi][:4]
            if not new_frames:
                v, phi, Q = solver.optimal_weights_W(J, U_r, alpha, v, tol=5e-4, max_iter=400)
                break
            added = []
            for nf in new_frames:
                if all(not solver._same_frame(nf, f) for f in frames + added):
                    added.append(nf)
            if not added:
                v, phi, Q = solver.optimal_weights_W(J, U_r, alpha, v, tol=5e-4, max_iter=400)
                break
            frames = frames + added
            J_add = np.array([L.T @ L for L in (mdl.factor(f) for f in added)])
            J = np.concatenate([J, J_add], axis=0)
            v = np.concatenate([v * 0.95, np.full(len(added), 0.05 / len(added))])

    # Record backward-pruning curve by progressively dropping smallest auxiliary weight
    fp, Jp, vp, phip = solver.greedy_backward_prune(frames, J, U_r, alpha, v, phi, tol_guard=0.02)
    eq_w_pre = np.full(len(frames), 1.0 / len(frames))
    v_pre = 1e6 * task_variances(ch, frames, eq_w_pre, s.oracle, tasks_ex) / 120_000
    eq_w_post = np.full(len(fp), 1.0 / len(fp))
    v_post = 1e6 * task_variances(ch, fp, eq_w_post, s.oracle, tasks_ex) / 120_000

    return dict(
        cg_trace=cg_trace,
        pre_prune=dict(K=len(frames), phi_aux=float(phi), eq_var_H=float(v_pre[0]), eq_var_F=float(v_pre[1])),
        post_prune=dict(K=len(fp), phi_aux=float(phip), eq_var_H=float(v_post[0]), eq_var_F=float(v_post[1])),
    )


def run_benchmark_01():
    t0 = time.time()
    print("=== BENCHMARK 01 (EQUAL SHOTS 1/K): N2 & CO ===", flush=True)
    saved_n2_co = pickle.loads((DATA_DIR / "designs_n2_co.pkl").read_bytes())
    prev_01 = json.loads((DATA_DIR / "results_01_budget_and_controls.json").read_text())

    out = dict(
        shot_allocation="equal_1_over_K",
        budgets=list(BUDGETS),
        n_streams=N_STREAMS,
        kappa=KAPPA,
        molecules={},
    )
    cfg_small = dict(
        delta=0.06, max_iter=35, n_init=24, n_rand=192, n_ref=6,
        steps=(math.pi / 4, math.pi / 8, math.pi / 16, math.pi / 32, math.pi / 64),
        use_stage2=True,
    )

    for mol in ("n2", "co"):
        print(f"\n--- {mol.upper()} ---", flush=True)
        s = build_system(mol)
        ch, V = s.chart, s.chart.V
        t_sp0 = time.perf_counter()
        ref = perfect_pairing_reference(s.h1, s.eri, s.n_alpha, s.e_core, max_structures=0)
        t_sp_ms = 1e3 * (time.perf_counter() - t_sp0)
        t_g0 = time.perf_counter()
        g_f_ref = s.gradient_pdft(ref.dm1, ref.dm2)
        t_grad_ms = 1e3 * (time.perf_counter() - t_g0)

        tasks_ref = np.vstack([s.h_vec, g_f_ref])
        tasks_ex = np.vstack([s.h_vec, s.gradient_pdft(s.dm1, s.dm2)])
        mdl = DesignModel(ch, ref, None, tasks_ref, eps=0.05)
        mdl_oracle = DesignModel(ch, s.oracle, s.z_exact, tasks_ex, eps=1e-4)
        order = saved_n2_co[mol]["chain_order"]
        fam_bw = LayeredFamily.brickwall(s.n_orb, order)
        fam_haar = HaarFamily(s.n_orb, order)

        if mol == "n2":
            out["n2_synthesis_trace"] = trace_n2_synthesis(s, ref, mdl, tasks_ref, tasks_ex, fam_bw, seed=0)
            tr = out["n2_synthesis_trace"]
            print(
                f"  N2 trace: init K={tr['cg_trace'][0]['K']} var_F={tr['cg_trace'][0]['eq_var_F']:.2f} -> "
                f"pre-prune K={tr['pre_prune']['K']} var_F={tr['pre_prune']['eq_var_F']:.2f} -> "
                f"post-prune K={tr['post_prune']['K']} var_F={tr['post_prune']['eq_var_F']:.2f}",
                flush=True,
            )

        # Reuse exact cached Balanced_BW, PDFT_only_BW, MatchedK_RandHaar with EQUAL shots 1/K
        des_bal = to_eq(saved_n2_co[mol]["Balanced_BW"])
        des_pdft = to_eq(saved_n2_co[mol]["PDFT_only_BW"])
        des_rand_hr_med = to_eq(saved_n2_co[mol]["MatchedK_RandHaar"])

        # Re-synthesize Oracle_BW and convert to equal shots 1/K
        U_ora, a_ora = r01.make_balanced_W(tasks_ex, V)
        des_ora = to_eq(solver.synthesize_pure_bw(mdl_oracle, fam_bw, U_ora, a_ora, seed=0, **cfg_small))

        # Matched-K RandBW (same 9 seeds as run_01) and Uniform Haar 1000 (already equal shots)
        K_bal = len(des_bal.frames)
        rand_bw_seeds = []
        for sd in range(9):
            db = r01.make_matched_random_design(fam_bw, K_bal, seed=1000 + sd, include_identity=True)
            try:
                vb = 1e6 * task_variances(ch, db.frames, db.weights, s.oracle, tasks_ex) / 120_000
            except Exception:
                vb = np.array([math.inf, math.inf])
            rand_bw_seeds.append((float(vb[1]), float(vb[0]), sd, db))
        rand_bw_seeds.sort(key=lambda x: x[0])
        des_rand_bw_med = rand_bw_seeds[4][3]
        des_haar1000 = haar_design(s.n_orb, 1000, seed=0, coupled=True)

        arm_specs = [
            ("Balanced_BW", des_bal, 10000),
            ("PDFT_only_BW", des_pdft, 20000),
            ("Oracle_BW", des_ora, 30000),
            ("MatchedK_RandHaar", des_rand_hr_med, 40000),
            ("MatchedK_RandBW", des_rand_bw_med, 50000),
            ("Uniform_Haar_1000", des_haar1000, 60000),
        ]
        arms = {}
        for aname, des, sbase in arm_specs:
            arms[aname] = r01.eval_arm_budgets(s, des, tasks_ex, order, aname, sbase)
            b120 = arms[aname]["by_budget"]["120000"]
            b60 = arms[aname]["by_budget"]["60000"]
            print(
                f"    {aname:18s} (K={arms[aname]['K']:4d}, CZ={arms[aname]['cz_mean']:5.1f}) | "
                f"60k H/F={b60['H']['rmse']:5.2f}/{b60['F']['rmse']:5.2f} | "
                f"120k H={b120['H']['rmse']:5.2f}(bnd {b120['bound_H']:5.2f}) "
                f"F={b120['F']['rmse']:5.2f}(bnd {b120['bound_F']:5.2f}) | "
                f"cov95={100*b120['cov95_H']:4.1f}%/{100*b120['cov95_F']:4.1f}%",
                flush=True,
            )

        bias_ctrl = r01.eval_bias_control(s, des_bal, seed=777, B=120_000, n_streams=64)
        print(
            f"  Bias audit (120k, 64 streams, eq shots): "
            f"cross H={bias_ctrl['cross']['H_bias']:+.2f}+-{bias_ctrl['cross']['H_bias_se']:.2f}, "
            f"F={bias_ctrl['cross']['F_bias']:+.2f}+-{bias_ctrl['cross']['F_bias_se']:.2f} | "
            f"pooled H={bias_ctrl['pooled']['H_bias']:+.2f}+-{bias_ctrl['pooled']['H_bias_se']:.2f}, "
            f"F={bias_ctrl['pooled']['F_bias']:+.2f}+-{bias_ctrl['pooled']['F_bias_se']:.2f}",
            flush=True,
        )

        # Preserve invariant exact / reference metadata from prev_01
        pm = prev_01["molecules"][mol]
        out["molecules"][mol] = dict(
            molecule=mol,
            n_orb=pm["n_orb"],
            n_alpha=pm["n_alpha"],
            d_m=pm["d_m"],
            dim_null=pm["dim_null"],
            exact_Ha=pm["exact_Ha"],
            sp_ref_Ha=pm["sp_ref_Ha"],
            sp_ref_err_mEh=pm["sp_ref_err_mEh"],
            cos_g_sp=pm["cos_g_sp"],
            grad_fd_check=pm["grad_fd_check"],
            timings=dict(
                sp_prior_ms=pm["timings"]["sp_prior_ms"],
                grad_pdft_ms=pm["timings"]["grad_pdft_ms"],
                synth_balanced_s=pm["timings"]["synth_balanced_s"],
                synth_pdft_only_s=pm["timings"]["synth_pdft_only_s"],
                gls_ms_1core=arms["Balanced_BW"]["gls_ms_1core"],
                jackknife_ms_1core=arms["Balanced_BW"]["jackknife_ms_1core"],
            ),
            eff_bound_balanced=pm["eff_bound_balanced"],
            eff_bound_pdft=pm["eff_bound_pdft"],
            matched_k_rand_9seed_theory=pm["matched_k_rand_9seed_theory"],
            bias_control_120k=bias_ctrl,
            arms=arms,
        )

    out["total_sec"] = round(time.time() - t0, 1)
    p = DATA_DIR / "results_01_budget_and_controls_eq.json"
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nDONE Benchmark 01 (equal shots) in {out['total_sec']}s -> {p}", flush=True)


def run_benchmark_02():
    t0 = time.time()
    print("\n=== BENCHMARK 02 (EQUAL SHOTS 1/K): 11-POINT N2 PES ===", flush=True)
    saved_pes = pickle.loads((DATA_DIR / "designs_n2_pes.pkl").read_bytes())
    prev_02 = json.loads((DATA_DIR / "results_02_n2_11pt_pes.json").read_text())

    cfg_small = dict(
        delta=0.06, max_iter=35, n_init=24, n_rand=192, n_ref=6,
        steps=(math.pi / 4, math.pi / 8, math.pi / 16, math.pi / 32, math.pi / 64),
        use_stage2=True,
    )
    geoms = {}
    pes_designs_eq = {}
    for idx, bond in enumerate(BONDS):
        tg = time.time()
        tag = f"n2_r{int(round(bond * 100)):03d}"
        s = build_system("n2", bond_length=bond, orbitals="rhf", otxc="ftPBE", grid_level=1)
        ch, V = s.chart, s.chart.V
        ref = perfect_pairing_reference(s.h1, s.eri, s.n_alpha, s.e_core, max_structures=0)
        tasks_ref = np.vstack([s.h_vec, s.gradient_pdft(ref.dm1, ref.dm2)])
        tasks_ex = np.vstack([s.h_vec, s.gradient_pdft(s.dm1, s.dm2)])
        mdl = DesignModel(ch, ref, None, tasks_ref, eps=0.05)

        order = saved_pes[tag]["chain_order"]
        fam_bw = LayeredFamily.brickwall(s.n_orb, order)
        fam_hr = HaarFamily(s.n_orb, order)

        # Reuse cached Balanced_BW converted to equal shots 1/K
        des_bal = to_eq(saved_pes[tag]["Balanced_BW"])
        # Synthesize PDFT_only_BW and convert to equal shots 1/K
        U_pdft, a_pdft = r02.make_pdft_W(tasks_ref, V)
        des_pdft = to_eq(solver.synthesize_pure_bw(mdl, fam_bw, U_pdft, a_pdft, seed=0, **cfg_small))

        # Matched-K RandHaar & Uniform Haar 1000 (exact same seeds, equal shots)
        K_bal = len(des_bal.frames)
        rh_cands = []
        for sd in range(5):
            rng_h = np.random.default_rng(5000 + 100 * idx + sd)
            fr = [Frame(np.eye(s.n_orb), np.eye(s.n_orb), True)] + [fam_hr.sample(rng_h) for _ in range(K_bal - 1)]
            d = Design(fr, np.full(K_bal, 1.0 / K_bal), eta=0.0, n_defensive=0)
            vf = float(1e6 * task_variances(ch, d.frames, d.weights, s.oracle, tasks_ex)[1] / r02.BUDGET)
            rh_cands.append((vf, d))
        rh_cands.sort(key=lambda x: x[0])
        des_rh = rh_cands[2][1]
        des_h1000 = haar_design(s.n_orb, 1000, seed=0, coupled=True)

        seed_g = 20261208 + int(round(bond * 1000))
        arms = {
            "Balanced_BW": r02.eval_arm(s, des_bal, tasks_ex, order, seed_g + 1),
            "PDFT_only_BW": r02.eval_arm(s, des_pdft, tasks_ex, order, seed_g + 2),
            "MatchedK_RandHaar": r02.eval_arm(s, des_rh, tasks_ex, order, seed_g + 3),
            "Uniform_Haar_1000": r02.eval_arm(s, des_h1000, tasks_ex, order, seed_g + 4),
        }
        pes_designs_eq[tag] = dict(
            bond=bond, chain_order=list(order),
            Balanced_BW=des_bal, PDFT_only_BW=des_pdft,
            Uniform_Haar_30=saved_pes[tag]["Uniform_Haar_30"],
        )

        pg = prev_02["geometries"][tag]
        geoms[tag] = dict(
            tag=tag,
            bond_angstrom=bond,
            e_h_exact_ha=pg["e_h_exact_ha"],
            e_f_exact_ha=pg["e_f_exact_ha"],
            e_h_ref_ha=pg["e_h_ref_ha"],
            e_f_ref_ha=pg["e_f_ref_ha"],
            ref_err_mEh=pg["ref_err_mEh"],
            cos_g_sp=pg["cos_g_sp"],
            sp_ms=pg["sp_ms"],
            synth_bal_s=pg["synth_bal_s"],
            eff_bound_bal=pg["eff_bound_bal"],
            total_s=round(time.time() - tg, 1),
            arms=arms,
        )
        ba, pa, ha = arms["Balanced_BW"], arms["PDFT_only_BW"], arms["Uniform_Haar_1000"]
        print(
            f"  [R={bond:4.2f}A] K={ba['K']:2d} CZ={ba['cz_mean']:4.1f} | "
            f"Bal H/F={ba['h_rmse']:4.2f}/{ba['f_rmse']:4.2f} (bnd {ba['bound_H']:4.2f}/{ba['bound_F']:4.2f}) | "
            f"PDFT F={pa['f_rmse']:4.2f} | Haar1000 H/F={ha['h_rmse']:5.2f}/{ha['f_rmse']:4.2f} | {geoms[tag]['total_s']:.0f}s",
            flush=True,
        )

    ordered = [f"n2_r{int(round(b * 100)):03d}" for b in BONDS]
    idx_eq = BONDS.index(1.10)
    idx_far = BONDS.index(2.50)
    summary = {}
    for arm_name in ("Balanced_BW", "PDFT_only_BW", "MatchedK_RandHaar", "Uniform_Haar_1000"):
        H_mat = np.array([geoms[t]["arms"][arm_name]["h_streams"] for t in ordered])
        F_mat = np.array([geoms[t]["arms"][arm_name]["f_streams"] for t in ordered])
        bH = np.array([geoms[t]["arms"][arm_name]["bound_H"] for t in ordered])
        bF = np.array([geoms[t]["arms"][arm_name]["bound_F"] for t in ordered])
        H_rel = H_mat - H_mat[idx_eq : idx_eq + 1, :]
        F_rel = F_mat - F_mat[idx_eq : idx_eq + 1, :]
        npe_H = np.max(H_mat, axis=0) - np.min(H_mat, axis=0)
        npe_F = np.max(F_mat, axis=0) - np.min(F_mat, axis=0)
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
        shot_allocation="equal_1_over_K",
        bonds=list(BONDS),
        budget=r02.BUDGET,
        n_streams=r02.N_STREAMS,
        kappa=KAPPA,
        geometries=geoms,
        summary=summary,
        total_sec=round(time.time() - t0, 1),
    )
    (DATA_DIR / "results_02_n2_11pt_pes_eq.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    with open(DATA_DIR / "designs_n2_pes_eq.pkl", "wb") as f:
        pickle.dump(pes_designs_eq, f)

    print("\n=== SUMMARY (11-point N2 PES, EQUAL SHOTS 1/K, 120k, 32 streams) ===", flush=True)
    for k, sm in summary.items():
        print(
            f"  {k:18s} | pooled H/F={sm['pooled_H_rmse']:.2f}/{sm['pooled_F_rmse']:.2f} "
            f"(max {sm['max_pointwise_H_rmse']:.2f}/{sm['max_pointwise_F_rmse']:.2f}) | "
            f"rel H/F={sm['pooled_rel_H_rmse']:.2f}/{sm['pooled_rel_F_rmse']:.2f} | "
            f"NPE H/F={sm['mean_NPE_H']:.2f}/{sm['mean_NPE_F']:.2f} | "
            f"D_e H/F={sm['De_H_rmse']:.2f}/{sm['De_F_rmse']:.2f} | "
            f"cov95={100*sm['cov95_H']:.1f}%/{100*sm['cov95_F']:.1f}% | CZ={sm['mean_cz']:.1f}",
            flush=True,
        )
    print(f"DONE Benchmark 02 (equal shots) in {out['total_sec']}s", flush=True)


if __name__ == "__main__":
    run_benchmark_01()
    run_benchmark_02()
