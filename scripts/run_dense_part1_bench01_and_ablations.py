#!/usr/bin/env python3
"""Part 1 of pure-dense O(n) (L=n) benchmark suite:
  1. Benchmark 01 dense supplements:
       - N2 dense synthesis trajectory + per-circuit task scores g_W(f_k) (for Fig. 1a Stage 2 & Fig. 1b!)
       - Oracle_Dense_Balance (exact CASCI dense O(n) for N2 & CO)
       - 64-stream 5-fold split vs same-sample WLS bias audit on Derandomize_Dense_Balance (Fig. 2f)
  2. Dense-only mechanistic ablations (Fig. 5a-c & SI Tables S6-S9):
       - Dense H-only, Balanced, Comp, Iso(W=I), RHF, Pool-500, Matched-K Random Haar across N2@1.10, CO, C2, N2@1.80, N2@2.40, Cr2@1.68
       - Dense 3-way prior ablation (S_mix+RHFg, RHF, SP) on H2O, N2@1.10, N2@2.40, H6
       - Dense kappa sweep {0.002, 0.005, 0.010, 0.020} on H2O, N2@1.10
       - Dense 60-stream equal-shots (1/K) vs auxiliary-weights (w_k) check on H2O, N2@1.10, N2@2.40
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import importlib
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
sys.path[:0] = [
    str(SCRIPT_DIR),
    str(V2_ROOT),
    str(V2_ROOT / "r2_support"),
    str(V2_ROOT / "r2_support"),
    str(V2_ROOT / "r2_support"),
]

import numpy as np

exp10 = importlib.import_module("10_full_10mol_24q_new_scheme")
exp10.N_JOBS = 6
import shootout as so
import pure_bw_solver as solver
import run_01_budget_and_controls as r01
from tads.design import Design, DesignModel, information, task_variances
from tads.estimator import Acquisition, cross_fitted_gls
from tads.frames import HaarFamily, LayeredFamily, frame_gate_count, identity_frame
from tads.reference import PairingReference, perfect_pairing_reference
from tads.systems import build_system

KAPPA = 0.005
CFG_SMALL = dict(
    delta=0.06, max_iter=35, n_init=24, n_rand=192, n_ref=6,
    steps=(math.pi / 4, math.pi / 8, math.pi / 16, math.pi / 32, math.pi / 64),
    use_stage2=True,
)


def unit(v):
    return v / np.linalg.norm(v)


def ensure_id_eq(des: Design, n_orb: int) -> Design:
    frames = list(des.frames)
    has_id = any(np.max(np.abs(np.abs(f.Ua) - np.eye(n_orb))) < 1e-8 for f in frames)
    if not has_id:
        frames = [identity_frame(n_orb)] + frames
    K = len(frames)
    return Design(frames, np.full(K, 1.0 / K), criterion=des.criterion,
                  efficiency_bound=des.efficiency_bound, eta=0.0, n_defensive=0,
                  converged=des.converged, seconds=des.seconds)


def build_rhf_ref(s):
    M, na = s.n_orb, s.n_alpha
    dm1 = np.zeros((M, M))
    for i in range(na):
        dm1[i, i] = 2.0
    dm2 = np.zeros((M, M, M, M))
    for i in range(na):
        for j in range(na):
            dm2[i, i, j, j] += 4.0
            dm2[i, j, j, i] -= 2.0
    return PairingReference(
        pairs=[(na - 1, na)], amplitudes=[(1.0, 0.0)], closed=list(range(na - 1)),
        energy=float(s.energy_h(dm1, dm2)), dm1=dm1, dm2=dm2, n_structures=1, exhaustive=True,
    )


def get_split_tasks(s, dm1, dm2):
    fn = s.functional
    M = s.n_orb
    fv = fn.evaluate(dm1, dm2, gradient=True)
    dm_ao = fn.dm_core + fn.active @ dm1 @ fn.active.T
    j_ao = fn.mf.get_j(dm=dm_ao)
    g1_C = 0.5 * (fn.active.T @ (fn.hcore + j_ao) @ fn.active)
    g1_C = g1_C + g1_C.T
    z_C = s.chart.gradient(g1_C, np.zeros((M, M, M, M)))
    z_ot = s.chart.gradient(fv.grad_dm1 - g1_C, fv.grad_dm2)
    z_F = s.chart.gradient(fv.grad_dm1, fv.grad_dm2)
    return np.vstack([s.h_vec, z_F, z_C, z_ot])


def trace_n2_dense_and_fig1b_data(s, ref, mdl, tasks_ref, tasks_ex, fam_dense, des_dense_cached, order, seed=0):
    """Record genuine dense O(n) synthesis trajectory (Fig. 1a Stage 2) and
    real per-circuit task alignment scores g_W(f) vs random Haar (Fig. 1b)."""
    ch, V = s.chart, s.chart.V
    U_r, alpha = solver.make_balanced_W(tasks_ref, V, KAPPA)
    dm = U_r.shape[0]
    rng = np.random.default_rng(seed)

    f0 = fam_dense.sample(rng, snap=0.0)
    id_f = fam_dense.with_angles(f0, np.zeros_like(fam_dense.angles(f0)))
    frames = [id_f] + [fam_dense.sample(rng, snap=0.0) for _ in range(23)]
    factors = [mdl.factor(f) for f in frames]
    for _ in range(128):
        ev = np.linalg.eigvalsh(information(factors, np.ones(len(factors))))
        if ev[0] > 1e-11 * ev[-1]:
            break
        nf = fam_dense.sample(rng, snap=0.0)
        frames.append(nf)
        factors.append(mdl.factor(nf))
    J = np.array([L.T @ L for L in factors])
    v = None
    cfg_steps = (math.pi / 4, math.pi / 8, math.pi / 16, math.pi / 32, math.pi / 64)
    solver._CTX["mdl"] = mdl
    solver._CTX["fam"] = fam_dense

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
            v_eq = 1e6 * task_variances(ch, frames, eq_w, s.oracle, tasks_ex) / 120_000
            cg_trace.append(dict(iter=it, K=len(frames), phi_aux=float(phi), eq_var_H=float(v_eq[0]), eq_var_F=float(v_eq[1])))

            cands = ([fam_dense.sample(rng, snap=0.5) for _ in range(96)] +
                     [fam_dense.sample(rng, snap=0.0) for _ in range(96)])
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
            added = [nf for nf in new_frames if all(not solver._same_frame(nf, f) for f in frames)]
            if not added:
                v, phi, Q = solver.optimal_weights_W(J, U_r, alpha, v, tol=5e-4, max_iter=400)
                break
            frames = frames + added
            J = np.concatenate([J, np.array([L.T @ L for L in (mdl.factor(f) for f in added)])], axis=0)
            v = np.concatenate([v * 0.95, np.full(len(added), 0.05 / len(added))])

    fp, _, _, phip = solver.greedy_backward_prune(frames, J, U_r, alpha, v, phi, tol_guard=0.02)
    v_pre = 1e6 * task_variances(ch, frames, np.full(len(frames), 1.0 / len(frames)), s.oracle, tasks_ex) / 120_000
    v_post = 1e6 * task_variances(ch, fp, np.full(len(fp), 1.0 / len(fp)), s.oracle, tasks_ex) / 120_000

    # Real Fig. 1b data: 2x2 projected covariance ellipses in (E_H, E_F) plane + per-frame task alignment
    hfam = HaarFamily(s.n_orb, order)
    rng_b = np.random.default_rng(42)
    K_d = len(des_dense_cached.frames)
    rand_pool_500 = [identity_frame(s.n_orb)] + [hfam.sample(rng_b) for _ in range(499)]
    rand_K = [identity_frame(s.n_orb)] + [hfam.sample(np.random.default_rng(7)) for _ in range(K_d - 1)]

    # Exact 2x2 (H, F) covariance matrices (in mEh^2 at 120k shots) for Random-dense vs Derandomize-dense
    G_ex = (tasks_ex @ V)  # (2, d_m)
    def cov_2x2(flist):
        w = np.full(len(flist), 1.0 / len(flist))
        M_ex = np.zeros((dm, dm))
        for f, wf in zip(flist, w):
            A = s.chart.design_matrix(f) @ V
            p_f, S_f = s.oracle.moments(s.oracle.probabilities(f.Ua, f.Ub))
            Q_f = f.Q if hasattr(f, "Q") and f.Q is not None else s.chart.Q_coupled
            S_r = Q_f.T @ S_f @ Q_f + 1e-12 * np.eye(Q_f.shape[1])
            M_ex += wf * (A.T @ np.linalg.solve(S_r, A))
        Minv = np.linalg.inv(M_ex)
        return (1e6 / 120_000.0) * (G_ex @ Minv @ G_ex.T)

    # Use task_variances-compatible exact factor calculation
    def exact_cov_2x2(flist):
        w = np.full(len(flist), 1.0 / len(flist))
        M_ex = np.zeros((dm, dm))
        for f, wf in zip(flist, w):
            L = DesignModel(ch, s.oracle, s.z_exact, tasks_ex, eps=1e-9).factor(f)
            M_ex += wf * (L.T @ L)
        Minv = np.linalg.inv(M_ex)
        return (1e6 / 120_000.0) * (G_ex @ Minv @ G_ex.T)

    mdl_ex = DesignModel(ch, s.oracle, s.z_exact, tasks_ex, eps=1e-9)
    def fast_cov_2x2(flist):
        w = np.full(len(flist), 1.0 / len(flist))
        M_ex = sum(wf * (L.T @ L) for wf, L in zip(w, (mdl_ex.factor(f) for f in flist)))
        Minv = np.linalg.inv(M_ex)
        return (1e6 / 120_000.0) * (G_ex @ Minv @ G_ex.T)

    cov_rand = fast_cov_2x2(rand_K)
    cov_derand = fast_cov_2x2(des_dense_cached.frames)

    # Compute per-frame Fisher information along the 2D target plane W_2 = h_hat h_hat^T + f_hat f_hat^T
    # (normalized to mean random Haar frame = 1.0!)
    h_hat = unit(G_ex[0])
    f_hat = unit(G_ex[1])
    def task_proj_score(f):
        L = mdl_ex.factor(f)
        return float(np.sum((L @ h_hat) ** 2) + np.sum((L @ f_hat) ** 2))

    sc_rand500 = [task_proj_score(f) for f in rand_pool_500[1:]]  # exclude I
    sc_derand = [task_proj_score(f) for f in des_dense_cached.frames if np.max(np.abs(np.abs(f.Ua) - np.eye(s.n_orb))) > 1e-6]
    sc_id = task_proj_score(identity_frame(s.n_orb))
    mean_rand = float(np.mean(sc_rand500))

    return dict(
        cg_trace=cg_trace,
        pre_prune=dict(K=len(frames), phi_aux=float(phi), eq_var_H=float(v_pre[0]), eq_var_F=float(v_pre[1])),
        post_prune=dict(K=len(fp), phi_aux=float(phip), eq_var_H=float(v_post[0]), eq_var_F=float(v_post[1])),
        fig1b_real=dict(
            cov2x2_rand_dense=cov_rand.tolist(),
            cov2x2_derand_dense=cov_derand.tolist(),
            rand500_norm_scores=[float(x / mean_rand) for x in sc_rand500],
            derand_norm_scores=[float(x / mean_rand) for x in sc_derand],
            id_norm_score=float(sc_id / mean_rand),
            mean_derand_over_rand=float(np.mean(sc_derand) / mean_rand),
            max_rand500_over_rand=float(np.max(sc_rand500) / mean_rand),
        ),
    )


def main():
    t0 = time.time()
    dense_pkl = pickle.loads((DATA_DIR / "designs_dense_balance.pkl").read_bytes())
    d01_path = DATA_DIR / "results_01_budget_and_controls_eq.json"
    d01 = json.loads(d01_path.read_text())

    # 1. Benchmark 01 dense supplements (Oracle, 64-stream bias audit, Fig. 1a/1b trace)
    print("=== PART 1A: BENCHMARK 01 DENSE SUPPLEMENTS ===", flush=True)
    for mol in ("n2", "co"):
        s = build_system(mol)
        ch, V = s.chart, s.chart.V
        ref = perfect_pairing_reference(s.h1, s.eri, s.n_alpha, s.e_core, max_structures=0)
        tasks_ref = np.vstack([s.h_vec, s.gradient_pdft(ref.dm1, ref.dm2)])
        tasks_ex = np.vstack([s.h_vec, s.gradient_pdft(s.dm1, s.dm2)])
        mdl = DesignModel(ch, ref, None, tasks_ref, eps=0.05)
        mdl_ora = DesignModel(ch, s.oracle, s.z_exact, tasks_ex, eps=1e-4)
        order = dense_pkl["bench01"][mol]["chain_order"]
        des_dense = dense_pkl["bench01"][mol]["design"]
        fam_dense = LayeredFamily.brickwall(s.n_orb, order, n_layers=s.n_orb)

        if mol == "n2":
            tr = trace_n2_dense_and_fig1b_data(s, ref, mdl, tasks_ref, tasks_ex, fam_dense, des_dense, order)
            d01["n2_dense_synthesis_trace"] = tr
            fb = tr["fig1b_real"]
            print(
                f"  N2 dense trace: init K={tr['cg_trace'][0]['K']} var_F={tr['cg_trace'][0]['eq_var_F']:.2f} -> "
                f"post-prune K={tr['post_prune']['K']} var_F={tr['post_prune']['eq_var_F']:.2f} | "
                f"Fig1b mean derand/rand={fb['mean_derand_over_rand']:.2f}x (max rand500={fb['max_rand500_over_rand']:.2f}x)",
                flush=True,
            )

        # Dense Oracle
        U_ora, a_ora = solver.make_balanced_W(tasks_ex, V, KAPPA)
        des_ora = ensure_id_eq(solver.synthesize_pure_bw(mdl_ora, fam_dense, U_ora, a_ora, seed=0, **CFG_SMALL), s.n_orb)
        res_ora = r01.eval_arm_budgets(s, des_ora, tasks_ex, order, "Oracle_Dense_Balance", 30000)
        d01["molecules"][mol]["arms"]["Oracle_Dense_Balance"] = res_ora
        b120_o = res_ora["by_budget"]["120000"]
        print(f"  {mol.upper()} Oracle_Dense_Balance K={res_ora['K']} CZ={res_ora['cz_mean']:.1f} | 120k bnd H/F={b120_o['bound_H']:.2f}/{b120_o['bound_F']:.2f} fs={b120_o['H']['rmse']:.2f}/{b120_o['F']['rmse']:.2f}", flush=True)

        # 64-stream bias audit on Derandomize_Dense_Balance
        bias_d = r01.eval_bias_control(s, des_dense, seed=777, B=120_000, n_streams=64)
        d01["molecules"][mol]["bias_control_120k_dense"] = bias_d
        print(
            f"  {mol.upper()} Dense 64-stream bias: cross H={bias_d['cross']['H_bias']:+.2f}+-{bias_d['cross']['H_bias_se']:.2f} "
            f"F={bias_d['cross']['F_bias']:+.2f}+-{bias_d['cross']['F_bias_se']:.2f} | "
            f"pooled H={bias_d['pooled']['H_bias']:+.2f}, F={bias_d['pooled']['F_bias']:+.2f}",
            flush=True,
        )

    d01_path.write_text(json.dumps(d01, indent=2), encoding="utf-8")
    print(f"Updated {d01_path}", flush=True)

    # 2. Dense-only Benchmark 05 ablations (all 6 systems) + Dense Prior + Dense Kappa + Dense 1/K vs w_k
    print("\n=== PART 1B: DENSE MECHANISTIC ABLATIONS (FIG 5a-c & SI TABLES S6-S9) ===", flush=True)
    prev05 = json.loads((DATA_DIR / "results_05_direction_and_dense_eq.json").read_text())
    proto_dense = {}
    specs5 = [
        ("n2@1.10", "n2@1.10_120k", 120_000, True),
        ("co", "co@1.128_120k", 120_000, True),
        ("c2", "c2@1.24_120k", 120_000, True),
        ("n2@1.80", "n2@1.80_120k", 120_000, True),
        ("n2@2.40", "n2@2.40_120k", 120_000, False),
        ("cr2_r168_12e12o", "cr2@1.68_240k", 240_000, False),
    ]
    for spec, out_key, B, include_pool in specs5:
        ts = time.time()
        if spec == "n2@2.40":
            s = build_system("n2", 2.40)
            ref_sp = perfect_pairing_reference(s.h1, s.eri, s.n_alpha, s.e_core, max_structures=0)
            tasks_sp2 = np.vstack([s.h_vec, s.gradient_pdft(ref_sp.dm1, ref_sp.dm2)])
            mdl_sp = DesignModel(s.chart, ref_sp, None, tasks_sp2, eps=0.05)
            order = ref_sp.chain_order(s.n_orb)
        else:
            s, ref_sp, mdl_sp, _, _, _, order = exp10.build_mol(spec)

        tasks_ex4 = get_split_tasks(s, s.dm1, s.dm2)
        tasks_sp4 = get_split_tasks(s, ref_sp.dm1, ref_sp.dm2)
        ref_rhf = build_rhf_ref(s)
        tasks_rhf4 = get_split_tasks(s, ref_rhf.dm1, ref_rhf.dm2)
        mdl_rhf = (so.PolynomialDesignModel(s.chart, ref_rhf, s.chart.z_from_dm2(ref_rhf.dm2), tasks_rhf4[:2], eps=0.05, covariance="reference")
                   if s.n_orb >= 10 else DesignModel(s.chart, ref_rhf, None, tasks_rhf4[:2], eps=0.05))

        V, dm = s.chart.V, s.chart.dim_meas
        h_u = unit(V.T @ tasks_sp4[0])
        gF_u = unit(V.T @ tasks_sp4[1])
        gC_u = unit(V.T @ tasks_sp4[2])
        got_u = unit(V.T @ tasks_sp4[3])
        gF_rhf_u = unit(V.T @ tasks_rhf4[1])

        fam_dense = LayeredFamily.brickwall(s.n_orb, order, n_layers=s.n_orb)
        hfam = HaarFamily(s.n_orb, order)
        cfg_d = dict(delta=0.08, max_iter=30, n_init=28, n_rand=128, n_ref=6) if s.n_orb >= 10 else dict(delta=0.08)

        d_bal = ensure_id_eq(exp10.synthesize_pure_bw(mdl_sp, fam_dense, np.column_stack([h_u, gF_u]), 2 * KAPPA / dm, seed=0, **cfg_d), s.n_orb)
        d_H   = ensure_id_eq(exp10.synthesize_pure_bw(mdl_sp, fam_dense, h_u[:, None], KAPPA / dm, seed=0, **cfg_d), s.n_orb)
        d_cmp = ensure_id_eq(exp10.synthesize_pure_bw(mdl_sp, fam_dense, np.column_stack([h_u, gC_u, got_u]), 3 * KAPPA / dm, seed=0, **cfg_d), s.n_orb)
        d_iso = ensure_id_eq(exp10.synthesize_pure_bw(mdl_sp, fam_dense, np.zeros((dm, 1)), 1.0 / dm, seed=0, **cfg_d), s.n_orb) if s.n_orb <= 8 else None
        d_rhf = ensure_id_eq(exp10.synthesize_pure_bw(mdl_rhf, fam_dense, np.column_stack([h_u, gF_rhf_u]), 2 * KAPPA / dm, seed=0, **cfg_d), s.n_orb) if s.n_orb <= 8 else None

        K0 = len(d_bal.frames)
        # 5-seed median Matched-K Random Dense ([I] + (K-1))
        rh_c = []
        for sd in range(5):
            rng_r = np.random.default_rng(70 + sd)
            dr = Design([identity_frame(s.n_orb)] + [hfam.sample(rng_r) for _ in range(K0 - 1)], np.full(K0, 1.0 / K0))
            vr = 1e6 * task_variances(s.chart, dr.frames, dr.weights, s.oracle, tasks_ex4) / B
            rh_c.append((float(vr[1]), dr))
        rh_c.sort(key=lambda x: x[0])
        d_rand = rh_c[2][1]

        arm_list = [("Random_Dense_Balance", d_rand)]
        if include_pool:
            rng_p = np.random.default_rng(42)
            hpool = [identity_frame(s.n_orb)] + [hfam.sample(rng_p) for _ in range(499)]
            J_hp = np.array([mdl_sp.factor(f).T @ mdl_sp.factor(f) for f in hpool])
            U_bal = np.column_stack([h_u, gF_u])
            vh, phih, _ = exp10._optimal_weights_W(J_hp, U_bal, 2 * KAPPA / dm, tol=1e-4, max_iter=400)
            fhp, _, vhp, _ = exp10.greedy_backward_prune(hpool, J_hp, U_bal, 2 * KAPPA / dm, vh, phih, tol_guard=0.02)
            arm_list.append(("Pool_Selected_Haar_500", ensure_id_eq(Design(fhp, vhp), s.n_orb)))
        if d_iso is not None:
            arm_list.append(("Derand_Dense_Iso", d_iso))
        if d_rhf is not None:
            arm_list.append(("Derand_Dense_RHF", d_rhf))
        arm_list.extend([
            ("Derand_Dense_Honly", d_H),
            ("Derand_Dense_Bal", d_bal),
            ("Derand_Dense_Comp", d_cmp),
        ])

        proto_dense[out_key] = {}
        print(f"\n  --- {out_key} ({time.time()-ts:.1f}s) ---", flush=True)
        for lbl, d in arm_list:
            cz = float(np.mean([frame_gate_count(f, s.n_orb, order)["cz_linear"] for f in d.frames]))
            v4 = 1e6 * task_variances(s.chart, d.frames, d.weights, s.oracle, tasks_ex4) / B
            proto_dense[out_key][lbl] = dict(
                K=len(d.frames), CZ=round(cz, 1),
                Var_H=round(float(v4[0]), 3), Var_F=round(float(v4[1]), 3),
                Var_C=round(float(v4[2]), 3), Var_ot=round(float(v4[3]), 3),
            )
            print(f"    {lbl:24s} | K={len(d.frames):2d} CZ={cz:5.1f} | H={v4[0]:6.3f} F={v4[1]:6.3f} C={v4[2]:5.3f} ot={v4[3]:5.3f}", flush=True)

    # Dense 3-way Prior Ablation (S_mix+RHFg, RHF, SP) on h2o, n2_1.10, n2_2.40, h6
    print("\n  --- Dense 3-way Prior Ablation ---", flush=True)
    prior_dense = {}
    for tag, name, bond in [("h2o", "h2o", None), ("n2_1.10", "n2", 1.10), ("n2_2.40", "n2", 2.40), ("h6", "h6", None)]:
        s = build_system(name, bond)
        ch, V, M = s.chart, s.chart.V, s.n_orb
        dm = ch.dim_meas
        ref_sp = perfect_pairing_reference(s.h1, s.eri, s.n_alpha, s.e_core, max_structures=0)
        ref_rhf = build_rhf_ref(s)
        tasks_sp = np.vstack([s.h_vec, s.gradient_pdft(ref_sp.dm1, ref_sp.dm2)])
        tasks_rhf = np.vstack([s.h_vec, s.gradient_pdft(ref_rhf.dm1, ref_rhf.dm2)])
        tasks_ex = np.vstack([s.h_vec, s.gradient_pdft(s.dm1, s.dm2)])
        order = ref_sp.chain_order(M)
        fam_d = LayeredFamily.brickwall(M, order, n_layers=M)

        mdl_sp = DesignModel(ch, ref_sp, None, tasks_sp, eps=0.05)
        mdl_rhf = DesignModel(ch, ref_rhf, None, tasks_rhf, eps=0.05)
        mdl_smix = so.PolynomialDesignModel(ch, ref_rhf, ch.z_from_dm2(ref_rhf.dm2), tasks_rhf, eps=0.05, covariance="uniform")

        U_sp = np.column_stack([unit(V.T @ tasks_sp[0]), unit(V.T @ tasks_sp[1])])
        U_rhf = np.column_stack([unit(V.T @ tasks_rhf[0]), unit(V.T @ tasks_rhf[1])])
        a_bal = 2 * KAPPA / dm

        prior_dense[tag] = {}
        for aname, mdl_a, U_a in [("SP_full", mdl_sp, U_sp), ("RHF", mdl_rhf, U_rhf), ("Smix_RHFg", mdl_smix, U_rhf)]:
            da = ensure_id_eq(exp10.synthesize_pure_bw(mdl_a, fam_d, U_a, a_bal, seed=0, delta=0.08), M)
            ve = 1e6 * task_variances(ch, da.frames, da.weights, s.oracle, tasks_ex) / 120_000
            prior_dense[tag][aname] = dict(K=len(da.frames), var_H=round(float(ve[0]), 3), var_F=round(float(ve[1]), 3))
        p_t = prior_dense[tag]
        print(f"    {tag:8s} | SP={p_t['SP_full']['var_F']:.3f} RHF={p_t['RHF']['var_F']:.3f} ({p_t['RHF']['var_F']/p_t['SP_full']['var_F']:.2f}x) Smix={p_t['Smix_RHFg']['var_F']:.3f} ({p_t['Smix_RHFg']['var_F']/p_t['SP_full']['var_F']:.2f}x)", flush=True)

    # Dense kappa sweep on h2o & n2_1.10
    print("\n  --- Dense kappa Sweep ---", flush=True)
    kappa_dense = {}
    for tag, name, bond in [("h2o", "h2o", None), ("n2_1.10", "n2", 1.10)]:
        s = build_system(name, bond)
        ch, V, M = s.chart, s.chart.V, s.n_orb
        dm = ch.dim_meas
        ref_sp = perfect_pairing_reference(s.h1, s.eri, s.n_alpha, s.e_core, max_structures=0)
        tasks_sp = np.vstack([s.h_vec, s.gradient_pdft(ref_sp.dm1, ref_sp.dm2)])
        tasks_ex = np.vstack([s.h_vec, s.gradient_pdft(s.dm1, s.dm2)])
        mdl_sp = DesignModel(ch, ref_sp, None, tasks_sp, eps=0.05)
        fam_d = LayeredFamily.brickwall(M, ref_sp.chain_order(M), n_layers=M)
        U_sp = np.column_stack([unit(V.T @ tasks_sp[0]), unit(V.T @ tasks_sp[1])])
        mdl_ex = DesignModel(ch, s.oracle, s.z_exact, tasks_ex, eps=1e-9)
        kappa_dense[tag] = {}
        for kap in (0.002, 0.005, 0.010, 0.020):
            dk = ensure_id_eq(exp10.synthesize_pure_bw(mdl_sp, fam_d, U_sp, 2 * kap / dm, seed=0, delta=0.08), M)
            ve = 1e6 * task_variances(ch, dk.frames, dk.weights, s.oracle, tasks_ex) / 120_000
            M_ex = sum(w * (L.T @ L) for w, L in zip(dk.weights, (mdl_ex.factor(f) for f in dk.frames)))
            tot_2r = float(1e6 * np.trace(np.linalg.inv(M_ex)) / 120_000)
            kappa_dense[tag][f"{kap:.3f}"] = dict(K=len(dk.frames), var_H=round(float(ve[0]), 3), var_F=round(float(ve[1]), 3), tot_2rdm=round(tot_2r, 1))
        print(f"    {tag:8s}:", {k: (v["var_H"] + v["var_F"], v["tot_2rdm"]) for k, v in kappa_dense[tag].items()}, flush=True)

    out_abl = dict(
        shot_allocation="equal_1_over_K",
        circuit_set="full_dense_O_n",
        gradient_geometry=prev05["gradient_geometry"],
        protocol_variances_mEh2=proto_dense,
        prior_ablation=prior_dense,
        kappa_sweep=kappa_dense,
        total_sec=round(time.time() - t0, 1),
    )
    out_p = DATA_DIR / "results_05_dense_ablations.json"
    out_p.write_text(json.dumps(out_abl, indent=2), encoding="utf-8")
    print(f"\nDONE Part 1 in {out_abl['total_sec']}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
