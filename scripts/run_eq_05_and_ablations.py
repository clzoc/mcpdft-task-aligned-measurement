#!/usr/bin/env python3
"""Equal-shot (n_k = B/K) re-evaluation of:
  1. Benchmark 05 (Fig. 5a-c & SI Table S6): Dense O(n) vs Half-BW universality, H-only vs Balanced vs Comp vs PDFT,
     Pool-Selected Haar-500, and RHF controls across N2@1.10, CO, N2@1.80, N2@2.40, C2, Cr2@1.68.
     Preserves coordinate-invariant gradient_geometry (independent of shot weights).
  2. SI Table S7 (Four-way prior ablation: SP, RHF K-paired, RHF canonical, S_mix+RHFg) on H2O, N2@1.10, N2@2.40, H6, Cr2@1.68.
  3. SI Table S8 (kappa sweep in {0.002, 0.005, 0.010, 0.020}) on H2O, N2@1.10, Cr2@1.68.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import importlib
import json
import math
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
from tads.design import Design, DesignModel, haar_design, information, task_variances
from tads.frames import HaarFamily, LayeredFamily, frame_gate_count, identity_frame
from tads.reference import PairingReference, perfect_pairing_reference
from tads.systems import build_system


def to_eq(des: Design) -> Design:
    K = len(des.frames)
    return Design(des.frames, np.full(K, 1.0 / K), eta=0.0, n_defensive=0)


def unit(v):
    return v / np.linalg.norm(v)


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


def exchange_pair_order(s):
    M, na = s.n_orb, s.n_alpha
    occ = list(range(na))
    virt = list(range(na, M))
    K_mat = np.array([[s.eri[i, a, a, i] for a in virt] for i in occ])
    from scipy.optimize import linear_sum_assignment
    r_ind, c_ind = linear_sum_assignment(-K_mat)
    pairs = sorted([(occ[r], virt[c], float(K_mat[r, c])) for r, c in zip(r_ind, c_ind)], key=lambda x: -x[2])
    used = set()
    order = []
    for i, a, _ in pairs:
        order.extend([i, a])
        used.update([i, a])
    for orb in range(M):
        if orb not in used:
            order.append(orb)
    return order


def eval_v4_eq(s, d, tasks4_ex, B):
    deq = to_eq(d)
    return 1e6 * task_variances(s.chart, deq.frames, deq.weights, s.oracle, tasks4_ex) / B


def run_benchmark_05():
    t0 = time.time()
    print("=== BENCHMARK 05 (EQUAL SHOTS 1/K): DENSE O(n) vs HALF-BW & DIRECTIONAL ABLATIONS ===", flush=True)
    prev05 = json.loads((DATA_DIR / "results_05_direction_and_dense_verification.json").read_text())

    specs = [
        ("n2@1.10", "n2@1.10_120k", 120_000, True),
        ("co", "co@1.128_120k", 120_000, True),
        ("n2@1.80", "n2@1.80_120k", 120_000, True),
        ("n2@2.40", "n2@2.40_120k", 120_000, False),
        ("c2", "c2@1.24_120k", 120_000, True),
        ("cr2_r168_12e12o", "cr2@1.68_240k", 240_000, False),
    ]
    proto_out = {}

    for spec, out_key, B, include_pool in specs:
        ts = time.time()
        if spec == "n2@2.40":
            s = build_system("n2", 2.40)
            ref_sp = perfect_pairing_reference(s.h1, s.eri, s.n_alpha, s.e_core, max_structures=0)
            tasks_sp2 = np.vstack([s.h_vec, s.gradient_pdft(ref_sp.dm1, ref_sp.dm2)])
            mdl_sp = DesignModel(s.chart, ref_sp, None, tasks_sp2, eps=0.05)
            order = ref_sp.chain_order(s.n_orb)
            fam_half = LayeredFamily.brickwall(s.n_orb, order)
        else:
            s, ref_sp, mdl_sp, _, _, fam_half, order = exp10.build_mol(spec)

        tasks_ex4 = get_split_tasks(s, s.dm1, s.dm2)
        tasks_sp4 = get_split_tasks(s, ref_sp.dm1, ref_sp.dm2)
        ref_rhf = build_rhf_ref(s)
        tasks_rhf4 = get_split_tasks(s, ref_rhf.dm1, ref_rhf.dm2)
        if s.n_orb >= 10:
            mdl_rhf = so.PolynomialDesignModel(
                s.chart, ref_rhf, s.chart.z_from_dm2(ref_rhf.dm2), tasks_rhf4[:2], eps=0.05, covariance="reference"
            )
        else:
            mdl_rhf = DesignModel(s.chart, ref_rhf, None, tasks_rhf4[:2], eps=0.05)

        V = s.chart.V
        dm = s.chart.dim_meas
        h_u = unit(V.T @ tasks_sp4[0])
        gF_sp_u = unit(V.T @ tasks_sp4[1])
        gC_sp_u = unit(V.T @ tasks_sp4[2])
        got_sp_u = unit(V.T @ tasks_sp4[3])
        gF_rhf_u = unit(V.T @ tasks_rhf4[1])

        kappa = 0.005
        delta = 0.08
        cfg_d = dict(delta=delta, max_iter=30, n_init=28, n_rand=128, n_ref=6) if s.n_orb >= 10 else dict(delta=delta)

        # Half-depth BW arms
        d_bw_H = exp10.synthesize_pure_bw(mdl_sp, fam_half, h_u[:, None], kappa / dm, seed=0, **cfg_d)
        d_bw_Bal = exp10.synthesize_pure_bw(mdl_sp, fam_half, np.column_stack([h_u, gF_sp_u]), 2 * kappa / dm, seed=0, **cfg_d)
        d_bw_Comp = exp10.synthesize_pure_bw(mdl_sp, fam_half, np.column_stack([h_u, gC_sp_u, got_sp_u]), 3 * kappa / dm, seed=0, **cfg_d)
        d_bw_PDFT = exp10.synthesize_pure_bw(mdl_sp, fam_half, gF_sp_u[:, None], kappa / dm, seed=0, **cfg_d)
        d_rhf_kord = exp10.synthesize_pure_bw(mdl_rhf, fam_half, np.column_stack([h_u, gF_rhf_u]), 2 * kappa / dm, seed=0, **cfg_d)

        # Full-depth Dense O(n) arms
        fam_dense = LayeredFamily.brickwall(s.n_orb, order, n_layers=s.n_orb)
        d_dense_Bal = exp10.synthesize_pure_bw(mdl_sp, fam_dense, np.column_stack([h_u, gF_sp_u]), 2 * kappa / dm, seed=0, **cfg_d)

        arms = []
        hfam = HaarFamily(s.n_orb, order)
        K0 = len(d_bw_Bal.frames)
        if include_pool:
            d_uhaar = haar_design(s.n_orb, 300, seed=99)
            rng = np.random.default_rng(7)
            d_rhaar_K = Design([identity_frame(s.n_orb)] + [hfam.sample(rng) for _ in range(K0 - 1)], np.full(K0, 1.0 / K0))

            rng_p = np.random.default_rng(42)
            hpool = [identity_frame(s.n_orb)] + [hfam.sample(rng_p) for _ in range(499)]
            J_hp = np.array([mdl_sp.factor(f).T @ mdl_sp.factor(f) for f in hpool])
            U_bal = np.column_stack([h_u, gF_sp_u])
            vh, phih, _ = exp10._optimal_weights_W(J_hp, U_bal, 2 * kappa / dm, tol=1e-4, max_iter=400)
            fhp, _, vhp, _ = exp10.greedy_backward_prune(hpool, J_hp, U_bal, 2 * kappa / dm, vh, phih, tol_guard=0.02)
            d_haar_pool = Design(fhp, vhp)

            d_dense_H = exp10.synthesize_pure_bw(mdl_sp, fam_dense, h_u[:, None], kappa / dm, seed=0, **cfg_d)
            d_dense_PDFT = exp10.synthesize_pure_bw(mdl_sp, fam_dense, gF_sp_u[:, None], kappa / dm, seed=0, **cfg_d)

            arms.extend([
                ("Random_Haar_300", d_uhaar),
                ("Matched_K_Haar", d_rhaar_K),
                ("Pool_Selected_Haar_500_Bal", d_haar_pool),
                ("Derand_Dense_On_Honly", d_dense_H),
                ("Derand_Dense_On_Bal", d_dense_Bal),
                ("Derand_Dense_On_PDFT", d_dense_PDFT),
            ])
        else:
            d_uhaar = haar_design(s.n_orb, 200, seed=99)
            arms.extend([
                ("Random_Haar_200", d_uhaar),
                ("Derand_Dense_On_Bal", d_dense_Bal),
            ])

        arms.extend([
            ("Derand_HalfBW_Honly", d_bw_H),
            ("Derand_HalfBW_RHF_Kord", d_rhf_kord),
            ("Derand_HalfBW_SP_Bal", d_bw_Bal),
            ("Derand_HalfBW_SP_Comp", d_bw_Comp),
            ("Derand_HalfBW_SP_PDFT", d_bw_PDFT),
        ])

        proto_out[out_key] = {}
        print(f"\n--- {out_key} ({time.time()-ts:.1f}s) ---", flush=True)
        for label, d in arms:
            deq = to_eq(d)
            cz = float(np.mean([frame_gate_count(f, s.n_orb, order)["cz_linear"] for f in deq.frames]))
            v4 = eval_v4_eq(s, deq, tasks_ex4, B)
            proto_out[out_key][label] = dict(
                K=len(deq.frames),
                CZ=round(cz, 1),
                Var_H=round(float(v4[0]), 3),
                Var_F=round(float(v4[1]), 3),
                Var_C=round(float(v4[2]), 3),
                Var_ot=round(float(v4[3]), 3),
            )
            print(f"  {label:28s} | K={len(deq.frames):3d} CZ={cz:5.1f} | H={v4[0]:7.3f} F={v4[1]:6.3f} C={v4[2]:6.3f} ot={v4[3]:6.3f}", flush=True)

    out05 = dict(
        shot_allocation="equal_1_over_K",
        description=prev05["description"] + " (All arms evaluated under equal shots n_k = B/K.)",
        gradient_geometry=prev05["gradient_geometry"],
        protocol_variances_mEh2=proto_out,
        total_sec=round(time.time() - t0, 1),
    )
    p = DATA_DIR / "results_05_direction_and_dense_eq.json"
    p.write_text(json.dumps(out05, indent=2), encoding="utf-8")
    print(f"\nDONE Benchmark 05 (equal shots) in {out05['total_sec']}s -> {p}", flush=True)


def run_si_prior_and_kappa():
    t0 = time.time()
    print("\n=== SI TABLES S7 & S8 (EQUAL SHOTS 1/K): 4-WAY PRIOR & KAPPA ABLATIONS ===", flush=True)
    kappa0 = 0.005
    prior_out = {}

    for tag, name, bond in [("h2o", "h2o", None), ("n2_1.10", "n2", 1.10), ("n2_2.40", "n2", 2.40), ("h6", "h6", None)]:
        s = build_system(name, bond)
        ch, V = s.chart, s.chart.V
        M = s.n_orb
        ref_pp = perfect_pairing_reference(s.h1, s.eri, s.n_alpha, s.e_core, max_structures=0)
        ref_rhf = build_rhf_ref(s)
        ord_pp = ref_pp.chain_order(M)
        ord_k = exchange_pair_order(s)
        ord_can = list(range(M))
        tasks_ex = np.vstack([s.h_vec, s.gradient_pdft(s.dm1, s.dm2)])
        tasks_pp = np.vstack([s.h_vec, s.gradient_pdft(ref_pp.dm1, ref_pp.dm2)])
        tasks_rhf = np.vstack([s.h_vec, s.gradient_pdft(ref_rhf.dm1, ref_rhf.dm2)])

        mdl_pp = DesignModel(ch, ref_pp, None, tasks_pp, eps=0.05)
        mdl_rhf = DesignModel(ch, ref_rhf, None, tasks_rhf, eps=0.05)
        mdl_mix = DesignModel(ch, ref_rhf, None, tasks_rhf, eps=1.0)

        def make_bal(tasks_r):
            hm, gm = tasks_r[0] @ V, tasks_r[1] @ V
            return np.column_stack([unit(hm), unit(gm)]), kappa0 * 2.0 / ch.dim_meas

        U_pp, a_pp = make_bal(tasks_pp)
        U_rhf, a_rhf = make_bal(tasks_rhf)
        prior_out[tag] = {}
        for lbl, mdl_i, ord_i, (U_i, a_i) in [
            ("SP_full", mdl_pp, ord_pp, (U_pp, a_pp)),
            ("RHF_Kpaired", mdl_rhf, ord_k, (U_rhf, a_rhf)),
            ("RHF_canon", mdl_rhf, ord_can, (U_rhf, a_rhf)),
            ("Smix_RHFg", mdl_mix, ord_k, (U_rhf, a_rhf)),
        ]:
            des = to_eq(exp10.synthesize_pure_bw(mdl_i, LayeredFamily.brickwall(M, ord_i), U_i, a_i, seed=0, delta=0.06))
            v = 1e6 * task_variances(ch, des.frames, des.weights, s.oracle, tasks_ex) / 120_000
            prior_out[tag][lbl] = dict(K=len(des.frames), var_H=round(float(v[0]), 3), var_F=round(float(v[1]), 3))
        print(f"  Prior {tag:8s}: " + " | ".join(f"{k}={d['var_H']:.3f}/{d['var_F']:.3f}" for k, d in prior_out[tag].items()), flush=True)

    # Cr2 24q 3-way prior ablation (SP, RHF K-paired, S_mix+RHFg) at B=240k
    s_cr, ref_cr, mdl_cr_sp, tasks_cr_sp, tasks_cr_ex, fam_cr_sp, ord_cr_sp = exp10.build_mol("cr2_r168_12e12o")
    ch_cr, V_cr = s_cr.chart, s_cr.chart.V
    ref_cr_rhf = build_rhf_ref(s_cr)
    ord_cr_k = exchange_pair_order(s_cr)
    tasks_cr_rhf = np.vstack([s_cr.h_vec, s_cr.gradient_pdft(ref_cr_rhf.dm1, ref_cr_rhf.dm2)])
    mdl_cr_rhf = so.PolynomialDesignModel(ch_cr, ref_cr_rhf, ch_cr.z_from_dm2(ref_cr_rhf.dm2), tasks_cr_rhf, eps=0.05, covariance="reference")
    mdl_cr_mix = so.PolynomialDesignModel(ch_cr, ref_cr_rhf, ch_cr.z_from_dm2(ref_cr_rhf.dm2), tasks_cr_rhf, eps=1.0, covariance="reference")

    U_cr_sp = np.column_stack([unit(tasks_cr_sp[0] @ V_cr), unit(tasks_cr_sp[1] @ V_cr)])
    U_cr_rhf = np.column_stack([unit(tasks_cr_rhf[0] @ V_cr), unit(tasks_cr_rhf[1] @ V_cr)])
    a_cr = kappa0 * 2.0 / ch_cr.dim_meas
    cfg_cr = dict(delta=0.08, max_iter=30, n_init=32, n_rand=128, n_ref=6, steps=(math.pi / 4, math.pi / 8, math.pi / 16), use_stage2=False)
    prior_out["cr2_168_240k"] = {}
    for lbl, mdl_i, ord_i, U_i in [
        ("SP_full", mdl_cr_sp, ord_cr_sp, U_cr_sp),
        ("RHF_Kpaired", mdl_cr_rhf, ord_cr_k, U_cr_rhf),
        ("Smix_RHFg", mdl_cr_mix, ord_cr_k, U_cr_rhf),
    ]:
        des = to_eq(exp10.synthesize_pure_bw(mdl_i, LayeredFamily.brickwall(s_cr.n_orb, ord_i), U_i, a_cr, seed=0, **cfg_cr))
        v = 1e6 * task_variances(ch_cr, des.frames, des.weights, s_cr.oracle, tasks_cr_ex) / 240_000
        prior_out["cr2_168_240k"][lbl] = dict(K=len(des.frames), var_H=round(float(v[0]), 3), var_F=round(float(v[1]), 3))
    print("  Prior cr2_24q: " + " | ".join(f"{k}={d['var_H']:.3f}/{d['var_F']:.3f}" for k, d in prior_out["cr2_168_240k"].items()), flush=True)

    # Kappa sweep (equal shots) on H2O, N2 1.10, Cr2 1.68
    kappa_out = {}
    for tag, name, bond, B in [("h2o", "h2o", None, 120_000), ("n2_1.10", "n2", 1.10, 120_000)]:
        s = build_system(name, bond)
        ch, V = s.chart, s.chart.V
        ref = perfect_pairing_reference(s.h1, s.eri, s.n_alpha, s.e_core, max_structures=0)
        tasks_ref = np.vstack([s.h_vec, s.gradient_pdft(ref.dm1, ref.dm2)])
        tasks_ex = np.vstack([s.h_vec, s.gradient_pdft(s.dm1, s.dm2)])
        mdl = DesignModel(ch, ref, None, tasks_ref, eps=0.05)
        fam = LayeredFamily.brickwall(s.n_orb, ref.chain_order(s.n_orb))
        U_bal = np.column_stack([unit(tasks_ref[0] @ V), unit(tasks_ref[1] @ V)])
        kappa_out[tag] = {}
        for kap in (0.002, 0.005, 0.010, 0.020):
            des = to_eq(exp10.synthesize_pure_bw(mdl, fam, U_bal, kap * 2.0 / ch.dim_meas, seed=0, delta=0.06))
            v = 1e6 * task_variances(ch, des.frames, des.weights, s.oracle, tasks_ex) / B
            t2r = float(1e6 * task_variances(ch, des.frames, des.weights, s.oracle, V.T).sum() / B)
            ev = np.linalg.eigvalsh(information([mdl.factor(f) for f in des.frames], des.weights))
            cond = float(ev[-1] / ev[0])
            kappa_out[tag][f"{kap:.3f}"] = dict(
                K=len(des.frames), var_H=round(float(v[0]), 3), var_F=round(float(v[1]), 3),
                tot_2rdm=round(t2r, 0), cond_M=cond,
            )
            print(f"  Kappa {tag:7s} k={kap:.3f} | K={len(des.frames):2d} H={v[0]:.3f} F={v[1]:.3f} 2RDM={t2r:.0f} cond={cond:.1e}", flush=True)

    kappa_out["cr2_168_240k"] = {}
    for kap in (0.005, 0.010):
        des = to_eq(exp10.synthesize_pure_bw(mdl_cr_sp, fam_cr_sp, U_cr_sp, kap * 2.0 / ch_cr.dim_meas, seed=0, **cfg_cr))
        v = 1e6 * task_variances(ch_cr, des.frames, des.weights, s_cr.oracle, tasks_cr_ex) / 240_000
        t2r = float(1e6 * task_variances(ch_cr, des.frames, des.weights, s_cr.oracle, V_cr.T).sum() / 240_000)
        ev = np.linalg.eigvalsh(information([mdl_cr_sp.factor(f) for f in des.frames], des.weights))
        cond = float(ev[-1] / ev[0])
        kappa_out["cr2_168_240k"][f"{kap:.3f}"] = dict(
            K=len(des.frames), var_H=round(float(v[0]), 3), var_F=round(float(v[1]), 3),
            tot_2rdm=round(t2r, 0), cond_M=cond,
        )
        print(f"  Kappa cr2_24q k={kap:.3f} | K={len(des.frames):2d} H={v[0]:.3f} F={v[1]:.3f} 2RDM={t2r:.0f} cond={cond:.1e}", flush=True)

    out_si = dict(
        shot_allocation="equal_1_over_K",
        prior_ablation=prior_out,
        kappa_sweep=kappa_out,
        total_sec=round(time.time() - t0, 1),
    )
    p = DATA_DIR / "results_si_prior_kappa_eq.json"
    p.write_text(json.dumps(out_si, indent=2), encoding="utf-8")
    print(f"\nDONE SI Prior + Kappa (equal shots) in {out_si['total_sec']}s -> {p}", flush=True)


if __name__ == "__main__":
    run_benchmark_05()
    run_si_prior_and_kappa()
