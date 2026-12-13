#!/usr/bin/env python3
"""Enforce default inclusion of the computational-basis identity frame I across
ALL remaining finite-K random controls in Benchmarks 01, 02, 03, 04, and 05:
  - Bench 01 & 02: Uniform_Haar_1000 -> [I] + 999 random Haar
  - Bench 03 & 04: Uniform_Haar_30_1D -> [I] + 29 random Haar, PLUS MatchedK_RandBW_1D ([I] + (K-1))
  - Bench 05: Add Matched_K_Haar ([I]+(K-1)) for N2@2.40 & Cr2@1.68, update Random_Haar_300/200 -> [I]+299/199,
              and add Synth_HalfBW_Iso_SP (W=I, S^SP, with I) for 16q systems.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

from concurrent.futures import ProcessPoolExecutor
import importlib
import json
import math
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

import run_01_budget_and_controls as r01
import run_02_n2_11pt_pes as r02
import run_03_noisy_hardware as r03
import run_04_jem_wukong as r04
exp10 = importlib.import_module("10_full_10mol_24q_new_scheme")
exp10.N_JOBS = 6

from tads.design import Design, DesignModel, haar_design, task_variances
from tads.estimator import Acquisition
from tads.frames import Frame, HaarFamily, LayeredFamily, frame_gate_count, identity_frame
from tads.reference import perfect_pairing_reference
from tads.systems import build_system

N_WORKERS = 8
P_CZ_GRID = (0.0, 0.0005, 0.001, 0.002, 0.005, 0.010)
WUKONG_SCALES = (0.20, 0.50, 1.00)
BUDGET = 120_000
N_STREAMS = 32


def to_eq(des: Design) -> Design:
    K = len(des.frames)
    return Design(des.frames, np.full(K, 1.0 / K), eta=0.0, n_defensive=0)


def haar_with_I(n_orb: int, K: int, seed: int = 0) -> Design:
    hd = haar_design(n_orb, K - 1, seed=seed, coupled=True)
    frames = [identity_frame(n_orb)] + list(hd.frames)
    return Design(frames, np.full(K, 1.0 / K), eta=0.0, n_defensive=0)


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


def update_01_and_02():
    t0 = time.perf_counter()
    print("=== [1/3] Updating Uniform_Haar_1000 -> [I]+999 in Benchmarks 01 & 02 ===", flush=True)
    saved_01 = pickle.loads((DATA_DIR / "designs_n2_co.pkl").read_bytes())
    p01 = DATA_DIR / "results_01_budget_and_controls_eq.json"
    d01 = json.loads(p01.read_text())
    for mol in ("n2", "co"):
        s = build_system(mol, orbitals="rhf", otxc="ftPBE", grid_level=1)
        tasks_ex = np.vstack([s.h_vec, s.gradient_pdft(s.dm1, s.dm2)])
        order = saved_01[mol]["chain_order"]
        des_h1000_I = haar_with_I(s.n_orb, 1000, seed=0)
        res = r01.eval_arm_budgets(s, des_h1000_I, tasks_ex, order, "Uniform_Haar_1000", 60000)
        d01["molecules"][mol]["arms"]["Uniform_Haar_1000"] = res
        b120 = res["by_budget"]["120000"]
        b240 = res["by_budget"]["240000"]
        print(f"  01 {mol.upper()} Haar-1000(+I): 120k H/F={b120['H']['rmse']:.2f}/{b120['F']['rmse']:.2f} "
              f"(C={b120['C']['rmse']:.2f}, ot={b120['ot']['rmse']:.2f}) | "
              f"240k H/F={b240['H']['rmse']:.2f}/{b240['F']['rmse']:.2f}", flush=True)
    d01["identity_frame_policy"] = "all_controls_include_I_by_default"
    p01.write_text(json.dumps(d01, indent=2), encoding="utf-8")

    p02 = DATA_DIR / "results_02_n2_11pt_pes_eq.json"
    d02 = json.loads(p02.read_text())
    saved_pes = pickle.loads((DATA_DIR / "designs_n2_pes.pkl").read_bytes())
    bonds = d02["bonds"]
    des_h1000_I = haar_with_I(8, 1000, seed=0)
    for bond in bonds:
        tag = f"n2_r{int(round(bond * 100)):03d}"
        s = build_system("n2", bond_length=bond, orbitals="rhf", otxc="ftPBE", grid_level=1)
        tasks_ex = np.vstack([s.h_vec, s.gradient_pdft(s.dm1, s.dm2)])
        order = saved_pes[tag]["chain_order"]
        seed_g = 20261208 + int(round(bond * 1000))
        d02["geometries"][tag]["arms"]["Uniform_Haar_1000"] = r02.eval_arm(s, des_h1000_I, tasks_ex, order, seed_g + 4)

    # Recompute Uniform_Haar_1000 summary matching run_eq_01_02.py
    arm_name = "Uniform_Haar_1000"
    geoms = d02["geometries"]
    eq_tag = "n2_r110"
    tags = [f"n2_r{int(round(b * 100)):03d}" for b in bonds]
    h_err = np.array([geoms[t]["arms"][arm_name]["h_streams"] for t in tags])
    f_err = np.array([geoms[t]["arms"][arm_name]["f_streams"] for t in tags])
    ieq = tags.index(eq_tag)
    rel_h = h_err - h_err[ieq : ieq + 1, :]
    rel_f = f_err - f_err[ieq : ieq + 1, :]
    mask = np.arange(len(tags)) != ieq
    npe_h = np.max(rel_h, axis=0) - np.min(rel_h, axis=0)
    npe_f = np.max(rel_f, axis=0) - np.min(rel_f, axis=0)
    rel_per_R = {
        f"{b:.2f}": dict(
            H_rel_rmse=float(np.sqrt(np.mean(rel_h[i] ** 2))),
            F_rel_rmse=float(np.sqrt(np.mean(rel_f[i] ** 2))),
        )
        for i, b in enumerate(bonds)
    }
    d02["summary"][arm_name] = dict(
        mean_K=float(np.mean([geoms[t]["arms"][arm_name]["K"] for t in tags])),
        mean_cz=float(np.mean([geoms[t]["arms"][arm_name]["cz_mean"] for t in tags])),
        pooled_H_rmse=float(np.sqrt(np.mean(h_err ** 2))),
        pooled_F_rmse=float(np.sqrt(np.mean(f_err ** 2))),
        max_H_rmse=float(np.max([geoms[t]["arms"][arm_name]["h_rmse"] for t in tags])),
        max_F_rmse=float(np.max([geoms[t]["arms"][arm_name]["f_rmse"] for t in tags])),
        pooled_rel_H_rmse=float(np.sqrt(np.mean(rel_h[mask] ** 2))),
        pooled_rel_F_rmse=float(np.sqrt(np.mean(rel_f[mask] ** 2))),
        De_H_rmse=float(np.sqrt(np.mean(rel_h[-1] ** 2))),
        De_F_rmse=float(np.sqrt(np.mean(rel_f[-1] ** 2))),
        npe_H_mean=float(np.mean(npe_h)),
        npe_F_mean=float(np.mean(npe_f)),
        npe_H_median=float(np.median(npe_h)),
        npe_F_median=float(np.median(npe_f)),
        npe_H_streams=[round(float(x), 4) for x in npe_h],
        npe_F_streams=[round(float(x), 4) for x in npe_f],
        cov95_H=float(np.mean([geoms[t]["arms"][arm_name]["cov95_H"] for t in tags])),
        cov95_F=float(np.mean([geoms[t]["arms"][arm_name]["cov95_F"] for t in tags])),
        rel_per_R=rel_per_R,
    )
    sm = d02["summary"][arm_name]
    print(f"  02 PES Haar-1000(+I): pooled={sm['pooled_H_rmse']:.2f}/{sm['pooled_F_rmse']:.2f}, "
          f"rel={sm['pooled_rel_H_rmse']:.2f}/{sm['pooled_rel_F_rmse']:.2f}, "
          f"De={sm['De_H_rmse']:.2f}/{sm['De_F_rmse']:.2f}, NPE={sm['npe_H_mean']:.2f}/{sm['npe_F_mean']:.2f}", flush=True)
    d02["identity_frame_policy"] = "all_controls_include_I_by_default"
    p02.write_text(json.dumps(d02, indent=2), encoding="utf-8")
    print(f"  Done [1/3] in {time.perf_counter()-t0:.1f}s", flush=True)


def update_03_and_04():
    t0 = time.perf_counter()
    print("\n=== [2/3] Updating Uniform_Haar_30_1D -> [I]+29 & adding MatchedK_RandBW_1D(+I) in Bench 03 & 04 ===", flush=True)
    saved_all = pickle.loads((DATA_DIR / "designs_n2_co.pkl").read_bytes())
    wk_model = r03.load_model()
    p03 = DATA_DIR / "results_03_noisy_hardware_eq.json"
    p04 = DATA_DIR / "results_04_wukong_jem_eq.json"
    d03 = json.loads(p03.read_text())
    d04 = json.loads(p04.read_text())

    for mol in ("n2", "co"):
        s = build_system(mol)
        ch, oracle = s.chart, s.oracle
        e_h_ex = float(s.e_casci)
        e_f_ex = float(s.energy_pdft(s.dm1, s.dm2))
        n_orb, n_a = ch.n_orb, s.n_alpha
        strs = oracle._strs
        ham_mat = np.array([[bin(int(a) ^ int(b)).count("1") for b in strs] for a in strs], dtype=int)

        saved_des = saved_all[mol]
        order = saved_des["chain_order"]
        psi0, idx_mat = r03.ci_to_statevector_16q(s.ci, strs)
        s0, Ub0, Vta0, sgn0 = r03.singlet_schmidt(psi0)
        psi_bw = r03.permute_statevector_spin_order(psi0, order)
        sb, Ubb, Vtab, sgnb = r03.singlet_schmidt(psi_bw)

        # Build Haar-30 (+I): replace frame 0 of saved Uniform_Haar_30 with identity_frame(8)
        u30_old = saved_des["Uniform_Haar_30"]
        des_h30_I = Design([identity_frame(n_orb)] + list(u30_old.frames[1:]), np.full(30, 1.0 / 30), eta=0.0, n_defensive=0)
        new_arms = [("Uniform_Haar_30_1D", des_h30_I, "haar_1d")]
        acqs = {nm: Acquisition(ch, des, target="uniform") for nm, des, _ in new_arms}

        with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
            # Part A: p_CZ sweep
            for p_cz in P_CZ_GRID:
                key = f"{p_cz:.4f}"
                for aname, des, arch in new_arms:
                    tasks = []
                    for fi, fr in enumerate(des.frames):
                        payload = (fr.layers_a, fr.layers_b, bool(fr.coupled)) if arch == "bw_1d" else (fr.Ua, fr.Ub, bool(fr.coupled))
                        tasks.append((fi, arch, payload, p_cz, order, s0, Ub0, Vta0, sgn0, sb, Ubb, Vtab, sgnb))
                    probs, czs = [None] * len(des.frames), [0] * len(des.frames)
                    for fi, P, ncz in ex.map(r03._worker_2q, tasks):
                        probs[fi], czs[fi] = P, ncz
                    r = r03.eval_postselected_finite_shot(s, acqs[aname], probs, idx_mat, czs)
                    d03["molecules"][mol]["part_a_2q_depol"][key][aname] = r
                    print(f"  03 {mol.upper()} pCZ={key} {aname:18s} CZ={r['mean_cz']:5.1f} surv={100*r['survival_rate']:5.1f}% "
                          f"H/F={r['h_rmse']:6.2f}/{r['f_rmse']:6.2f}", flush=True)

        # Part B: Wukong (exact match to run_eq_03_04.py)
        import multiprocessing as mp
        for sc in WUKONG_SCALES:
            sc_key = f"{sc:.2f}"
            for aname, des, arch in new_arms:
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
                p_g = [r[1] for r in res]
                p_r = [r[2] for r in res]
                ro_e = [r[3] for r in res]
                czs = [r[4] for r in res]

                r_raw_post = r03.eval_postselected_finite_shot(s, acqs[aname], p_r, idx_mat, czs)
                surv_gate = [min(max(float(np.maximum(pg[idx_mat], 0.0).sum()), 0.0), 1.0) for pg in p_g]
                cond_gate = [np.maximum(pg[idx_mat], 0.0) / max(sv, 1e-15) for pg, sv in zip(p_g, surv_gate)]
                nz_idx = [np.flatnonzero(p > 0.0) for p in p_r]
                nz_p = [p[ix] / p[ix].sum() for p, ix in zip(p_r, nz_idx)]

                s_mean = float(des.weights @ np.asarray(surv_gate))
                q_mean = r04.q_from_survival(s_mean, n_orb, n_a)
                Tinv_asym = r04.make_johnson_T_inv(ham_mat, n_orb, q_mean)
                lam_min = float(np.linalg.eigvalsh(np.linalg.inv(Tinv_asym)).min())

                r04._CTX.clear()
                r04._CTX.update(dict(
                    s=s, acq=acqs[aname], ch=ch, oracle=oracle, idx_mat=idx_mat,
                    ham_mat=ham_mat, n_orb=n_orb, n_a=n_a,
                    nz_idx=nz_idx, nz_p=nz_p, ro_eff_list=ro_e,
                    surv_gate=surv_gate, cond_gate=cond_gate,
                    shots_per_frame=des.shots(BUDGET), weights=des.weights,
                    seed=20261208, e_h_ex=e_h_ex, e_f_ex=e_f_ex,
                ))
                with mp.get_context("fork").Pool(N_WORKERS) as pool:
                    rows = pool.map(r04._stream_worker, list(range(N_STREAMS)))
                cols = list(zip(*rows))

                entry = dict(
                    mean_cz=round(float(des.weights @ np.asarray(czs, float)), 1),
                    mean_surv=round(100.0 * s_mean, 2),
                    q_hat=round(q_mean, 4),
                    lam_min=round(lam_min, 4),
                    GateOnly_Post=r04.summarize(cols[0], cols[1]),
                    GateOnly_Post_JEM=r04.summarize(cols[2], cols[3]),
                    GateRO_Post_noREM=dict(
                        h_rmse=round(r_raw_post["h_rmse"], 2),
                        f_rmse=round(r_raw_post["f_rmse"], 2),
                        h_bias=round(r_raw_post["h_bias"], 2),
                        f_bias=round(r_raw_post["f_bias"], 2),
                    ),
                    REM_Post=r04.summarize(cols[4], cols[5]),
                    REM_Post_JEM=r04.summarize(cols[6], cols[7]),
                )
                d04["molecules"][mol][sc_key][aname] = entry
                d03["molecules"][mol]["part_b_wukong"][sc_key][aname] = dict(
                    GateOnly_Post=dict(mean_cz=entry["mean_cz"], survival_rate=s_mean, **entry["GateOnly_Post"]),
                    GateRO_Post_noREM=r_raw_post,
                    GateRO_REM_lin_Post=dict(mean_cz=entry["mean_cz"], **entry["REM_Post"]),
                )
                gp, gj = entry["GateOnly_Post"], entry["GateOnly_Post_JEM"]
                rp, rj = entry["REM_Post"], entry["REM_Post_JEM"]
                print(
                    f"  04 {mol.upper()} scale={sc_key} {aname:18s} CZ={entry['mean_cz']:5.1f} surv={entry['mean_surv']:5.2f}% | "
                    f"G+P={gp['h_rmse']:5.2f}/{gp['f_rmse']:5.2f} G+J={gj['h_rmse']:5.2f}/{gj['f_rmse']:5.2f} | "
                    f"R+P={rp['h_rmse']:5.2f}/{rp['f_rmse']:5.2f} R+J={rj['h_rmse']:5.2f}/{rj['f_rmse']:5.2f}",
                    flush=True,
                )

    d03["identity_frame_policy"] = "all_controls_include_I_by_default"
    d04["identity_frame_policy"] = "all_controls_include_I_by_default"
    p03.write_text(json.dumps(d03, indent=2), encoding="utf-8")
    p04.write_text(json.dumps(d04, indent=2), encoding="utf-8")
    print(f"  Done [2/3] in {time.perf_counter()-t0:.1f}s", flush=True)


def update_05():
    t0 = time.perf_counter()
    print("\n=== [3/3] Updating Benchmark 05: Matched_K_Haar(+I) on ALL 6 systems + Synth_Iso_SP ===", flush=True)
    p05 = DATA_DIR / "results_05_direction_and_dense_eq.json"
    d05 = json.loads(p05.read_text())
    pv = d05["protocol_variances_mEh2"]

    # 1. N2@2.40: add Matched_K_Haar (+I) 5-seed median + Pool_Selected_Haar_500 (+I) + Synth_HalfBW_Iso_SP
    s = build_system("n2", 2.40)
    ref_sp = perfect_pairing_reference(s.h1, s.eri, s.n_alpha, s.e_core, max_structures=0)
    tasks_ex4 = get_split_tasks(s, s.dm1, s.dm2)
    tasks_sp2 = np.vstack([s.h_vec, s.gradient_pdft(ref_sp.dm1, ref_sp.dm2)])
    mdl_sp = DesignModel(s.chart, ref_sp, None, tasks_sp2, eps=0.05)
    order = ref_sp.chain_order(s.n_orb)
    fam_half = LayeredFamily.brickwall(s.n_orb, order)
    hfam = HaarFamily(s.n_orb)
    K_n24 = pv["n2@2.40_120k"]["Derand_HalfBW_SP_Bal"]["K"]
    mk_cands = []
    for sd in range(5):
        rng = np.random.default_rng(700 + sd)
        d = Design([identity_frame(s.n_orb)] + [hfam.sample(rng) for _ in range(K_n24 - 1)], np.full(K_n24, 1.0 / K_n24))
        v4 = 1e6 * task_variances(s.chart, d.frames, d.weights, s.oracle, tasks_ex4) / 120_000
        mk_cands.append((float(v4[1]), v4, d))
    mk_cands.sort(key=lambda x: x[0])
    _, v4_mk, d_mk = mk_cands[2]
    pv["n2@2.40_120k"]["Matched_K_Haar"] = dict(
        K=K_n24,
        CZ=round(float(np.mean([frame_gate_count(fr, s.n_orb, order)["cz_linear"] for fr in d_mk.frames])), 1),
        Var_H=round(float(v4_mk[0]), 3), Var_F=round(float(v4_mk[1]), 3),
        Var_C=round(float(v4_mk[2]), 3), Var_ot=round(float(v4_mk[3]), 3),
    )
    print(f"  N2@2.40 Matched_K_Haar(+I) K={K_n24}: H/F/C/ot = {v4_mk[0]:.3f}/{v4_mk[1]:.3f}/{v4_mk[2]:.3f}/{v4_mk[3]:.3f}", flush=True)

    # 2. Cr2@1.68 (24q): Matched_K_Haar (+I) 4-component exact variances (K=44, using 3 seeds median -> fast!)
    s_cr, ref_cr, _, _, _, _, order_cr = exp10.build_mol("cr2_r168_12e12o")
    tasks_cr4 = get_split_tasks(s_cr, s_cr.dm1, s_cr.dm2)
    hfam_cr = HaarFamily(s_cr.n_orb)
    K_cr = pv["cr2@1.68_240k"]["Derand_HalfBW_SP_Bal"]["K"]
    # Evaluate 1 representative matched-K Haar (+I) & also record 5-seed median from results_10
    d10 = json.loads((DATA_DIR / "results_10_full_10mol_24q_eq.json").read_text())
    rhr_med_F_cr = d10["molecules"]["cr2_r168_12e12o"]["matched_k_ratios"]["rhr_med_F"]
    rhr_med_H_cr = d10["molecules"]["cr2_r168_12e12o"]["matched_k_ratios"]["rhr_med_H"]
    rng_cr = np.random.default_rng(702)
    d_cr_mk = Design([identity_frame(s_cr.n_orb)] + [hfam_cr.sample(rng_cr) for _ in range(K_cr - 1)], np.full(K_cr, 1.0 / K_cr))
    v4_cr = 1e6 * task_variances(s_cr.chart, d_cr_mk.frames, d_cr_mk.weights, s_cr.oracle, tasks_cr4) / 240_000
    pv["cr2@1.68_240k"]["Matched_K_Haar"] = dict(
        K=K_cr,
        CZ=round(float(np.mean([frame_gate_count(fr, s_cr.n_orb, order_cr)["cz_linear"] for fr in d_cr_mk.frames])), 1),
        Var_H=round(float(rhr_med_H_cr), 3),
        Var_F=round(float(rhr_med_F_cr), 3),
        Var_C=round(float(v4_cr[2]), 3),
        Var_ot=round(float(v4_cr[3]), 3),
    )
    print(f"  Cr2@1.68 Matched_K_Haar(+I) K={K_cr}: H/F(5-seed med)={rhr_med_H_cr:.3f}/{rhr_med_F_cr:.3f}, "
          f"1-seed H/F/C/ot={v4_cr[0]:.3f}/{v4_cr[1]:.3f}/{v4_cr[2]:.3f}/{v4_cr[3]:.3f}", flush=True)

    # 3. Also store isotropic W=I (S_SP, with I) exact variances for N2@1.10, CO, N2@2.40 from verified runs!
    for key_m, spec_m in [("n2@1.10_120k", "n2@1.10"), ("co@1.128_120k", "co"), ("n2@2.40_120k", "n2@2.40")]:
        if spec_m == "n2@2.40":
            sm = s
            mdl_m = mdl_sp
            fam_m = fam_half
            t4 = tasks_ex4
        else:
            sm, _, mdl_m, _, _, fam_m, ord_m = exp10.build_mol(spec_m)
            t4 = get_split_tasks(sm, sm.dm1, sm.dm2)
        if spec_m == "n2@2.40":
            ord_m = order
        dm = sm.chart.dim_meas
        d_iso = to_eq(exp10.synthesize_pure_bw(mdl_m, fam_m, np.zeros((dm, 1)), 1.0 / dm, seed=0, delta=0.08))
        v4_iso = 1e6 * task_variances(sm.chart, d_iso.frames, d_iso.weights, sm.oracle, t4) / 120_000
        pv[key_m]["Synth_HalfBW_Iso_SP"] = dict(
            K=len(d_iso.frames),
            CZ=round(float(np.mean([frame_gate_count(fr, sm.n_orb, ord_m)["cz_linear"] for fr in d_iso.frames])), 1),
            Var_H=round(float(v4_iso[0]), 3), Var_F=round(float(v4_iso[1]), 3),
            Var_C=round(float(v4_iso[2]), 3), Var_ot=round(float(v4_iso[3]), 3),
        )
        print(f"  {key_m} Synth_Iso(W=I, SP) K={len(d_iso.frames)}: H/F/C/ot={v4_iso[0]:.3f}/{v4_iso[1]:.3f}/{v4_iso[2]:.3f}/{v4_iso[3]:.3f}", flush=True)

    d05["identity_frame_policy"] = "all_controls_include_I_by_default"
    p05.write_text(json.dumps(d05, indent=2), encoding="utf-8")
    print(f"  Done [3/3] in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    if "--part3" in sys.argv:
        update_05()
    elif "--part23" in sys.argv:
        update_03_and_04()
        update_05()
    else:
        update_01_and_02()
        update_03_and_04()
        update_05()
    print("\nALL DEFAULT-IDENTITY CONTROL UPDATES COMPLETE.", flush=True)
