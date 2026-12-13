#!/usr/bin/env python3
"""Run Derandomize_Dense_H (pure full-depth O(n), changing ONLY W_Bal -> W_H in Eq. 16,
keeping SP reference, exchange-paired chain, kappa=0.005, equal shots, default I, and
5-fold split weighted least squares identical) across Benchmarks 01, 02, 03, and 04:
  - Benchmark 01: N2 (1.10 A) & CO (1.128 A) budget scan {12k..240k} + CO components
  - Benchmark 02: 11-point N2 PES (0.80 -> 2.50 A, 120k shots, 32 streams)
  - Benchmark 03: 16q N2 & CO 1D p_CZ depolarizing sweep
  - Benchmark 04: 16q N2 & CO calibrated Origin Wukong-180-2 + J-EM
Updates existing *_eq.json files in place (preserving all existing arms untouched)
and caches designs in data/designs_dense_Honly.pkl.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

from concurrent.futures import ProcessPoolExecutor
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
]

import numpy as np

from tads.design import Design, DesignModel
from tads.estimator import Acquisition
from tads.frames import LayeredFamily, identity_frame
from tads.reference import perfect_pairing_reference
from tads.systems import build_system

import pure_bw_solver as solver
import run_01_budget_and_controls as r01
import run_02_n2_11pt_pes as r02
import run_03_noisy_hardware as r03
import run_04_jem_wukong as r04
solver.N_JOBS = 6

KAPPA = 0.005
N_WORKERS = 6
BUDGET = 120_000
N_STREAMS = 32
BONDS = (0.80, 0.90, 1.00, 1.10, 1.25, 1.45, 1.60, 1.80, 2.00, 2.20, 2.50)
P_CZ_GRID = (0.0, 0.0005, 0.001, 0.002, 0.005, 0.010)
WUKONG_SCALES = (0.20, 0.50, 1.00)

CFG_SMALL = dict(
    delta=0.06,
    max_iter=35,
    n_init=24,
    n_rand=192,
    n_ref=6,
    steps=(math.pi / 4, math.pi / 8, math.pi / 16, math.pi / 32, math.pi / 64),
    use_stage2=True,
)


def make_honly_W(tasks_ref, V, kappa=KAPPA):
    dm = V.shape[1]
    h_m = tasks_ref[0] @ V
    hn = h_m / np.linalg.norm(h_m)
    return hn[:, None], kappa * 1.0 / dm


def to_eq_with_id(des: Design, n_orb: int) -> Design:
    frames = list(des.frames)
    has_id = any(np.max(np.abs(np.abs(f.Ua) - np.eye(n_orb))) < 1e-8 for f in frames)
    if not has_id:
        frames = [identity_frame(n_orb)] + frames
    K = len(frames)
    return Design(
        frames,
        np.full(K, 1.0 / K),
        criterion=des.criterion,
        efficiency_bound=des.efficiency_bound,
        eta=0.0,
        n_defensive=0,
        converged=des.converged,
        n_evaluations=des.n_evaluations,
        seconds=des.seconds,
    )


def main():
    t0 = time.time()
    saved_n2_co = pickle.loads((DATA_DIR / "designs_n2_co.pkl").read_bytes())
    saved_pes = pickle.loads((DATA_DIR / "designs_n2_pes.pkl").read_bytes())
    d01_path = DATA_DIR / "results_01_budget_and_controls_eq.json"
    d02_path = DATA_DIR / "results_02_n2_11pt_pes_eq.json"
    d03_path = DATA_DIR / "results_03_noisy_hardware_eq.json"
    d04_path = DATA_DIR / "results_04_wukong_jem_eq.json"
    d01 = json.loads(d01_path.read_text())
    d02 = json.loads(d02_path.read_text())
    d03 = json.loads(d03_path.read_text())
    d04 = json.loads(d04_path.read_text())

    cached_designs = {"bench01": {}, "bench02": {}}

    # =========================================================================
    # BENCHMARK 01: N2 (1.10 A) & CO (1.128 A) across B in {12k..240k}
    # =========================================================================
    print("=== BENCHMARK 01: Derandomize_Dense_H (W_H, L=n, equal shots) ===", flush=True)
    for mol in ("n2", "co"):
        ts = time.time()
        s = build_system(mol)
        ch, V = s.chart, s.chart.V
        ref = perfect_pairing_reference(s.h1, s.eri, s.n_alpha, s.e_core, max_structures=0)
        tasks_ref = np.vstack([s.h_vec, s.gradient_pdft(ref.dm1, ref.dm2)])
        tasks_ex = np.vstack([s.h_vec, s.gradient_pdft(s.dm1, s.dm2)])
        mdl = DesignModel(ch, ref, None, tasks_ref, eps=0.05)

        order = saved_n2_co[mol]["chain_order"]
        fam_dense = LayeredFamily.brickwall(s.n_orb, order, n_layers=s.n_orb)
        U_h, a_h = make_honly_W(tasks_ref, V, KAPPA)
        des_raw = solver.synthesize_pure_bw(mdl, fam_dense, U_h, a_h, seed=0, **CFG_SMALL)
        des_h = to_eq_with_id(des_raw, s.n_orb)
        cached_designs["bench01"][mol] = dict(chain_order=list(order), design=des_h)

        res = r01.eval_arm_budgets(s, des_h, tasks_ex, order, "Derandomize_Dense_H", 60000)
        res["synth_s"] = round(float(des_raw.seconds), 2)
        res["eff_bound"] = round(float(des_raw.efficiency_bound), 4)
        res["has_identity"] = True
        d01["molecules"][mol]["arms"]["Derandomize_Dense_H"] = res

        b60 = res["by_budget"]["60000"]
        b120 = res["by_budget"]["120000"]
        b240 = res["by_budget"]["240000"]
        bal120 = d01["molecules"][mol]["arms"]["Derandomize_Dense_Balance"]["by_budget"]["120000"]
        print(
            f"  {mol.upper():3s} H-only (K={res['K']:2d}, CZ={res['cz_mean']:5.1f}, synth={res['synth_s']:5.1f}s) | "
            f"60k H/F={b60['H']['rmse']:4.2f}/{b60['F']['rmse']:4.2f} | "
            f"120k H={b120['H']['rmse']:4.2f}(bnd {b120['bound_H']:4.2f}) "
            f"F={b120['F']['rmse']:4.2f}(bnd {b120['bound_F']:4.2f} vs Bal {bal120['bound_F']:4.2f}) "
            f"C={b120['C']['rmse']:4.2f} ot={b120['ot']['rmse']:4.2f} | "
            f"240k H/F={b240['H']['rmse']:4.2f}/{b240['F']['rmse']:4.2f} | "
            f"elapsed={time.time()-ts:.1f}s",
            flush=True,
        )

    d01_path.write_text(json.dumps(d01, indent=2), encoding="utf-8")
    print(f"Updated {d01_path}", flush=True)

    # =========================================================================
    # BENCHMARK 02: 11-Point N2 PES (0.80 -> 2.50 A, B=120k, 32 streams)
    # =========================================================================
    print("\n=== BENCHMARK 02: 11-Point N2 PES Derandomize_Dense_H ===", flush=True)
    geoms = d02["geometries"]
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
        if abs(bond - 1.10) < 1e-9 and list(order) == cached_designs["bench01"]["n2"]["chain_order"]:
            des_h = cached_designs["bench01"]["n2"]["design"]
            synth_s = float(d01["molecules"]["n2"]["arms"]["Derandomize_Dense_H"]["synth_s"])
        else:
            fam_dense = LayeredFamily.brickwall(s.n_orb, order, n_layers=s.n_orb)
            U_h, a_h = make_honly_W(tasks_ref, V, KAPPA)
            des_raw = solver.synthesize_pure_bw(mdl, fam_dense, U_h, a_h, seed=0, **CFG_SMALL)
            des_h = to_eq_with_id(des_raw, s.n_orb)
            synth_s = float(des_raw.seconds)

        cached_designs["bench02"][tag] = dict(bond=bond, chain_order=list(order), design=des_h)
        seed_g = 20261208 + int(round(bond * 1000))
        res_g = r02.eval_arm(s, des_h, tasks_ex, order, seed_g + 5)
        res_g["synth_s"] = round(synth_s, 2)
        geoms[tag]["arms"]["Derandomize_Dense_H"] = res_g

        bal_g = geoms[tag]["arms"]["Derandomize_Dense_Balance"]
        print(
            f"  [R={bond:4.2f}A] H-only K={res_g['K']:2d} CZ={res_g['cz_mean']:5.1f} | "
            f"H-only H/F={res_g['h_rmse']:4.2f}/{res_g['f_rmse']:4.2f} (bnd {res_g['bound_H']:4.2f}/{res_g['bound_F']:4.2f}) | "
            f"Bal H/F={bal_g['h_rmse']:4.2f}/{bal_g['f_rmse']:4.2f} (bnd {bal_g['bound_H']:4.2f}/{bal_g['bound_F']:4.2f}) | {time.time()-tg:.1f}s",
            flush=True,
        )

    ordered = [f"n2_r{int(round(b * 100)):03d}" for b in BONDS]
    idx_eq = BONDS.index(1.10)
    idx_far = BONDS.index(2.50)
    arm_name = "Derandomize_Dense_H"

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
    d02["summary"][arm_name] = dict(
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
        De_H_rmse=float(np.sqrt(np.mean(de_H ** 2))),
        De_H_bias=float(np.mean(de_H)),
        De_F_rmse=float(np.sqrt(np.mean(de_F ** 2))),
        De_F_bias=float(np.mean(de_F)),
        npe_H_streams=[float(v) for v in npe_H],
        npe_F_streams=[float(v) for v in npe_F],
        cov95_H=float(np.mean([geoms[t]["arms"][arm_name]["cov95_H"] for t in ordered])),
        cov95_F=float(np.mean([geoms[t]["arms"][arm_name]["cov95_F"] for t in ordered])),
        mean_K=float(np.mean([geoms[t]["arms"][arm_name]["K"] for t in ordered])),
        mean_cz=float(np.mean([geoms[t]["arms"][arm_name]["cz_mean"] for t in ordered])),
        rel_per_R=rel_per_R,
    )

    d02_path.write_text(json.dumps(d02, indent=2), encoding="utf-8")
    (DATA_DIR / "designs_dense_Honly.pkl").write_bytes(pickle.dumps(cached_designs))

    s_sum = d02["summary"][arm_name]
    b_sum = d02["summary"]["Derandomize_Dense_Balance"]
    print("\n=== PES SUMMARY: Derandomize_Dense_H vs Balance ===", flush=True)
    print(f"  Mean K/CZ: H-only={s_sum['mean_K']:.1f}/{s_sum['mean_cz']:.1f} | Bal={b_sum['mean_K']:.1f}/{b_sum['mean_cz']:.1f}", flush=True)
    print(f"  Pooled RMSE H/F:   H-only={s_sum['pooled_H_rmse']:.2f}/{s_sum['pooled_F_rmse']:.2f} (bnd {s_sum['pooled_H_bound']:.2f}/{s_sum['pooled_F_bound']:.2f}) | Bal={b_sum['pooled_H_rmse']:.2f}/{b_sum['pooled_F_rmse']:.2f}", flush=True)
    print(f"  Max pointwise H/F: H-only={s_sum['max_pointwise_H_rmse']:.2f}/{s_sum['max_pointwise_F_rmse']:.2f} | Bal={b_sum['max_pointwise_H_rmse']:.2f}/{b_sum['max_pointwise_F_rmse']:.2f}", flush=True)
    print(f"  Pooled rel H/F:    H-only={s_sum['pooled_rel_H_rmse']:.2f}/{s_sum['pooled_rel_F_rmse']:.2f} | Bal={b_sum['pooled_rel_H_rmse']:.2f}/{b_sum['pooled_rel_F_rmse']:.2f}", flush=True)
    print(f"  De RMSE H/F:       H-only={s_sum['De_H_rmse']:.2f}/{s_sum['De_F_rmse']:.2f} | Bal={b_sum['De_H_rmse']:.2f}/{b_sum['De_F_rmse']:.2f}", flush=True)
    print(f"  Mean NPE H/F:      H-only={s_sum['mean_NPE_H']:.2f}/{s_sum['mean_NPE_F']:.2f} | Bal={b_sum['mean_NPE_H']:.2f}/{b_sum['mean_NPE_F']:.2f}", flush=True)

    # =========================================================================
    # BENCHMARKS 03 & 04: 16q 1D p_CZ sweep & Calibrated Origin Wukong-180-2 + J-EM
    # =========================================================================
    print("\n=== BENCHMARKS 03 & 04: Derandomize_Dense_H_1D Noisy + Wukong J-EM ===", flush=True)
    wk_model = r03.load_model()
    aname = "Derandomize_Dense_H_1D"
    for mol in ("n2", "co"):
        print(f"\n--- {aname} on {mol.upper()} ---", flush=True)
        s = build_system(mol)
        ch, oracle = s.chart, s.oracle
        e_h_ex = float(s.e_casci)
        e_f_ex = float(s.energy_pdft(s.dm1, s.dm2))
        n_orb, n_a = ch.n_orb, s.n_alpha
        strs = oracle._strs
        ham_mat = np.array([[bin(int(a) ^ int(b)).count("1") for b in strs] for a in strs], dtype=int)

        order = cached_designs["bench01"][mol]["chain_order"]
        des = cached_designs["bench01"][mol]["design"]
        psi0, idx_mat = r03.ci_to_statevector_16q(s.ci, strs)
        s0, Ub0, Vta0, sgn0 = r03.singlet_schmidt(psi0)
        psi_bw = r03.permute_statevector_spin_order(psi0, order)
        sb, Ubb, Vtab, sgnb = r03.singlet_schmidt(psi_bw)
        acq = Acquisition(ch, des, target="uniform")

        with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
            for p_cz in P_CZ_GRID:
                key = f"{p_cz:.4f}"
                tasks = [
                    (fi, "bw_1d", (fr.layers_a, fr.layers_b, bool(fr.coupled)), p_cz, order, s0, Ub0, Vta0, sgn0, sb, Ubb, Vtab, sgnb)
                    for fi, fr in enumerate(des.frames)
                ]
                probs, czs = [None] * len(des.frames), [0] * len(des.frames)
                for fi, P, ncz in ex.map(r03._worker_2q, tasks):
                    probs[fi], czs[fi] = P, ncz
                r = r03.eval_postselected_finite_shot(s, acq, probs, idx_mat, czs)
                d03["molecules"][mol]["part_a_2q_depol"][key][aname] = r
                bal_r = d03["molecules"][mol]["part_a_2q_depol"][key]["Derandomize_Dense_Balance_1D"]
                print(
                    f"  p_CZ={key} | H-only CZ={r['mean_cz']:5.1f} surv={100*r['survival_rate']:5.1f}% H/F={r['h_rmse']:5.2f}/{r['f_rmse']:5.2f} "
                    f"| Bal H/F={bal_r['h_rmse']:5.2f}/{bal_r['f_rmse']:5.2f}",
                    flush=True,
                )

        for sc in WUKONG_SCALES:
            sc_key = f"{sc:.2f}"
            tasks = [
                (fi, "bw_1d", (fr.layers_a, fr.layers_b, bool(fr.coupled)), sc, wk_model, order, s0, Ub0, Vta0, sb, Ubb, Vtab)
                for fi, fr in enumerate(des.frames)
            ]
            with mp.get_context("fork").Pool(N_WORKERS) as pool:
                res = sorted(pool.map(r03._worker_wukong, tasks), key=lambda x: x[0])
            p_g = [r[1] for r in res]
            p_r = [r[2] for r in res]
            ro_e = [r[3] for r in res]
            czs = [r[4] for r in res]

            r_raw_post = r03.eval_postselected_finite_shot(s, acq, p_r, idx_mat, czs)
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
                s=s, acq=acq, ch=ch, oracle=oracle, idx_mat=idx_mat,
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
            gj, rp, rj = entry["GateOnly_Post_JEM"], entry["REM_Post"], entry["REM_Post_JEM"]
            bal_j = d04["molecules"][mol][sc_key]["Derandomize_Dense_Balance_1D"]
            print(
                f"  Wukong {sc_key}x | H-only CZ={entry['mean_cz']:5.1f} surv={entry['mean_surv']:5.1f}% | "
                f"Gate+JEM H/F={gj['h_rmse']:4.2f}/{gj['f_rmse']:4.2f} (Bal {bal_j['GateOnly_Post_JEM']['f_rmse']:4.2f}) | "
                f"REM+Post H/F={rp['h_rmse']:5.2f}/{rp['f_rmse']:5.2f} | "
                f"REM+JEM H/F={rj['h_rmse']:5.2f}/{rj['f_rmse']:5.2f} (Bal {bal_j['REM_Post_JEM']['f_rmse']:4.2f})",
                flush=True,
            )

    d03_path.write_text(json.dumps(d03, indent=2), encoding="utf-8")
    d04_path.write_text(json.dumps(d04, indent=2), encoding="utf-8")
    print(f"\nALL BENCHMARKS 01-04 H-ONLY DONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
