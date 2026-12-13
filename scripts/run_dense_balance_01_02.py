#!/usr/bin/env python3
"""Synthesize and evaluate Derandomize-dense-balance (full-depth L=n O(n) circuits
under the identical Balanced objective W_Bal, SP reference, kappa=0.005, equal shots 1/K,
and 5-fold split WLS estimator) to replace Uniform_Haar_1000 in Benchmarks 01 & 02.

Updates in-place (preserving all other arms untouched):
  - data/results_01_budget_and_controls_eq.json  (adds 'Derandomize_Dense_Balance')
  - data/results_02_n2_11pt_pes_eq.json          (adds 'Derandomize_Dense_Balance' & summary)
  - data/designs_dense_balance.pkl               (caches synthesized full-depth designs)
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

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
]

import numpy as np

from tads.design import Design, DesignModel
from tads.frames import LayeredFamily, identity_frame
from tads.reference import perfect_pairing_reference
from tads.systems import build_system

import pure_bw_solver as solver
import run_01_budget_and_controls as r01
import run_02_n2_11pt_pes as r02

KAPPA = 0.005
BONDS = (0.80, 0.90, 1.00, 1.10, 1.25, 1.45, 1.60, 1.80, 2.00, 2.20, 2.50)

CFG_SMALL = dict(
    delta=0.06,
    max_iter=35,
    n_init=24,
    n_rand=192,
    n_ref=6,
    steps=(math.pi / 4, math.pi / 8, math.pi / 16, math.pi / 32, math.pi / 64),
    use_stage2=True,
)


def to_eq_with_id(des: Design, n_orb: int) -> Design:
    """Convert to equal shots (1/K) and verify the default identity frame I is present."""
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
    d01 = json.loads(d01_path.read_text())
    d02 = json.loads(d02_path.read_text())

    cached_designs = {"bench01": {}, "bench02": {}}

    # =========================================================================
    # BENCHMARK 01: N2 (1.10 A) & CO (1.128 A) across B in {12k..240k}
    # =========================================================================
    print("=== BENCHMARK 01: Derandomize-dense-balance (L=n, equal shots 1/K) ===", flush=True)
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
        U_bal, a_bal = solver.make_balanced_W(tasks_ref, V, KAPPA)
        des_raw = solver.synthesize_pure_bw(mdl, fam_dense, U_bal, a_bal, seed=0, **CFG_SMALL)
        des_dense = to_eq_with_id(des_raw, s.n_orb)
        cached_designs["bench01"][mol] = dict(chain_order=list(order), design=des_dense)

        res = r01.eval_arm_budgets(s, des_dense, tasks_ex, order, "Derandomize_Dense_Balance", 60000)
        res["synth_s"] = round(float(des_raw.seconds), 2)
        res["eff_bound"] = round(float(des_raw.efficiency_bound), 4)
        res["has_identity"] = True
        d01["molecules"][mol]["arms"]["Derandomize_Dense_Balance"] = res

        b60 = res["by_budget"]["60000"]
        b120 = res["by_budget"]["120000"]
        b240 = res["by_budget"]["240000"]
        print(
            f"  {mol.upper():3s} (K={res['K']:2d}, CZ={res['cz_mean']:5.1f}, synth={res['synth_s']:5.1f}s) | "
            f"60k H/F={b60['H']['rmse']:4.2f}/{b60['F']['rmse']:4.2f} | "
            f"120k H={b120['H']['rmse']:4.2f}(bnd {b120['bound_H']:4.2f}) "
            f"F={b120['F']['rmse']:4.2f}(bnd {b120['bound_F']:4.2f}) "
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
    print("\n=== BENCHMARK 02: 11-Point N2 PES Derandomize-dense-balance ===", flush=True)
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
            des_dense = cached_designs["bench01"]["n2"]["design"]
            synth_s = float(d01["molecules"]["n2"]["arms"]["Derandomize_Dense_Balance"]["synth_s"])
        else:
            fam_dense = LayeredFamily.brickwall(s.n_orb, order, n_layers=s.n_orb)
            U_bal, a_bal = solver.make_balanced_W(tasks_ref, V, KAPPA)
            des_raw = solver.synthesize_pure_bw(mdl, fam_dense, U_bal, a_bal, seed=0, **CFG_SMALL)
            des_dense = to_eq_with_id(des_raw, s.n_orb)
            synth_s = float(des_raw.seconds)

        cached_designs["bench02"][tag] = dict(bond=bond, chain_order=list(order), design=des_dense)
        seed_g = 20261208 + int(round(bond * 1000))
        res_g = r02.eval_arm(s, des_dense, tasks_ex, order, seed_g + 4)
        res_g["synth_s"] = round(synth_s, 2)
        geoms[tag]["arms"]["Derandomize_Dense_Balance"] = res_g

        ba = geoms[tag]["arms"]["Balanced_BW"]
        print(
            f"  [R={bond:4.2f}A] Dense K={res_g['K']:2d} CZ={res_g['cz_mean']:5.1f} | "
            f"Dense H/F={res_g['h_rmse']:4.2f}/{res_g['f_rmse']:4.2f} (bnd {res_g['bound_H']:4.2f}/{res_g['bound_F']:4.2f}) | "
            f"BW H/F={ba['h_rmse']:4.2f}/{ba['f_rmse']:4.2f} | {time.time()-tg:.1f}s",
            flush=True,
        )

    # Scan-wide summary matching run_eq_01_02.py exactly
    ordered = [f"n2_r{int(round(b * 100)):03d}" for b in BONDS]
    idx_eq = BONDS.index(1.10)
    idx_far = BONDS.index(2.50)
    arm_name = "Derandomize_Dense_Balance"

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
    (DATA_DIR / "designs_dense_balance.pkl").write_bytes(pickle.dumps(cached_designs))

    s_sum = d02["summary"][arm_name]
    print("\n=== PES SUMMARY: Derandomize_Dense_Balance ===", flush=True)
    print(f"  Mean K={s_sum['mean_K']:.1f}, Mean CZ={s_sum['mean_cz']:.1f}, cov95={100*s_sum['cov95_H']:.1f}%/{100*s_sum['cov95_F']:.1f}%", flush=True)
    print(f"  Pooled RMSE H/F    = {s_sum['pooled_H_rmse']:.2f} / {s_sum['pooled_F_rmse']:.2f}", flush=True)
    print(f"  Max pointwise H/F  = {s_sum['max_pointwise_H_rmse']:.2f} / {s_sum['max_pointwise_F_rmse']:.2f}", flush=True)
    print(f"  Pooled rel H/F     = {s_sum['pooled_rel_H_rmse']:.2f} / {s_sum['pooled_rel_F_rmse']:.2f}", flush=True)
    print(f"  De RMSE H/F        = {s_sum['De_H_rmse']:.2f} / {s_sum['De_F_rmse']:.2f}", flush=True)
    print(f"  Mean NPE H/F       = {s_sum['mean_NPE_H']:.2f} / {s_sum['mean_NPE_F']:.2f}", flush=True)
    print(f"\nALL DONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
