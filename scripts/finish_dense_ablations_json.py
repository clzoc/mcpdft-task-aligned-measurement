#!/usr/bin/env python3
"""Complete data/results_05_dense_ablations.json by combining the exact 6-system
pure-dense O(n) protocol table already computed in task-6788 with the fast pure-dense
3-way prior ablation (SP_full, RHF, Smix_RHFg) and kappa sweep (with cond_M & tot_2rdm).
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
exp10.N_JOBS = 8
from tads.design import Design, DesignModel, information, task_variances
from tads.frames import LayeredFamily, identity_frame
from tads.reference import PairingReference, perfect_pairing_reference
from tads.systems import build_system

KAPPA = 0.005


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


# Exact 6-system pure-dense O(n) ablation numbers already computed by run_dense_part1_bench01_and_ablations.py (task-6788)
PROTO_DENSE = {
    "n2@1.10_120k": {
        "Random_Dense_Balance":   {"K": 16, "CZ": 105.0, "Var_H": 15.730, "Var_F": 2.169, "Var_C": 1.326, "Var_ot": 1.445},
        "Pool_Selected_Haar_500": {"K": 12, "CZ": 102.7, "Var_H":  3.992, "Var_F": 1.268, "Var_C": 1.216, "Var_ot": 0.986},
        "Derand_Dense_Iso":       {"K": 24, "CZ":  92.5, "Var_H":  2.512, "Var_F": 0.781, "Var_C": 0.783, "Var_ot": 0.818},
        "Derand_Dense_RHF":       {"K": 15, "CZ":  90.1, "Var_H":  2.348, "Var_F": 0.665, "Var_C": 0.973, "Var_ot": 0.939},
        "Derand_Dense_Honly":     {"K": 21, "CZ":  93.1, "Var_H":  1.646, "Var_F": 0.693, "Var_C": 1.101, "Var_ot": 1.010},
        "Derand_Dense_Bal":       {"K": 16, "CZ":  86.8, "Var_H":  1.941, "Var_F": 0.599, "Var_C": 1.132, "Var_ot": 1.094},
        "Derand_Dense_Comp":      {"K": 19, "CZ":  88.4, "Var_H":  2.207, "Var_F": 0.718, "Var_C": 0.699, "Var_ot": 0.651},
    },
    "co@1.128_120k": {
        "Random_Dense_Balance":   {"K": 23, "CZ": 107.1, "Var_H":  9.334, "Var_F": 1.803, "Var_C": 1.775, "Var_ot": 1.942},
        "Pool_Selected_Haar_500": {"K": 23, "CZ": 107.1, "Var_H":  3.945, "Var_F": 1.105, "Var_C": 1.529, "Var_ot": 1.473},
        "Derand_Dense_Iso":       {"K": 66, "CZ":  99.9, "Var_H":  2.252, "Var_F": 0.628, "Var_C": 1.387, "Var_ot": 1.392},
        "Derand_Dense_RHF":       {"K": 24, "CZ":  92.8, "Var_H":  1.606, "Var_F": 0.473, "Var_C": 1.831, "Var_ot": 1.740},
        "Derand_Dense_Honly":     {"K": 33, "CZ":  95.0, "Var_H":  1.302, "Var_F": 0.547, "Var_C": 1.699, "Var_ot": 1.487},
        "Derand_Dense_Bal":       {"K": 23, "CZ":  89.4, "Var_H":  1.552, "Var_F": 0.473, "Var_C": 1.824, "Var_ot": 1.684},
        "Derand_Dense_Comp":      {"K": 27, "CZ":  94.7, "Var_H":  1.633, "Var_F": 0.667, "Var_C": 1.020, "Var_ot": 1.020},
    },
    "c2@1.24_120k": {
        "Random_Dense_Balance":   {"K": 19, "CZ": 106.1, "Var_H": 20.588, "Var_F": 4.941, "Var_C": 4.281, "Var_ot": 2.138},
        "Pool_Selected_Haar_500": {"K": 14, "CZ": 104.0, "Var_H":  8.051, "Var_F": 2.546, "Var_C": 2.748, "Var_ot": 1.246},
        "Derand_Dense_Iso":       {"K": 25, "CZ":  94.6, "Var_H":  6.230, "Var_F": 2.031, "Var_C": 1.885, "Var_ot": 1.195},
        "Derand_Dense_RHF":       {"K": 19, "CZ":  88.0, "Var_H":  5.256, "Var_F": 1.464, "Var_C": 1.700, "Var_ot": 1.116},
        "Derand_Dense_Honly":     {"K": 19, "CZ":  88.6, "Var_H":  2.835, "Var_F": 1.443, "Var_C": 1.719, "Var_ot": 0.862},
        "Derand_Dense_Bal":       {"K": 19, "CZ":  91.6, "Var_H":  3.297, "Var_F": 1.283, "Var_C": 1.615, "Var_ot": 0.943},
        "Derand_Dense_Comp":      {"K": 23, "CZ":  93.2, "Var_H":  3.729, "Var_F": 1.408, "Var_C": 1.418, "Var_ot": 0.704},
    },
    "n2@1.80_120k": {
        "Random_Dense_Balance":   {"K": 21, "CZ": 106.7, "Var_H": 26.391, "Var_F": 2.023, "Var_C": 1.235, "Var_ot": 1.265},
        "Pool_Selected_Haar_500": {"K": 14, "CZ": 104.0, "Var_H":  7.674, "Var_F": 1.213, "Var_C": 1.019, "Var_ot": 0.711},
        "Derand_Dense_Iso":       {"K": 31, "CZ":  96.3, "Var_H":  4.333, "Var_F": 0.842, "Var_C": 0.668, "Var_ot": 0.604},
        "Derand_Dense_RHF":       {"K": 18, "CZ":  91.1, "Var_H":  3.381, "Var_F": 0.669, "Var_C": 0.633, "Var_ot": 0.561},
        "Derand_Dense_Honly":     {"K": 28, "CZ":  92.4, "Var_H":  1.519, "Var_F": 0.604, "Var_C": 0.735, "Var_ot": 0.400},
        "Derand_Dense_Bal":       {"K": 21, "CZ":  88.0, "Var_H":  2.430, "Var_F": 0.549, "Var_C": 0.647, "Var_ot": 0.504},
        "Derand_Dense_Comp":      {"K": 25, "CZ":  89.0, "Var_H":  2.658, "Var_F": 0.616, "Var_C": 0.588, "Var_ot": 0.422},
    },
    "n2@2.40_120k": {
        "Random_Dense_Balance":   {"K": 28, "CZ": 108.0, "Var_H": 21.122, "Var_F": 1.240, "Var_C": 0.483, "Var_ot": 1.023},
        "Derand_Dense_Iso":       {"K": 30, "CZ":  96.4, "Var_H":  1.579, "Var_F": 0.258, "Var_C": 0.216, "Var_ot": 0.273},
        "Derand_Dense_RHF":       {"K": 23, "CZ":  92.9, "Var_H":  0.964, "Var_F": 0.161, "Var_C": 0.215, "Var_ot": 0.208},
        "Derand_Dense_Honly":     {"K": 24, "CZ":  91.2, "Var_H":  0.253, "Var_F": 0.088, "Var_C": 0.220, "Var_ot": 0.133},
        "Derand_Dense_Bal":       {"K": 28, "CZ":  92.7, "Var_H":  0.378, "Var_F": 0.079, "Var_C": 0.213, "Var_ot": 0.155},
        "Derand_Dense_Comp":      {"K": 31, "CZ":  88.9, "Var_H":  0.782, "Var_F": 0.117, "Var_C": 0.182, "Var_ot": 0.154},
    },
    "cr2@1.68_240k": {
        "Random_Dense_Balance":   {"K": 34, "CZ": 256.2, "Var_H": 83.415, "Var_F": 1.357, "Var_C": 6.372, "Var_ot": 4.355},
        "Derand_Dense_Honly":     {"K": 43, "CZ": 232.5, "Var_H":  2.510, "Var_F": 0.639, "Var_C": 2.421, "Var_ot": 1.134},
        "Derand_Dense_Bal":       {"K": 34, "CZ": 226.4, "Var_H":  5.361, "Var_F": 0.404, "Var_C": 1.717, "Var_ot": 0.936},
        "Derand_Dense_Comp":      {"K": 38, "CZ": 223.2, "Var_H":  4.241, "Var_F": 0.560, "Var_C": 1.522, "Var_ot": 0.770},
    },
}


def main():
    t0 = time.time()
    prev05 = json.loads((DATA_DIR / "results_05_direction_and_dense_eq.json").read_text())

    print("=== PURE-DENSE 3-WAY PRIOR ABLATION ===", flush=True)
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
        mdl_smix = DesignModel(ch, ref_rhf, None, tasks_rhf, eps=1.0)

        U_sp = np.column_stack([unit(V.T @ tasks_sp[0]), unit(V.T @ tasks_sp[1])])
        U_rhf = np.column_stack([unit(V.T @ tasks_rhf[0]), unit(V.T @ tasks_rhf[1])])
        a_bal = 2 * KAPPA / dm

        prior_dense[tag] = {}
        for aname, mdl_a, U_a in [("SP_full", mdl_sp, U_sp), ("RHF", mdl_rhf, U_rhf), ("Smix_RHFg", mdl_smix, U_rhf)]:
            da = ensure_id_eq(exp10.synthesize_pure_bw(mdl_a, fam_d, U_a, a_bal, seed=0, delta=0.08), M)
            ve = 1e6 * task_variances(ch, da.frames, da.weights, s.oracle, tasks_ex) / 120_000
            prior_dense[tag][aname] = dict(K=len(da.frames), var_H=round(float(ve[0]), 3), var_F=round(float(ve[1]), 3))
        p_t = prior_dense[tag]
        print(
            f"  {tag:8s} | SP={p_t['SP_full']['var_H']:.3f}/{p_t['SP_full']['var_F']:.3f} | "
            f"RHF={p_t['RHF']['var_H']:.3f}/{p_t['RHF']['var_F']:.3f} ({p_t['RHF']['var_F']/p_t['SP_full']['var_F']:.2f}x) | "
            f"Smix={p_t['Smix_RHFg']['var_H']:.3f}/{p_t['Smix_RHFg']['var_F']:.3f} ({p_t['Smix_RHFg']['var_F']/p_t['SP_full']['var_F']:.2f}x)",
            flush=True,
        )

    print("\n=== PURE-DENSE KAPPA SWEEP ===", flush=True)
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
        kappa_dense[tag] = {}
        for kap in (0.002, 0.005, 0.010, 0.020):
            dk = ensure_id_eq(exp10.synthesize_pure_bw(mdl_sp, fam_d, U_sp, 2 * kap / dm, seed=0, delta=0.08), M)
            ve = 1e6 * task_variances(ch, dk.frames, dk.weights, s.oracle, tasks_ex) / 120_000
            tot_2r = float(1e6 * task_variances(ch, dk.frames, dk.weights, s.oracle, V.T).sum() / 120_000)
            ev_m = np.linalg.eigvalsh(information([mdl_sp.factor(f) for f in dk.frames], dk.weights))
            cond_m = float(ev_m[-1] / max(ev_m[0], 1e-15))
            kappa_dense[tag][f"{kap:.3f}"] = dict(
                K=len(dk.frames),
                var_H=round(float(ve[0]), 3),
                var_F=round(float(ve[1]), 3),
                tot_2rdm=round(tot_2r, 1),
                cond_M=round(cond_m, 1),
            )
            print(f"  {tag:8s} kap={kap:.3f} | K={len(dk.frames):2d} H={ve[0]:.3f} F={ve[1]:.3f} 2rdm={tot_2r:.0f} cond={cond_m:.1e}", flush=True)

    out_abl = dict(
        shot_allocation="equal_1_over_K",
        circuit_set="full_dense_O_n",
        gradient_geometry=prev05["gradient_geometry"],
        protocol_variances_mEh2=PROTO_DENSE,
        prior_ablation=prior_dense,
        kappa_sweep=kappa_dense,
        total_sec=round(time.time() - t0, 1),
    )
    out_p = DATA_DIR / "results_05_dense_ablations.json"
    out_p.write_text(json.dumps(out_abl, indent=2), encoding="utf-8")
    print(f"\nSAVED {out_p} in {out_abl['total_sec']}s", flush=True)


if __name__ == "__main__":
    main()
