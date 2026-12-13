#!/usr/bin/env python3
"""Evaluate Derandomize_Dense_Balance_1D (full-depth L=n, equal shots 1/K) on:
  - Part A: 1D 2Q depolarizing sweep (p_CZ in {0, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2})
  - Part B: Calibrated Origin Wukong-180-2 (scale in {0.20, 0.50, 1.00}) + J-EM
Updates results_03_noisy_hardware_eq.json and results_04_wukong_jem_eq.json in place
(preserving existing arms untouched).
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

from concurrent.futures import ProcessPoolExecutor
import json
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

import run_03_noisy_hardware as r03
import run_04_jem_wukong as r04
from tads.estimator import Acquisition
from tads.systems import build_system

N_WORKERS = 8
BUDGET = 120_000
N_STREAMS = 32
P_CZ_GRID = (0.0, 0.0005, 0.001, 0.002, 0.005, 0.010)
WUKONG_SCALES = (0.20, 0.50, 1.00)


def main():
    t0 = time.perf_counter()
    dense_all = pickle.loads((DATA_DIR / "designs_dense_balance.pkl").read_bytes())["bench01"]
    d03_path = DATA_DIR / "results_03_noisy_hardware_eq.json"
    d04_path = DATA_DIR / "results_04_wukong_jem_eq.json"
    d03 = json.loads(d03_path.read_text())
    d04 = json.loads(d04_path.read_text())
    wk_model = r03.load_model()

    aname = "Derandomize_Dense_Balance_1D"
    for mol in ("n2", "co"):
        print(f"\n=== NOISY + J-EM: {aname} on {mol.upper()} ===", flush=True)
        s = build_system(mol)
        ch, oracle = s.chart, s.oracle
        e_h_ex = float(s.e_casci)
        e_f_ex = float(s.energy_pdft(s.dm1, s.dm2))
        n_orb, n_a = ch.n_orb, s.n_alpha
        strs = oracle._strs
        ham_mat = np.array([[bin(int(a) ^ int(b)).count("1") for b in strs] for a in strs], dtype=int)

        order = dense_all[mol]["chain_order"]
        des = dense_all[mol]["design"]
        psi0, idx_mat = r03.ci_to_statevector_16q(s.ci, strs)
        s0, Ub0, Vta0, sgn0 = r03.singlet_schmidt(psi0)
        psi_bw = r03.permute_statevector_spin_order(psi0, order)
        sb, Ubb, Vtab, sgnb = r03.singlet_schmidt(psi_bw)
        acq = Acquisition(ch, des, target="uniform")

        # Note: des.frames are LayeredFamily(n_layers=n_orb) with explicit layers_a/layers_b in chain_order!
        # Using arch="bw_1d" executes the exact compiled 1D Givens layers (L=n) along chain_order!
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
                rh = d03["molecules"][mol]["part_a_2q_depol"][key]["MatchedK_RandHaar_1D"]
                print(
                    f"  p_CZ={key} | Dense CZ={r['mean_cz']:5.1f} surv={100*r['survival_rate']:5.1f}% H/F={r['h_rmse']:5.2f}/{r['f_rmse']:5.2f} "
                    f"| RandDense H/F={rh['h_rmse']:5.2f}/{rh['f_rmse']:5.2f}",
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
            gp, gj = entry["GateOnly_Post"], entry["GateOnly_Post_JEM"]
            rp, rj = entry["REM_Post"], entry["REM_Post_JEM"]
            rh_j = d04["molecules"][mol][sc_key]["MatchedK_RandHaar_1D"]
            print(
                f"  Wukong {sc_key}x | Dense CZ={entry['mean_cz']:5.1f} surv={entry['mean_surv']:5.1f}% | "
                f"Gate+JEM H/F={gj['h_rmse']:4.2f}/{gj['f_rmse']:4.2f} | "
                f"REM+Post H/F={rp['h_rmse']:5.2f}/{rp['f_rmse']:5.2f} | "
                f"REM+JEM H/F={rj['h_rmse']:5.2f}/{rj['f_rmse']:5.2f} "
                f"(vs RandDense REM+Post F={rh_j['REM_Post']['f_rmse']:5.2f}, REM+JEM F={rh_j['REM_Post_JEM']['f_rmse']:5.2f})",
                flush=True,
            )

    d03_path.write_text(json.dumps(d03, indent=2), encoding="utf-8")
    d04_path.write_text(json.dumps(d04, indent=2), encoding="utf-8")
    print(f"\nDONE in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
