#!/usr/bin/env python3
"""Equal-shot (n_k = B/K) unified re-evaluation of Benchmarks 03 and 04 (16-qubit noisy hardware & J-EM).

Runs BOTH N2 (1.10 A) and CO (1.128 A) with equal shot counts (1/K) per circuit on all three arms:
  - Balanced_BW_1D (re-weighted from cached designs_n2_co.pkl to exact 1/K equal shots)
  - MatchedK_RandHaar_1D (already 1/K)
  - Uniform_Haar_30_1D (already 1/K)

Outputs:
  - data/results_03_noisy_hardware_eq.json  (Part A p_CZ sweep + Part B Wukong Gate/RO/REM)
  - data/results_04_wukong_jem_eq.json      (Part B Wukong Gate+Post, Gate+J-EM, REM+Post, REM+J-EM for BOTH N2 & CO)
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
from tads.design import Design
from tads.estimator import Acquisition
from tads.systems import build_system

N_WORKERS = 8
BUDGET = 120_000
N_STREAMS = 32
P_CZ_GRID = (0.0, 0.0005, 0.001, 0.002, 0.005, 0.010)
WUKONG_SCALES = (0.20, 0.50, 1.00)


def to_eq(des: Design) -> Design:
    K = len(des.frames)
    return Design(
        des.frames,
        np.full(K, 1.0 / K),
        criterion=des.criterion,
        efficiency_bound=des.efficiency_bound,
        eta=0.0,
        n_defensive=0,
    )


def main():
    t0 = time.perf_counter()
    saved_all = pickle.loads((DATA_DIR / "designs_n2_co.pkl").read_bytes())
    wk_model = r03.load_model()

    out03 = dict(
        shot_allocation="equal_1_over_K",
        budget=BUDGET,
        n_streams=N_STREAMS,
        p_cz_grid=list(P_CZ_GRID),
        wukong_scales=list(WUKONG_SCALES),
        molecules={},
    )
    out04 = dict(
        shot_allocation="equal_1_over_K",
        budget=BUDGET,
        n_streams=N_STREAMS,
        wukong_scales=list(WUKONG_SCALES),
        molecules={},
    )

    for mol in ("n2", "co"):
        print(f"\n==================== NOISY + J-EM (EQUAL SHOTS 1/K): {mol.upper()} ====================", flush=True)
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

        arms_cfg = [
            ("Balanced_BW_1D", to_eq(saved_des["Balanced_BW"]), "bw_1d"),
            ("MatchedK_RandHaar_1D", to_eq(saved_des["MatchedK_RandHaar"]), "haar_1d"),
            ("Uniform_Haar_30_1D", to_eq(saved_des["Uniform_Haar_30"]), "haar_1d"),
        ]
        acqs = {nm: Acquisition(ch, des, target="uniform") for nm, des, _ in arms_cfg}

        # Part A: 1D 2Q depolarizing sweep
        part_a = {}
        with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
            for p_cz in P_CZ_GRID:
                key = f"{p_cz:.4f}"
                part_a[key] = {}
                print(f"  [{mol.upper()} | p_CZ={key}]", flush=True)
                for aname, des, arch in arms_cfg:
                    tasks = []
                    for fi, fr in enumerate(des.frames):
                        payload = (fr.layers_a, fr.layers_b, bool(fr.coupled)) if arch == "bw_1d" else (fr.Ua, fr.Ub, bool(fr.coupled))
                        tasks.append((fi, arch, payload, p_cz, order, s0, Ub0, Vta0, sgn0, sb, Ubb, Vtab, sgnb))
                    probs, czs = [None] * len(des.frames), [0] * len(des.frames)
                    for fi, P, ncz in ex.map(r03._worker_2q, tasks):
                        probs[fi], czs[fi] = P, ncz
                    r = r03.eval_postselected_finite_shot(s, acqs[aname], probs, idx_mat, czs)
                    part_a[key][aname] = r
                    print(
                        f"    {aname:20s} | CZ={r['mean_cz']:5.1f} surv={100*r['survival_rate']:5.1f}% | "
                        f"H={r['h_rmse']:6.2f} F={r['f_rmse']:6.2f}",
                        flush=True,
                    )

        # Part B: Calibrated Wukong-180-2 (Gate+Post, RO+Post, REM+Post, Gate+J-EM, REM+J-EM in one pass!)
        part_b = {}
        mol_jem = {}
        for sc in WUKONG_SCALES:
            sc_key = f"{sc:.2f}"
            part_b[sc_key] = {}
            mol_jem[sc_key] = {}
            print(f"\n  [{mol.upper()} | Wukong scale={sc_key}x]", flush=True)
            for aname, des, arch in arms_cfg:
                ts = time.perf_counter()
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

                # Raw RO+Post (no REM) for Table S13
                r_raw_post = r03.eval_postselected_finite_shot(s, acqs[aname], p_r, idx_mat, czs)

                # Paired Gate+Post, Gate+J-EM, REM+Post, REM+J-EM via r04._stream_worker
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
                mol_jem[sc_key][aname] = entry
                part_b[sc_key][aname] = dict(
                    GateOnly_Post=dict(mean_cz=entry["mean_cz"], survival_rate=s_mean, **entry["GateOnly_Post"]),
                    GateRO_Post_noREM=r_raw_post,
                    GateRO_REM_lin_Post=dict(mean_cz=entry["mean_cz"], **entry["REM_Post"]),
                )
                gp, gj = entry["GateOnly_Post"], entry["GateOnly_Post_JEM"]
                rp, rj = entry["REM_Post"], entry["REM_Post_JEM"]
                rn = entry["GateRO_Post_noREM"]
                print(
                    f"    {aname:20s} | CZ={entry['mean_cz']:5.1f} surv={entry['mean_surv']:5.2f}% | "
                    f"Gate H/F={gp['h_rmse']:5.2f}/{gp['f_rmse']:5.2f}->JEM {gj['h_rmse']:5.2f}/{gj['f_rmse']:5.2f} | "
                    f"noREM H/F={rn['h_rmse']:5.2f}/{rn['f_rmse']:5.2f} | "
                    f"REM H/F={rp['h_rmse']:5.2f}/{rp['f_rmse']:5.2f}->JEM {rj['h_rmse']:5.2f}/{rj['f_rmse']:5.2f} ({time.perf_counter()-ts:.1f}s)",
                    flush=True,
                )

        out03["molecules"][mol] = dict(molecule=mol, part_a_2q_depol=part_a, part_b_wukong=part_b)
        out04["molecules"][mol] = mol_jem

    out03["total_sec"] = round(time.perf_counter() - t0, 1)
    out04["total_sec"] = out03["total_sec"]
    (DATA_DIR / "results_03_noisy_hardware_eq.json").write_text(json.dumps(out03, indent=2), encoding="utf-8")
    (DATA_DIR / "results_04_wukong_jem_eq.json").write_text(json.dumps(out04, indent=2), encoding="utf-8")
    print(f"\nDONE Benchmarks 03+04 (equal shots) in {out03['total_sec']}s", flush=True)


if __name__ == "__main__":
    main()
