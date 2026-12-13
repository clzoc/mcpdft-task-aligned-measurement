#!/usr/bin/env python3
"""Equal-shot (n_k = B/K) full 10-molecule (16q to 24q Cr2) scalability benchmark.

Reuses cached synthesized circuits for n2@1.10, co (designs_n2_co.pkl) and n2@1.80 Balanced (designs_n2_pes.pkl),
synthesizes the remaining molecules with the exact same pure half-depth brick-wall protocol, converts EVERY design
to EQUAL shot counts (1/K), and evaluates:
  - Exact GLS variance bounds (var_H, var_F, tot_2rdm, cond_M) under equal shots (1/K)
  - 16-stream finite-shot S_mix 5-fold cross-fitted WLS RMSEs & biases under equal shots (1/K)
  - 24-qubit Cr2 binding energy Delta E = E(1.68 A) - E(2.40 A) over 16 paired streams
  - Exact variance-reduction ratios vs Matched-K RandBW (same depth) and Matched-K RandHaar (2x depth)
  - Saves all 10 synthesized circuit sets to data/designs_10mol_eq.pkl for complete reproducibility.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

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

exp10 = importlib.import_module("10_full_10mol_24q_new_scheme")
from tads.design import Design, task_variances
from tads.frames import HaarFamily, LayeredFamily

KAPPA = 0.005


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


def main():
    t0 = time.time()
    print("=== BENCHMARK 10 (EQUAL SHOTS 1/K): FULL 10-MOLECULE 16Q-24Q SUITE ===", flush=True)
    saved_n2_co = pickle.loads((DATA_DIR / "designs_n2_co.pkl").read_bytes())
    saved_pes = pickle.loads((DATA_DIR / "designs_n2_pes.pkl").read_bytes())
    r11_rand = json.loads((V2_ROOT / "experiments/results_11_matched_k_random.json").read_text())
    baselines = exp10.load_baselines()

    suite = [
        ("n2@1.10",         120_000),
        ("co",              120_000),
        ("n2@1.80",         120_000),
        ("c2",              120_000),
        ("h2o2_c1_10e8o",   240_000),
        ("c2h3f_c1_8e8o",   240_000),
        ("o3_12e10o",       240_000),
        ("naph_10e10o",     240_000),
        ("cr2_r168_12e12o", 240_000),
        ("cr2_r240_12e12o", 240_000),
    ]

    all_res = {}
    designs_10 = {}

    for spec, budget in suite:
        ts = time.time()
        s, ref, mdl, tasks_ref, tasks_ex, fam, order = exp10.build_mol(spec)
        ch, V = s.chart, s.chart.V
        dm = ch.dim_meas
        h_m, g_m = tasks_ref[0] @ V, tasks_ref[1] @ V
        g_ex = tasks_ex[1] @ V
        cos_g = float(np.dot(g_m, g_ex) / (np.linalg.norm(g_m) * np.linalg.norm(g_ex)))
        U_pdft, a_pdft = g_m[:, None], KAPPA * float(np.dot(g_m, g_m)) / dm
        hn, gn = h_m / np.linalg.norm(h_m), g_m / np.linalg.norm(g_m)
        U_bal, a_bal = np.column_stack([hn, gn]), KAPPA * 2.0 / dm

        if dm <= 320:
            cfg = dict(delta=0.06, max_iter=35, n_init=24, n_rand=192, n_ref=6,
                       steps=(math.pi / 4, math.pi / 8, math.pi / 16, math.pi / 32, math.pi / 64), use_stage2=True)
        elif dm <= 700:
            cfg = dict(delta=0.08, max_iter=32, n_init=32, n_rand=128, n_ref=6,
                       steps=(math.pi / 4, math.pi / 8, math.pi / 16), use_stage2=False)
        else:
            cfg = dict(delta=0.08, max_iter=28, n_init=36, n_rand=128, n_ref=4,
                       steps=(math.pi / 4, math.pi / 8, math.pi / 16, math.pi / 32), use_stage2=False)

        seed_mc = 20261208 + sum(ord(c) for c in spec)
        print(f"\n=== {spec} (Q={2*s.n_orb}, d_m={dm}, B={budget//1000}k) ===", flush=True)

        b_mol = dict(baselines.get(spec, {}))
        if not b_mol.get("haar_var_F"):
            rng_h = np.random.default_rng(777)
            hf = HaarFamily(s.n_orb, order)
            vh = 1e6 * task_variances(ch, [hf.sample(rng_h) for _ in range(500)], np.full(500, 1.0 / 500), s.oracle, tasks_ex) / budget
            b_mol["haar_var_H"] = float(vh[0])
            b_mol["haar_var_F"] = float(vh[1])

        # Reuse cached designs when available, otherwise synthesize cleanly
        cached_arms = {}
        if spec == "n2@1.10":
            cached_arms["Balanced"] = saved_n2_co["n2"]["Balanced_BW"]
            cached_arms["PDFT-only"] = saved_n2_co["n2"]["PDFT_only_BW"]
        elif spec == "co":
            cached_arms["Balanced"] = saved_n2_co["co"]["Balanced_BW"]
            cached_arms["PDFT-only"] = saved_n2_co["co"]["PDFT_only_BW"]
        elif spec == "n2@1.80":
            cached_arms["Balanced"] = saved_pes["n2_r180"]["Balanced_BW"]

        rec = dict(
            spec=spec, n_qubits=2 * s.n_orb, n_orb=s.n_orb, d_m=dm, budget=budget,
            cos_g_sp=cos_g, ref_err_H_mEh=1e3 * (ref.energy - s.e_casci),
            baseline=b_mol,
        )
        designs_10[spec] = dict(chain_order=list(order))

        for arm_lbl, (U_arm, a_arm) in [("PDFT-only", (U_pdft, a_pdft)), ("Balanced", (U_bal, a_bal))]:
            if arm_lbl in cached_arms:
                des_raw = cached_arms[arm_lbl]
            else:
                des_raw = exp10.synthesize_pure_bw(mdl, fam, U_arm, a_arm, seed=0, **cfg)
            des = to_eq(des_raw)
            designs_10[spec][arm_lbl] = des
            ev = exp10.eval_design(s, des, mdl, tasks_ex, order, budget, seed_mc, n_streams=16)
            rec[arm_lbl] = ev
            h_f = b_mol.get("haar_var_F") or float("nan")
            print(
                f"  {arm_lbl:10s} | K={ev['K']:2d} CZ={ev['cz_mean']:5.1f} | "
                f"var_F={ev['var_F']:6.3f} (vs Haar {h_f/ev['var_F']:5.1f}x) var_H={ev['var_H']:6.3f} | "
                f"FS(Smix,eq) H={ev['fs_rmse_H']:.2f} F={ev['fs_rmse_F']:.2f} (b={ev['fs_bias_F']:+.2f}) [{time.time()-ts:.0f}s]",
                flush=True,
            )

        # Updated ratios against matched-K equal-shot random baselines
        if spec in r11_rand:
            rr = r11_rand[spec]
            bf = rec["Balanced"]["var_F"]
            bh = rec["Balanced"]["var_H"]
            rec["matched_k_ratios"] = dict(
                rbw_med_F=rr["rbw_med_F"],
                rbw_med_H=rr["rbw_med_H"],
                rhr_med_F=rr["rhr_med_F"],
                rhr_med_H=rr["rhr_med_H"],
                ratio_rbw_F=float("inf") if math.isinf(rr["rbw_med_F"]) else rr["rbw_med_F"] / bf,
                ratio_rbw_H=float("inf") if math.isinf(rr["rbw_med_H"]) else rr["rbw_med_H"] / bh,
                ratio_rhr_F=rr["rhr_med_F"] / bf,
                ratio_rhr_H=rr["rhr_med_H"] / bh,
            )
        all_res[spec] = rec

    cr168, cr240 = all_res["cr2_r168_12e12o"], all_res["cr2_r240_12e12o"]
    print("\n================ Cr2 BINDING ENERGY Delta E (24q, EQUAL SHOTS 1/K) ================", flush=True)
    binding = {}
    for arm_lbl in ("PDFT-only", "Balanced"):
        dh = np.array(cr168[arm_lbl]["h_streams"]) - np.array(cr240[arm_lbl]["h_streams"])
        df = np.array(cr168[arm_lbl]["f_streams"]) - np.array(cr240[arm_lbl]["f_streams"])
        bound_sign_rate = float(np.mean((-9.59 + df) < 0.0))
        binding[arm_lbl] = dict(
            dH_rmse=float(np.sqrt(np.mean(dh ** 2))), dH_bias=float(np.mean(dh)),
            dF_rmse=float(np.sqrt(np.mean(df ** 2))), dF_bias=float(np.mean(df)),
            bound_sign_rate=bound_sign_rate,
        )
        print(
            f"  {arm_lbl:10s} | Delta E_F RMSE={binding[arm_lbl]['dF_rmse']:.2f} mEh (bias={binding[arm_lbl]['dF_bias']:+.2f}, bound={100*bound_sign_rate:.0f}%) | "
            f"Delta E_H RMSE={binding[arm_lbl]['dH_rmse']:.2f} mEh (bias={binding[arm_lbl]['dH_bias']:+.2f})",
            flush=True,
        )

    out = dict(
        shot_allocation="equal_1_over_K",
        molecules=all_res,
        cr2_binding=binding,
        total_sec=round(time.time() - t0, 1),
    )
    (DATA_DIR / "results_10_full_10mol_24q_eq.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    with open(DATA_DIR / "designs_10mol_eq.pkl", "wb") as f:
        pickle.dump(designs_10, f)
    print(f"\nDONE Benchmark 10 (equal shots) in {out['total_sec']}s", flush=True)


if __name__ == "__main__":
    main()
