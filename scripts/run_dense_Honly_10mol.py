#!/usr/bin/env python3
"""Run Derandomize_Dense_H (pure full-depth O(n), changing ONLY W_Bal -> W_H in Eq. 16,
keeping SP reference, chain order, kappa=0.005, equal shots, default I, and 5-fold split
weighted least squares identical) across the full 10-Molecule (16q to 24q Cr2) suite
plus 24-qubit Cr2 binding energy Delta E_F.

Updates data/results_10_dense_10mol_24q.json in place (adding 'Derandomize_Dense_H' to every
molecule and to 'cr2_binding') and caches designs in data/designs_10mol_dense_Honly.pkl.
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
exp10.N_JOBS = 6
from tads.design import Design, task_variances
from tads.frames import LayeredFamily, identity_frame

KAPPA = 0.005


def ensure_id_and_eq(des: Design, n_orb: int) -> tuple[Design, Design]:
    frames = list(des.frames)
    w_opt = np.asarray(des.weights, dtype=float).copy()
    has_id = any(np.max(np.abs(np.abs(f.Ua) - np.eye(n_orb))) < 1e-8 for f in frames)
    if not has_id:
        frames = [identity_frame(n_orb)] + frames
        w_opt = np.concatenate([[1.0 / len(frames)], w_opt * (1.0 - 1.0 / len(frames))])
    w_opt = w_opt / w_opt.sum()
    K = len(frames)
    des_eq = Design(
        frames, np.full(K, 1.0 / K),
        criterion=des.criterion, efficiency_bound=des.efficiency_bound,
        eta=0.0, n_defensive=0, converged=des.converged,
        n_evaluations=des.n_evaluations, seconds=des.seconds,
    )
    des_opt = Design(
        frames, w_opt,
        criterion=des.criterion, efficiency_bound=des.efficiency_bound,
        eta=0.0, n_defensive=0, converged=des.converged,
        n_evaluations=des.n_evaluations, seconds=des.seconds,
    )
    return des_eq, des_opt


def main():
    t0 = time.time()
    print("=== 10-MOLECULE (16Q-24Q) DERANDOMIZE_DENSE_H (W_H) BENCHMARK ===", flush=True)
    d10_path = DATA_DIR / "results_10_dense_10mol_24q.json"
    d10 = json.loads(d10_path.read_text())
    saved_n2_co = pickle.loads((DATA_DIR / "designs_n2_co.pkl").read_bytes())
    saved_pes = pickle.loads((DATA_DIR / "designs_n2_pes.pkl").read_bytes())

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

    designs_h = {}
    for spec, budget in suite:
        ts = time.time()
        s, ref, mdl, tasks_ref, tasks_ex, _fam_bw, order = exp10.build_mol(spec)
        if spec == "n2@1.10":
            order = saved_n2_co["n2"]["chain_order"]
        elif spec == "co":
            order = saved_n2_co["co"]["chain_order"]
        elif spec == "n2@1.80":
            order = saved_pes["n2_r180"]["chain_order"]

        ch, V = s.chart, s.chart.V
        dm = ch.dim_meas
        fam_dense = LayeredFamily.brickwall(s.n_orb, order, n_layers=s.n_orb)

        h_m = tasks_ref[0] @ V
        hn = h_m / np.linalg.norm(h_m)
        U_h, a_h = hn[:, None], KAPPA * 1.0 / dm

        if dm <= 320:
            cfg = dict(
                delta=0.06, max_iter=35, n_init=24, n_rand=192, n_ref=6,
                steps=(math.pi / 4, math.pi / 8, math.pi / 16, math.pi / 32, math.pi / 64),
                max_sweeps=2, use_stage2=True,
            )
        elif dm <= 700:
            cfg = dict(
                delta=0.08, max_iter=30, n_init=32, n_rand=128, n_ref=5,
                steps=(math.pi / 4, math.pi / 8, math.pi / 16),
                max_sweeps=1, use_stage2=False,
            )
        else:
            cfg = dict(
                delta=0.08, max_iter=26, n_init=36, n_rand=128, n_ref=4,
                steps=(math.pi / 4, math.pi / 8, math.pi / 16),
                max_sweeps=1, use_stage2=False,
            )

        seed_mc = 20261210 + sum(ord(c) for c in spec)
        print(f"\n=== {spec} H-only (Q={2*s.n_orb}, L={s.n_orb}, d_m={dm}, B={budget//1000}k) ===", flush=True)
        des_raw = exp10.synthesize_pure_bw(mdl, fam_dense, U_h, a_h, seed=0, **cfg)
        des_eq, des_opt = ensure_id_and_eq(des_raw, s.n_orb)
        designs_h[spec] = dict(chain_order=list(order), Derandomize_Dense_H=des_eq, Derandomize_Dense_H_opt=des_opt)

        ev = exp10.eval_design(s, des_eq, mdl, tasks_ex, order, budget, seed_mc, n_streams=16)
        v_opt = 1e6 * task_variances(ch, des_opt.frames, des_opt.weights, s.oracle, tasks_ex) / budget
        ev["opt_var_H"] = float(v_opt[0])
        ev["opt_var_F"] = float(v_opt[1])
        ev["opt_bound_H"] = math.sqrt(float(v_opt[0]))
        ev["opt_bound_F"] = math.sqrt(float(v_opt[1]))

        mol_rec = d10["molecules"][spec]
        mol_rec["Derandomize_Dense_H"] = ev
        bal_ev = mol_rec["Derandomize_Dense_Balance"]
        rand_ev = mol_rec["Random_Dense_Balance"]
        excess_F_pct = 100.0 * (ev["var_F"] / bal_ev["var_F"] - 1.0)
        ratio_rd_F_Honly = rand_ev["var_F_med"] / ev["var_F"]
        mol_rec["ratios"]["Honly_vs_Bal_varF"] = ev["var_F"] / bal_ev["var_F"]
        mol_rec["ratios"]["Honly_vs_Bal_varH"] = ev["var_H"] / bal_ev["var_H"]
        mol_rec["ratios"]["Honly_vs_rand_dense_F"] = ratio_rd_F_Honly

        print(
            f"  H-only K={ev['K']:2d} CZ={ev['cz_mean']:5.1f} | "
            f"var H/F={ev['var_H']:6.3f}/{ev['var_F']:6.3f} (Bal {bal_ev['var_H']:6.3f}/{bal_ev['var_F']:6.3f}, "
            f"H-only F excess={excess_F_pct:+5.1f}%) | "
            f"FS RMSE H/F={ev['fs_rmse_H']:.2f}/{ev['fs_rmse_F']:.2f} (Bal {bal_ev['fs_rmse_H']:.2f}/{bal_ev['fs_rmse_F']:.2f}) "
            f"[{time.time()-ts:.0f}s]",
            flush=True,
        )

    # 24-qubit Cr2 binding energy Delta E = E(1.68 A) - E(2.40 A) for H-only
    h168 = d10["molecules"]["cr2_r168_12e12o"]["Derandomize_Dense_H"]
    h240 = d10["molecules"]["cr2_r240_12e12o"]["Derandomize_Dense_H"]
    dh = np.array(h168["h_streams"]) - np.array(h240["h_streams"])
    df = np.array(h168["f_streams"]) - np.array(h240["f_streams"])
    d10["cr2_binding"]["Derandomize_Dense_H"] = dict(
        dH_rmse=float(np.sqrt(np.mean(dh ** 2))),
        dH_bias=float(np.mean(dh)),
        dH_bound=math.sqrt(h168["var_H"] + h240["var_H"]),
        dF_rmse=float(np.sqrt(np.mean(df ** 2))),
        dF_bias=float(np.mean(df)),
        dF_bound=math.sqrt(h168["var_F"] + h240["var_F"]),
        bound_sign_rate=float(np.mean((-9.59 + df) < 0.0)),
        f_streams=[float(x) for x in df],
        h_streams=[float(x) for x in dh],
    )

    d10_path.write_text(json.dumps(d10, indent=2), encoding="utf-8")
    (DATA_DIR / "designs_10mol_dense_Honly.pkl").write_bytes(pickle.dumps(designs_h))

    bh = d10["cr2_binding"]["Derandomize_Dense_H"]
    bb = d10["cr2_binding"]["Derandomize_Dense_Balance"]
    print("\n=== 24Q Cr2 BINDING: H-only vs Balance ===", flush=True)
    print(f"  H-only : dF_RMSE={bh['dF_rmse']:.2f} (bnd {bh['dF_bound']:.2f}, {100*bh['bound_sign_rate']:.0f}% bound), dH_RMSE={bh['dH_rmse']:.2f}", flush=True)
    print(f"  Balance: dF_RMSE={bb['dF_rmse']:.2f} (bnd {bb['dF_bound']:.2f}, {100*bb['bound_sign_rate']:.0f}% bound), dH_RMSE={bb['dH_rmse']:.2f}", flush=True)
    print(f"\nALL 10-MOL H-ONLY DONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
