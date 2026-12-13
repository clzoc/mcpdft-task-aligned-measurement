#!/usr/bin/env python3
"""Uniformly upgrade 10-molecule finite-shot evaluation from 16 to 64 independent streams
for BOTH Derandomize_Dense_Balance and Derandomize_Dense_H using the already-cached
designs (zero circuit re-synthesis; purely reduces Monte Carlo sampling noise)."""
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
exp10.N_JOBS = 8

N_STREAMS = 64
SPECS = [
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


def main() -> None:
    t0 = time.time()
    d10_path = DATA_DIR / "results_10_dense_10mol_24q.json"
    d10 = json.loads(d10_path.read_text())
    des_bal_all = pickle.loads((DATA_DIR / "designs_10mol_dense.pkl").read_bytes())
    des_hon_all = pickle.loads((DATA_DIR / "designs_10mol_dense_Honly.pkl").read_bytes())

    d10["n_streams"] = N_STREAMS
    print(f"=== UPGRADING 10-MOLECULE BENCHMARK TO {N_STREAMS} STREAMS (Bal & H-only) ===", flush=True)

    for spec, budget in SPECS:
        ts = time.time()
        s, ref, mdl, tasks_ref, tasks_ex, _fam_bw, _order = exp10.build_mol(spec)

        order = des_bal_all[spec]["chain_order"]
        des_bal = des_bal_all[spec]["Derandomize_Dense_Balance"]
        des_hon = des_hon_all[spec]["Derandomize_Dense_H"]

        seed_mc = 20261210 + sum(ord(c) for c in spec)
        ev_bal = exp10.eval_design(s, des_bal, mdl, tasks_ex, order, budget, seed_mc, n_streams=N_STREAMS)
        ev_hon = exp10.eval_design(s, des_hon, mdl, tasks_ex, order, budget, seed_mc, n_streams=N_STREAMS)

        for k_keep in ("opt_var_H", "opt_var_F", "opt_bound_H", "opt_bound_F"):
            if k_keep in d10["molecules"][spec]["Derandomize_Dense_Balance"]:
                ev_bal[k_keep] = d10["molecules"][spec]["Derandomize_Dense_Balance"][k_keep]
            if k_keep in d10["molecules"][spec]["Derandomize_Dense_H"]:
                ev_hon[k_keep] = d10["molecules"][spec]["Derandomize_Dense_H"][k_keep]

        d10["molecules"][spec]["Derandomize_Dense_Balance"] = ev_bal
        d10["molecules"][spec]["Derandomize_Dense_H"] = ev_hon
        exc = 100.0 * (ev_hon["var_F"] / ev_bal["var_F"] - 1.0)
        print(
            f"  {spec:16s} | Exact SD F: Bal {ev_bal['bound_F']:.2f} vs H {ev_hon['bound_F']:.2f} (+{exc:4.1f}% var) | "
            f"64-str FS RMSE F: Bal {ev_bal['fs_rmse_F']:.2f} vs H {ev_hon['fs_rmse_F']:.2f} | "
            f"FS RMSE H: Bal {ev_bal['fs_rmse_H']:.2f} vs H {ev_hon['fs_rmse_H']:.2f} [{time.time()-ts:.1f}s]",
            flush=True,
        )

    for arm in ("Derandomize_Dense_Balance", "Derandomize_Dense_H"):
        r168 = d10["molecules"]["cr2_r168_12e12o"][arm]
        r240 = d10["molecules"]["cr2_r240_12e12o"][arm]
        dh = np.array(r168["h_streams"]) - np.array(r240["h_streams"])
        df = np.array(r168["f_streams"]) - np.array(r240["f_streams"])
        d10["cr2_binding"][arm] = dict(
            dH_rmse=float(np.sqrt(np.mean(dh ** 2))),
            dH_bias=float(np.mean(dh)),
            dH_bound=math.sqrt(r168["var_H"] + r240["var_H"]),
            dF_rmse=float(np.sqrt(np.mean(df ** 2))),
            dF_bias=float(np.mean(df)),
            dF_bound=math.sqrt(r168["var_F"] + r240["var_F"]),
            bound_sign_rate=float(np.mean((-9.589275 + df) < 0.0)),
            f_streams=[float(x) for x in df],
            h_streams=[float(x) for x in dh],
        )

    d10_path.write_text(json.dumps(d10, indent=2), encoding="utf-8")
    print("\n=== 24Q Cr2 BINDING (64 STREAMS) ===", flush=True)
    for arm in ("Derandomize_Dense_Balance", "Derandomize_Dense_H"):
        c = d10["cr2_binding"][arm]
        print(f"  {arm:26s}: dF_RMSE={c['dF_rmse']:.2f} (exact {c['dF_bound']:.2f}, bias {c['dF_bias']:+.2f}, {100*c['bound_sign_rate']:.0f}% bound) | dH_RMSE={c['dH_rmse']:.2f} (exact {c['dH_bound']:.2f})", flush=True)
    print(f"Done in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
