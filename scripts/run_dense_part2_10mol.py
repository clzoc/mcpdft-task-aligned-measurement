#!/usr/bin/env python3
"""Part 2 of Pure-Dense O(n) Benchmarks:
  (A) Full 10-Molecule (16q to 24q Cr2) Scalability Suite in Pure Dense O(n) (L = n),
      equal shots (1/K), default identity frame I retained in both Derandomize_Dense_Balance
      and matched-K Random_Dense_Balance (5-seed median exact bound), plus 24q Cr2 binding energy.
      Saves: data/results_10_dense_10mol_24q.json, data/designs_10mol_dense.pkl.
  (B) Pure-Dense 60-Stream Equal-Shot (1/K) vs Convex-Weight (w_k^*) Audit for SI Table S9
      on H2O, N2 (1.10 A), N2 (2.40 A, SP & RHF), CO (+ exact variance on 24q Cr2 1.68 A).
      Saves: data/results_si_dense_eq_vs_opt.json.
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
from tads.design import Design, DesignModel, task_variances
from tads.estimator import Acquisition, cross_fitted_gls
from tads.frames import HaarFamily, LayeredFamily, frame_gate_count, identity_frame
from tads.reference import perfect_pairing_reference
from tads.systems import build_system

KAPPA = 0.005


def ensure_id_and_eq(des: Design, n_orb: int) -> tuple[Design, Design]:
    """Return (des_eq, des_opt) where both contain the default identity frame I."""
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


def eval_matched_k_random_dense(s, order, K: int, tasks_ex, budget: int, n_seeds: int = 5) -> dict:
    """Evaluate matched-K Random-dense-balance ([I] + K-1 Haar O(n) frames, equal shots 1/K)."""
    ch = s.chart
    hf = HaarFamily(s.n_orb, order)
    id_f = identity_frame(s.n_orb)
    w_eq = np.full(K, 1.0 / K)
    vh_list, vf_list, cz_list = [], [], []
    for sd in range(n_seeds):
        rng = np.random.default_rng(9100 + 37 * sd + sum(ord(c) for c in s.name))
        # Ensure full-rank draw
        for _ in range(16):
            frames = [id_f] + [hf.sample(rng) for _ in range(K - 1)]
            vv = 1e6 * task_variances(ch, frames, w_eq, s.oracle, tasks_ex) / budget
            if np.all(np.isfinite(vv)) and vv[0] < 1e8 and vv[1] < 1e8:
                break
        vh_list.append(float(vv[0]))
        vf_list.append(float(vv[1]))
        czs = [frame_gate_count(f, s.n_orb, order)["cz_linear"] for f in frames]
        cz_list.append(float(np.mean(czs)))
    vh_med = float(np.median(vh_list))
    vf_med = float(np.median(vf_list))
    return dict(
        K=K,
        cz_mean=float(np.mean(cz_list)),
        var_H_med=vh_med,
        var_F_med=vf_med,
        bound_H_med=math.sqrt(vh_med),
        bound_F_med=math.sqrt(vf_med),
        var_H_seeds=vh_list,
        var_F_seeds=vf_list,
    )


def run_part_a_10mol():
    t0 = time.time()
    print("=== PART 2A: PURE-DENSE O(n) 10-MOLECULE (16Q-24Q) SCALABILITY SUITE ===", flush=True)
    saved_dense = pickle.loads((DATA_DIR / "designs_dense_balance.pkl").read_bytes())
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
        s, ref, mdl, tasks_ref, tasks_ex, _fam_bw, order = exp10.build_mol(spec)
        ch, V = s.chart, s.chart.V
        dm = ch.dim_meas
        fam_dense = LayeredFamily.brickwall(s.n_orb, order, n_layers=s.n_orb)

        h_m, g_m = tasks_ref[0] @ V, tasks_ref[1] @ V
        g_ex = tasks_ex[1] @ V
        cos_g = float(np.dot(g_m, g_ex) / (np.linalg.norm(g_m) * np.linalg.norm(g_ex)))
        hn, gn = h_m / np.linalg.norm(h_m), g_m / np.linalg.norm(g_m)
        U_bal, a_bal = np.column_stack([hn, gn]), KAPPA * 2.0 / dm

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
        print(f"\n=== {spec} (Q={2*s.n_orb}, L={s.n_orb}, d_m={dm}, B={budget//1000}k) ===", flush=True)

        # Asymptotic uniform Haar reference
        b_mol = dict(baselines.get(spec, {}))
        if not b_mol.get("haar_var_F"):
            rng_h = np.random.default_rng(777)
            hf = HaarFamily(s.n_orb, order)
            vh = 1e6 * task_variances(ch, [hf.sample(rng_h) for _ in range(500)], np.full(500, 1.0 / 500), s.oracle, tasks_ex) / budget
            b_mol["haar_var_H"] = float(vh[0])
            b_mol["haar_var_F"] = float(vh[1])

        # Reuse cached pure-dense designs for n2@1.10, co, n2@1.80 so numbers are 100% consistent across Figs 2-4!
        if spec == "n2@1.10":
            des_raw = saved_dense["bench01"]["n2"]["design"]
            order = saved_dense["bench01"]["n2"]["chain_order"]
        elif spec == "co":
            des_raw = saved_dense["bench01"]["co"]["design"]
            order = saved_dense["bench01"]["co"]["chain_order"]
        elif spec == "n2@1.80":
            des_raw = saved_dense["bench02"]["n2_r180"]["design"]
            order = saved_dense["bench02"]["n2_r180"]["chain_order"]
        else:
            des_raw = exp10.synthesize_pure_bw(mdl, fam_dense, U_bal, a_bal, seed=0, **cfg)

        des_eq, des_opt = ensure_id_and_eq(des_raw, s.n_orb)
        designs_10[spec] = dict(chain_order=list(order), Derandomize_Dense_Balance=des_eq, Derandomize_Dense_Balance_opt=des_opt)

        ev = exp10.eval_design(s, des_eq, mdl, tasks_ex, order, budget, seed_mc, n_streams=16)
        # Also record exact variance under optimal w_k^* for Cr2 / SI Table S9
        v_opt = 1e6 * task_variances(ch, des_opt.frames, des_opt.weights, s.oracle, tasks_ex) / budget
        ev["opt_var_H"] = float(v_opt[0])
        ev["opt_var_F"] = float(v_opt[1])
        ev["opt_bound_H"] = math.sqrt(float(v_opt[0]))
        ev["opt_bound_F"] = math.sqrt(float(v_opt[1]))

        rand_dense = eval_matched_k_random_dense(s, order, ev["K"], tasks_ex, budget, n_seeds=5)
        ratio_rd_H = rand_dense["var_H_med"] / ev["var_H"]
        ratio_rd_F = rand_dense["var_F_med"] / ev["var_F"]
        ratio_haar_H = b_mol["haar_var_H"] / ev["var_H"]
        ratio_haar_F = b_mol["haar_var_F"] / ev["var_F"]

        print(
            f"  Derand-dense | K={ev['K']:2d} CZ={ev['cz_mean']:5.1f} | "
            f"var H/F={ev['var_H']:6.3f}/{ev['var_F']:6.3f} "
            f"(vs RandDense {ratio_rd_H:4.1f}x/{ratio_rd_F:4.1f}x | vs Haar {ratio_haar_H:4.1f}x/{ratio_haar_F:4.1f}x) | "
            f"FS(Smix,eq) H={ev['fs_rmse_H']:.2f} F={ev['fs_rmse_F']:.2f} (b={ev['fs_bias_F']:+.2f}) [{time.time()-ts:.0f}s]",
            flush=True,
        )

        all_res[spec] = dict(
            spec=spec,
            n_qubits=2 * s.n_orb,
            n_orb=s.n_orb,
            d_m=dm,
            budget=budget,
            cos_g_sp=cos_g,
            ref_err_H_mEh=1e3 * (ref.energy - s.e_casci),
            baseline=b_mol,
            Derandomize_Dense_Balance=ev,
            Random_Dense_Balance=rand_dense,
            ratios=dict(
                vs_rand_dense_H=ratio_rd_H,
                vs_rand_dense_F=ratio_rd_F,
                vs_haar_H=ratio_haar_H,
                vs_haar_F=ratio_haar_F,
            ),
        )

    # 24-qubit Cr2 binding energy Delta E = E(1.68 A) - E(2.40 A)
    cr168, cr240 = all_res["cr2_r168_12e12o"], all_res["cr2_r240_12e12o"]
    d168, d240 = cr168["Derandomize_Dense_Balance"], cr240["Derandomize_Dense_Balance"]
    r168, r240 = cr168["Random_Dense_Balance"], cr240["Random_Dense_Balance"]
    dh = np.array(d168["h_streams"]) - np.array(d240["h_streams"])
    df = np.array(d168["f_streams"]) - np.array(d240["f_streams"])
    bound_sign_rate = float(np.mean((-9.59 + df) < 0.0))
    binding = dict(
        exact_dE_F_mEh=-9.59,
        Derandomize_Dense_Balance=dict(
            dH_rmse=float(np.sqrt(np.mean(dh ** 2))),
            dH_bias=float(np.mean(dh)),
            dH_bound=math.sqrt(d168["var_H"] + d240["var_H"]),
            dF_rmse=float(np.sqrt(np.mean(df ** 2))),
            dF_bias=float(np.mean(df)),
            dF_bound=math.sqrt(d168["var_F"] + d240["var_F"]),
            bound_sign_rate=bound_sign_rate,
            f_streams=[float(x) for x in df],
            h_streams=[float(x) for x in dh],
        ),
        Random_Dense_Balance=dict(
            dH_bound=math.sqrt(r168["var_H_med"] + r240["var_H_med"]),
            dF_bound=math.sqrt(r168["var_F_med"] + r240["var_F_med"]),
        ),
        Asymptotic_Haar=dict(
            dH_bound=math.sqrt(cr168["baseline"]["haar_var_H"] + cr240["baseline"]["haar_var_H"]),
            dF_bound=math.sqrt(cr168["baseline"]["haar_var_F"] + cr240["baseline"]["haar_var_F"]),
        ),
    )
    print("\n================ Cr2 BINDING ENERGY Delta E (24q, PURE DENSE O(12)) ================", flush=True)
    db = binding["Derandomize_Dense_Balance"]
    rb = binding["Random_Dense_Balance"]
    print(
        f"  Derand-dense: dF RMSE={db['dF_rmse']:.2f} (bnd {db['dF_bound']:.2f}, bias {db['dF_bias']:+.2f}, bound={100*db['bound_sign_rate']:.0f}%) | "
        f"dH RMSE={db['dH_rmse']:.2f} (bnd {db['dH_bound']:.2f})",
        flush=True,
    )
    print(
        f"  Rand-dense  : dF bnd={rb['dF_bound']:.2f} ({rb['dF_bound']/db['dF_bound']:.2f}x larger SD) | "
        f"dH bnd={rb['dH_bound']:.2f} ({rb['dH_bound']/db['dH_bound']:.2f}x larger SD)",
        flush=True,
    )

    out = dict(
        circuit_family="dense_O_n_L_eq_n",
        shot_allocation="equal_1_over_K",
        default_identity=True,
        molecules=all_res,
        cr2_binding=binding,
        total_sec=round(time.time() - t0, 1),
    )
    (DATA_DIR / "results_10_dense_10mol_24q.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    with open(DATA_DIR / "designs_10mol_dense.pkl", "wb") as f:
        pickle.dump(designs_10, f)
    print(f"\nDONE Part 2A in {out['total_sec']}s", flush=True)
    return out, designs_10


def run_part_b_si_eq_vs_opt(res_10mol: dict):
    """60-stream comparison of equal (1/K) vs optimal (w_k^*) on pure-dense O(n) circuits (SI Table S9)."""
    t0 = time.time()
    print("\n=== PART 2B: PURE-DENSE 60-STREAM EQUAL (1/K) VS OPTIMAL (w_k^*) AUDIT (SI TABLE S9) ===", flush=True)
    import pure_bw_solver as solver
    from tads.reference import PairingReference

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

    cases = [
        ("h2o",      None, "sp",  "H2O (14q)"),
        ("n2_1.10",  1.10, "sp",  "N2 1.10 A (16q)"),
        ("n2_2.40_sp",  2.40, "sp",  "N2 2.40 A (SP, 16q)"),
        ("n2_2.40_rhf", 2.40, "rhf", "N2 2.40 A (RHF, 16q)"),
        ("co",       None, "sp",  "CO (16q)"),
    ]
    cfg = dict(
        delta=0.06, max_iter=35, n_init=24, n_rand=192, n_ref=6,
        steps=(math.pi / 4, math.pi / 8, math.pi / 16, math.pi / 32, math.pi / 64),
        use_stage2=True,
    )

    out = {"budgets": [12_000, 120_000], "n_streams": 60, "systems": {}}
    for key, bond, prior_kind, label in cases:
        mol = "n2" if key.startswith("n2") else key
        s = build_system(mol, bond)
        ch, V = s.chart, s.chart.V
        if prior_kind == "sp":
            ref = perfect_pairing_reference(s.h1, s.eri, s.n_alpha, s.e_core, max_structures=0)
            order = ref.chain_order(s.n_orb)
        else:
            ref_sp = perfect_pairing_reference(s.h1, s.eri, s.n_alpha, s.e_core, max_structures=0)
            order = ref_sp.chain_order(s.n_orb)
            ref = build_rhf_ref(s)
        tasks_ref = np.vstack([s.h_vec, s.gradient_pdft(ref.dm1, ref.dm2)])
        tasks_ex = np.vstack([s.h_vec, s.gradient_pdft(s.dm1, s.dm2)])
        mdl = DesignModel(ch, ref, None, tasks_ref, eps=0.05)
        fam = LayeredFamily.brickwall(s.n_orb, order, n_layers=s.n_orb)
        U_bal, a_bal = solver.make_balanced_W(tasks_ref, V, KAPPA)
        des_raw = solver.synthesize_pure_bw(mdl, fam, U_bal, a_bal, seed=0, **cfg)
        des_eq, des_opt = ensure_id_and_eq(des_raw, s.n_orb)

        eh_ex, ef_ex = s.e_casci, s.energy_pdft(s.dm1, s.dm2)
        rec = {"label": label, "K": len(des_eq.frames), "by_budget": {}}
        for B in (12_000, 120_000):
            row = {}
            for alloc_name, des in (("opt", des_opt), ("eq", des_eq)):
                vv = 1e6 * task_variances(ch, des.frames, des.weights, s.oracle, tasks_ex) / B
                acq = Acquisition(ch, des, target="uniform")
                rng = np.random.default_rng(77001 + B + sum(ord(c) for c in key))
                he, fe = [], []
                for _ in range(60):
                    est = cross_fitted_gls(acq.simulate(s.oracle, B, rng))
                    eh, ef = s.energies(est.z(ch))
                    he.append(1e3 * (eh - eh_ex))
                    fe.append(1e3 * (ef - ef_ex))
                row[alloc_name] = dict(
                    rmse_H=float(np.sqrt(np.mean(np.square(he)))),
                    rmse_F=float(np.sqrt(np.mean(np.square(fe)))),
                    bound_H=math.sqrt(float(vv[0])),
                    bound_F=math.sqrt(float(vv[1])),
                )
            rec["by_budget"][str(B)] = row
        out["systems"][key] = rec
        b12, b120 = rec["by_budget"]["12000"], rec["by_budget"]["120000"]
        print(
            f"  {label:20s} (K={rec['K']:2d}) | "
            f"12k opt={b12['opt']['rmse_H']:.3f}/{b12['opt']['rmse_F']:.3f} eq={b12['eq']['rmse_H']:.3f}/{b12['eq']['rmse_F']:.3f} | "
            f"120k opt={b120['opt']['rmse_H']:.3f}/{b120['opt']['rmse_F']:.3f} eq={b120['eq']['rmse_H']:.3f}/{b120['eq']['rmse_F']:.3f}",
            flush=True,
        )

    # Also include exact variance on 24q Cr2 (1.68 A) at 240k
    cr = res_10mol["molecules"]["cr2_r168_12e12o"]["Derandomize_Dense_Balance"]
    out["cr2_168_240k_exact"] = dict(
        K=cr["K"],
        opt_bound_H=cr["opt_bound_H"], opt_bound_F=cr["opt_bound_F"],
        eq_bound_H=cr["bound_H"], eq_bound_F=cr["bound_F"],
    )
    out["total_sec"] = round(time.time() - t0, 1)
    (DATA_DIR / "results_si_dense_eq_vs_opt.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"DONE Part 2B in {out['total_sec']}s", flush=True)


if __name__ == "__main__":
    res10, _ = run_part_a_10mol()
    run_part_b_si_eq_vs_opt(res10)
