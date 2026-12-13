#!/usr/bin/env python3
"""Benchmark 01 for JCTC Round-3 Revision:
  1. Budget-scaling & decoupled acquisition controls on N2 (1.10 A) and CO (1.128 A)
     at B in {12k, 30k, 60k, 120k, 240k} (32 streams each, identical prior-free S_unif GLS):
       - Balanced_BW       : Primary pure half-depth brick-wall (kappa=0.005, 2% prune, eta=0)
       - PDFT_only_BW      : Pure MC-PDFT alpha-beta on-top focused BW (kappa=0.005, 2% prune)
       - Oracle_BW         : Same Balanced objective with exact CASCI state prior
       - MatchedK_RandHaar : [I] + (K-1) Haar-random frames (2x depth, 112 CZ), equal shots
       - MatchedK_RandBW   : [I] + (K-1) random half-depth BW frames (same depth), equal shots
       - Uniform_Haar_1000 : 1000 Haar-random frames (asymptotic shadow baseline), equal shots
  2. Unscaled energy-component decomposition (E_C, E_ot, E_H - E_C) at all budgets (R1 Minor 3)
  3. Analytic vs central finite-difference ftPBE gradient verification (R1 Minor 1)
  4. Classical wall-clock timing audit: SP prior, gradient, synthesis, GLS, jackknife (R1 Major 2)
  5. Cross-fitted vs same-sample ("pooled") GLS bias audit at B=120k
  6. Saves exact Design objects to data/designs_n2_co.pkl for Benchmark 03 (noisy hardware).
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
DATA_DIR.mkdir(exist_ok=True)
V2_ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [
    str(SCRIPT_DIR),
    str(V2_ROOT),
    str(V2_ROOT / "r2_support"),
    str(V2_ROOT / "r2_support"),
]

import numpy as np
from scipy.stats import t as student_t

from tads.design import Design, DesignModel, haar_design, information, task_variances
from tads.estimator import Acquisition, cross_fitted_gls
from tads.frames import Frame, HaarFamily, LayeredFamily, frame_gate_count
from tads.reference import perfect_pairing_reference
from tads.systems import build_system

import pure_bw_solver as solver
assert solver.N_JOBS == 8

KAPPA = 0.005
BUDGETS = (12_000, 30_000, 60_000, 120_000, 240_000)
N_STREAMS = 32
N_BOOT = 10_000


def energy_components(system, dm1, dm2):
    """Return exact unscaled (E_H, E_F, E_C, E_ot, E_H_minus_C, E_1e)."""
    fn = system.functional
    dm1_s = 0.5 * (np.asarray(dm1) + np.asarray(dm1).T)
    dm_ao = fn.dm_core + fn.active @ dm1_s @ fn.active.T
    j_ao = fn.mf.get_j(dm=dm_ao)
    e_1e = float(np.einsum("uv,uv->", fn.hcore, dm_ao))
    e_c = float(fn.e_nuc + e_1e + 0.5 * np.einsum("uv,uv->", dm_ao, j_ao))
    e_f = float(fn.evaluate(dm1_s, dm2, gradient=False).energy)
    e_ot = e_f - e_c
    e_h = float(system.energy_h(dm1_s, dm2))
    return e_h, e_f, e_c, e_ot, e_h - e_c, e_1e


def verify_analytic_gradient(system, dm1, dm2, seed=0):
    """Compare analytic ftPBE gradient g_F with central finite differences along 5 random directions."""
    ch, V = system.chart, system.chart.V
    z0 = ch.z_from_dm2(dm2)
    g_an = system.gradient_pdft(dm1, dm2) @ V
    rng = np.random.default_rng(seed)
    dirs = rng.standard_normal((5, ch.dim_meas))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    out = {}
    for h in (1e-4, 1e-5, 1e-6, 1e-7):
        rel_errs = []
        abs_errs = []
        for u in dirs:
            ep = system.energies(z0 + h * (V @ u))[1]
            em = system.energies(z0 - h * (V @ u))[1]
            fd = (ep - em) / (2.0 * h)
            an = float(g_an @ u)
            abs_errs.append(abs(fd - an))
            rel_errs.append(abs(fd - an) / max(abs(an), 1e-12))
        out[f"{h:.0e}"] = dict(
            max_abs=float(max(abs_errs)),
            max_rel=float(max(rel_errs)),
            median_rel=float(np.median(rel_errs)),
        )
    return out


def boot_rmse_ci(arr, seed=42):
    rng = np.random.default_rng(seed)
    a = np.asarray(arr, dtype=float)
    n = len(a)
    idx = rng.integers(0, n, size=(N_BOOT, n))
    vals = np.sqrt(np.mean(a[idx] ** 2, axis=1))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def make_balanced_W(tasks_ref, V, kappa=KAPPA):
    dm = V.shape[1]
    h_m = tasks_ref[0] @ V
    g_m = tasks_ref[1] @ V
    hn = h_m / np.linalg.norm(h_m)
    gn = g_m / np.linalg.norm(g_m)
    U_r = np.column_stack([hn, gn])
    alpha = kappa * 2.0 / dm
    return U_r, alpha


def make_pdft_W(tasks_ref, V, kappa=KAPPA):
    dm = V.shape[1]
    g_m = tasks_ref[1] @ V
    U_r = g_m[:, None]
    alpha = kappa * float(g_m @ g_m) / dm
    return U_r, alpha


def make_matched_random_design(fam, K, seed=0, include_identity=True):
    rng = np.random.default_rng(seed)
    if include_identity:
        if isinstance(fam, LayeredFamily):
            f0 = fam.sample(rng, snap=0.0)
            id_f = fam.with_angles(f0, np.zeros_like(fam.angles(f0)))
        else:
            id_f = Frame(np.eye(fam.n_orb), np.eye(fam.n_orb), True)
        frames = [id_f] + [fam.sample(rng) for _ in range(K - 1)]
    else:
        frames = [fam.sample(rng) for _ in range(K)]
    return Design(frames, np.full(K, 1.0 / K), eta=0.0, n_defensive=0)


def eval_arm_budgets(system, design, tasks_ex, order, arm_name, seed_base, budgets=BUDGETS, n_streams=N_STREAMS):
    ch, V = system.chart, system.chart.V
    h_meas = tasks_ex[0] @ V
    ex_comps = energy_components(system, system.dm1, system.dm2)
    e_h_ex, e_f_ex, e_c_ex, e_ot_ex, e_hmc_ex, e_1e_ex = ex_comps

    cz = np.array([frame_gate_count(f, system.n_orb, order)["cz_linear"] for f in design.frames], dtype=float)
    v_unit = task_variances(ch, design.frames, design.weights, system.oracle, tasks_ex)
    tot_2r_unit = float(task_variances(ch, design.frames, design.weights, system.oracle, V.T).sum())

    acq = Acquisition(ch, design, target="uniform")
    t_crit = float(student_t.ppf(0.975, 4))  # Q=5 folds -> df=4

    res_by_B = {}
    gls_times = []
    jk_times = []
    for B in budgets:
        rng = np.random.default_rng(seed_base + B)
        dh_l, df_l, dc_l, dot_l, dhmc_l, d1e_l = [], [], [], [], [], []
        ed_l, eg_l = [], []
        se_h_l, se_f_l, cov_h_l, cov_f_l = [], [], [], []
        n_fail = 0
        for s_idx in range(n_streams):
            recs = acq.simulate(system.oracle, B, rng)
            t_gls0 = time.perf_counter()
            try:
                est = cross_fitted_gls(recs)
            except ValueError:
                n_fail += 1
                continue
            t_gls1 = time.perf_counter()
            if B == 120_000 and s_idx < 8:
                gls_times.append(t_gls1 - t_gls0)

            z = est.z(ch)
            dm1, dm2 = ch.dm12(z)
            eh, ef, ec, eot, ehmc, e1e = energy_components(system, dm1, dm2)
            dh = 1e3 * (eh - e_h_ex)
            df = 1e3 * (ef - e_f_ex)
            dh_l.append(dh)
            df_l.append(df)
            dc_l.append(1e3 * (ec - e_c_ex))
            dot_l.append(1e3 * (eot - e_ot_ex))
            dhmc_l.append(1e3 * (ehmc - e_hmc_ex))
            d1e_l.append(1e3 * (e1e - e_1e_ex))
            ed_l.append(float(np.linalg.norm(dm2 - system.dm2)))
            eg_l.append(float(np.linalg.norm(dm1 - system.dm1)))

            _, se_h = est.linear(h_meas)
            t_jk0 = time.perf_counter()
            _, ef_jk, se_f = est.jackknife(lambda zeta: system.energies(V @ zeta)[1])
            t_jk1 = time.perf_counter()
            if B == 120_000 and s_idx < 8:
                jk_times.append(t_jk1 - t_jk0)
            se_h_m, se_f_m = 1e3 * se_h, 1e3 * se_f
            se_h_l.append(se_h_m)
            se_f_l.append(se_f_m)
            cov_h_l.append(abs(dh) <= t_crit * se_h_m)
            cov_f_l.append(abs(1e3 * (ef_jk - e_f_ex)) <= t_crit * se_f_m)

        def _stats(xs):
            a = np.asarray(xs, dtype=float)
            if len(a) == 0:
                return dict(rmse=float("inf"), mean=float("nan"), sd=float("nan"), se_mean=float("nan"), ci95=(float("nan"), float("nan")))
            return dict(
                rmse=float(np.sqrt(np.mean(a ** 2))),
                mean=float(np.mean(a)),
                sd=float(np.std(a, ddof=1)) if len(a) > 1 else 0.0,
                se_mean=float(np.std(a, ddof=1) / math.sqrt(len(a))) if len(a) > 1 else 0.0,
                ci95=boot_rmse_ci(a, seed=seed_base + B),
            )

        res_by_B[str(B)] = dict(
            budget=B,
            n_ok=len(dh_l),
            n_fail=n_fail,
            bound_H=float(1e3 * math.sqrt(v_unit[0] / B)),
            bound_F=float(1e3 * math.sqrt(v_unit[1] / B)),
            var_H=float(1e6 * v_unit[0] / B),
            var_F=float(1e6 * v_unit[1] / B),
            tot_2rdm=float(1e6 * tot_2r_unit / B),
            H=_stats(dh_l),
            F=_stats(df_l),
            C=_stats(dc_l),
            ot=_stats(dot_l),
            H_minus_C=_stats(dhmc_l),
            E_1e=_stats(d1e_l),
            rms_dm2=float(np.sqrt(np.mean(np.square(ed_l)))) if ed_l else float("nan"),
            rms_dm1=float(np.sqrt(np.mean(np.square(eg_l)))) if eg_l else float("nan"),
            mean_se_H=float(np.mean(se_h_l)) if se_h_l else float("nan"),
            mean_se_F=float(np.mean(se_f_l)) if se_f_l else float("nan"),
            cov95_H=float(np.mean(cov_h_l)) if cov_h_l else float("nan"),
            cov95_F=float(np.mean(cov_f_l)) if cov_f_l else float("nan"),
            h_streams=[float(x) for x in dh_l],
            f_streams=[float(x) for x in df_l],
        )

    return dict(
        arm=arm_name,
        K=len(design.frames),
        cz_mean=float(design.weights @ cz),
        cz_max=int(cz.max()),
        gls_ms_1core=round(1e3 * float(np.mean(gls_times)), 2) if gls_times else None,
        jackknife_ms_1core=round(1e3 * float(np.mean(jk_times)), 2) if jk_times else None,
        by_budget=res_by_B,
    )


def eval_bias_control(system, design, seed=999, B=120_000, n_streams=64):
    """Compare cross-fitted ('cross') vs same-sample ('pooled') GLS at B=120k."""
    ch = system.chart
    acq = Acquisition(ch, design, target="uniform")
    e_h_ex = float(system.e_casci)
    e_f_ex = float(system.energy_pdft(system.dm1, system.dm2))
    out = {}
    for mode in ("cross", "pooled"):
        rng = np.random.default_rng(seed)
        hs, fs = [], []
        for _ in range(n_streams):
            est = cross_fitted_gls(acq.simulate(system.oracle, B, rng), mode=mode)
            eh, ef = system.energies(est.z(ch))
            hs.append(1e3 * (eh - e_h_ex))
            fs.append(1e3 * (ef - e_f_ex))
        ha, fa = np.array(hs), np.array(fs)
        out[mode] = dict(
            n_streams=n_streams,
            H_bias=float(np.mean(ha)),
            H_bias_se=float(np.std(ha, ddof=1) / math.sqrt(n_streams)),
            H_rmse=float(np.sqrt(np.mean(ha ** 2))),
            F_bias=float(np.mean(fa)),
            F_bias_se=float(np.std(fa, ddof=1) / math.sqrt(n_streams)),
            F_rmse=float(np.sqrt(np.mean(fa ** 2))),
        )
    return out


def run_molecule(mol_name: str):
    print(f"\n==================== {mol_name.upper()} ====================", flush=True)
    s = build_system(mol_name)
    ch, V = s.chart, s.chart.V

    # Timing: strictly polynomial SP prior (max_structures=0)
    t0 = time.perf_counter()
    ref = perfect_pairing_reference(s.h1, s.eri, s.n_alpha, s.e_core, max_structures=0)
    t_sp_ms = 1e3 * (time.perf_counter() - t0)

    t0 = time.perf_counter()
    g_f_ref = s.gradient_pdft(ref.dm1, ref.dm2)
    t_grad_ms = 1e3 * (time.perf_counter() - t0)

    tasks_ref = np.vstack([s.h_vec, g_f_ref])
    tasks_ex = np.vstack([s.h_vec, s.gradient_pdft(s.dm1, s.dm2)])
    cos_g = float((tasks_ref[1] @ V) @ (tasks_ex[1] @ V) /
                  (np.linalg.norm(tasks_ref[1] @ V) * np.linalg.norm(tasks_ex[1] @ V)))

    e_h_ex, e_f_ex, e_c_ex, e_ot_ex, _, _ = energy_components(s, s.dm1, s.dm2)
    e_h_ref, e_f_ref, e_c_ref, e_ot_ref, _, _ = energy_components(s, ref.dm1, ref.dm2)

    # Analytic gradient finite-difference verification (R1 Minor 1)
    grad_check = verify_analytic_gradient(s, ref.dm1, ref.dm2, seed=123)
    print(f"  SP prior: {t_sp_ms:.2f} ms | grad: {t_grad_ms:.1f} ms | cos(g_F)={cos_g:.6f} | "
          f"SP err H={1e3*(e_h_ref-e_h_ex):+.2f}, F={1e3*(e_f_ref-e_f_ex):+.2f} mEh", flush=True)
    print(f"  ftPBE grad FD check (h=1e-6): max_rel={grad_check['1e-06']['max_rel']:.2e}", flush=True)

    mdl = DesignModel(ch, ref, None, tasks_ref, eps=0.05)
    mdl_oracle = DesignModel(ch, s.oracle, s.z_exact, tasks_ex, eps=1e-4)
    order = ref.chain_order(s.n_orb)
    fam_bw = LayeredFamily.brickwall(s.n_orb, order)
    fam_haar = HaarFamily(s.n_orb, order)

    cfg_small = dict(delta=0.06, max_iter=35, n_init=24, n_rand=192, n_ref=6,
                     steps=(math.pi / 4, math.pi / 8, math.pi / 16, math.pi / 32, math.pi / 64), use_stage2=True)

    # 1. Primary: Balanced_BW
    U_bal, a_bal = make_balanced_W(tasks_ref, V)
    des_bal = solver.synthesize_pure_bw(mdl, fam_bw, U_bal, a_bal, seed=0, **cfg_small)
    K_bal = len(des_bal.frames)
    print(f"  Balanced_BW : K={K_bal}, eff>={des_bal.efficiency_bound:.3f}, synth={des_bal.seconds:.1f}s", flush=True)

    # 2. Companion: PDFT_only_BW
    U_pdft, a_pdft = make_pdft_W(tasks_ref, V)
    des_pdft = solver.synthesize_pure_bw(mdl, fam_bw, U_pdft, a_pdft, seed=0, **cfg_small)
    print(f"  PDFT_only_BW: K={len(des_pdft.frames)}, eff>={des_pdft.efficiency_bound:.3f}, synth={des_pdft.seconds:.1f}s", flush=True)

    # 3. Oracle_BW (same Balanced objective using exact CASCI state)
    U_ora, a_ora = make_balanced_W(tasks_ex, V)
    des_ora = solver.synthesize_pure_bw(mdl_oracle, fam_bw, U_ora, a_ora, seed=0, **cfg_small)
    print(f"  Oracle_BW   : K={len(des_ora.frames)}, eff>={des_ora.efficiency_bound:.3f}, synth={des_ora.seconds:.1f}s", flush=True)

    # 4. Matched-K RandHaar & Matched-K RandBW (pick median-variance seed out of 9 for finite-shot, also report 9-seed median theory)
    rand_bw_seeds = []
    rand_hr_seeds = []
    for sd in range(9):
        db = make_matched_random_design(fam_bw, K_bal, seed=1000 + sd, include_identity=True)
        dh = make_matched_random_design(fam_haar, K_bal, seed=2000 + sd, include_identity=True)
        try:
            vb = 1e6 * task_variances(ch, db.frames, db.weights, s.oracle, tasks_ex) / 120_000
        except Exception:
            vb = np.array([math.inf, math.inf])
        vh = 1e6 * task_variances(ch, dh.frames, dh.weights, s.oracle, tasks_ex) / 120_000
        rand_bw_seeds.append((float(vb[1]), float(vb[0]), sd, db))
        rand_hr_seeds.append((float(vh[1]), float(vh[0]), sd, dh))
    rand_bw_seeds.sort(key=lambda x: x[0])
    rand_hr_seeds.sort(key=lambda x: x[0])
    des_rand_bw_med = rand_bw_seeds[4][3]
    des_rand_hr_med = rand_hr_seeds[4][3]
    print(f"  MatchedK({K_bal}) RandBW 9-seed med var H/F = {rand_bw_seeds[4][1]:.1f}/{rand_bw_seeds[4][0]:.1f} mEh^2", flush=True)
    print(f"  MatchedK({K_bal}) RandHaar 9-seed med var H/F = {rand_hr_seeds[4][1]:.2f}/{rand_hr_seeds[4][0]:.2f} mEh^2", flush=True)

    # 5. Uniform Haar-1000 & Uniform Haar-30 (for noisy hardware continuity with R1)
    des_haar1000 = haar_design(s.n_orb, 1000, seed=0, coupled=True)
    des_haar30 = haar_design(s.n_orb, 30, seed=0, coupled=True)

    # Evaluate all arms across all 5 budgets (32 streams each, identical S_unif estimator)
    arm_specs = [
        ("Balanced_BW", des_bal, 10000),
        ("PDFT_only_BW", des_pdft, 20000),
        ("Oracle_BW", des_ora, 30000),
        ("MatchedK_RandHaar", des_rand_hr_med, 40000),
        ("MatchedK_RandBW", des_rand_bw_med, 50000),
        ("Uniform_Haar_1000", des_haar1000, 60000),
    ]
    arms = {}
    for aname, des, sbase in arm_specs:
        arms[aname] = eval_arm_budgets(s, des, tasks_ex, order, aname, sbase)
        b120 = arms[aname]["by_budget"]["120000"]
        print(
            f"    {aname:18s} (K={arms[aname]['K']:4d}, CZ={arms[aname]['cz_mean']:5.1f}) | "
            f"120k H={b120['H']['rmse']:5.2f} (bnd {b120['bound_H']:5.2f}) | "
            f"F={b120['F']['rmse']:5.2f} (bnd {b120['bound_F']:5.2f}) | "
            f"cov95 H/F={100*b120['cov95_H']:4.1f}%/{100*b120['cov95_F']:4.1f}%",
            flush=True,
        )

    # Cross-fitted vs pooled bias control at 120k (64 streams)
    bias_ctrl = eval_bias_control(s, des_bal, seed=777, B=120_000, n_streams=64)
    print(
        f"  Bias audit (120k, 64 streams): cross H={bias_ctrl['cross']['H_bias']:+.2f}+-{bias_ctrl['cross']['H_bias_se']:.2f} | "
        f"pooled H={bias_ctrl['pooled']['H_bias']:+.2f}+-{bias_ctrl['pooled']['H_bias_se']:.2f} mEh",
        flush=True,
    )

    mol_out = dict(
        molecule=mol_name,
        n_orb=s.n_orb,
        n_alpha=s.n_alpha,
        d_m=ch.dim_meas,
        dim_null=ch.dim - ch.dim_meas,
        exact_Ha=dict(H=e_h_ex, F=e_f_ex, C=e_c_ex, ot=e_ot_ex),
        sp_ref_Ha=dict(H=e_h_ref, F=e_f_ref, C=e_c_ref, ot=e_ot_ref),
        sp_ref_err_mEh=dict(H=1e3 * (e_h_ref - e_h_ex), F=1e3 * (e_f_ref - e_f_ex)),
        cos_g_sp=cos_g,
        grad_fd_check=grad_check,
        timings=dict(
            sp_prior_ms=round(t_sp_ms, 2),
            grad_pdft_ms=round(t_grad_ms, 2),
            synth_balanced_s=round(des_bal.seconds, 2),
            synth_pdft_only_s=round(des_pdft.seconds, 2),
            gls_ms_1core=arms["Balanced_BW"]["gls_ms_1core"],
            jackknife_ms_1core=arms["Balanced_BW"]["jackknife_ms_1core"],
        ),
        eff_bound_balanced=float(des_bal.efficiency_bound),
        eff_bound_pdft=float(des_pdft.efficiency_bound),
        matched_k_rand_9seed_theory=dict(
            K=K_bal,
            rand_bw_var_F_median=rand_bw_seeds[4][0],
            rand_bw_var_H_median=rand_bw_seeds[4][1],
            rand_haar_var_F_median=rand_hr_seeds[4][0],
            rand_haar_var_H_median=rand_hr_seeds[4][1],
        ),
        bias_control_120k=bias_ctrl,
        arms=arms,
    )
    saved_designs = dict(
        chain_order=list(order),
        Balanced_BW=des_bal,
        PDFT_only_BW=des_pdft,
        MatchedK_RandHaar=des_rand_hr_med,
        Uniform_Haar_30=des_haar30,
    )
    return mol_out, saved_designs


def main():
    t0 = time.time()
    out = dict(budgets=list(BUDGETS), n_streams=N_STREAMS, kappa=KAPPA, molecules={})
    designs_pkl = {}
    for mol in ("n2", "co"):
        mout, dpkl = run_molecule(mol)
        out["molecules"][mol] = mout
        designs_pkl[mol] = dpkl
    out["total_sec"] = round(time.time() - t0, 1)
    (DATA_DIR / "results_01_budget_and_controls.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    with open(DATA_DIR / "designs_n2_co.pkl", "wb") as f:
        pickle.dump(designs_pkl, f)
    print(f"\nDONE Benchmark 01 in {out['total_sec']}s -> {DATA_DIR / 'results_01_budget_and_controls.json'}", flush=True)


if __name__ == "__main__":
    main()
