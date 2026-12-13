#!/usr/bin/env python3
"""Complete 10-Molecule (16q to 24q Cr2) Benchmark of the New Pure Half-Depth Brick-Wall Scheme
against Round-16 (Clean_SP_D2), Uniform Haar, and legacy method-v2.

New scheme (ZERO Haar defensive frames, eta=0, ZERO v_min/tau/k_max):
  - Strictly polynomial Separated-Pair (SP) reference (max_structures=0: O(M^3) Hungarian K + O(M^4) local swap)
  - 100% pure half-depth nearest-neighbor brick-wall circuits (L = ceil(M/2), 0 FSWAP, spin-coupled)
  - 2-RDM-regularized energy objective (kappa = 0.005):
      * PDFT-only : W = g_F g_F^T + kappa * ||g_F||^2 * (I / d_m)
      * Balanced  : W = h_hat h_hat^T + g_hat g_hat^T + kappa * 2 * (I / d_m)
  - Parameter-free 2% objective-tolerance backward pruning
  - Prior-free S_unif (n_0 = 5p) 5-fold cross-fitted GLS estimator (16 paired streams at R16 exact budget!)

Covers ALL 10 Round-16 molecules (saving per-molecule caches under experiments/cache_10mol/):
  Suite A (16q, B=120k): n2@1.10, co, n2@1.80, c2
  Suite B (16q C1, d_m=965, B=240k): h2o2_c1_10e8o, c2h3f_c1_8e8o
  Suite C (20q-24q, B=240k): o3_12e10o, naph_10e10o, cr2_r168_12e12o, cr2_r240_12e12o (+ Cr2 binding energy Delta E)
"""
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT), str(ROOT / "decisions" / "estimator"), str(ROOT / "closure")]

import numpy as np
from scipy.linalg import cho_factor, solve_triangular
from scipy.linalg.blas import dsyrk

import shootout as so
from tads.design import Design, DesignModel, information, task_variances
from tads.estimator import Acquisition, cross_fitted_gls
from tads.frames import HaarFamily, LayeredFamily, frame_gate_count
from tads.reference import perfect_pairing_reference
from tads.systems import build_system

N_JOBS = 8  # leaves 8/16 CPU threads completely free (>= 4 reserved as requested!)
KAPPA = 0.005
CACHE_DIR = HERE / "cache_10mol"
CACHE_DIR.mkdir(exist_ok=True)


# =============================================================================
# Core Solver (Yu Monotone Multiplicative Updates + Parallel Search + 2% Prune)
# =============================================================================
def _optimal_weights_W(J, U_r, alpha, v0=None, tol=1e-4, max_iter=400):
    """Minimise Phi(v) = tr((U_r U_r^T + alpha I) M(v)^{-1}) via Yu (2010) monotone updates.

    Exploits low-rank + isotropic structure of W and symmetric dsyrk (3x faster at d_m=600-965).
    """
    K, d, _ = J.shape
    J_flat = J.reshape(K, d * d)
    eye_d = np.eye(d)
    v = np.full(K, 1.0 / K) if v0 is None else np.clip(np.asarray(v0, dtype=float), 1e-12, None)
    v = v / v.sum()

    def eval_pq(w):
        M = (w @ J_flat).reshape(d, d)
        try:
            L_M, _ = cho_factor(M, lower=True, check_finite=False)
        except np.linalg.LinAlgError:
            return math.inf, None, None
        L_inv = solve_triangular(L_M, eye_d, lower=True, check_finite=False)
        Y = L_inv @ U_r                                # (d, r)
        phi = float(np.sum(Y * Y)) + alpha * float(np.sum(L_inv * L_inv))
        X = L_inv.T @ Y                                # M^{-1} U_r, (d, r)
        # Symmetric Minv = L_inv^T @ L_inv and Minv2 = Minv @ Minv via dsyrk
        Minv = dsyrk(1.0, L_inv, trans=1, lower=1)
        # Fill upper triangle of Minv before dsyrk
        iu = np.triu_indices(d, 1)
        Minv[iu] = Minv.T[iu]
        Minv2 = dsyrk(1.0, Minv, trans=0, lower=1)
        Minv2[iu] = Minv2.T[iu]
        Q = X @ X.T + alpha * Minv2
        sens = J_flat @ Q.ravel()
        return phi, sens, Q

    phi, sens, Q = eval_pq(v)
    for _ in range(max_iter):
        if Q is None:
            break
        act = v > 1e-10
        if sens[act].max() <= (1.0 + tol) * phi:
            break
        v_try = v * np.maximum(sens, 0.0) / max(phi, 1e-30)
        s_try = v_try.sum()
        if s_try > 0:
            v_try /= s_try
            phi_try, sens_try, Q_try = eval_pq(v_try)
            if phi_try <= phi:
                v, phi, sens, Q = v_try, phi_try, sens_try, Q_try
                continue
        v_try = v * np.sqrt(np.maximum(sens, 0.0) / max(phi, 1e-30))
        v_try /= v_try.sum()
        phi_try, sens_try, Q_try = eval_pq(v_try)
        if Q_try is not None and phi_try <= phi:
            v, phi, sens, Q = v_try, phi_try, sens_try, Q_try
        else:
            break
    return v, phi, Q


def greedy_backward_prune(frames, J, U_r, alpha, v, phi0, tol_guard=0.02):
    """Parameter-free 2% objective-tolerance backward pruning using adaptive batch halving."""
    idx = np.arange(len(frames))
    v = np.asarray(v, dtype=float).copy()
    v /= v.sum()
    dm = J.shape[1]
    w_it = 90 if dm >= 600 else 220

    # Adaptive batch halving: try dropping largest safe batch of lowest-weight frames first!
    batch = max(1, len(idx) // 3)
    while batch >= 1 and len(idx) > 2:
        order = np.argsort(v)
        if batch >= len(idx) - 1:
            batch = max(1, batch // 2)
            continue
        keep_pos = order[batch:]
        idx_try = idx[keep_pos]
        v_try, phi_try, Q_try = _optimal_weights_W(J[idx_try], U_r, alpha, v[keep_pos], tol=5e-3, max_iter=w_it)
        if Q_try is not None and phi_try <= (1.0 + tol_guard) * phi0:
            idx, v = idx_try, v_try
            if v.min() > 0.025:
                break
        else:
            if batch == 1:
                break
            batch = max(1, batch // 2)

    # Final single-frame sweep over any remaining tiny frames
    tried = set()
    while len(idx) > 2:
        order = np.argsort(v)
        pick = next((pos for pos in order if int(idx[pos]) not in tried), None)
        if pick is None or v[pick] > 0.025:
            break
        mask = np.ones(len(idx), dtype=bool)
        mask[pick] = False
        idx_try = idx[mask]
        v_try, phi_try, Q_try = _optimal_weights_W(J[idx_try], U_r, alpha, v[mask], tol=5e-3, max_iter=w_it)
        if Q_try is not None and phi_try <= (1.0 + tol_guard) * phi0:
            idx, v = idx_try, v_try
        else:
            tried.add(int(idx[pick]))
            if len(tried) >= 3:
                break

    v, phi_cur, _ = _optimal_weights_W(J[idx], U_r, alpha, v, tol=5e-4, max_iter=400)
    return [frames[i] for i in idx], J[idx], v, phi_cur


_CTX: dict = {}


def _sens_batch(args):
    frames, Q = args
    mdl = _CTX["mdl"]
    out = []
    for f in frames:
        L = mdl.factor(f)
        out.append(float(np.sum((L @ Q) * L)))
    return out


def _refine_one(args):
    frame, score, Q, steps, max_sweeps = args
    mdl, fam = _CTX["mdl"], _CTX["fam"]
    th = fam.angles(frame).copy()
    n_ev = 0
    for step in steps:
        for _ in range(max_sweeps):
            improved = False
            for i in range(len(th)):
                for sgn in (1.0, -1.0):
                    tr = th.copy()
                    tr[i] += sgn * step
                    cand = fam.with_angles(frame, tr)
                    L = mdl.factor(cand)
                    sc = float(np.sum((L @ Q) * L))
                    n_ev += 1
                    if sc > score:
                        th, frame, score, improved = tr, cand, sc, True
                        break
            if not improved:
                break
    return frame, score, n_ev


def _same_frame(f, g):
    return np.max(np.abs(np.abs(f.Ua) - np.abs(g.Ua))) < 0.05


def synthesize_pure_bw(mdl, fam, U_r, alpha, seed=0, delta=0.08, max_iter=36, n_init=32, n_rand=128, n_ref=6,
                       steps=(math.pi / 4, math.pi / 8, math.pi / 16, math.pi / 32),
                       max_sweeps=2, tol_prune=0.02, use_stage2=True):
    t0 = time.time()
    rng = np.random.default_rng(seed)
    dm = U_r.shape[0]
    w_tol = 4e-2 if dm >= 600 else 2e-2
    w_it = 50 if dm >= 600 else 150

    f0 = fam.sample(rng, snap=0.0)
    id_bw = fam.with_angles(f0, np.zeros_like(fam.angles(f0)))
    frames = [id_bw] + [fam.sample(rng, snap=0.0) for _ in range(n_init - 1)]
    factors = [mdl.factor(f) for f in frames]
    for _ in range(128):
        ev = np.linalg.eigvalsh(information(factors, np.ones(len(factors))))
        if ev[0] > 1e-11 * ev[-1]:
            break
        nf = fam.sample(rng, snap=0.0)
        frames.append(nf)
        factors.append(mdl.factor(nf))
    J = np.array([L.T @ L for L in factors])
    v = None
    n_eval = 0
    converged = False
    last_ratio = float("inf")

    _CTX["mdl"] = mdl
    _CTX["fam"] = fam
    with mp.get_context("fork").Pool(N_JOBS) as pool:
        for it in range(max_iter):
            v, phi, Q = _optimal_weights_W(J, U_r, alpha, v, tol=w_tol, max_iter=w_it)
            keep = v > 1e-6
            if not keep.all() and keep.any():
                v_k = v[keep] / v[keep].sum()
                if np.linalg.eigvalsh((v_k @ J[keep].reshape(int(keep.sum()), -1)).reshape(dm, dm))[0] > 1e-13:
                    frames = [f for f, k in zip(frames, keep) if k]
                    J = J[keep]
                    v, phi, Q = _optimal_weights_W(J, U_r, alpha, v_k, tol=w_tol, max_iter=w_it)

            cands = ([fam.sample(rng, snap=0.5) for _ in range(n_rand // 2)] +
                     [fam.sample(rng, snap=0.0) for _ in range(n_rand - n_rand // 2)])
            chunks = [cands[i::N_JOBS] for i in range(N_JOBS)]
            sc_chunks = pool.map(_sens_batch, [(ch, Q) for ch in chunks])
            scores = np.empty(len(cands))
            for i, sc_c in enumerate(sc_chunks):
                scores[i::N_JOBS] = sc_c
            n_eval += len(cands)
            top_idx = np.argsort(scores)[::-1][:n_ref]
            best = pool.map(_refine_one, [(cands[i], float(scores[i]), Q, steps, max_sweeps) for i in top_idx])
            n_eval += sum(b[2] for b in best)
            best.sort(key=lambda x: -x[1])
            last_ratio = best[0][1] / max(phi, 1e-30)
            new_frames = [b[0] for b in best if b[1] > (1.0 + delta) * phi][:4]

            if not new_frames and use_stage2:
                cur_s = J.reshape(len(J), -1) @ Q.ravel()
                top_cur = np.argsort(cur_s)[::-1][:min(len(frames), 8)]
                ref_cur = pool.map(_refine_one, [(frames[i], float(cur_s[i]), Q, steps, max_sweeps) for i in top_cur])
                n_eval += sum(b[2] for b in ref_cur)
                ref_cur.sort(key=lambda x: -x[1])
                last_ratio = max(last_ratio, ref_cur[0][1] / max(phi, 1e-30))
                new_frames = [b[0] for b in ref_cur if b[1] > (1.0 + delta) * phi][:4]

            if dm >= 600 and (it % 10 == 0 or not new_frames):
                print(f"    [it {it:2d}] K={len(frames):3d} phi={phi:.4f} max_s/phi={last_ratio:.2f} ({time.time()-t0:.1f}s)", flush=True)

            if not new_frames:
                v, phi, Q = _optimal_weights_W(J, U_r, alpha, v, tol=5e-4, max_iter=400)
                converged = True
                break
            added = []
            for nf in new_frames:
                if all(not _same_frame(nf, f) for f in frames + added):
                    added.append(nf)
            if not added:
                v, phi, Q = _optimal_weights_W(J, U_r, alpha, v, tol=5e-4, max_iter=400)
                converged = True
                break
            frames = frames + added
            J_add = np.array([L.T @ L for L in (mdl.factor(f) for f in added)])
            J = np.concatenate([J, J_add], axis=0)
            v = np.concatenate([v * 0.95, np.full(len(added), 0.05 / len(added))])
        else:
            v, phi, Q = _optimal_weights_W(J, U_r, alpha, v, tol=5e-4, max_iter=400)

    fp, _, vp, phip = greedy_backward_prune(frames, J, U_r, alpha, v, phi, tol_guard=tol_prune)
    return Design(fp, vp, criterion=phip, efficiency_bound=min(1.0, 1.0 / max(last_ratio, 1.0)),
                  eta=0.0, n_defensive=0, converged=converged, n_evaluations=n_eval,
                  seconds=time.time() - t0)


def build_mol(spec: str):
    """Build any of the 10 Round-16 molecules with strictly polynomial SP prior (max_structures=0)."""
    if spec in ("n2@1.10", "n2@1.80", "co"):
        name, _, bond = spec.partition("@")
        s = build_system(name, float(bond) if bond else None)
        ref = perfect_pairing_reference(s.h1, s.eri, s.n_alpha, s.e_core, max_structures=0)
        tasks_ref = np.vstack([s.h_vec, s.gradient_pdft(ref.dm1, ref.dm2)])
        tasks_ex = np.vstack([s.h_vec, s.gradient_pdft(s.dm1, s.dm2)])
        mdl = DesignModel(s.chart, ref, None, tasks_ref, eps=0.05)
        order = ref.chain_order(s.n_orb)
        fam = LayeredFamily.brickwall(s.n_orb, order)
        return s, ref, mdl, tasks_ref, tasks_ex, fam, order
    else:
        s, ref_orig, mdl_orig, tasks_ex, fam_orig = so.build_problem(spec)
        # Re-build strictly polynomial SP prior (max_structures=0) & PolynomialDesignModel
        ref = perfect_pairing_reference(s.h1, s.eri, s.n_alpha, s.e_core, max_structures=0)
        tasks_ref = np.vstack([s.h_vec, s.gradient_pdft(ref.dm1, ref.dm2)])
        mdl = so.PolynomialDesignModel(s.chart, ref, s.chart.z_from_dm2(ref.dm2), tasks_ref, eps=0.05, covariance="reference")
        order = ref.chain_order(s.n_orb)
        fam = LayeredFamily.brickwall(s.n_orb, order)
        return s, ref, mdl, tasks_ref, tasks_ex, fam, order


def eval_design(s, des, mdl, tasks_ex, order, budget, seed_mc, n_streams=16):
    ch, V = s.chart, s.chart.V
    cz = np.array([frame_gate_count(f, s.n_orb, order)["cz_linear"] for f in des.frames])
    v_ex = 1e6 * task_variances(ch, des.frames, des.weights, s.oracle, tasks_ex) / budget
    tot_2r = float(1e6 * task_variances(ch, des.frames, des.weights, s.oracle, V.T).sum() / budget)
    ev_m = np.linalg.eigvalsh(information([mdl.factor(f) for f in des.frames], des.weights))
    cond_m = float(ev_m[-1] / ev_m[0]) if ev_m[0] > 1e-14 else float("inf")

    # 16-stream finite-shot S_unif (prior-free!) evaluation
    acq = Acquisition(ch, des, mdl, target="uniform")
    eh_ex, ef_ex = s.e_casci, s.energy_pdft(s.dm1, s.dm2)
    rng = np.random.default_rng(seed_mc)
    h_errs, f_errs = [], []
    for _ in range(n_streams):
        est = cross_fitted_gls(acq.simulate(s.oracle, budget, rng))
        eh, ef = s.energies(est.z(ch))
        h_errs.append(1e3 * (eh - eh_ex))
        f_errs.append(1e3 * (ef - ef_ex))
    ha, fa = np.array(h_errs), np.array(f_errs)
    return dict(
        K=len(des.frames), cz_mean=float(des.weights @ cz), cz_max=int(cz.max()),
        var_H=float(v_ex[0]), var_F=float(v_ex[1]), var_sum=float(v_ex.sum()),
        bound_H=math.sqrt(float(v_ex[0])), bound_F=math.sqrt(float(v_ex[1])),
        tot_2rdm=tot_2r, cond_M=cond_m,
        converged=bool(des.converged), eff_bound=float(des.efficiency_bound),
        synth_s=round(des.seconds, 1),
        fs_budget=budget, fs_streams=n_streams,
        fs_rmse_H=float(np.sqrt(np.mean(ha ** 2))),
        fs_rmse_F=float(np.sqrt(np.mean(fa ** 2))),
        fs_bias_H=float(np.mean(ha)), fs_bias_F=float(np.mean(fa)),
        h_streams=[float(x) for x in ha],
        f_streams=[float(x) for x in fa],
    )


def load_baselines():
    """Load exact cached R16_D2, Haar, and legacy v2 numbers for all 10 molecules."""
    base = {}
    r16_small = json.loads((ROOT / "closure/results_r16_vs_v2_benchmark.json").read_text())
    for spec, key in [("n2@1.10", "n2_1.10"), ("co", "co"), ("n2@1.80", "n2_1.8")]:
        ds = r16_small[key]["designs"]
        base[spec] = dict(
            r16_var_H=ds["r16_clean_sp_d2"]["var_H"],
            r16_var_F=ds["r16_clean_sp_d2"]["var_F"],
            r16_var_sum=ds["r16_clean_sp_d2"]["var_sum"],
            old_v2_var_H=ds["v2_brickwall"]["var_H"],
            old_v2_var_F=ds["v2_brickwall"]["var_F"],
            old_v2_K=ds["v2_brickwall"]["K"],
            haar_var_H=ds.get("uniform_haar_3000", ds.get("haar_3000", {})).get("var_H"),
            haar_var_F=ds.get("uniform_haar_3000", ds.get("haar_3000", {})).get("var_F"),
        )
    r16_big = json.loads((ROOT / "closure/results_04_v2_10mol_24q.json").read_text())["molecules"]
    for spec, rec in r16_big.items():
        g = rec["gls_exact"]
        base[spec] = dict(
            r16_var_H=g["R16_Clean_SP_D2"]["var_H"],
            r16_var_F=g["R16_Clean_SP_D2"]["var_F"],
            r16_var_sum=g["R16_Clean_SP_D2"]["var_sum"],
            old_v2_var_H=g["v2_BrickWall_PolyExact"]["var_H"],
            old_v2_var_F=g["v2_BrickWall_PolyExact"]["var_F"],
            old_v2_K=g["v2_BrickWall_PolyExact"]["K"],
            haar_var_H=g["Uniform_Haar_100"]["var_H"],
            haar_var_F=g["Uniform_Haar_100"]["var_F"],
        )
    return base


def main():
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
    baselines = load_baselines()
    all_res = {}

    for spec, budget in suite:
        cpath = CACHE_DIR / f"{spec.replace('@', '_')}.json"
        if cpath.exists():
            rec = json.loads(cpath.read_text())
            all_res[spec] = rec
            print(f"[cached] {spec:16s} | PDFT-only var_F={rec['PDFT-only']['var_F']:.3f}(K={rec['PDFT-only']['K']}) | "
                  f"Balanced var_F={rec['Balanced']['var_F']:.3f}(K={rec['Balanced']['K']})", flush=True)
            continue

        t0 = time.time()
        s, ref, mdl, tasks_ref, tasks_ex, fam, order = build_mol(spec)
        ch, V = s.chart, s.chart.V
        dm = ch.dim_meas
        h_m, g_m = tasks_ref[0] @ V, tasks_ref[1] @ V
        g_ex = tasks_ex[1] @ V
        cos_g = float(np.dot(g_m, g_ex) / (np.linalg.norm(g_m) * np.linalg.norm(g_ex)))
        U_pdft, a_pdft = g_m[:, None], KAPPA * float(np.dot(g_m, g_m)) / dm
        hn, gn = h_m / np.linalg.norm(h_m), g_m / np.linalg.norm(g_m)
        U_bal, a_bal = np.column_stack([hn, gn]), KAPPA * 2.0 / dm

        # Adaptive solver settings by dimension (all fast, accurate, high convergence)
        if dm <= 320:
            cfg = dict(delta=0.06, max_iter=35, n_init=24, n_rand=192, n_ref=6,
                       steps=(math.pi / 4, math.pi / 8, math.pi / 16, math.pi / 32, math.pi / 64), use_stage2=True)
        elif dm <= 700:
            cfg = dict(delta=0.08, max_iter=32, n_init=32, n_rand=128, n_ref=6,
                       steps=(math.pi / 4, math.pi / 8, math.pi / 16), use_stage2=False)
        else:  # C1 d_m = 965 (only 14 angles, fast factor!)
            cfg = dict(delta=0.08, max_iter=28, n_init=36, n_rand=128, n_ref=4,
                       steps=(math.pi / 4, math.pi / 8, math.pi / 16, math.pi / 32), use_stage2=False)

        seed_mc = 20261208 + sum(ord(c) for c in spec)
        print(f"\n=== {spec} (Q={2*s.n_orb}, d_m={dm}, B={budget//1000}k, SP cos_g={cos_g:.4f}) ===", flush=True)

        b_mol = dict(baselines.get(spec, {}))
        if not b_mol.get("haar_var_F"):
            rng_h = np.random.default_rng(777)
            hf = HaarFamily(s.n_orb, order)
            vh = 1e6 * task_variances(ch, [hf.sample(rng_h) for _ in range(500)], np.full(500, 1.0 / 500), s.oracle, tasks_ex) / budget
            b_mol["haar_var_H"] = float(vh[0])
            b_mol["haar_var_F"] = float(vh[1])

        rec = dict(spec=spec, n_qubits=2 * s.n_orb, n_orb=s.n_orb, d_m=dm, budget=budget,
                   cos_g_sp=cos_g, ref_err_H_mEh=1e3 * (ref.energy - s.e_casci),
                   baseline=b_mol)

        for arm_lbl, (U_arm, a_arm) in [("PDFT-only", (U_pdft, a_pdft)), ("Balanced", (U_bal, a_bal))]:
            des = synthesize_pure_bw(mdl, fam, U_arm, a_arm, seed=0, **cfg)
            ev = eval_design(s, des, mdl, tasks_ex, order, budget, seed_mc, n_streams=16)
            rec[arm_lbl] = ev
            r16_f = b_mol.get("r16_var_F", float("nan"))
            h_f = b_mol.get("haar_var_F") or float("nan")
            print(f"  {arm_lbl:10s} | K={ev['K']:2d} CZ={ev['cz_mean']:5.1f}(max {ev['cz_max']:3d}) | "
                  f"var_F={ev['var_F']:6.3f} (vs R16 {r16_f/ev['var_F']:4.2f}x, vs Haar {h_f/ev['var_F']:5.1f}x) | "
                  f"var_H={ev['var_H']:6.3f} | 2RDM={ev['tot_2rdm']:6.0f} | "
                  f"FS(sunif) F={ev['fs_rmse_F']:.2f}(b={ev['fs_bias_F']:+.2f}) H={ev['fs_rmse_H']:.2f} "
                  f"[conv={ev['converged']}, {ev['synth_s']}s]", flush=True)

        cpath.write_text(json.dumps(rec, indent=2))
        all_res[spec] = rec

    # Cr2 binding energy Delta E = E(1.68 A) - E(2.40 A) (16 paired streams!)
    cr168, cr240 = all_res["cr2_r168_12e12o"], all_res["cr2_r240_12e12o"]
    print("\n================ Cr2 BINDING ENERGY Delta E (24q, 240k/geom, S_unif) ================", flush=True)
    binding = {}
    for arm_lbl in ("PDFT-only", "Balanced"):
        dh = np.array(cr168[arm_lbl]["h_streams"]) - np.array(cr240[arm_lbl]["h_streams"])
        df = np.array(cr168[arm_lbl]["f_streams"]) - np.array(cr240[arm_lbl]["f_streams"])
        # Exact binding energies: E_H(1.68)-E_H(2.40) = +54.62 mEh, E_F = -9.59 mEh
        # Streams are errors (est - exact), so est_DeltaE = exact_DeltaE + d
        bound_sign_rate = float(np.mean((-9.59 + df) < 0.0))
        binding[arm_lbl] = dict(
            dH_rmse=float(np.sqrt(np.mean(dh ** 2))), dH_bias=float(np.mean(dh)),
            dF_rmse=float(np.sqrt(np.mean(df ** 2))), dF_bias=float(np.mean(df)),
            bound_sign_rate=bound_sign_rate,
        )
        print(f"  {arm_lbl:10s} | Delta E_F RMSE={binding[arm_lbl]['dF_rmse']:.2f} mEh (bias={binding[arm_lbl]['dF_bias']:+.2f}, bound_sign={100*bound_sign_rate:.0f}%) | "
              f"Delta E_H RMSE={binding[arm_lbl]['dH_rmse']:.2f} mEh (bias={binding[arm_lbl]['dH_bias']:+.2f})", flush=True)

    summary = dict(molecules=all_res, cr2_binding=binding)
    out_path = HERE / "results_10_full_10mol_24q.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print("\nFULL 10-MOLECULE BENCHMARK DONE ->", out_path, flush=True)


if __name__ == "__main__":
    main()
