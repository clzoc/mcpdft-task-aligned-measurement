"""Clean self-contained solver for Task-Aligned Derandomized Shallow Fermionic Shadows.

- Pure half-depth nearest-neighbor brick-wall frames (L = ceil(M/2), spin-coupled, 0 FSWAP, eta = 0)
- 2-RDM-regularized energy objective (kappa = 0.005):
    Balanced  : W = h_hat h_hat^T + g_hat g_hat^T + kappa * 2 * (I / d_m)
    PDFT-only : W = g_F g_F^T + kappa * ||g_F||^2 * (I / d_m)
- Yu (2010) monotone multiplicative weight solver using low-rank + isotropic dsyrk
- Kiefer-Wolfowitz column generation with automatic stopping (max_f phi_sens(f) <= (1 + delta) Phi)
- Parameter-free 2% objective-tolerance backward pruning (adaptive batch halving + final single sweep)
"""
from __future__ import annotations

import math
import multiprocessing as mp
import time

import numpy as np
from scipy.linalg import cho_factor, solve_triangular
from scipy.linalg.blas import dsyrk

from tads.design import Design, information

N_JOBS = 8  # strictly <= 8 of 16 CPU threads (leaves >= 8 threads free)
KAPPA = 0.005

_CTX: dict = {}


def make_balanced_W(tasks_ref, V, kappa=KAPPA):
    dm = V.shape[1]
    h_m = tasks_ref[0] @ V
    g_m = tasks_ref[1] @ V
    hn = h_m / np.linalg.norm(h_m)
    gn = g_m / np.linalg.norm(g_m)
    return np.column_stack([hn, gn]), kappa * 2.0 / dm


def make_pdft_W(tasks_ref, V, kappa=KAPPA):
    dm = V.shape[1]
    g_m = tasks_ref[1] @ V
    return g_m[:, None], kappa * float(g_m @ g_m) / dm


def optimal_weights_W(J, U_r, alpha, v0=None, tol=1e-4, max_iter=400):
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
        Y = L_inv @ U_r
        phi = float(np.sum(Y * Y)) + alpha * float(np.sum(L_inv * L_inv))
        X = L_inv.T @ Y
        Minv = dsyrk(1.0, L_inv, trans=1, lower=1)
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
    idx = np.arange(len(frames))
    v = np.asarray(v, dtype=float).copy()
    v /= v.sum()
    dm = J.shape[1]
    w_it = 90 if dm >= 600 else 220

    batch = max(1, len(idx) // 3)
    while batch >= 1 and len(idx) > 2:
        order = np.argsort(v)
        if batch >= len(idx) - 1:
            batch = max(1, batch // 2)
            continue
        keep_pos = order[batch:]
        idx_try = idx[keep_pos]
        v_try, phi_try, Q_try = optimal_weights_W(J[idx_try], U_r, alpha, v[keep_pos], tol=5e-3, max_iter=w_it)
        if Q_try is not None and phi_try <= (1.0 + tol_guard) * phi0:
            idx, v = idx_try, v_try
            if v.min() > 0.025:
                break
        else:
            if batch == 1:
                break
            batch = max(1, batch // 2)

    tried = set()
    while len(idx) > 2:
        order = np.argsort(v)
        pick = next((pos for pos in order if int(idx[pos]) not in tried), None)
        if pick is None or v[pick] > 0.025:
            break
        mask = np.ones(len(idx), dtype=bool)
        mask[pick] = False
        idx_try = idx[mask]
        v_try, phi_try, Q_try = optimal_weights_W(J[idx_try], U_r, alpha, v[mask], tol=5e-3, max_iter=w_it)
        if Q_try is not None and phi_try <= (1.0 + tol_guard) * phi0:
            idx, v = idx_try, v_try
        else:
            tried.add(int(idx[pick]))
            if len(tried) >= 3:
                break

    v, phi_cur, _ = optimal_weights_W(J[idx], U_r, alpha, v, tol=5e-4, max_iter=400)
    return [frames[i] for i in idx], J[idx], v, phi_cur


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
                       max_sweeps=2, tol_prune=0.02, use_stage2=True, n_jobs=N_JOBS):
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
    with mp.get_context("fork").Pool(n_jobs) as pool:
        for it in range(max_iter):
            v, phi, Q = optimal_weights_W(J, U_r, alpha, v, tol=w_tol, max_iter=w_it)
            keep = v > 1e-6
            if not keep.all() and keep.any():
                v_k = v[keep] / v[keep].sum()
                if np.linalg.eigvalsh((v_k @ J[keep].reshape(int(keep.sum()), -1)).reshape(dm, dm))[0] > 1e-13:
                    frames = [f for f, k in zip(frames, keep) if k]
                    J = J[keep]
                    v, phi, Q = optimal_weights_W(J, U_r, alpha, v_k, tol=w_tol, max_iter=w_it)

            cands = ([fam.sample(rng, snap=0.5) for _ in range(n_rand // 2)] +
                     [fam.sample(rng, snap=0.0) for _ in range(n_rand - n_rand // 2)])
            chunks = [cands[i::n_jobs] for i in range(n_jobs)]
            sc_chunks = pool.map(_sens_batch, [(ch, Q) for ch in chunks])
            scores = np.empty(len(cands))
            for i, sc_c in enumerate(sc_chunks):
                scores[i::n_jobs] = sc_c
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

            if not new_frames:
                v, phi, Q = optimal_weights_W(J, U_r, alpha, v, tol=5e-4, max_iter=400)
                converged = True
                break
            added = []
            for nf in new_frames:
                if all(not _same_frame(nf, f) for f in frames + added):
                    added.append(nf)
            if not added:
                v, phi, Q = optimal_weights_W(J, U_r, alpha, v, tol=5e-4, max_iter=400)
                converged = True
                break
            frames = frames + added
            J_add = np.array([L.T @ L for L in (mdl.factor(f) for f in added)])
            J = np.concatenate([J, J_add], axis=0)
            v = np.concatenate([v * 0.95, np.full(len(added), 0.05 / len(added))])
        else:
            v, phi, Q = optimal_weights_W(J, U_r, alpha, v, tol=5e-4, max_iter=400)

    fp, _, vp, phip = greedy_backward_prune(frames, J, U_r, alpha, v, phi, tol_guard=tol_prune)
    return Design(fp, vp, criterion=phip, efficiency_bound=min(1.0, 1.0 / max(last_ratio, 1.0)),
                  eta=0.0, n_defensive=0, converged=converged, n_evaluations=n_eval,
                  seconds=time.time() - t0)
