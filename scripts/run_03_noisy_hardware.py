#!/usr/bin/env python3
"""Benchmark 03 for JCTC Round-3 Revision:
Calibrated 16-Qubit Gate & Readout Noise Validation of the New Pure Half-Depth Brick-Wall Scheme.

Reuses the exact synthesized Designs from Benchmark 01 (`data/designs_n2_co.pkl`):
  1. Balanced_BW_1D     : Pure half-depth brick-wall (L=4, 0 Haar defensive frames, 0 FSWAPs, max 56 CZ!)
  2. MatchedK_RandHaar  : [I] + (K-1) Haar-random frames compiled on 1D chain (112 CZ)
  3. Uniform_Haar_30_1D : 30 uniform Haar frames compiled on 1D chain (112 CZ; R1 baseline)

Evaluates with identical prior-free S_unif (n0=5p) 5-fold cross-fitted GLS at B=120,000 shots (32 streams):
  Part A: 2-qubit depolarizing gate-noise sweep p_CZ in {0.0, 0.0005, 0.001, 0.002, 0.005, 0.010}
          on N2 (1.10 A) and CO (1.128 A) with exact physical (N_a, N_b) particle-number post-selection.
  Part B: Calibrated Origin Wukong-180-2 gate + readout noise on N2 (1.10 A) and CO (1.128 A)
          at gate_scale in {0.20, 0.50, 1.00} comparing:
            - GateOnly_Post   : calibrated gate noise + exact physical (N_a, N_b) post-selection
            - Raw_GateRO_Post : calibrated gate + readout noise + physical post-selection (no REM)
            - REM_lin_Post    : calibrated gate + readout noise + TRUE finite-shot tensor-product
                                linear readout inversion + (N_a, N_b) sector conditioning!
          (Exact finite-shot REM includes true readout-inversion variance amplification!)
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

from concurrent.futures import ProcessPoolExecutor
import json
import math
import multiprocessing as mp
import pickle
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR.parent / "data"
V2_ROOT = Path(__file__).resolve().parent.parent
CLOSURE = V2_ROOT / "r2_support"
R16_DIR = V2_ROOT / "r2_support"

sys.path[:0] = [
    str(SCRIPT_DIR),
    str(V2_ROOT),
    str(CLOSURE),
    str(R16_DIR),
    str(R16_DIR / "round9_mcpdft_molecules"),
    str(Path(__file__).resolve().parent.parent / "r2_support"),
    str(Path(__file__).resolve().parent.parent / "analysis" / "guard15_lammu"),
    str(Path(__file__).resolve().parent.parent / "analysis" / "original_bands"),
    str(Path(__file__).resolve().parent.parent / "noise-study" / "code" / "mindquantum_poc"),
]

import numpy as np

import circuit_sampler as cs
from r6_4_wukong_noisy_circuit_validation import (
    apply_forward_readout,
    compile_real_1d_adjacent,
    evolve_spin_channel_adjoint,
    permute_statevector_spin_order,
    readout_invert_custom,
)
from r11_2_noisy_hardware_benchmark import (
    compile_haar_1d_2q,
    evolve_spin_channel_2qdepol,
)
from wukong_noise import load_model

from tads.estimator import Acquisition, FrameRecord, cross_fitted_gls, split_shots
from tads.frames import Frame
from tads.systems import build_system

N_WORKERS = 8  # strictly <= 8 of 16 CPU threads
BUDGET = 120_000
N_STREAMS = 32
N_FOLDS = 5
P_CZ_GRID = (0.0, 0.0005, 0.001, 0.002, 0.005, 0.010)
WUKONG_SCALES = (0.20, 0.50, 1.00)


def ci_to_statevector_16q(ci: np.ndarray, strs: list[int]):
    psi = np.zeros((256, 256), dtype=np.complex128)
    s_arr = np.asarray(strs, dtype=np.int64)
    idx_mat = 256 * s_arr[None, :] + s_arr[:, None]
    psi.reshape(-1)[idx_mat] = ci
    return psi.reshape(-1), idx_mat


def singlet_schmidt(psi: np.ndarray):
    mat = np.real(psi.reshape(256, 256))
    lam, Q = np.linalg.eigh(0.5 * (mat + mat.T))
    keep = np.abs(lam) > 1e-10
    lam, Q = lam[keep], Q[:, keep]
    s = np.abs(lam)
    sgn = np.where(lam >= 0.0, 1.0, -1.0)
    Ub = Q.astype(np.complex128)
    Vta = (sgn[:, None] * Q.T).astype(np.complex128)
    return s, Ub, Vta, sgn


def _normalize_angle(th: float):
    t = math.atan2(math.sin(th), math.cos(th))
    if abs(math.sin(t)) < 1e-12:
        return 0.0, (math.cos(t) < 0.0)
    return t, False


def compile_brickwall_1d_2q(layers: list, p_cz: float, chain_order: list[int]):
    p2_eff = 1.0 - (1.0 - p_cz) ** 2
    pos = {orb: j for j, orb in enumerate(chain_order)}
    ops, n_cz = [], 0
    for pairs, thetas in reversed(list(layers)):
        for (p, q), th in zip(pairs, thetas):
            th_n, flip_z = _normalize_angle(float(th))
            jp, jq = pos[int(p)], pos[int(q)]
            j = min(jp, jq)
            if flip_z:
                ops.append(("z", j))
                ops.append(("z", j + 1))
                continue
            if abs(th_n) < 1e-12:
                continue
            th_phys = th_n if jp < jq else -th_n
            ops.append(("givens_adj_2q", j, -th_phys, p2_eff))
            n_cz += 2
    return ops, n_cz


def compile_brickwall_1d_wukong(layers: list, spin: int, model: dict, gate_scale: float, chain_order: list[int]):
    off = spin * 8
    pos = {orb: j for j, orb in enumerate(chain_order)}
    ops, n_cz = [], 0
    for pairs, thetas in reversed(list(layers)):
        for (p, q), th in zip(pairs, thetas):
            th_n, flip_z = _normalize_angle(float(th))
            jp, jq = pos[int(p)], pos[int(q)]
            j = min(jp, jq)
            if flip_z:
                ops.append(("z", j))
                ops.append(("z", j + 1))
                continue
            if abs(th_n) < 1e-12:
                continue
            th_phys = th_n if jp < jq else -th_n
            edge = j if spin == 0 else 8 + j
            rp = cs.gate_error(model, off + j, edge, gate_scale) if gate_scale > 0 else 0.0
            rq = cs.gate_error(model, off + j + 1, edge, gate_scale) if gate_scale > 0 else 0.0
            ops.append(("givens_adj", j, -th_phys, rp, rq))
            n_cz += 2
    return ops, n_cz


def _worker_2q(args):
    f_idx, arch, payload, p_cz, chain_order, s0, Ub0, Vta0, sgn0, sb, Ubb, Vtab, sgnb = args
    if arch == "bw_1d":
        layers_a, layers_b, coupled = payload
        oa, cza = compile_brickwall_1d_2q(layers_a, p_cz, chain_order)
        A = evolve_spin_channel_2qdepol(oa, Vtab, perm_out=chain_order)
        czb = cza
        B = A * (sgnb[None, :, None] * sgnb[None, None, :])
        s_v = sb
    elif arch == "haar_1d":
        Ua, Ub, coupled = payload
        if np.allclose(Ua, np.eye(8)):
            # Identity frame: 0 CZ gates, exact noiseless evolution!
            oa, cza = [], 0
        else:
            oa, cza = compile_haar_1d_2q(Ua, p_cz)
        A = evolve_spin_channel_2qdepol(oa, Vta0, perm_out=None)
        czb = cza
        B = A * (sgn0[None, :, None] * sgn0[None, None, :])
        s_v = s0
    else:
        raise ValueError(arch)
    r = len(s_v)
    W_a = A * (s_v[None, :, None] * s_v[None, None, :])
    P = np.real(B.reshape(256, r * r) @ W_a.reshape(256, r * r).T).reshape(-1)
    P = np.maximum(P, 0.0)
    P /= float(P.sum())
    return f_idx, P, int(cza + czb)


def _worker_wukong(args):
    f_idx, arch, payload, gate_scale, model, chain_order, s0, Ub0, Vta0, sb, Ubb, Vtab = args
    if arch == "bw_1d":
        layers_a, layers_b, _ = payload
        oa, cza = compile_brickwall_1d_wukong(layers_a, 0, model, gate_scale, chain_order)
        ob, czb = compile_brickwall_1d_wukong(layers_b, 1, model, gate_scale, chain_order)
        pa = pb = chain_order
        A = evolve_spin_channel_adjoint(oa, Vtab, perm_out=pa)
        B = evolve_spin_channel_adjoint(ob, Ubb.T, perm_out=pb)
        s_v = sb
    elif arch == "haar_1d":
        Ua, Ub, _ = payload
        if np.allclose(Ua, np.eye(8)):
            oa, ob, cza, czb = [], [], 0, 0
        else:
            oa, nsa = compile_real_1d_adjacent(np.real(Ua), 0, model, gate_scale)
            ob, nsb = compile_real_1d_adjacent(np.real(Ub), 1, model, gate_scale)
            cza, czb = 2 * nsa, 2 * nsb
        A = evolve_spin_channel_adjoint(oa, Vta0, perm_out=None)
        B = evolve_spin_channel_adjoint(ob, Ub0.T, perm_out=None)
        s_v, pa, pb = s0, None, None
    else:
        raise ValueError(arch)
    r = len(s_v)
    W_a = A * (s_v[None, :, None] * s_v[None, None, :])
    P_gate = np.real(B.reshape(256, r * r) @ W_a.reshape(256, r * r).T).reshape(-1)
    P_gate = np.maximum(P_gate, 0.0)
    P_gate /= float(P_gate.sum())
    P_ro, ro_eff = apply_forward_readout(P_gate, model, perm_a=pa, perm_b=pb)
    return f_idx, P_gate, P_ro, ro_eff, int(cza + czb)


def eval_postselected_finite_shot(system, acq, probs_list, idx_mat, cz_list, budget=BUDGET, n_streams=N_STREAMS, seed=20261208):
    """Exact physical finite-shot sampling + (N_a, N_b) particle-number post-selection + S_unif GLS."""
    ch, oracle, des = system.chart, system.oracle, acq.design
    e_h_ex = float(system.e_casci)
    e_f_ex = float(system.energy_pdft(system.dm1, system.dm2))
    shots_per_frame = des.shots(budget)
    K = len(des.frames)

    surv_probs, cond_probs = [], []
    for k in range(K):
        p_sec = np.maximum(np.asarray(probs_list[k], dtype=float)[idx_mat], 0.0)
        sv = float(p_sec.sum())
        surv_probs.append(min(max(sv, 0.0), 1.0))
        cond_probs.append(p_sec / max(sv, 1e-15))

    # Asymptotic noisy bias floor (infinite-shot)
    asym_recs = []
    for (frame, q, A, y0, target), p_cond, sv, w_k in zip(acq.items, cond_probs, surv_probs, des.weights):
        mu, sig = oracle.moments(p_cond)
        asym_recs.append(FrameRecord(
            A=A, n=np.full(N_FOLDS, max(w_k * sv, 1e-12) * 1e6),
            mean=np.tile(q.T @ (mu - y0), (N_FOLDS, 1)),
            cov=np.tile(q.T @ sig @ q, (N_FOLDS, 1, 1)),
            target=target, pseudo_shots=acq._default_n0(q.shape[1]),
        ))
    est_asym = cross_fitted_gls(asym_recs, mode="target")
    eh_a, ef_a = system.energies(est_asym.z(ch))

    h_errs, f_errs, survs = [], [], []
    for s_idx in range(n_streams):
        rng = np.random.default_rng(seed + 1009 * s_idx)
        recs = []
        kept_tot = 0
        for k, ((frame, q, A, y0, target), p_cond, sv, n_raw) in enumerate(zip(acq.items, cond_probs, surv_probs, shots_per_frame)):
            n_raw_f = split_shots(int(n_raw), N_FOLDS, offset=k)
            n_keep_f = np.zeros(N_FOLDS, dtype=int)
            p_dim = q.shape[1]
            mean = np.zeros((N_FOLDS, p_dim))
            cov = np.zeros((N_FOLDS, p_dim, p_dim))
            for f in range(N_FOLDS):
                if n_raw_f[f] <= 0:
                    continue
                nk = int(rng.binomial(int(n_raw_f[f]), sv))
                n_keep_f[f] = nk
                kept_tot += nk
                if nk > 0:
                    cnt = oracle.sample_counts(p_cond, nk, rng)
                    mu, sig = oracle.moments(cnt / nk)
                    mean[f] = q.T @ (mu - y0)
                    cov[f] = q.T @ sig @ q
            recs.append(FrameRecord(A, n_keep_f, mean, cov, target, acq._default_n0(p_dim)))
        est = cross_fitted_gls(recs, mode="cross")
        eh, ef = system.energies(est.z(ch))
        h_errs.append(1e3 * (eh - e_h_ex))
        f_errs.append(1e3 * (ef - e_f_ex))
        survs.append(float(kept_tot) / float(budget))

    ha, fa = np.asarray(h_errs), np.asarray(f_errs)
    cz_a = np.asarray(cz_list, dtype=float)
    return dict(
        K=K, mean_cz=float(des.weights @ cz_a), max_cz=int(cz_a.max()),
        survival_rate=float(np.mean(survs)),
        asym_bias_H=float(1e3 * (eh_a - e_h_ex)),
        asym_bias_F=float(1e3 * (ef_a - e_f_ex)),
        h_rmse=float(np.sqrt(np.mean(ha ** 2))),
        f_rmse=float(np.sqrt(np.mean(fa ** 2))),
        h_bias=float(np.mean(ha)), f_bias=float(np.mean(fa)),
        h_sd=float(np.std(ha, ddof=1)), f_sd=float(np.std(fa, ddof=1)),
        h_streams=[float(x) for x in ha], f_streams=[float(x) for x in fa],
    )


def readout_invert_linear_signed(prob_16: np.ndarray, ro_eff: list[float]) -> np.ndarray:
    """Exact UNCLIPPED linear tensor-product readout matrix inversion (retains negative quasi-probabilities!)."""
    arr = np.asarray(prob_16, dtype=np.float64).copy()
    for q in range(16):
        p = float(ro_eff[q])
        if p <= 0.0:
            continue
        denom = 1.0 - 2.0 * p
        c0 = (1.0 - p) / denom
        c1 = -p / denom
        # Bit q has stride 2^q in standard LSB=q0 (axis 15-q in big-endian (2,)*16)
        stride = 1 << q
        view = arr.reshape(-1, 2, stride)
        a = view[:, 0, :].copy()
        b = view[:, 1, :].copy()
        view[:, 0, :] = c0 * a + c1 * b
        view[:, 1, :] = c1 * a + c0 * b
    return arr


_REM_CTX = {}


def _rem_one_stream(s_idx: int):
    ctx = _REM_CTX
    s, acq, ch, oracle, idx_mat, nz_idx, nz_p, ro_eff_list, shots_per_frame, seed, e_h_ex, e_f_ex = (
        ctx["s"], ctx["acq"], ctx["ch"], ctx["oracle"], ctx["idx_mat"],
        ctx["nz_idx"], ctx["nz_p"], ctx["ro_eff_list"], ctx["shots_per_frame"],
        ctx["seed"], ctx["e_h_ex"], ctx["e_f_ex"],
    )
    rng = np.random.default_rng(seed + 1009 * s_idx)
    recs = []
    for k, ((frame, q, A, y0, target), ix_nz, p_nz, ro_eff, n_raw) in enumerate(
        zip(acq.items, nz_idx, nz_p, ro_eff_list, shots_per_frame)
    ):
        n_raw_f = split_shots(int(n_raw), N_FOLDS, offset=k)
        n_eff_f = np.zeros(N_FOLDS, dtype=int)
        p_dim = q.shape[1]
        mean = np.zeros((N_FOLDS, p_dim))
        cov = np.zeros((N_FOLDS, p_dim, p_dim))
        for f in range(N_FOLDS):
            nf = int(n_raw_f[f])
            if nf <= 0:
                continue
            cnt_nz = rng.multinomial(nf, p_nz)
            p_emp = np.zeros(65536, dtype=np.float64)
            p_emp[ix_nz] = cnt_nz / float(nf)
            # TRUE UNCLIPPED linear readout inversion!
            p_inv = readout_invert_linear_signed(p_emp, ro_eff)
            p_sec = p_inv[idx_mat]
            mass = float(p_sec.sum())
            if mass <= 1e-8:
                continue
            n_eff_f[f] = max(1, int(round(nf * min(max(mass, 0.0), 1.0))))
            # Unbiased mean from signed quasi-probability p_sec / mass
            mu, _ = oracle.moments(p_sec / mass)
            mean[f] = q.T @ (mu - y0)
            # Strictly PSD covariance for fold-independent weights W_{fj} from clipped p_sec
            p_pos = np.maximum(p_sec, 0.0)
            s_pos = float(p_pos.sum())
            if s_pos > 1e-12:
                _, sig = oracle.moments(p_pos / s_pos)
                cov[f] = q.T @ sig @ q
        recs.append(FrameRecord(A, n_eff_f, mean, cov, target, acq._default_n0(p_dim)))
    est = cross_fitted_gls(recs, mode="cross")
    eh, ef = s.energies(est.z(ch))
    return 1e3 * (eh - e_h_ex), 1e3 * (ef - e_f_ex)


def eval_true_finite_shot_rem_post(system, acq, p_ro_list, ro_eff_list, idx_mat, cz_list,
                                   budget=BUDGET, n_streams=N_STREAMS, seed=20261208):
    """TRUE finite-shot UNCLIPPED REM-lin + Post (parallelized across N_WORKERS=8):
    Sample n_raw noisy 16-qubit bitstrings from P_ro in each fold -> exact unclipped tensor-product
    linear readout inversion M^{-1} -> condition on (N_a, N_b) sector -> prior-free S_unif GLS!
    """
    ch, oracle, des = system.chart, system.oracle, acq.design
    e_h_ex = float(system.e_casci)
    e_f_ex = float(system.energy_pdft(system.dm1, system.dm2))
    shots_per_frame = des.shots(budget)
    K = len(des.frames)

    nz_idx = [np.flatnonzero(p > 0.0) for p in p_ro_list]
    nz_p = [p[ix] / p[ix].sum() for p, ix in zip(p_ro_list, nz_idx)]

    # Verify readout_invert_linear_signed recovers P_gate from P_ro cleanly; compute exact asymptotic REM-lin + Post
    asym_recs = []
    asym_mass = []
    for k, ((frame, q, A, y0, target), p_ro, ro_eff, w_k) in enumerate(zip(acq.items, p_ro_list, ro_eff_list, des.weights)):
        p_inv = readout_invert_linear_signed(p_ro, ro_eff)
        p_sec = p_inv[idx_mat]
        mass = float(p_sec.sum())
        asym_mass.append(mass)
        p_cond = p_sec / mass
        mu, _ = oracle.moments(p_cond)
        p_pos = np.maximum(p_sec, 0.0)
        p_pos /= max(float(p_pos.sum()), 1e-15)
        _, sig = oracle.moments(p_pos)
        asym_recs.append(FrameRecord(
            A=A, n=np.full(N_FOLDS, max(w_k * mass, 1e-12) * 1e6),
            mean=np.tile(q.T @ (mu - y0), (N_FOLDS, 1)),
            cov=np.tile(q.T @ sig @ q, (N_FOLDS, 1, 1)),
            target=target, pseudo_shots=acq._default_n0(q.shape[1]),
        ))
    est_asym = cross_fitted_gls(asym_recs, mode="target")
    eh_a, ef_a = system.energies(est_asym.z(ch))

    _REM_CTX.update(dict(
        s=system, acq=acq, ch=ch, oracle=oracle, idx_mat=idx_mat,
        nz_idx=nz_idx, nz_p=nz_p, ro_eff_list=ro_eff_list,
        shots_per_frame=shots_per_frame, seed=seed, e_h_ex=e_h_ex, e_f_ex=e_f_ex,
    ))
    with mp.get_context("fork").Pool(N_WORKERS) as pool:
        rows = pool.map(_rem_one_stream, list(range(n_streams)))
    h_errs, f_errs = map(list, zip(*rows))

    ha, fa = np.asarray(h_errs), np.asarray(f_errs)
    cz_a = np.asarray(cz_list, dtype=float)
    return dict(
        K=K, mean_cz=float(des.weights @ cz_a), max_cz=int(cz_a.max()),
        sector_mass=float(des.weights @ np.asarray(asym_mass)),
        asym_bias_H=float(1e3 * (eh_a - e_h_ex)),
        asym_bias_F=float(1e3 * (ef_a - e_f_ex)),
        h_rmse=float(np.sqrt(np.mean(ha ** 2))),
        f_rmse=float(np.sqrt(np.mean(fa ** 2))),
        h_bias=float(np.mean(ha)), f_bias=float(np.mean(fa)),
        h_sd=float(np.std(ha, ddof=1)), f_sd=float(np.std(fa, ddof=1)),
        h_streams=[float(x) for x in ha], f_streams=[float(x) for x in fa],
    )


def run_molecule_noise(mol_name: str, saved_des: dict, wk_model: dict):
    print(f"\n==================== NOISY HARDWARE: {mol_name.upper()} ====================", flush=True)
    s = build_system(mol_name)
    ch = s.chart
    order = saved_des["chain_order"]
    psi0, idx_mat = ci_to_statevector_16q(s.ci, s.oracle._strs)
    s0, Ub0, Vta0, sgn0 = singlet_schmidt(psi0)
    psi_bw = permute_statevector_spin_order(psi0, order)
    sb, Ubb, Vtab, sgnb = singlet_schmidt(psi_bw)

    # Zero-noise self-test against exact FrameOracle + exact readout inverse check
    for lbl, arch, fr in (("Balanced_BW_1D[-1]", "bw_1d", saved_des["Balanced_BW"].frames[-1]),
                          ("Uniform_Haar_30_1D[0]", "haar_1d", saved_des["Uniform_Haar_30"].frames[0])):
        payload = (fr.layers_a, fr.layers_b, bool(fr.coupled)) if arch == "bw_1d" else (fr.Ua, fr.Ub, bool(fr.coupled))
        p_or = s.oracle.probabilities(fr.Ua, fr.Ub)
        _, p_2q, cz_2q = _worker_2q((0, arch, payload, 0.0, order, s0, Ub0, Vta0, sgn0, sb, Ubb, Vtab, sgnb))
        _, p_wk, p_ro_wk, ro_e_wk, cz_wk = _worker_wukong((0, arch, payload, 0.0, wk_model, order, s0, Ub0, Vta0, sb, Ubb, Vtab))
        e1, e2 = float(np.max(np.abs(p_2q[idx_mat] - p_or))), float(np.max(np.abs(p_wk[idx_mat] - p_or)))
        e3 = float(np.max(np.abs(readout_invert_linear_signed(p_ro_wk, ro_e_wk) - p_wk)))
        print(f"  [Self-Test] {lbl:22s} CZ={cz_2q}/{cz_wk} max|dP_2q|={e1:.2e} max|dP_wk|={e2:.2e} max|dREM|={e3:.2e}", flush=True)
        assert e1 < 1e-10 and e2 < 1e-10 and e3 < 1e-12

    arms_cfg = [
        ("Balanced_BW_1D", saved_des["Balanced_BW"], "bw_1d"),
        ("MatchedK_RandHaar_1D", saved_des["MatchedK_RandHaar"], "haar_1d"),
        ("Uniform_Haar_30_1D", saved_des["Uniform_Haar_30"], "haar_1d"),
    ]
    acqs = {name: Acquisition(ch, des, target="uniform") for name, des, _ in arms_cfg}

    part_a = {}
    # Part A: 2Q depolarizing sweep (close pool before REM fork pool so <= 8 workers at all times!)
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        for p_cz in P_CZ_GRID:
            key = f"{p_cz:.4f}"
            part_a[key] = {}
            print(f"  [{mol_name.upper()} | p_CZ={key}]", flush=True)
            for name, des, arch in arms_cfg:
                tasks = []
                for fi, fr in enumerate(des.frames):
                    payload = (fr.layers_a, fr.layers_b, bool(fr.coupled)) if arch == "bw_1d" else (fr.Ua, fr.Ub, bool(fr.coupled))
                    tasks.append((fi, arch, payload, p_cz, order, s0, Ub0, Vta0, sgn0, sb, Ubb, Vtab, sgnb))
                probs, czs = [None] * len(des.frames), [0] * len(des.frames)
                for fi, P, ncz in ex.map(_worker_2q, tasks):
                    probs[fi], czs[fi] = P, ncz
                r = eval_postselected_finite_shot(s, acqs[name], probs, idx_mat, czs)
                part_a[key][name] = r
                print(
                    f"    {name:20s} | CZ={r['mean_cz']:5.1f} surv={100*r['survival_rate']:5.1f}% | "
                    f"H={r['h_rmse']:6.2f} (asym {r['asym_bias_H']:+6.2f}) | "
                    f"F={r['f_rmse']:6.2f} (asym {r['asym_bias_F']:+6.2f})",
                    flush=True,
                )

    # Part B: Calibrated Origin Wukong-180-2 gate + readout noise (exact unclipped finite-shot REM!)
    part_b = {}
    for scale in WUKONG_SCALES:
        key = f"{scale:.2f}"
        part_b[key] = {}
        print(f"  [{mol_name.upper()} | Wukong scale={key}x]", flush=True)
        for name, des, arch in arms_cfg:
            tasks = []
            for fi, fr in enumerate(des.frames):
                payload = (fr.layers_a, fr.layers_b, bool(fr.coupled)) if arch == "bw_1d" else (fr.Ua, fr.Ub, bool(fr.coupled))
                tasks.append((fi, arch, payload, scale, wk_model, order, s0, Ub0, Vta0, sb, Ubb, Vtab))
            p_g, p_r, ro_e, czs = [None] * len(des.frames), [None] * len(des.frames), [None] * len(des.frames), [0] * len(des.frames)
            with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
                for fi, pg, pr, reff, ncz in ex.map(_worker_wukong, tasks):
                    p_g[fi], p_r[fi], ro_e[fi], czs[fi] = pg, pr, reff, ncz
            r_gate = eval_postselected_finite_shot(s, acqs[name], p_g, idx_mat, czs)
            r_raw_post = eval_postselected_finite_shot(s, acqs[name], p_r, idx_mat, czs)
            r_rem = eval_true_finite_shot_rem_post(s, acqs[name], p_r, ro_e, idx_mat, czs)
            part_b[key][name] = dict(
                GateOnly_Post=r_gate,
                GateRO_Post_noREM=r_raw_post,
                GateRO_REM_lin_Post=r_rem,
            )
            print(
                f"    {name:20s} | CZ={r_gate['mean_cz']:5.1f} | "
                f"Gate+Post H/F={r_gate['h_rmse']:5.2f}/{r_gate['f_rmse']:5.2f} | "
                f"RO+Post(noREM) H/F={r_raw_post['h_rmse']:6.2f}/{r_raw_post['f_rmse']:6.2f} | "
                f"REM-lin+Post(trueFS) H/F={r_rem['h_rmse']:5.2f}/{r_rem['f_rmse']:5.2f} (asym {r_rem['asym_bias_H']:+.2f}/{r_rem['asym_bias_F']:+.2f})",
                flush=True,
            )

    return dict(molecule=mol_name, part_a_2q_depol=part_a, part_b_wukong=part_b)


def main():
    t0 = time.time()
    pkl_path = DATA_DIR / "designs_n2_co.pkl"
    with open(pkl_path, "rb") as f:
        designs = pickle.load(f)
    wk_model = load_model()
    out = dict(budget=BUDGET, n_streams=N_STREAMS, p_cz_grid=list(P_CZ_GRID), wukong_scales=list(WUKONG_SCALES), molecules={})
    for mol in ("n2", "co"):
        out["molecules"][mol] = run_molecule_noise(mol, designs[mol], wk_model)
    out["total_sec"] = round(time.time() - t0, 1)
    (DATA_DIR / "results_03_noisy_hardware.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nDONE Benchmark 03 in {out['total_sec']}s -> {DATA_DIR / 'results_03_noisy_hardware.json'}", flush=True)


if __name__ == "__main__":
    main()
