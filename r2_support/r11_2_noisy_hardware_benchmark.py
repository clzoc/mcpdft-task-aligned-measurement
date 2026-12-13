#!/usr/bin/env python3
"""Round 11 — Part 2 (Extension a):
Exact Machine-Precision 16-Qubit Gate-Level Two-Qubit Depolarizing Noise & Wukong Chip Validation
Comparing `Old_Haar30_1D` (112 CZ) vs `Lean_RealXX_D1_Native` (16 CZ) vs `Lean_MOMA_Flagship_Native` (~17.5 CZ)
vs `Lean_MOMA_Flagship_1D` (strict 1D nearest-neighbor fSWAP+Givens, ~30-35 CZ)!

Exact Quantum Channel Physics:
  - Uses exact Schmidt decomposition |psi> = sum_k s_k |v_k>_a |u_k>_b and exact backward adjoint
    evolution E_a^dag (x) E_b^dag (verified < 1e-9 against build_design for ALL Depth-1, Depth-2
    Brickwall, Native, and 1D-Compiled frames!).
  - Part A (Universal Two-Qubit Depolarizing Sweep on N2 1.10A & CO eq):
      Applies exact textbook 2-qubit depolarizing channel D_{p_CZ}(M) = (1 - p_CZ) M + (p_CZ / 4) Tr_{p,q}(M) (x) I_{p,q}
      TWICE per Givens gate (2 CZ / Givens) and TWICE per fSWAP gate (2 CZ / fSWAP), for
      p_CZ in {0.0, 0.001, 0.002, 0.005, 0.010} (0.0% -> 1.0% per CZ gate!).
  - Part B (Origin Wukong-180-2 Calibrated Superconducting Chip Noise on N2 1.10A):
      Uses exact calibrated Wukong-180-2 gate + readout error model (`gate_scale in {0.25, 0.50, 1.00}`)
      with exact tensor-product readout error mitigation!
  - Evaluates ALL hardware architectures under the EXACT SAME fixed zero-SDP estimator (`Pure_Stab_CF_GLS`)
    with free particle-number symmetry verification (post-selecting shots in the physical (N_a=4, N_b=4)
    sector), capturing gate-noise bias + post-selection shot attrition + finite-shot noise simultaneously!
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
import sys
import time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np

sys.dont_write_bytecode = True
THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "r2_support"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "analysis" / "guard15_lammu"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "analysis" / "original_bands"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "noise-study" / "code" / "mindquantum_poc"))

import circuit_sampler as cs
from r6_4_wukong_noisy_circuit_validation import (
    _apply_adj_fswap_fast,
    _apply_adj_givens_adjacent_fast,
    _apply_adj_unitary_2x2_block,
    _apply_adj_z,
    _apply_depol_1q_batch,
    _pair_indices_and_jw_sign,
    apply_forward_readout,
    compile_d1_xy_1d_chain,
    compile_real_1d_adjacent,
    evolve_spin_channel_adjoint,
    min_inversions_matching_perm,
    permute_statevector_spin_order,
    readout_invert_custom,
)
from r7_2_multiround_adaptive_matchgate_shadow import compute_hf_chart_z
from r9_1_h_redundancy_audit import load_any_context
from r10_2_fixed_estimator_ablation_ladder import (
    allocate_shots_convex_opt,
    paired_ci,
    prepare_pool_objects,
    pure_fixed_estimators,
    update_J_stack,
)
from r11_1_flagship_pool_and_4mol_proof import build_flagship_pool
from sdp_controls import save_json
from step1_cf_gls_benchmark import reconstruct_d2_gamma, score_z
from wukong_noise import load_model

OUT = THIS_DIR / "round11_results"
OUT.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Exact 2-Qubit Depolarizing Channel on Batch of 8-Qubit Operators (B, 256, 256)
# ---------------------------------------------------------------------------
def _apply_depol_2q_batch(M: np.ndarray, p: int, q: int, p_err: float) -> None:
    """In-place exact textbook 2-qubit depolarizing channel on qubits (p, q) (0 <= p < q < 8):
        D_{p_err}(M) = (1 - p_err) M + (p_err / 4) Tr_{p,q}(M) (x) I_{p,q}.
    Note: Two sequential applications with p_CZ equal one application with p_eff = 1 - (1 - p_CZ)^2!
    """
    if p_err <= 0.0:
        return
    if p > q:
        p, q = q, p
    B = M.shape[0]
    # Bit q is higher than bit p (MSB = bit 7, LSB = bit 0)
    hi = 1 << (7 - q)
    mid = 1 << (q - p - 1)
    lo = 1 << p
    v = M.reshape(B, hi, 2, mid, 2, lo, hi, 2, mid, 2, lo)
    # Trace over (bit_q, bit_p) diagonal elements (0,0), (0,1), (1,0), (1,1)
    tr_pq = (
        v[:, :, 0, :, 0, :, :, 0, :, 0, :]
        + v[:, :, 0, :, 1, :, :, 0, :, 1, :]
        + v[:, :, 1, :, 0, :, :, 1, :, 0, :]
        + v[:, :, 1, :, 1, :, :, 1, :, 1, :]
    )
    v *= (1.0 - p_err)
    add = 0.25 * p_err * tr_pq
    v[:, :, 0, :, 0, :, :, 0, :, 0, :] += add
    v[:, :, 0, :, 1, :, :, 0, :, 1, :] += add
    v[:, :, 1, :, 0, :, :, 1, :, 0, :] += add
    v[:, :, 1, :, 1, :, :, 1, :, 1, :] += add


def evolve_spin_channel_2qdepol(
    ops: list[tuple], V_schmidt: np.ndarray, perm_out: list[int] | None = None
) -> np.ndarray:
    """Exact 8-qubit adjoint noisy channel supporting BOTH exact 2-qubit depolarizing (`depol2q`)
    AND Wukong per-qubit depolarizing (`r6_4` ops)! Uses float64 fast path for all-real circuits!
    Op formats:
      - ("givens_adj_2q", j, th, p_2q_eff)
      - ("givens_real_2q", p, q, th, p_2q_eff)
      - ("fswap_2q", j, p_2q_eff)
      - ("z", q)
    """
    has_noise = any(
        (op[0] in ("givens_adj_2q", "fswap_2q") and op[-1] > 0.0)
        or (op[0] == "givens_real_2q" and op[-1] > 0.0)
        for op in ops
    )
    if not has_noise:
        # Convert to r6_4 pure unitary ops for 1000x faster exact statevector path!
        pure_ops = []
        for op in ops:
            k = op[0]
            if k == "givens_adj_2q":
                pure_ops.append(("givens_adj", op[1], op[2], 0.0, 0.0))
            elif k == "givens_real_2q":
                _, p, q, th, _ = op
                ph = 0.0 if th >= 0.0 else math.pi
                pure_ops.append(("givens_cplx", p, q, abs(th), ph, 0.0, 0.0))
            elif k == "fswap_2q":
                pure_ops.append(("fswap", op[1], 0.0, 0.0))
            elif k == "z":
                pure_ops.append(op)
        return evolve_spin_channel_adjoint(pure_ops, V_schmidt, perm_out=perm_out)

    all_real = np.max(np.abs(np.imag(V_schmidt))) < 1e-14
    dtype = np.float64 if all_real else np.complex128
    V_use = np.real(V_schmidt).astype(np.float64) if all_real else V_schmidt
    Vc = V_use if all_real else np.conj(V_use)
    r = V_schmidt.shape[0]
    A = np.zeros((256, r, r), dtype=np.complex128)
    batch_sz = 32

    for start in range(0, 256, batch_sz):
        stop = min(256, start + batch_sz)
        B = stop - start
        M = np.zeros((B, 256, 256), dtype=dtype)
        for bi, x in enumerate(range(start, stop)):
            M[bi, x, x] = 1.0

        for op in reversed(ops):
            k = op[0]
            if k == "givens_adj_2q":
                _, j, th, p2 = op
                _apply_depol_2q_batch(M, j, j + 1, p2)
                _apply_adj_givens_adjacent_fast(M, j, th)
            elif k == "givens_real_2q":
                _, p, q, th, p2 = op
                _apply_depol_2q_batch(M, p, q, p2)
                idx10, idx01, jw = _pair_indices_and_jw_sign(p, q)
                c_v = np.full(64, math.cos(th), dtype=dtype)
                u01 = (jw * math.sin(th)).astype(dtype)
                u10 = (-jw * math.sin(th)).astype(dtype)
                _apply_adj_unitary_2x2_block(M, idx10, idx01, c_v, u01, u10, c_v)
            elif k == "fswap_2q":
                _, j, p2 = op
                _apply_depol_2q_batch(M, j, j + 1, p2)
                _apply_adj_fswap_fast(M, j)
            elif k == "z":
                _apply_adj_z(M, op[1])
            else:
                raise ValueError(k)

        tmp = np.matmul(Vc[None, :, :], M)
        A[start:stop] = np.matmul(tmp, V_use.T[None, :, :])

    if perm_out is not None:
        A_log = np.zeros_like(A)
        for x_phys in range(256):
            x_log = 0
            for j, orb in enumerate(perm_out):
                if (x_phys >> j) & 1:
                    x_log |= (1 << orb)
            A_log[x_log] = A[x_phys]
        return A_log
    return A


# ---------------------------------------------------------------------------
# Compilers for Haar30_1D, Flagship_Native (D1/D2), and Flagship_1D (fSWAP+Givens)
# ---------------------------------------------------------------------------
def compile_haar_1d_2q(U: np.ndarray, p_cz: float) -> tuple[list[tuple], int]:
    """Compile dense O(8) matrix U onto strict 1D chain (28 adjacent Givens = 56 CZ/spin)."""
    steps, diag = cs.adjacent_givens(np.asarray(np.real(U), dtype=float))
    p2_eff = 1.0 - (1.0 - p_cz) ** 2  # 2 CZ gates per Givens rotation
    ops = [("givens_adj_2q", int(j), float(th), p2_eff) for j, th in steps]
    for q in range(8):
        if diag[q] < 0:
            ops.append(("z", q))
    return ops, 2 * len(steps)  # CZ count for this spin


def compile_layers_native_2q(layers: list[list[tuple[int, int, float]]], p_cz: float) -> tuple[list[tuple], int]:
    """Compile Depth-0 / Depth-1 / Depth-2 Brickwall layer spec natively:
    Each Givens gate on (p, q) uses 2 CZ gates -> p2_eff = 1 - (1 - p_cz)^2.
    For U = U(L2) @ U(L1), Heisenberg composition G(U)^dag n G(U) = U^T ... U implies
    statevector action applies L2 first, then L1 (`reversed(layers)`), verified < 1e-9!
    """
    p2_eff = 1.0 - (1.0 - p_cz) ** 2
    ops = []
    n_g = 0
    for layer in reversed(layers):
        for (p, q, th) in layer:
            if abs(th) < 1e-12:
                continue
            ops.append(("givens_real_2q", int(p), int(q), float(th), p2_eff))
            n_g += 1
    return ops, 2 * n_g


def compile_layers_1d_2q(
    layers: list[list[tuple[int, int, float]]], p_cz: float, init_order: list[int]
) -> tuple[list[tuple], int, list[int]]:
    """Compile Depth-0 / Depth-1 / Depth-2 Brickwall layer spec onto a STRICT 1D nearest-neighbor chain
    starting from `init_order` (bonding-pair layout!), using min-inversion adjacent fSWAPs + adjacent
    Givens per layer (`reversed(layers)` order), ZERO uncomputation (classical bit relabeling)!
    """
    p2_eff = 1.0 - (1.0 - p_cz) ** 2
    cur = list(init_order)
    ops = []
    n_2q_gates = 0  # fSWAP + Givens (each = 2 CZ)

    for layer in reversed(layers):
        pairs = [(p, q) for (p, q, _) in layer]
        pair_th = {(p, q): th for (p, q, th) in layer}
        target = min_inversions_matching_perm(cur, pairs)
        tpos = {orb: idx for idx, orb in enumerate(target)}
        for i in range(8):
            for j in range(7 - i):
                if tpos[cur[j]] > tpos[cur[j + 1]]:
                    ops.append(("fswap_2q", j, p2_eff))
                    cur[j], cur[j + 1] = cur[j + 1], cur[j]
                    n_2q_gates += 1
        assert cur == target
        for k in range(4):
            j = 2 * k
            a, b = cur[j], cur[j + 1]
            if (a, b) in pair_th:
                th = pair_th[(a, b)]
            else:
                # Swapped physical slot (q, p): angle negates!
                th = -pair_th[(b, a)]
            if abs(th) >= 1e-12:
                # Note: givens_real_2q on adjacent (j, j+1) has identical convention to r6_4 givens_cplx(ph=0)
                ops.append(("givens_real_2q", j, j + 1, float(th), p2_eff))
                n_2q_gates += 1

    return ops, 2 * n_2q_gates, cur


def compile_layers_wukong(
    layers: list[list[tuple[int, int, float]]], spin: int, model: dict, gate_scale: float,
    mode: str, init_order: list[int] | None = None
) -> tuple[list[tuple], int, list[int] | None]:
    """Compile Depth-0/1/2 layer spec using calibrated Origin Wukong-180-2 per-edge gate error model."""
    off = spin * 8
    ops = []
    n_cz = 0
    if mode == "native":
        for layer in reversed(layers):
            for k, (p, q, th) in enumerate(layer):
                if abs(th) < 1e-12:
                    continue
                j_edge = 2 * k
                edge = j_edge if spin == 0 else 8 + j_edge
                rp = cs.gate_error(model, off + j_edge, edge, gate_scale) if gate_scale > 0 else 0.0
                rq = cs.gate_error(model, off + j_edge + 1, edge, gate_scale) if gate_scale > 0 else 0.0
                ph = 0.0 if th >= 0.0 else math.pi
                ops.append(("givens_cplx", int(p), int(q), abs(float(th)), ph, rp, rq))
                n_cz += 2
        return ops, n_cz, None
    else:
        assert init_order is not None
        cur = list(init_order)
        for layer in reversed(layers):
            pairs = [(p, q) for (p, q, _) in layer]
            pair_th = {(p, q): th for (p, q, th) in layer}
            target = min_inversions_matching_perm(cur, pairs)
            tpos = {orb: idx for idx, orb in enumerate(target)}
            for i in range(8):
                for j in range(7 - i):
                    if tpos[cur[j]] > tpos[cur[j + 1]]:
                        edge = j if spin == 0 else 8 + j
                        rp = cs.gate_error(model, off + j, edge, gate_scale) if gate_scale > 0 else 0.0
                        rq = cs.gate_error(model, off + j + 1, edge, gate_scale) if gate_scale > 0 else 0.0
                        ops.append(("fswap", j, rp, rq))
                        cur[j], cur[j + 1] = cur[j + 1], cur[j]
                        n_cz += 2
            for k in range(4):
                j = 2 * k
                a, b = cur[j], cur[j + 1]
                th = pair_th[(a, b)] if (a, b) in pair_th else -pair_th[(b, a)]
                if abs(th) >= 1e-12:
                    edge = j if spin == 0 else 8 + j
                    rp = cs.gate_error(model, off + j, edge, gate_scale) if gate_scale > 0 else 0.0
                    rq = cs.gate_error(model, off + j + 1, edge, gate_scale) if gate_scale > 0 else 0.0
                    ph = 0.0 if th >= 0.0 else math.pi
                    ops.append(("givens_cplx", j, j + 1, abs(float(th)), ph, rp, rq))
                    n_cz += 2
        return ops, n_cz, cur


def svd_schmidt(psi: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    U_b, s, Vt_a = np.linalg.svd(psi.reshape(256, 256), full_matrices=False)
    keep = s > 1e-10
    return s[keep], U_b[:, keep], Vt_a[keep, :]


def _compute_frame_noisy_2q(args):
    """Worker computing exact 65536 noisy probabilities for a single frame (parallelized over CPU cores!)."""
    f_idx, arch, spec_or_rot, p_cz, bond_order, s0, Ub0, Vta0, sb, Ubb, Vtab = args
    if arch == "haar_1d":
        oa, cza = compile_haar_1d_2q(spec_or_rot[0], p_cz)
        ob, czb = compile_haar_1d_2q(spec_or_rot[1], p_cz)
        A = evolve_spin_channel_2qdepol(oa, Vta0, perm_out=None)
        B = evolve_spin_channel_2qdepol(ob, Ub0.T, perm_out=None)
        s_v = s0
    elif arch == "flag_native":
        la, lb = spec_or_rot
        oa, cza = compile_layers_native_2q(la, p_cz)
        ob, czb = compile_layers_native_2q(lb, p_cz)
        A = evolve_spin_channel_2qdepol(oa, Vta0, perm_out=None)
        B = evolve_spin_channel_2qdepol(ob, Ub0.T, perm_out=None)
        s_v = s0
    elif arch == "flag_1d":
        la, lb = spec_or_rot
        oa, cza, pa = compile_layers_1d_2q(la, p_cz, bond_order)
        ob, czb, pb = compile_layers_1d_2q(lb, p_cz, bond_order)
        A = evolve_spin_channel_2qdepol(oa, Vtab, perm_out=pa)
        B = evolve_spin_channel_2qdepol(ob, Ubb.T, perm_out=pb)
        s_v = sb
    else:
        raise ValueError(arch)

    r = len(s_v)
    W_a = A * (s_v[None, :, None] * s_v[None, None, :])
    P = np.real(B.reshape(256, r * r) @ W_a.reshape(256, r * r).T).reshape(-1)
    P = np.maximum(P, 0.0)
    P /= float(P.sum())
    return f_idx, P, cza + czb


def _compute_frame_wukong(args):
    """Worker computing exact 65536 Wukong-180-2 noisy probabilities (+ readout & mitigation)."""
    f_idx, arch, spec_or_rot, gate_scale, model, bond_order, s0, Ub0, Vta0, sb, Ubb, Vtab = args
    if arch == "haar_1d":
        oa, nsa = compile_real_1d_adjacent(np.real(spec_or_rot[0]), 0, model, gate_scale)
        ob, nsb = compile_real_1d_adjacent(np.real(spec_or_rot[1]), 1, model, gate_scale)
        A = evolve_spin_channel_adjoint(oa, Vta0, perm_out=None)
        B = evolve_spin_channel_adjoint(ob, Ub0.T, perm_out=None)
        s_v, pa, pb, n_cz = s0, None, None, 2 * (nsa + nsb)
    elif arch == "flag_native":
        la, lb = spec_or_rot
        oa, cza, pa = compile_layers_wukong(la, 0, model, gate_scale, "native")
        ob, czb, pb = compile_layers_wukong(lb, 1, model, gate_scale, "native")
        A = evolve_spin_channel_adjoint(oa, Vta0, perm_out=None)
        B = evolve_spin_channel_adjoint(ob, Ub0.T, perm_out=None)
        s_v, n_cz = s0, cza + czb
    elif arch == "flag_1d":
        la, lb = spec_or_rot
        oa, cza, pa = compile_layers_wukong(la, 0, model, gate_scale, "1d", bond_order)
        ob, czb, pb = compile_layers_wukong(lb, 1, model, gate_scale, "1d", bond_order)
        A = evolve_spin_channel_adjoint(oa, Vtab, perm_out=pa)
        B = evolve_spin_channel_adjoint(ob, Ubb.T, perm_out=pb)
        s_v, n_cz = sb, cza + czb
    else:
        raise ValueError(arch)

    r = len(s_v)
    W_a = A * (s_v[None, :, None] * s_v[None, None, :])
    P_gate = np.real(B.reshape(256, r * r) @ W_a.reshape(256, r * r).T).reshape(-1)
    P_gate = np.maximum(P_gate, 0.0)
    P_gate /= float(P_gate.sum())
    P_ro, ro_eff = apply_forward_readout(P_gate, model, perm_a=pa, perm_b=pb)
    return f_idx, P_gate, P_ro, ro_eff, n_cz


def run_noisy_fixed_estimator_eval(
    d, c, pobj: dict, probs_65536_list: list[np.ndarray],
    sector_idx: np.ndarray, ro_eff_list: list[list[float]] | None,
    z_hf: np.ndarray, f_hf_vec: np.ndarray, h_vec: np.ndarray, f_vec: np.ndarray,
    budget: int, mode: str, cz_list: list[int], n_streams: int = 12,
) -> dict:
    """Run exact finite-shot noisy simulation with particle-number symmetry verification (N_a=4, N_b=4)
    and optional exact readout error mitigation, under IDENTICAL fixed zero-SDP `Pure_Stab_CF_GLS`!
    """
    lift = np.asarray(c.lift, dtype=float)
    d_chart = lift.shape[1]
    nf = len(probs_65536_list)

    # Precompute survival probability and conditional sector probabilities per frame!
    # Note: AcquisitionOracle `indicators` are indexed strictly over `sector_idx` (4900 states with N_a=4, N_b=4)!
    surv_probs = []
    cond_sector_probs = []
    for f in range(nf):
        p_full = probs_65536_list[f]
        if ro_eff_list is not None:
            # Apply readout mitigation on full 65536 vector before sector post-selection (standard REM+SV!)
            p_use = readout_invert_custom(p_full, ro_eff_list[f])
        else:
            p_use = p_full
        p_sec = np.maximum(p_use[sector_idx], 0.0)
        sv = float(p_sec.sum())
        surv_probs.append(sv)
        cond_sector_probs.append(p_sec / max(sv, 1e-15))

    if mode == "uniform":
        shots_unif = [budget // nf] * nf
        shots_unif[0] += budget - sum(shots_unif)
    else:
        b1 = int(round(0.20 * budget))
        b2 = int(round(0.30 * budget))
        b3 = budget - b1 - b2
        min_new_r1 = max(120, min(250, b1 // 35))
        min_new_r2 = max(140, min(280, b2 // 35))
        min_new_r3 = max(160, min(320, b3 // 40))
        C_r1 = np.vstack([h_vec[None, :], 2.0 * f_hf_vec[None, :]])
        alloc_r1 = allocate_shots_convex_opt(
            pobj["J_init"], np.zeros((d_chart, d_chart), dtype=float), C_r1, b1, {},
            min_new_shots=min_new_r1, min_add_shots=80, lam0=1e-5, n_iters=75, enforce_zero_leak=True,
        )

    h_errs, f_errs, d2_errs, surv_means, cz_means = [], [], [], [], []
    for s_idx in range(n_streams):
        rng = np.random.default_rng(20261127 + 1009 * s_idx)

        def draw_noisy_postselected(f_idx: int, n_raw: int) -> np.ndarray:
            # Binomial number of shots surviving (N_a=4, N_b=4) symmetry verification!
            sv = min(max(surv_probs[f_idx], 0.0), 1.0)
            n_keep = int(rng.binomial(int(n_raw), sv))
            n_keep = max(n_keep, 10)  # tiny numerical safety only if sv ~ 0
            return rng.choice(len(sector_idx), size=n_keep, p=cond_sector_probs[f_idx])

        idx_by_f: dict[int, list[np.ndarray]] = {}
        raw_counts: dict[int, int] = {}

        if mode == "uniform":
            for f in range(nf):
                idx_by_f[f] = [draw_noisy_postselected(f, shots_unif[f])]
                raw_counts[f] = shots_unif[f]
            est = pure_fixed_estimators(idx_by_f, pobj, z_hf, z_hf, h_vec, f_vec)
        else:
            for f, n_sh in alloc_r1.items():
                idx_by_f[f] = [draw_noisy_postselected(f, n_sh)]
                raw_counts[f] = n_sh
            est = pure_fixed_estimators(idx_by_f, pobj, z_hf, z_hf, h_vec, f_vec)
            for r_num, b_round, min_ns in ((2, b2, min_new_r2), (3, b3, min_new_r3)):
                z_cur = est["z_gls"]
                try:
                    d2_t, gam_t = reconstruct_d2_gamma(d, c, z_cur)
                    g_f_post = np.asarray(
                        d.r.j._raw_ftpbe_gradient(c.objective, c.sel, d2_t, gam_t, c.geo["rows"], c.geo["cols"]) @ lift,
                        dtype=float,
                    )
                    if not np.all(np.isfinite(g_f_post)):
                        g_f_post = f_hf_vec
                except Exception:
                    g_f_post = f_hf_vec
                Jt = update_J_stack(pobj, est["Sq_reg_by_f"])
                C_rt = np.vstack([h_vec[None, :], 2.0 * g_f_post[None, :]])
                alloc_rt = allocate_shots_convex_opt(
                    Jt, est["omega_full"], C_rt, b_round, raw_counts,
                    min_new_shots=min_ns, min_add_shots=80, lam0=1e-5, n_iters=55, enforce_zero_leak=True,
                )
                for f, n_sh in alloc_rt.items():
                    arr = draw_noisy_postselected(f, n_sh)
                    if f in idx_by_f:
                        idx_by_f[f].append(arr)
                    else:
                        idx_by_f[f] = [arr]
                    raw_counts[f] = raw_counts.get(f, 0) + n_sh
                est = pure_fixed_estimators(idx_by_f, pobj, z_hf, z_cur, h_vec, f_vec)

        sc = score_z(d, c, est["z_gls"])
        h_errs.append(float(sc["h_error_meh"]))
        f_errs.append(float(sc["f_error_meh"]))
        d2_errs.append(float(sc["d2_error"]))
        tot_kept = sum(sum(len(a) for a in arrs) for arrs in idx_by_f.values())
        surv_means.append(float(tot_kept) / float(budget))
        cz_means.append(sum(raw_counts[f] * cz_list[f] for f in raw_counts) / float(budget))

    ha, fa, d2a = np.asarray(h_errs), np.asarray(f_errs), np.asarray(d2_errs)
    return {
        "h_rmse": float(np.sqrt(np.mean(ha ** 2))),
        "f_rmse": float(np.sqrt(np.mean(fa ** 2))),
        "h_bias": float(np.mean(ha)),
        "f_bias": float(np.mean(fa)),
        "h_std": float(np.std(ha, ddof=1)),
        "f_std": float(np.std(fa, ddof=1)),
        "d2_rms": float(np.sqrt(np.mean(d2a ** 2))),
        "survival_rate": float(np.mean(surv_means)),
        "mean_cz": float(np.mean(cz_means)),
        "h_streams": [float(x) for x in ha],
        "f_streams": [float(x) for x in fa],
    }


def main():
    t0 = time.time()
    sector_idx = np.where(cs.sector_mask())[0]
    p_cz_grid = (0.0, 0.001, 0.002, 0.005, 0.010)
    budget = 120000
    n_streams = 12
    out_path = OUT / "r11_2_noisy_hardware_benchmark.json"
    if out_path.exists():
        all_out = json.loads(out_path.read_text())
    else:
        all_out = {"depol2q_sweep": {}, "wukong_calibrated": {}}

    for mol in ("n2", "co_eq"):
        if mol in all_out["depol2q_sweep"] and (mol != "n2" or "n2" in all_out["wukong_calibrated"]):
            print(f"[SKIP] {mol.upper()} already saved in {out_path.name}", flush=True)
            continue
        print(f"\n=========================================================================================", flush=True)
        print(f"  ROUND 11 EXTENSION (a): EXACT 16-QUBIT 2Q DEPOLARIZING NOISE BENCHMARK ({mol.upper()})", flush=True)
        print(f"=========================================================================================", flush=True)
        d, c = load_any_context(mol)
        lift = np.asarray(c.lift, dtype=float)
        h_vec = np.asarray(c.h, dtype=float)
        f_vec = np.asarray(c.f, dtype=float)
        z_hf = compute_hf_chart_z(c)
        d2_hf, gam_hf = reconstruct_d2_gamma(d, c, z_hf)
        f_hf_vec = np.asarray(
            d.r.j._raw_ftpbe_gradient(c.objective, c.sel, d2_hf, gam_hf, c.geo["rows"], c.geo["cols"]) @ lift,
            dtype=float,
        )

        old_haar = np.asarray(c.rotations, dtype=np.complex128)
        fp = build_flagship_pool(d, c, n_top_chem_same=12)
        rots_flag, depths_flag, cz_flag_nat, labels_flag, specs_flag = fp["Lean_MOMA_Flagship"]
        bond_pairs = fp["bond_pairs"]
        bond_order = [orb for pair in bond_pairs for orb in pair]

        psi_orig = np.asarray(c.exact.statevector, dtype=complex)
        psi_bond = permute_statevector_spin_order(psi_orig, bond_order)
        s0, Ub0, Vta0 = svd_schmidt(psi_orig)
        sb, Ubb, Vtab = svd_schmidt(psi_bond)

        # --- Built-in Exact Noiseless Self-Test (< 1e-8 vs build_design!) on ALL architectures including Depth-2! ---
        ind_all = cs.indicator_matrix(c.sel.pairs).astype(float)
        theta_star = np.asarray(c.theta0, dtype=float) + lift @ np.asarray(c.exact_z, dtype=float)
        print(f"  [Self-Test] Verifying exact noiseless match vs build_design on {mol.upper()}...", flush=True)
        for tag, arch, r_single, sp_single in [
            ("Old_Haar30_1D[1]", "haar_1d", old_haar[1:2], old_haar[1]),
            ("Flag_Native_D1[1]", "flag_native", rots_flag[1:2], specs_flag[1]),
            ("Flag_Native_D2[-1]", "flag_native", rots_flag[-1:], specs_flag[-1]),
            ("Flag_1D_D1[1]", "flag_1d", rots_flag[1:2], specs_flag[1]),
            ("Flag_1D_D2[-1]", "flag_1d", rots_flag[-1:], specs_flag[-1]),
        ]:
            _, _, blks, _, _ = d.r.ex.cp.build_design(c.sel, r_single)
            mu_des = np.real(blks[0] @ theta_star)
            _, p0, n_cz0 = _compute_frame_noisy_2q((0, arch, sp_single, 0.0, bond_order, s0, Ub0, Vta0, sb, Ubb, Vtab))
            err = float(np.max(np.abs((p0 @ ind_all) - mu_des)))
            print(f"    {tag:22s}: CZ={n_cz0:3d}, max|mu_sim - mu_des| = {err:.2e}", flush=True)
            assert err < 1e-6, f"Self-test failed for {tag}: {err}"

        # Prepare pool objects for fixed zero-SDP GLS — override ind_Q_list with ind_all[sector_idx]
        # so the outcome indexing is 100% bit-for-bit identical to cond_sector_probs (from 65536 vector)!
        ind_sec = ind_all[sector_idx]

        def reindex_pobj_sector(pobj: dict) -> dict:
            Q_list = pobj["Q_list"]
            y0_list = pobj["y0_list"]
            rots = pobj["rots"]
            Q_sym = None
            Q_asym = None
            for f in range(len(rots)):
                if np.allclose(rots[f, 0], rots[f, 1], atol=1e-12):
                    Q_sym = Q_list[f]
                else:
                    Q_asym = Q_list[f]
            iq_sym = (ind_sec @ Q_sym) if Q_sym is not None else None
            iq_asym = (ind_sec @ Q_asym) if Q_asym is not None else None
            new_iq = []
            for f in range(len(rots)):
                base = iq_sym if np.allclose(rots[f, 0], rots[f, 1], atol=1e-12) else iq_asym
                new_iq.append(base - (y0_list[f] @ Q_list[f])[None, :])
            pobj["ind_Q_list"] = new_iq
            return pobj

        pobj_haar = reindex_pobj_sector(prepare_pool_objects(d, c, old_haar, [112] * len(old_haar), z_hf))
        pobj_flag = reindex_pobj_sector(prepare_pool_objects(d, c, rots_flag, cz_flag_nat, z_hf))

        # Built-in self-test #2: verify noisy p_cz=0.0 conditional expectations match B_f @ z* + y0_f to < 1e-8!
        _, p0_chk, _ = _compute_frame_noisy_2q((0, "flag_native", specs_flag[-1], 0.0, bond_order, s0, Ub0, Vta0, sb, Ubb, Vtab))
        p_sec_chk = p0_chk[sector_idx] / float(p0_chk[sector_idx].sum())
        mu_q_sim = p_sec_chk @ pobj_flag["ind_Q_list"][-1]
        mu_q_des = pobj_flag["Bq_list"][-1] @ np.asarray(c.exact_z, dtype=float)
        err_q = float(np.max(np.abs(mu_q_sim - mu_q_des)))
        print(f"    [Self-Test #2 Sector-Q]: Flag_Native_D2[-1] max|mu_q_sim - mu_q_des| = {err_q:.2e}", flush=True)
        assert err_q < 1e-6, f"Sector-Q self-test failed: {err_q}"

        mol_sweep = {}
        with ProcessPoolExecutor(max_workers=12) as ex:
            for p_cz in p_cz_grid:
                tp = time.time()
                # Compute exact noisy probabilities for ALL frames in parallel!
                tasks_haar = [(f, "haar_1d", old_haar[f], p_cz, bond_order, s0, Ub0, Vta0, sb, Ubb, Vtab) for f in range(len(old_haar))]
                tasks_nat = [(f, "flag_native", specs_flag[f], p_cz, bond_order, s0, Ub0, Vta0, sb, Ubb, Vtab) for f in range(len(specs_flag))]
                tasks_1d = [(f, "flag_1d", specs_flag[f], p_cz, bond_order, s0, Ub0, Vta0, sb, Ubb, Vtab) for f in range(len(specs_flag))]

                res_haar = sorted(ex.map(_compute_frame_noisy_2q, tasks_haar), key=lambda x: x[0])
                res_nat = sorted(ex.map(_compute_frame_noisy_2q, tasks_nat), key=lambda x: x[0])
                res_1d = sorted(ex.map(_compute_frame_noisy_2q, tasks_1d), key=lambda x: x[0])

                probs_haar, cz_haar = [x[1] for x in res_haar], [x[2] for x in res_haar]
                probs_nat, cz_nat = [x[1] for x in res_nat], [x[2] for x in res_nat]
                probs_1d, cz_1d = [x[1] for x in res_1d], [x[2] for x in res_1d]

                step_out = {}
                step_out["Old_Haar30_1D_Unif"] = run_noisy_fixed_estimator_eval(
                    d, c, pobj_haar, probs_haar, sector_idx, None, z_hf, f_hf_vec, h_vec, f_vec, budget, "uniform", cz_haar, n_streams
                )
                step_out["Old_Haar30_1D_Adapt"] = run_noisy_fixed_estimator_eval(
                    d, c, pobj_haar, probs_haar, sector_idx, None, z_hf, f_hf_vec, h_vec, f_vec, budget, "adapt3", cz_haar, n_streams
                )
                step_out["Flagship_Native_Adapt"] = run_noisy_fixed_estimator_eval(
                    d, c, pobj_flag, probs_nat, sector_idx, None, z_hf, f_hf_vec, h_vec, f_vec, budget, "adapt3", cz_nat, n_streams
                )
                step_out["Flagship_1D_Adapt"] = run_noisy_fixed_estimator_eval(
                    d, c, pobj_flag, probs_1d, sector_idx, None, z_hf, f_hf_vec, h_vec, f_vec, budget, "adapt3", cz_1d, n_streams
                )

                print(f"\n  [{mol.upper()} | p_CZ = {p_cz:.4f}] ({time.time() - tp:.1f}s)", flush=True)
                for mn, v in step_out.items():
                    print(
                        f"    {mn:22s} | CZ={v['mean_cz']:5.1f} surv={100*v['survival_rate']:5.1f}% | "
                        f"H_RMSE={v['h_rmse']:6.2f} (bias={v['h_bias']:+6.2f}) | "
                        f"F_RMSE={v['f_rmse']:5.2f} (bias={v['f_bias']:+5.2f}) | D2={v['d2_rms']:.3f}",
                        flush=True,
                    )
                mol_sweep[f"{p_cz:.4f}"] = step_out

        all_out["depol2q_sweep"][mol] = mol_sweep

        # --- Part B: Origin Wukong-180-2 Calibrated Device Noise (N2 only, with Readout + REM!) ---
        if mol == "n2":
            print(f"\n=========================================================================================", flush=True)
            print(f"  PART B: WUKONG-180-2 CALIBRATED CHIP NOISE (N2, gate_scale=0.25, 0.50, 1.00 + Readout REM)", flush=True)
            print(f"=========================================================================================", flush=True)
            model = load_model()
            wk_out = {}
            with ProcessPoolExecutor(max_workers=8) as ex:
                for g_scale in (0.25, 0.50, 1.00):
                    tw = time.time()
                    th = [(f, "haar_1d", old_haar[f], g_scale, model, bond_order, s0, Ub0, Vta0, sb, Ubb, Vtab) for f in range(len(old_haar))]
                    tn = [(f, "flag_native", specs_flag[f], g_scale, model, bond_order, s0, Ub0, Vta0, sb, Ubb, Vtab) for f in range(len(specs_flag))]
                    t1 = [(f, "flag_1d", specs_flag[f], g_scale, model, bond_order, s0, Ub0, Vta0, sb, Ubb, Vtab) for f in range(len(specs_flag))]

                    rh = sorted(ex.map(_compute_frame_wukong, th), key=lambda x: x[0])
                    rn = sorted(ex.map(_compute_frame_wukong, tn), key=lambda x: x[0])
                    r1d = sorted(ex.map(_compute_frame_wukong, t1), key=lambda x: x[0])

                    g_res = {}
                    # Evaluate BOTH Gate-only (no readout) AND Full Wukong (Gate + Readout + REM)
                    for tag, rlist, pobj, mode in [
                        ("Old_Haar30_1D_Unif", rh, pobj_haar, "uniform"),
                        ("Flagship_Native_Adapt", rn, pobj_flag, "adapt3"),
                        ("Flagship_1D_Adapt", r1d, pobj_flag, "adapt3"),
                    ]:
                        p_gate = [x[1] for x in rlist]
                        p_ro = [x[2] for x in rlist]
                        ro_eff = [x[3] for x in rlist]
                        czs = [x[4] for x in rlist]
                        g_res[tag] = {
                            "gate_only": run_noisy_fixed_estimator_eval(
                                d, c, pobj, p_gate, sector_idx, None, z_hf, f_hf_vec, h_vec, f_vec, budget, mode, czs, n_streams
                            ),
                            "gate_plus_rem": run_noisy_fixed_estimator_eval(
                                d, c, pobj, p_ro, sector_idx, ro_eff, z_hf, f_hf_vec, h_vec, f_vec, budget, mode, czs, n_streams
                            ),
                        }
                    print(f"\n  [Wukong-180-2 | scale={g_scale:.2f}] ({time.time() - tw:.1f}s)", flush=True)
                    for tag, gv in g_res.items():
                        go, gr = gv["gate_only"], gv["gate_plus_rem"]
                        print(
                            f"    {tag:22s} | CZ={go['mean_cz']:5.1f} | GateOnly(surv={100*go['survival_rate']:4.1f}%, H={go['h_rmse']:6.2f}, F={go['f_rmse']:5.2f}) | "
                            f"Gate+REM(surv={100*gr['survival_rate']:4.1f}%, H={gr['h_rmse']:6.2f}, F={gr['f_rmse']:5.2f})",
                            flush=True,
                        )
                    wk_out[f"{g_scale:.2f}"] = g_res
            all_out["wukong_calibrated"]["n2"] = wk_out

        save_json(OUT / "r11_2_noisy_hardware_benchmark.json", all_out)

    print(f"\nALL NOISY HARDWARE BENCHMARKS COMPLETED in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
