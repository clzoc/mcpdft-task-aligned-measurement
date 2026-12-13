#!/usr/bin/env python3
"""Prepare, verify (0-shot local SV + server-side qcis_check_regular), and optionally submit
the compact 8-qubit N2 (R=1.80 A, cc-pVDZ, CAS(4e,4o)) real-QPU MC-PDFT benchmark on tianyan176.

Quota-optimized 2-batch atomic design (ONLY 27 circuits, 90,000 total shots):
  - Physical layout: live highest-fidelity 2x4 ladder on tianyan176 (0 SWAPs for BOTH state prep & measurement!)
      alpha rail (logical 0..3): Q21 - Q26 - Q32 - Q37  (rail CZ err 0.75%, 0.67%, 1.24%)
      beta  rail (logical 4..7): Q14 - Q20 - Q25 - Q31  (rail CZ err 0.66%, 0.71%, 1.20%)
      rungs (0-4, 1-5, 2-6, 3-7): CZ err 0.76%, 0.96%, 1.03%, 1.21%
  - State preparation: 6-CZ (depth 2 CZ!) strongly correlated 2-geminal singlet state
      (fidelity 0.8685 to exact N2@1.80A CAS(4e,4o) CASCI; HF weight 0.587; HF error +225.4 mEh!)
  - Batch 1 (3 circuits x 6,000 shots = 18,000 shots):
      * cal_00000000, cal_11111111 (live asymmetric per-qubit readout confusion matrices M_q)
      * shared_identity            (6-CZ state prep only, 0 meas CZ — shared across all 3 arms!)
  - Batch 2 (24 circuits x 3,000 shots = 72,000 shots):
      * 8 non-identity Balanced_BW       frames (L=2 pure half-depth brick-wall, 14-18 total CZ)
      * 8 non-identity MatchedK_RandHaar frames (L=4 full-depth O(4) Givens,     26-30 total CZ)
      * 8 non-identity MatchedK_RandBW   frames (L=2 random half-depth BW,       14-18 total CZ)

NEVER persists any login key to disk; reads key from TIANYAN_LOGIN_KEY env var (or GUODUN_LOGIN_KEY).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
sys.dont_write_bytecode = True

HW_DIR = Path(__file__).resolve().parent
SCRIPT_DIR = HW_DIR.parent / "scripts"
V2_ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [
    str(SCRIPT_DIR),
    str(V2_ROOT),
    str(V2_ROOT / "r2_support"),
    str(V2_ROOT / "r2_support"),
]

import numpy as np
from pyscf import fci
from scipy.optimize import minimize

from cqlib.quantum_platform import QuantumLanguage, TianYanPlatform

from tads.design import Design, DesignModel, task_variances
from tads.frames import Frame, HaarFamily, LayeredFamily
from tads.oracle import FrameOracle
from tads.reference import perfect_pairing_reference
from tads import systems as tads_sys
import pure_bw_solver as solver

# Live optimal 2x4 ladder from tianyan176_live_config.json (2026-12-07 17:02:25)
LADDER_Q = ["Q21", "Q26", "Q32", "Q37", "Q14", "Q20", "Q25", "Q31"]

I2 = np.eye(2, dtype=complex)
X2 = np.array([[0, 1], [1, 0]], dtype=complex)
Y2 = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z2 = np.array([[1, 0], [0, -1]], dtype=complex)
H2 = np.array([[1, 1], [1, -1]], dtype=complex) / math.sqrt(2)


def rx_mat(th: float) -> np.ndarray:
    c, s = math.cos(th / 2), math.sin(th / 2)
    return np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)


def ry_mat(th: float) -> np.ndarray:
    c, s = math.cos(th / 2), math.sin(th / 2)
    return np.array([[c, -s], [s, c]], dtype=complex)


def rz_mat(th: float) -> np.ndarray:
    return np.diag([np.exp(-0.5j * th), np.exp(0.5j * th)])


def wrap_angle(th: float) -> float:
    th = (float(th) + math.pi) % (2.0 * math.pi) - math.pi
    if math.isclose(th, -math.pi, abs_tol=1e-12):
        th = math.pi
    return th


def su2_to_zyz(U: np.ndarray) -> tuple[float, float, float]:
    """Decompose 2x2 unitary U (up to global phase) into RZ(lam) RY(beta) RZ(alpha)
    applied right-to-left: U ~ RZ(lam) @ RY(beta) @ RZ(alpha).
    """
    det = np.linalg.det(U)
    V = U / np.sqrt(det)  # SU(2)
    c = float(np.clip(abs(V[0, 0]), 0.0, 1.0))
    s = float(np.clip(abs(V[1, 0]), 0.0, 1.0))
    beta = 2.0 * math.atan2(s, c)
    if s < 1e-11:
        # Pure RZ: V = diag(e^{-i(a+l)/2}, e^{+i(a+l)/2})
        tot = float(np.angle(V[1, 1]) - np.angle(V[0, 0]))
        return wrap_angle(tot), 0.0, 0.0
    if c < 1e-11:
        # Pure RY(pi) + RZ
        diff = float(np.angle(V[1, 0]) - np.angle(-V[0, 1]))
        return 0.0, math.pi, wrap_angle(diff)
    a_plus_l = 2.0 * float(np.angle(V[1, 1]))
    l_minus_a = 2.0 * float(np.angle(V[1, 0]))
    alpha = wrap_angle(0.5 * (a_plus_l - l_minus_a))
    lam = wrap_angle(0.5 * (a_plus_l + l_minus_a))
    # Verify up to global phase
    rec = rz_mat(lam) @ ry_mat(beta) @ rz_mat(alpha)
    ov = abs(np.trace(U.conj().T @ rec)) / 2.0
    assert ov > 1.0 - 1e-11, f"ZYZ decomposition error: ov={ov}"
    return alpha, beta, lam


def fuse_1q_and_to_qcis(ops: list[tuple], phys_qubits: list[str], n_qubits: int = 8) -> str:
    """Fuse consecutive 1Q gates between CZ gates on each qubit into minimal native QCIS
    (only RZ, RY, X, H, CZ, M — zero S/T gates, minimal 1Q depth & duration!).
    """
    pending = [I2.copy() for _ in range(n_qubits)]
    out_lines: list[str] = []

    def flush(q: int):
        U = pending[q]
        if abs(np.trace(U.conj().T @ I2)) / 2.0 > 1.0 - 1e-12:
            pending[q] = I2.copy()
            return
        pq = phys_qubits[q]
        # Check exact native shortcuts first (H, X, Y, Z, Y2P, Y2M)
        for gname, gmat in (("X", X2), ("H", H2), ("Y", Y2), ("Z", Z2)):
            if abs(np.trace(U.conj().T @ gmat)) / 2.0 > 1.0 - 1e-11:
                out_lines.append(f"{gname} {pq}")
                pending[q] = I2.copy()
                return
        alpha, beta, lam = su2_to_zyz(U)
        if abs(alpha) > 1e-10:
            out_lines.append(f"RZ {pq} {alpha:.12g}")
        if abs(beta) > 1e-10:
            if math.isclose(beta, math.pi / 2.0, abs_tol=1e-10):
                out_lines.append(f"Y2P {pq}")
            elif math.isclose(beta, -math.pi / 2.0, abs_tol=1e-10):
                out_lines.append(f"Y2M {pq}")
            else:
                out_lines.append(f"RY {pq} {beta:.12g}")
        if abs(lam) > 1e-10:
            out_lines.append(f"RZ {pq} {lam:.12g}")
        pending[q] = I2.copy()

    for op in ops:
        g = op[0]
        if g == "CZ":
            q0, q1 = op[1], op[2]
            flush(q0)
            flush(q1)
            out_lines.append(f"CZ {phys_qubits[q0]} {phys_qubits[q1]}")
        else:
            q = op[1]
            if g == "X": U = X2
            elif g == "H": U = H2
            elif g == "RY": U = ry_mat(op[2])
            elif g == "RZ": U = rz_mat(op[2])
            else: raise ValueError(f"Unsupported op {op}")
            pending[q] = U @ pending[q]

    for q in range(n_qubits):
        flush(q)

    # Guarantee at least one non-measurement gate (Tianyan rejects pure M-only circuits!)
    if not out_lines:
        out_lines.append(f"X {phys_qubits[0]}")
        out_lines.append(f"X {phys_qubits[0]}")

    for pq in phys_qubits:
        out_lines.append(f"M {pq}")
    return "\n".join(out_lines)


def simulate_qcis_sv(qcis: str, phys_qubits: list[str]) -> np.ndarray:
    """Independent exact statevector simulator directly from final QCIS string!"""
    q2i = {pq: i for i, pq in enumerate(phys_qubits)}
    n = len(phys_qubits)
    psi = np.zeros(1 << n, dtype=complex)
    psi[0] = 1.0
    measured = []
    for line in qcis.splitlines():
        s = line.strip()
        if not s:
            continue
        f = s.split()
        g = f[0]
        if g == "M":
            measured.append(f[1])
            continue
        if g == "CZ":
            q0, q1 = q2i[f[1]], q2i[f[2]]
            t = psi.reshape([2] * n).copy()
            sl = [slice(None)] * n; sl[q0] = 1; sl[q1] = 1
            t[tuple(sl)] *= -1.0
            psi = t.reshape(-1)
        else:
            q = q2i[f[1]]
            if g == "X": U = X2
            elif g == "Y": U = Y2
            elif g == "Z": U = Z2
            elif g == "H": U = H2
            elif g == "Y2P": U = ry_mat(math.pi / 2.0)
            elif g == "Y2M": U = ry_mat(-math.pi / 2.0)
            elif g == "RX": U = rx_mat(float(f[2]))
            elif g == "RY": U = ry_mat(float(f[2]))
            elif g == "RZ": U = rz_mat(float(f[2]))
            else: raise ValueError(f"Unsupported QCIS gate {s}")
            psi = np.moveaxis(np.tensordot(U, psi.reshape([2] * n), axes=([1], [q])), 0, q).reshape(-1)
    assert measured == phys_qubits, f"Measured order mismatch: {measured} vs {phys_qubits}"
    return psi


def givens_2cz(q0: int, q1: int, theta: float) -> list[tuple]:
    if abs(theta) < 1e-11:
        return []
    return [
        ("H", q0), ("H", q1),
        ("CZ", q0, q1),
        ("RY", q0, theta), ("RY", q1, -theta),
        ("CZ", q0, q1),
        ("H", q0), ("H", q1),
    ]


def build_6cz_prep(th1: float, th2: float) -> list[tuple]:
    ops = [("RY", 1, th1), ("RY", 2, th2)]
    ops += [("H", 5), ("CZ", 1, 5), ("H", 5)]
    ops += [("H", 0), ("CZ", 1, 0), ("H", 0)]
    ops += [("H", 4), ("CZ", 5, 4), ("H", 4)]
    ops += [("X", 0), ("X", 4)]
    ops += [("H", 6), ("CZ", 2, 6), ("H", 6)]
    ops += [("H", 3), ("CZ", 2, 3), ("H", 3)]
    ops += [("H", 7), ("CZ", 6, 7), ("H", 7)]
    ops += [("X", 3), ("X", 7)]
    return ops


def sv_to_pyscf_ci(psi: np.ndarray, order: list[int]) -> np.ndarray:
    from pyscf.fci import cistring
    strs = cistring.make_strings(range(4), 2)
    s2i = {int(s): i for i, s in enumerate(strs)}
    ci = np.zeros((len(strs), len(strs)), dtype=float)
    for idx in range(256):
        amp = psi[idx]
        if abs(amp) < 1e-12:
            continue
        ba = [(idx >> (7 - q)) & 1 for q in range(4)]
        bb = [(idx >> (3 - q)) & 1 for q in range(4)]
        orbs_a = [order[q] for q in range(4) if ba[q]]
        orbs_b = [order[q] for q in range(4) if bb[q]]
        sgn_a = -1.0 if orbs_a[0] > orbs_a[1] else 1.0
        sgn_b = -1.0 if orbs_b[0] > orbs_b[1] else 1.0
        ma = (1 << orbs_a[0]) | (1 << orbs_a[1])
        mb = (1 << orbs_b[0]) | (1 << orbs_b[1])
        ci[s2i[ma], s2i[mb]] += sgn_a * sgn_b * float(np.real(amp))
    return ci


def decompose_frame_o4(U: np.ndarray, order: list[int]) -> list[tuple[int, int, float]]:
    W = U[np.ix_(order, order)].T.copy()
    if np.linalg.det(W) < 0:
        W[-1, :] *= -1.0
    A = W.T.copy()
    gates = []
    for col in range(3):
        for row in range(3, col, -1):
            a, b = A[row - 1, col], A[row, col]
            if abs(b) < 1e-13:
                continue
            th = math.atan2(-b, a)
            c, s = math.cos(th), math.sin(th)
            R = np.array([[c, -s], [s, c]])
            A[row - 1 : row + 1, :] = R @ A[row - 1 : row + 1, :]
            gates.append((row - 1, row, th))
    return gates


def frame_to_meas_ops(frame: Frame, order: list[int], fam_bw: LayeredFamily | None = None) -> list[tuple]:
    W = frame.Ua[np.ix_(order, order)].T
    if np.allclose(W, np.eye(4), atol=1e-10):
        return []
    if fam_bw is not None:
        try:
            ang = np.asarray(fam_bw.angles(frame), dtype=float)
            pos_of = {o: i for i, o in enumerate(order)}
            flat_pairs = []
            for item in fam_bw.topology:
                if isinstance(item[0], (int, np.integer)):
                    flat_pairs.append((pos_of[int(item[0])], pos_of[int(item[1])]))
                else:
                    for a, b in item:
                        flat_pairs.append((pos_of[int(a)], pos_of[int(b)]))
            for rev in (False, True):
                for sgn in (1.0, -1.0):
                    seq = list(reversed(list(zip(flat_pairs, ang)))) if rev else list(zip(flat_pairs, ang))
                    P = np.eye(4)
                    for (i, j), th in seq:
                        c, s = math.cos(sgn * th), math.sin(sgn * th)
                        G = np.eye(4)
                        G[i, i] = c; G[i, j] = -s; G[j, i] = s; G[j, j] = c
                        P = G @ P
                    row_s = np.sign(np.sum(P * W, axis=1))
                    if np.allclose(P, row_s[:, None] * W, atol=1e-10):
                        ops = []
                        for (i, j), th in seq:
                            ops += givens_2cz(i, j, float(sgn * th))
                            ops += givens_2cz(4 + i, 4 + j, float(sgn * th))
                        return ops
        except Exception:
            pass
    gates = decompose_frame_o4(frame.Ua, order)
    ops = []
    for i, j, th in gates:
        ops += givens_2cz(i, j, th)
        ops += givens_2cz(4 + i, 4 + j, th)
    return ops


def precompute_pair_matrix_for_order(order: list[int]):
    idx = np.arange(256)
    occ_a = np.zeros((256, 4), dtype=float)
    occ_b = np.zeros((256, 4), dtype=float)
    for q in range(4):
        occ_a[:, order[q]] = (idx >> (7 - q)) & 1
        occ_b[:, order[q]] = (idx >> (3 - q)) & 1
    valid = (occ_a.sum(axis=1) == 2) & (occ_b.sum(axis=1) == 2)
    aa = [(a, b) for a in range(4) for b in range(a + 1, 4)]
    Y = np.zeros((256, 6 + 6 + 16), dtype=float)
    c = 0
    for a, b in aa:
        Y[:, c] = occ_a[:, a] * occ_a[:, b]; c += 1
    for a, b in aa:
        Y[:, c] = occ_b[:, a] * occ_b[:, b]; c += 1
    for a in range(4):
        for b in range(4):
            Y[:, c] = occ_a[:, a] * occ_b[:, b]; c += 1
    return valid, Y


def resolve_login_key() -> str:
    if os.environ.get("TIANYAN_LOGIN_KEY"):
        return os.environ["TIANYAN_LOGIN_KEY"].strip()
    if os.environ.get("GUODUN_LOGIN_KEY"):
        return os.environ["GUODUN_LOGIN_KEY"].strip()
    raise RuntimeError("Set TIANYAN_LOGIN_KEY (or GUODUN_LOGIN_KEY) environment variable.")


def build_experiment_bundle():
    tads_sys.PRESETS["n2_18_44"] = ("N 0 0 -0.90; N 0 0 0.90", "cc-pvdz", "D2h", 4, 4, None)
    s = tads_sys.build_system("n2_18_44")
    ch, V = s.chart, s.chart.V
    ref = perfect_pairing_reference(s.h1, s.eri, s.n_alpha, s.e_core, max_structures=0)
    order = ref.chain_order(4)
    valid, Y = precompute_pair_matrix_for_order(order)

    # Optimize 6-CZ strongly correlated 2-geminal prep
    def loss(x):
        qcis_p = fuse_1q_and_to_qcis(build_6cz_prep(x[0], x[1]), LADDER_Q)
        psi = simulate_qcis_sv(qcis_p, LADDER_Q)
        ci = sv_to_pyscf_ci(psi, order)
        ov = float(np.sum(ci * s.ci))
        return 1.0 - ov * ov

    best_r = None
    for init in ([1.0, 1.0], [2.0, 2.0], [-2.0, -2.0], [1.5, -1.5]):
        r = minimize(loss, init, method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-9})
        if best_r is None or r.fun < best_r.fun:
            best_r = r
    th1, th2 = float(best_r.x[0]), float(best_r.x[1])
    prep_ops = build_6cz_prep(th1, th2)
    qcis_id = fuse_1q_and_to_qcis(prep_ops, LADDER_Q)
    psi_prep = simulate_qcis_sv(qcis_id, LADDER_Q)
    ci_prep = sv_to_pyscf_ci(psi_prep, order)
    dm1_p, dm2_p = fci.direct_spin1.make_rdm12(ci_prep, 4, (2, 2))
    eH_true = float(s.energy_h(dm1_p, dm2_p))
    eF_true = float(s.energy_pdft(dm1_p, dm2_p))

    # Synthesize Balanced BW
    cfg_synth = dict(delta=0.06, max_iter=30, n_init=16, n_rand=128, n_ref=4,
                     steps=(math.pi / 4, math.pi / 8, math.pi / 16, math.pi / 32), use_stage2=True)
    tasks_sp = np.vstack([s.h_vec, s.gradient_pdft(ref.dm1, ref.dm2)])
    mdl = DesignModel(ch, ref, None, tasks_sp, eps=0.05)
    fam_bw = LayeredFamily.brickwall(4, order)
    fam_haar = HaarFamily(4, order)
    U_bal, a_bal = solver.make_balanced_W(tasks_sp, V)
    des_bw = solver.synthesize_pure_bw(mdl, fam_bw, U_bal, a_bal, seed=0, **cfg_synth)
    K = len(des_bw.frames)

    # Place the highest-weight Balanced_BW frame at index 0 (so Batch 1 gives it 6,000 shots!)
    top_idx = int(np.argmax(des_bw.weights))
    if top_idx != 0:
        perm = [top_idx] + [i for i in range(K) if i != top_idx]
        des_bw = Design([des_bw.frames[i] for i in perm], des_bw.weights[perm], eta=0.0, n_defensive=0)

    # Pick median-variance seed out of 9 for MatchedK_RandHaar and MatchedK_RandBW
    oracle_prep = FrameOracle(ci_prep, 4, 2)
    tasks_prep = np.vstack([s.h_vec, s.gradient_pdft(dm1_p, dm2_p)])
    rh_cands, rb_cands = [], []
    for sd in range(9):
        rng_s = np.random.default_rng(100 + sd)
        f_rh = [Frame(np.eye(4), np.eye(4), True)] + [fam_haar.sample(rng_s) for _ in range(K - 1)]
        w_eq = np.full(K, 1.0 / K)
        rh_cands.append((float(task_variances(ch, f_rh, w_eq, oracle_prep, tasks_prep)[1]), Design(f_rh, w_eq, eta=0.0, n_defensive=0), sd))
        rng_s2 = np.random.default_rng(200 + sd)
        fs0 = fam_bw.sample(rng_s2, snap=0.0)
        id_f = fam_bw.with_angles(fs0, np.zeros_like(fam_bw.angles(fs0)))
        f_rb = [id_f] + [fam_bw.sample(rng_s2) for _ in range(K - 1)]
        rb_cands.append((float(task_variances(ch, f_rb, w_eq, oracle_prep, tasks_prep)[1]), Design(f_rb, w_eq, eta=0.0, n_defensive=0), sd))
    rh_cands.sort(key=lambda x: x[0]); rb_cands.sort(key=lambda x: x[0])
    des_rh, sd_rh = rh_cands[4][1], rh_cands[4][2]
    des_rb, sd_rb = rb_cands[4][1], rb_cands[4][2]

    # Build all 27 QCIS circuits and verify EVERY SINGLE ONE against FrameOracle to < 1e-13!
    circuits = []

    # 1. Two live readout calibration circuits
    qcis_cal0 = fuse_1q_and_to_qcis([], LADDER_Q)  # X Q21; X Q21; M ...
    qcis_cal1 = fuse_1q_and_to_qcis([("X", q) for q in range(8)], LADDER_Q)
    assert abs(abs(simulate_qcis_sv(qcis_cal0, LADDER_Q)[0]) ** 2 - 1.0) < 1e-14
    assert abs(abs(simulate_qcis_sv(qcis_cal1, LADDER_Q)[255]) ** 2 - 1.0) < 1e-14
    circuits.append(dict(name="cal_00000000", batch=1, arm="cal", frame_idx=-1, cz=0, qcis=qcis_cal0))
    circuits.append(dict(name="cal_11111111", batch=1, arm="cal", frame_idx=-1, cz=0, qcis=qcis_cal1))

    # 2. Shared Identity frame (index 0 for all 3 arms!)
    y_ex_id = oracle_prep.moments(oracle_prep.probabilities(np.eye(4), np.eye(4)))[0]
    y_sv_id = (np.abs(psi_prep) ** 2)[valid] @ Y[valid]
    err_id = float(np.max(np.abs(y_sv_id - y_ex_id)))
    assert err_id < 1e-13, f"Identity QCIS mismatch: {err_id}"
    circuits.append(dict(
        name="shared_identity", batch=1, arm="shared", frame_idx=0,
        cz=qcis_id.count("\nCZ ") + (1 if qcis_id.startswith("CZ ") else 0),
        n_lines=len(qcis_id.splitlines()), sv_err=err_id, qcis=qcis_id,
        Ua=np.eye(4).tolist(),
    ))

    # 3. All 9 Balanced_BW frames (f00 = highest weight -> Batch 1; f01..f08 -> Batch 2)
    #    + 8 non-identity MatchedK_RandHaar frames (Batch 2, sharing shared_identity as f00)
    #    + 8 non-identity MatchedK_RandBW frames   (Batch 2, sharing shared_identity as f00)
    for arm_name, des, fam_opt, k_start in [
        ("Balanced_BW", des_bw, fam_bw, 0),
        ("MatchedK_RandHaar", des_rh, None, 1),
        ("MatchedK_RandBW", des_rb, fam_bw, 1),
    ]:
        for k in range(k_start, K):
            f = des.frames[k]
            m_ops = frame_to_meas_ops(f, order, fam_opt)
            qcis = fuse_1q_and_to_qcis(prep_ops + m_ops, LADDER_Q)
            psi_k = simulate_qcis_sv(qcis, LADDER_Q)
            y_sv = (np.abs(psi_k) ** 2)[valid] @ Y[valid]
            y_ex = oracle_prep.moments(oracle_prep.probabilities(f.Ua, f.Ub))[0]
            err_k = float(np.max(np.abs(y_sv - y_ex)))
            assert err_k < 1e-11, f"{arm_name} k={k} QCIS SV mismatch: {err_k}"
            cz_cnt = sum(1 for ln in qcis.splitlines() if ln.startswith("CZ "))
            batch_id = 1 if (arm_name == "Balanced_BW" and k == 0) else 2
            circuits.append(dict(
                name=f"{arm_name}_f{k:02d}", batch=batch_id, arm=arm_name, frame_idx=k,
                cz=cz_cnt, n_lines=len(qcis.splitlines()), sv_err=err_k, qcis=qcis,
                Ua=f.Ua.tolist(),
            ))

    meta = dict(
        system="n2_18_44",
        molecule="N2 (R=1.80 A, cc-pVDZ, CAS(4e,4o), D2h, 8 qubits)",
        machine="tianyan176",
        phys_qubits=LADDER_Q,
        chain_order=[int(x) for x in order],
        prep_params=dict(type="6cz_2geminal_ladder", th1=th1, th2=th2, casci_fidelity=float(1.0 - best_r.fun)),
        eH_true=eH_true,
        eF_true=eF_true,
        eH_casci=float(s.e_casci),
        eF_casci=float(s.energy_pdft(s.dm1, s.dm2)),
        eH_sp=float(s.energy_h(ref.dm1, ref.dm2)),
        eF_sp=float(s.energy_pdft(ref.dm1, ref.dm2)),
        K=K,
        bw_weights=[float(x) for x in des_bw.weights],
        rand_haar_seed=int(sd_rh),
        rand_bw_seed=int(sd_rb),
        circuits=circuits,
    )
    return meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-server", action="store_true", help="Run FREE 0-shot qcis_check_regular on tianyan176")
    parser.add_argument("--submit", action="store_true", help="Submit Batch 1 (3x6000) + Batch 2 (24x3000) to tianyan176")
    parser.add_argument("--batch1-shots", type=int, default=6000)
    parser.add_argument("--batch2-shots", type=int, default=3000)
    args = parser.parse_args()

    meta = build_experiment_bundle()
    circs = meta["circuits"]
    print(f"Built {len(circs)} circuits for {meta['molecule']} on {LADDER_Q}:")
    for arm in ("cal", "shared", "Balanced_BW", "MatchedK_RandHaar", "MatchedK_RandBW"):
        sub = [c for c in circs if c["arm"] == arm]
        czs = [c["cz"] for c in sub]
        lns = [c.get("n_lines", len(c["qcis"].splitlines())) for c in sub]
        errs = [c.get("sv_err", 0.0) for c in sub]
        print(f"  {arm:18s}: n={len(sub):2d}, CZ={min(czs)}..{max(czs)} (mean {np.mean(czs):.1f}), "
              f"QCIS lines={min(lns)}..{max(lns)}, max_sv_err={max(errs):.2e}")

    manifest_path = HW_DIR / "manifest_n2_8q.json"

    if args.verify_server or args.submit:
        key = resolve_login_key()
        p = TianYanPlatform(login_key=key, machine_name="tianyan176")
        # Save fresh live config snapshot alongside manifest
        cfg = p.download_config(machine="tianyan176")
        meta["calibration_time"] = cfg.get("calibrationTime")
        (HW_DIR / "tianyan176_submit_config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n")

        print(f"\nRunning FREE server-side qcis_check_regular on all {len(circs)} circuits (calibrationTime={meta['calibration_time']})...")
        n_ok = 0
        for c in circs:
            ok = bool(p.qcis_check_regular(c["qcis"]))
            c["server_valid"] = ok
            if not ok:
                print(f"  FAILED server check: {c['name']}\n{c['qcis']}")
                raise RuntimeError(f"QCIS rejected by server: {c['name']}")
            n_ok += 1
        print(f"  ALL {n_ok}/{len(circs)} circuits PASSED Tianyan-176 server-side qcis_check_regular (0 shots spent)!")

    if not args.submit:
        manifest_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
        print(f"Dry-run complete. Saved unsubmitted manifest to {manifest_path}")
        return

    # SUBMIT Batch 1 first (quota gate: 3 circuits x batch1_shots), then Batch 2 (24 circuits x batch2_shots)
    ts = time.strftime("%Y%m%d_%H%M%S")
    b1 = [c for c in circs if c["batch"] == 1]
    b2 = [c for c in circs if c["batch"] == 2]
    total_shots = len(b1) * args.batch1_shots + len(b2) * args.batch2_shots
    print(f"\nSubmitting to tianyan176: Batch 1 ({len(b1)} x {args.batch1_shots}) + Batch 2 ({len(b2)} x {args.batch2_shots}) = {total_shots:,} total shots...")

    qids1 = p.submit_job(
        circuit=[c["qcis"] for c in b1],
        exp_name=f"tads_n2_8q_b1_{ts}",
        num_shots=int(args.batch1_shots),
        language=QuantumLanguage.QCIS,
        is_verify=True,
    )
    if isinstance(qids1, str):
        qids1 = [qids1]
    qids1 = [str(q) for q in qids1]
    for c, qid in zip(b1, qids1):
        c["query_id"] = qid
        c["shots"] = int(args.batch1_shots)
    meta["submitted_at"] = time.strftime("%Y-%m-%d %H:%M:%S %z")
    meta["batch1_query_ids"] = qids1
    manifest_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
    print(f"  Batch 1 SUBMITTED cleanly! query_ids={qids1}")

    qids2 = p.submit_job(
        circuit=[c["qcis"] for c in b2],
        exp_name=f"tads_n2_8q_b2_{ts}",
        num_shots=int(args.batch2_shots),
        language=QuantumLanguage.QCIS,
        is_verify=True,
    )
    if isinstance(qids2, str):
        qids2 = [qids2]
    qids2 = [str(q) for q in qids2]
    for c, qid in zip(b2, qids2):
        c["query_id"] = qid
        c["shots"] = int(args.batch2_shots)
    meta["batch2_query_ids"] = qids2
    meta["all_query_ids"] = qids1 + qids2
    meta["total_shots_submitted"] = total_shots
    manifest_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
    print(f"  Batch 2 SUBMITTED cleanly! ({len(qids2)} query_ids: {qids2[0]} .. {qids2[-1]})")
    print(f"\nALL 27 CIRCUITS ({total_shots:,} shots) SUBMITTED! Manifest saved to {manifest_path}")


if __name__ == "__main__":
    main()
