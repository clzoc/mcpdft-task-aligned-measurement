#!/usr/bin/env python3
"""Prepare, verify (local SV + free server-side qcis_check_regular), and submit
the pure dense O(4) (L=4) 8-qubit N2 (R=1.80 A, cc-pVDZ, CAS(4e,4o)) paired 2-arm
real-QPU MC-PDFT benchmark on tianyan176:
  - Arm 1: derandomize-dense-balance (L=4 full O(4), [I] + (K-1) synthesized circuits)
  - Arm 2: random-dense-balance      (L=4 full O(4), [I] + (K-1) Haar-random circuits, median seed)

Physical layout selected from live 2026-12-10 09:35:51 calibration (ZERO SWAPs!):
  alpha rail (logical 0..3): Q8  - Q14 - Q20 - Q13
  beta  rail (logical 4..7): Q15 - Q21 - Q26 - Q32
  state-prep rungs: Q14-Q21 (1-5) and Q20-Q26 (2-6)
  (mean rail CZ 0.97%, max 1.30%; rung CZ 0.91%; T2 min 11.0 us, avg 24.9 us; RO avg 2.78%, max 4.35%)

Quota-optimized 2-batch atomic design:
  - Batch 1 (3 circuits x 6,000 shots = 18,000 shots):
      cal_00000000, cal_11111111, shared_identity (6 CZ)
  - Batch 2 (2*(K-1) circuits x 3,000 shots):
      (K-1) rotated derandomize-dense-balance + (K-1) rotated random-dense-balance
  Every 2-arm comparison evaluates all K circuits per arm at equal 3,000 shots/circuit!
"""
from __future__ import annotations

import argparse
import json
import math
import os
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
    str(HW_DIR),
    str(SCRIPT_DIR),
    str(V2_ROOT),
    str(V2_ROOT / "r2_support"),
    str(V2_ROOT / "r2_support"),
]

import numpy as np
from pyscf import fci
from scipy.optimize import minimize

from cqlib.quantum_platform import QuantumLanguage, TianYanPlatform
import prepare_and_submit_n2_8q as base
import pure_bw_solver as solver
from tads import systems as tads_sys
from tads.design import Design, DesignModel, task_variances
from tads.frames import Frame, HaarFamily, LayeredFamily
from tads.oracle import FrameOracle
from tads.reference import perfect_pairing_reference

# Optimal high-T2, low-RO, zero-SWAP H-ladder from live 2026-12-10 calibration
LADDER_Q = ["Q8", "Q14", "Q20", "Q13", "Q15", "Q21", "Q26", "Q32"]


def build_dense_experiment_bundle():
    tads_sys.PRESETS["n2_18_44"] = ("N 0 0 -0.90; N 0 0 0.90", "cc-pvdz", "D2h", 4, 4, None)
    s = tads_sys.build_system("n2_18_44")
    ch, V = s.chart, s.chart.V
    ref = perfect_pairing_reference(s.h1, s.eri, s.n_alpha, s.e_core, max_structures=0)
    order = ref.chain_order(4)
    valid, Y = base.precompute_pair_matrix_for_order(order)

    # Optimize 6-CZ strongly correlated 2-geminal state preparation (same logical circuit on LADDER_Q)
    def loss(x):
        qcis_p = base.fuse_1q_and_to_qcis(base.build_6cz_prep(x[0], x[1]), LADDER_Q)
        psi = base.simulate_qcis_sv(qcis_p, LADDER_Q)
        ci = base.sv_to_pyscf_ci(psi, order)
        ov = float(np.sum(ci * s.ci))
        return 1.0 - ov * ov

    best_r = None
    for init in ([1.0, 1.0], [2.0, 2.0], [-2.0, -2.0], [1.5, -1.5]):
        r = minimize(loss, init, method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-9})
        if best_r is None or r.fun < best_r.fun:
            best_r = r
    th1, th2 = float(best_r.x[0]), float(best_r.x[1])
    prep_ops = base.build_6cz_prep(th1, th2)
    qcis_id = base.fuse_1q_and_to_qcis(prep_ops, LADDER_Q)
    psi_prep = base.simulate_qcis_sv(qcis_id, LADDER_Q)
    ci_prep = base.sv_to_pyscf_ci(psi_prep, order)
    dm1_p, dm2_p = fci.direct_spin1.make_rdm12(ci_prep, 4, (2, 2))
    eH_true = float(s.energy_h(dm1_p, dm2_p))
    eF_true = float(s.energy_pdft(dm1_p, dm2_p))

    # Synthesize derandomize-dense-balance (L=4 full O(4) Clements/Givens network)
    cfg_synth = dict(
        delta=0.06, max_iter=30, n_init=16, n_rand=128, n_ref=4,
        steps=(math.pi / 4, math.pi / 8, math.pi / 16, math.pi / 32),
        use_stage2=True,
    )
    tasks_sp = np.vstack([s.h_vec, s.gradient_pdft(ref.dm1, ref.dm2)])
    mdl = DesignModel(ch, ref, None, tasks_sp, eps=0.05)
    fam_dense = LayeredFamily.brickwall(4, order, n_layers=4)
    fam_haar = HaarFamily(4, order)
    U_bal, a_bal = solver.make_balanced_W(tasks_sp, V)
    des_raw = solver.synthesize_pure_bw(mdl, fam_dense, U_bal, a_bal, seed=0, **cfg_synth)

    # Ensure identity frame I is index 0 (shared across both arms), equal shots 1/K
    frames_d = list(des_raw.frames)
    id_idx = next((i for i, f in enumerate(frames_d) if np.max(np.abs(np.abs(f.Ua) - np.eye(4))) < 1e-8), None)
    if id_idx is None:
        frames_d = [Frame(np.eye(4), np.eye(4), True)] + frames_d
    elif id_idx != 0:
        frames_d = [frames_d[id_idx]] + [f for i, f in enumerate(frames_d) if i != id_idx]
    K = len(frames_d)
    w_eq = np.full(K, 1.0 / K)
    des_dense = Design(frames_d, w_eq, eta=0.0, n_defensive=0)

    # Pick median-variance seed out of 9 for random-dense-balance (full O(4), [I] + (K-1))
    oracle_prep = FrameOracle(ci_prep, 4, 2)
    tasks_prep = np.vstack([s.h_vec, s.gradient_pdft(dm1_p, dm2_p)])
    rh_cands = []
    for sd in range(9):
        rng_s = np.random.default_rng(100 + sd)
        f_rh = [Frame(np.eye(4), np.eye(4), True)] + [fam_haar.sample(rng_s) for _ in range(K - 1)]
        vr = task_variances(ch, f_rh, w_eq, oracle_prep, tasks_prep)
        rh_cands.append((float(vr[1]), float(vr[0]), Design(f_rh, w_eq, eta=0.0, n_defensive=0), sd))
    rh_cands.sort(key=lambda x: x[0])
    des_rh, sd_rh = rh_cands[4][2], rh_cands[4][3]

    B_arm = K * 3000
    v_derand = 1e6 * task_variances(ch, des_dense.frames, w_eq, oracle_prep, tasks_prep) / B_arm
    v_rand = 1e6 * task_variances(ch, des_rh.frames, w_eq, oracle_prep, tasks_prep) / B_arm

    circuits = []

    # 1. Two live readout calibration circuits (Batch 1, 6,000 shots each)
    qcis_cal0 = base.fuse_1q_and_to_qcis([], LADDER_Q)
    qcis_cal1 = base.fuse_1q_and_to_qcis([("X", q) for q in range(8)], LADDER_Q)
    assert abs(abs(base.simulate_qcis_sv(qcis_cal0, LADDER_Q)[0]) ** 2 - 1.0) < 1e-14
    assert abs(abs(base.simulate_qcis_sv(qcis_cal1, LADDER_Q)[255]) ** 2 - 1.0) < 1e-14
    circuits.append(dict(name="cal_00000000", batch=1, arm="cal", frame_idx=-1, cz=0, qcis=qcis_cal0))
    circuits.append(dict(name="cal_11111111", batch=1, arm="cal", frame_idx=-1, cz=0, qcis=qcis_cal1))

    # 2. Shared identity frame I (Batch 1, 6,000 shots -> first 3,000 used for equal-shot evaluation)
    y_ex_id = oracle_prep.moments(oracle_prep.probabilities(np.eye(4), np.eye(4)))[0]
    y_sv_id = (np.abs(psi_prep) ** 2)[valid] @ Y[valid]
    err_id = float(np.max(np.abs(y_sv_id - y_ex_id)))
    assert err_id < 1e-13, f"Identity QCIS mismatch: {err_id}"
    circuits.append(dict(
        name="shared_identity", batch=1, arm="shared", frame_idx=0,
        cz=sum(1 for ln in qcis_id.splitlines() if ln.startswith("CZ ")),
        n_lines=len(qcis_id.splitlines()), sv_err=err_id, qcis=qcis_id,
        Ua=np.eye(4).tolist(),
    ))

    # 3. Non-identity frames for BOTH dense arms (Batch 2, 3,000 shots each, verified < 1e-11 vs FrameOracle!)
    for arm_name, des, fam_opt in [
        ("Derandomize_Dense_Balance", des_dense, fam_dense),
        ("Random_Dense_Balance", des_rh, None),
    ]:
        for k in range(1, K):
            f = des.frames[k]
            m_ops = base.frame_to_meas_ops(f, order, fam_opt)
            qcis = base.fuse_1q_and_to_qcis(prep_ops + m_ops, LADDER_Q)
            psi_k = base.simulate_qcis_sv(qcis, LADDER_Q)
            y_sv = (np.abs(psi_k) ** 2)[valid] @ Y[valid]
            y_ex = oracle_prep.moments(oracle_prep.probabilities(f.Ua, f.Ub))[0]
            err_k = float(np.max(np.abs(y_sv - y_ex)))
            assert err_k < 1e-11, f"{arm_name} k={k} QCIS SV mismatch: {err_k}"
            cz_cnt = sum(1 for ln in qcis.splitlines() if ln.startswith("CZ "))
            circuits.append(dict(
                name=f"{arm_name}_f{k:02d}", batch=2, arm=arm_name, frame_idx=k,
                cz=cz_cnt, n_lines=len(qcis.splitlines()), sv_err=err_k, qcis=qcis,
                Ua=f.Ua.tolist(),
            ))

    meta = dict(
        system="n2_18_44_dense",
        molecule="N2 (R=1.80 A, cc-pVDZ, CAS(4e,4o), D2h, 8 qubits, pure dense O(4))",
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
        B_arm_eq=B_arm,
        exact_var_mEh2=dict(
            derandomize_dense_balance=[float(v_derand[0]), float(v_derand[1])],
            random_dense_balance=[float(v_rand[0]), float(v_rand[1])],
            ratio=[float(v_rand[0] / v_derand[0]), float(v_rand[1] / v_derand[1])],
        ),
        rand_haar_seed=int(sd_rh),
        circuits=circuits,
    )
    return meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-server", action="store_true")
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--batch1-shots", type=int, default=6000)
    parser.add_argument("--batch2-shots", type=int, default=3000)
    args = parser.parse_args()

    meta = build_dense_experiment_bundle()
    circs = meta["circuits"]
    print(f"Built {len(circs)} circuits for {meta['molecule']} on {LADDER_Q} (K={meta['K']}):")
    ev = meta["exact_var_mEh2"]
    print(f"  Exact noiseless Var H/F at B={meta['B_arm_eq']:,}: "
          f"derand={ev['derandomize_dense_balance'][0]:.2f}/{ev['derandomize_dense_balance'][1]:.2f} vs "
          f"rand={ev['random_dense_balance'][0]:.2f}/{ev['random_dense_balance'][1]:.2f} "
          f"(ratio {ev['ratio'][0]:.2f}x / {ev['ratio'][1]:.2f}x)")
    for arm in ("cal", "shared", "Derandomize_Dense_Balance", "Random_Dense_Balance"):
        sub = [c for c in circs if c["arm"] == arm]
        czs = [c["cz"] for c in sub]
        lns = [c.get("n_lines", len(c["qcis"].splitlines())) for c in sub]
        errs = [c.get("sv_err", 0.0) for c in sub]
        print(f"  {arm:26s}: n={len(sub):2d}, CZ={min(czs)}..{max(czs)} (mean {np.mean(czs):.1f}), "
              f"QCIS lines={min(lns)}..{max(lns)}, max_sv_err={max(errs):.2e}")

    manifest_path = HW_DIR / "manifest_dense_n2_8q.json"

    if args.verify_server or args.submit:
        key = base.resolve_login_key()
        p = TianYanPlatform(login_key=key, machine_name="tianyan176")
        cfg = p.download_config(machine="tianyan176")
        meta["calibration_time"] = cfg.get("calibrationTime")
        (HW_DIR / "tianyan176_dense_submit_config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n")

        print(f"\nRunning FREE server-side qcis_check_regular on all {len(circs)} circuits (cal={meta['calibration_time']})...")
        for c in circs:
            ok = bool(p.qcis_check_regular(c["qcis"]))
            c["server_valid"] = ok
            if not ok:
                raise RuntimeError(f"QCIS rejected by server: {c['name']}\n{c['qcis']}")
        print(f"  ALL {len(circs)}/{len(circs)} circuits PASSED server-side qcis_check_regular (0 shots spent)!")

    if not args.submit:
        manifest_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
        print(f"Dry-run complete -> {manifest_path}")
        return

    ts = time.strftime("%Y%m%d_%H%M%S")
    b1 = [c for c in circs if c["batch"] == 1]
    b2 = [c for c in circs if c["batch"] == 2]
    total_shots = len(b1) * args.batch1_shots + len(b2) * args.batch2_shots
    print(f"\nSubmitting to tianyan176: Batch 1 ({len(b1)}x{args.batch1_shots}) + Batch 2 ({len(b2)}x{args.batch2_shots}) = {total_shots:,} total shots...")

    qids1 = p.submit_job(
        circuit=[c["qcis"] for c in b1],
        exp_name=f"tads_dense_n2_8q_b1_{ts}",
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
    print(f"  Batch 1 SUBMITTED! query_ids={qids1}")

    qids2 = p.submit_job(
        circuit=[c["qcis"] for c in b2],
        exp_name=f"tads_dense_n2_8q_b2_{ts}",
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
    print(f"  Batch 2 SUBMITTED! ({len(qids2)} query_ids: {qids2[0]} .. {qids2[-1]})")
    print(f"ALL {len(circs)} CIRCUITS ({total_shots:,} shots) SUBMITTED -> {manifest_path}")


if __name__ == "__main__":
    main()
