#!/usr/bin/env python3
"""Fetch finished results from tianyan176 for the 28-circuit 8-qubit N2 CAS(4e,4o) experiment
(ZERO re-submission!) and run our exact prior-free 5-fold chronological cross-fitted S_unif GLS
with live asymmetric unclipped linear readout mitigation (REM-lin + Post) and jackknife CIs.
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
from scipy.stats import t as student_t
from cqlib.quantum_platform import TianYanPlatform

from tads.design import Design
from tads.estimator import Acquisition, FrameRecord, cross_fitted_gls, split_shots
from tads.frames import Frame
from tads import systems as tads_sys
from prepare_and_submit_n2_8q import precompute_pair_matrix_for_order, resolve_login_key


def extract_shot_indices(item: dict, phys_qubits: list[str]) -> np.ndarray | None:
    """Return chronological 1D int array of 8-bit indices (MSB = phys_qubits[0], LSB = phys_qubits[7])
    directly from Tianyan's resultStatus raw shot list (zero endian ambiguity!).
    """
    rs = item.get("resultStatus")
    if isinstance(rs, list) and len(rs) > 1 and isinstance(rs[0], list):
        hdr = [f"Q{q}" for q in rs[0]]
        col_idx = [hdr.index(pq) for pq in phys_qubits]
        arr = np.asarray(rs[1:], dtype=np.int32)[:, col_idx]
        weights = (1 << np.arange(len(phys_qubits) - 1, -1, -1, dtype=np.int32))
        return arr @ weights
    return None


def invert_ro_unclipped(p_emp: np.ndarray, p01: list[float], p10: list[float]) -> np.ndarray:
    arr = p_emp.reshape([2] * 8)
    for q in range(8):
        M = np.array([[1.0 - p01[q], p10[q]], [p01[q], 1.0 - p10[q]]], dtype=float)
        arr = np.moveaxis(np.tensordot(np.linalg.inv(M), arr, axes=([1], [q])), 0, q)
    return arr.reshape(256)


def analyze_arm_from_shots(
    s, frames: list[Frame], weights: np.ndarray, shot_arrays: list[np.ndarray],
    n_use: list[int], p01_hat: list[float], p10_hat: list[float], valid: np.ndarray, Y: np.ndarray,
    eH_true: float, eF_true: float,
) -> dict:
    ch, V = s.chart, s.chart.V
    h_meas = s.h_vec @ V
    des = Design(frames, weights, eta=0.0, n_defensive=0)
    acq = Acquisition(ch, des, target="uniform")
    Q = 5
    Y_val = Y[valid]
    t_crit = float(student_t.ppf(0.975, Q - 1))

    recs_mit, recs_raw = [], []
    surv_raw_list, surv_mit_list = [], []

    for k, ((frame, qmat, A, y0, target), shots_k, nk) in enumerate(zip(acq.items, shot_arrays, n_use)):
        sub_k = shots_k[: int(nk)]
        n_folds = split_shots(len(sub_k), Q, k)
        p_dim = qmat.shape[1]
        m_mit = np.zeros((Q, p_dim)); c_mit = np.zeros((Q, p_dim, p_dim)); nf_mit = np.zeros(Q)
        m_raw = np.zeros((Q, p_dim)); c_raw = np.zeros((Q, p_dim, p_dim)); nf_raw = np.zeros(Q)
        R_val = (Y_val - y0[None, :]) @ qmat

        # Overall frame survival diagnostics
        cnt_all = np.bincount(sub_k, minlength=256).astype(float)
        p_all = cnt_all / float(len(sub_k))
        surv_raw_list.append(float(p_all[valid].sum()))
        p_mit_all = invert_ro_unclipped(p_all, p01_hat, p10_hat)
        surv_mit_list.append(float(p_mit_all[valid].sum()))

        pos = 0
        for j in range(Q):
            nj = int(n_folds[j])
            fold_s = sub_k[pos : pos + nj]
            pos += nj
            p_emp = np.bincount(fold_s, minlength=256).astype(float) / float(nj)

            # Raw + Post
            w_r = p_emp[valid]
            mr = float(w_r.sum())
            pr = w_r / mr if mr > 1e-6 else np.full(len(w_r), 1.0 / len(w_r))
            m_raw[j] = pr @ R_val
            dR = R_val - m_raw[j][None, :]
            c_raw[j] = (dR.T * pr[None, :]) @ dR
            nf_raw[j] = max(float(nj) * max(mr, 0.05), 1.0)

            # Unclipped REM-lin + Post
            p_mit = invert_ro_unclipped(p_emp, p01_hat, p10_hat)
            w_v = p_mit[valid]
            mv = float(w_v.sum())
            pv = w_v / mv if mv > 1e-6 else np.full(len(w_v), 1.0 / len(w_v))
            m_mit[j] = pv @ R_val
            w_pos = np.maximum(w_v, 0.0)
            sp = float(w_pos.sum())
            pp = w_pos / sp if sp > 1e-9 else np.full(len(w_v), 1.0 / len(w_v))
            dRm = R_val - (pp @ R_val)[None, :]
            c_mit[j] = (dRm.T * pp[None, :]) @ dRm
            nf_mit[j] = max(float(nj) * max(mv, 0.1), 1.0)

        n0 = acq._default_n0(p_dim)
        recs_mit.append(FrameRecord(A, nf_mit, m_mit, c_mit, target, n0))
        recs_raw.append(FrameRecord(A, nf_raw, m_raw, c_raw, target, n0))

    def summarize(recs):
        est = cross_fitted_gls(recs)
        eh, ef = s.energies(est.z(ch))
        _, se_h = est.linear(h_meas)
        _, ef_jk, se_f = est.jackknife(lambda zeta: s.energies(V @ zeta)[1])
        return dict(
            E_H=float(eh), dE_H_mEh=float(1e3 * (eh - eH_true)), se_H_mEh=float(1e3 * se_h),
            ci95_H_mEh=float(1e3 * t_crit * se_h),
            E_F=float(ef), dE_F_mEh=float(1e3 * (ef - eF_true)),
            E_F_jk=float(ef_jk), dE_F_jk_mEh=float(1e3 * (ef_jk - eF_true)),
            se_F_mEh=float(1e3 * se_f), ci95_F_mEh=float(1e3 * t_crit * se_f),
        )

    return dict(
        B_used=int(sum(n_use)),
        n_per_frame=[int(x) for x in n_use],
        mean_raw_survival=float(np.mean(surv_raw_list)),
        mean_rem_survival=float(np.mean(surv_mit_list)),
        raw_post=summarize(recs_raw),
        rem_lin_post=summarize(recs_mit),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=HW_DIR / "manifest_n2_8q.json")
    parser.add_argument("--status-only", action="store_true")
    args = parser.parse_args()

    meta = json.loads(args.manifest.read_text(encoding="utf-8"))
    qids = meta["all_query_ids"]
    phys_qubits = meta["phys_qubits"]

    key = resolve_login_key()
    p = TianYanPlatform(login_key=key, machine_name=meta["machine"])

    # Non-blocking single status query via TianYanPlatform raw endpoint
    res = p._send_request(path=p.QUERY_EXP_PATH, data={"query_ids": qids}, method="POST")
    lst = res.get("data", {}).get("experimentResultModelList", [])
    by_id = {str(item.get("experimentTaskId", item.get("queryId", ""))): item for item in lst}
    n_with_shots = 0
    status_counts: dict[str, int] = {}
    failed_msgs: list[str] = []
    for q in qids:
        it = by_id.get(str(q))
        if not it:
            status_counts["pending"] = status_counts.get("pending", 0) + 1
            continue
        st = str(it.get("runStatus", it.get("status", "unknown")))
        status_counts[st] = status_counts.get(st, 0) + 1
        if extract_shot_indices(it, phys_qubits) is not None:
            n_with_shots += 1
        elif st == "3":
            failed_msgs.append(f"{q}: {it.get('msg', 'failed')}")
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Tianyan-176 status: {len(lst)}/{len(qids)} returned, "
          f"{n_with_shots}/{len(qids)} have raw shot data | statuses={status_counts}")
    if failed_msgs:
        print("  FAILED TASKS:", failed_msgs[:5])

    if args.status_only or n_with_shots < len(qids):
        if n_with_shots < len(qids):
            print("Still queued/running on tianyan176. Re-run this script later (0 shots consumed).")
        return

    # Save raw results immediately so we NEVER have to re-query!
    raw_path = HW_DIR / "raw_results_n2_8q.json"
    raw_path.write_text(json.dumps(lst, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved raw shot results ({len(lst)} tasks) to {raw_path}")

    # Parse all 28 shot arrays
    circ_by_name = {c["name"]: c for c in meta["circuits"]}
    shots_by_name = {}
    for c in meta["circuits"]:
        it = by_id[str(c["query_id"])]
        arr = extract_shot_indices(it, phys_qubits)
        assert arr is not None, f"Missing shots for {c['name']}"
        shots_by_name[c["name"]] = arr

    # Live asymmetric per-qubit readout calibration from cal_00000000 and cal_11111111!
    s0 = shots_by_name["cal_00000000"]
    s1 = shots_by_name["cal_11111111"]
    p01_hat = [float(np.mean((s0 >> (7 - q)) & 1)) for q in range(8)]
    p10_hat = [float(np.mean(1 - ((s1 >> (7 - q)) & 1))) for q in range(8)]
    print("\n=== Live Empirical Readout Calibration (6,000 shots each) ===")
    for q, pq in enumerate(phys_qubits):
        print(f"  logical {q} ({pq}): p(1|0)={100*p01_hat[q]:.2f}%, p(0|1)={100*p10_hat[q]:.2f}%")

    # Rebuild exact molecular system
    tads_sys.PRESETS["n2_18_44"] = ("N 0 0 -0.90; N 0 0 0.90", "cc-pvdz", "D2h", 4, 4, None)
    s = tads_sys.build_system("n2_18_44")
    order = meta["chain_order"]
    valid, Y = precompute_pair_matrix_for_order(order)
    K = int(meta["K"])
    eH_true, eF_true = float(meta["eH_true"]), float(meta["eF_true"])

    # Assemble frames & shot arrays for each arm
    def get_arm(arm_name: str):
        frames, s_arrs = [], []
        for k in range(K):
            if arm_name != "Balanced_BW" and k == 0:
                c = circ_by_name["shared_identity"]
            else:
                c = circ_by_name[f"{arm_name}_f{k:02d}"]
            Ua = np.asarray(c["Ua"], dtype=float)
            frames.append(Frame(Ua, Ua, True))
            s_arrs.append(shots_by_name[c["name"]])
        return frames, s_arrs

    results = dict(
        machine=meta["machine"],
        calibration_time=meta.get("calibration_time"),
        phys_qubits=phys_qubits,
        eH_true=eH_true,
        eF_true=eF_true,
        live_p01=p01_hat,
        live_p10=p10_hat,
        arms={},
    )

    # 1. Matched equal-shot comparison at B = 27,000 (3,000 shots/frame x 9 frames) across ALL 3 arms!
    bw_w = np.asarray(meta["bw_weights"], dtype=float)
    eq_w = np.full(K, 1.0 / K)
    for arm_name in ("Balanced_BW", "MatchedK_RandHaar", "MatchedK_RandBW"):
        frames, s_arrs = get_arm(arm_name)
        n_use = [min(3000, len(a)) for a in s_arrs]
        out = analyze_arm_from_shots(s, frames, eq_w, s_arrs, n_use, p01_hat, p10_hat, valid, Y, eH_true, eF_true)
        results["arms"][f"{arm_name}_eq27k"] = out

    # 2. Exact optimal convex weights w_k^* for Balanced_BW at B = 12,500 (uses full 6,000 shots on f00!)
    frames_bw, s_arrs_bw = get_arm("Balanced_BW")
    B_opt = int(min(len(a) / w for a, w in zip(s_arrs_bw, bw_w)))
    n_opt = [max(5, int(round(w * B_opt))) for w in bw_w]
    results["arms"][f"Balanced_BW_opt{B_opt}"] = analyze_arm_from_shots(
        s, frames_bw, bw_w, s_arrs_bw, n_opt, p01_hat, p10_hat, valid, Y, eH_true, eF_true
    )

    # 3. Also evaluate Balanced_BW using ALL collected 30,000 shots (6,000 on f00 + 8 x 3,000)
    n_all = [len(a) for a in s_arrs_bw]
    results["arms"]["Balanced_BW_all30k"] = analyze_arm_from_shots(
        s, frames_bw, np.array(n_all) / sum(n_all), s_arrs_bw, n_all, p01_hat, p10_hat, valid, Y, eH_true, eF_true
    )

    out_path = HW_DIR / "analysis_tianyan176_n2_8q.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== REAL TIANYAN-176 8-QUBIT N2 RESULTS (saved to {out_path}) ===")
    for k, v in results["arms"].items():
        rm = v["rem_lin_post"]
        rr = v["raw_post"]
        print(
            f"  {k:22s} | B={v['B_used']:5d} | surv(raw/REM)={100*v['mean_raw_survival']:4.1f}%/{100*v['mean_rem_survival']:4.1f}% | "
            f"Raw dE_F={rr['dE_F_mEh']:+6.2f} | "
            f"REM+Post: dE_H={rm['dE_H_mEh']:+6.2f}±{rm['se_H_mEh']:.2f} mEh, "
            f"dE_F={rm['dE_F_mEh']:+6.2f}±{rm['se_F_mEh']:.2f} mEh (jk {rm['dE_F_jk_mEh']:+6.2f})"
        )


if __name__ == "__main__":
    main()
