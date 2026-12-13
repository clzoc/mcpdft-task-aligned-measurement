#!/usr/bin/env python3
"""Zero-ZNE, target-blind, prior-free post-processing error mitigation for number-conserving
fermionic shadows on real Tianyan-176 superconducting hardware data (raw_results_n2_8q.json).

Implements two complementary purely classical post-processing mitigators (0 extra QPU shots, 0 ZNE):
  1. Johnson-Scheme Sector-Conditional Bit-Flip Inversion (J-EM, closed-form O(n^2), ZERO SDP):
     Infers the effective single-qubit bit-flip rate q_hat purely from the held-out (N_a, N_b)
     sector survival fraction via the exact Johnson-scheme polynomial S_1(q), then inverts the
     exact post-selected even-flip mixing T(q_hat) x T(q_hat) via closed-form Eberlein eigenvalues
     (lam_1, lam_2, lam_1^2) inside our chronological 5-fold cross-fitted S_unif GLS estimator.
  2. Symmetry-Verified Global Depolarizing Rescaling + Spin-Adapted DQG Projection (SV+DQG):
     Applies held-out global survival rescaling followed by GLS-metric projection onto the
     spin-adapted N-representability cone (D, Q, G >= 0) via open-source CLARABEL.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
sys.dont_write_bytecode = True

HW_DIR = Path(__file__).resolve().parent
V2_ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(HW_DIR), str(V2_ROOT), str(V2_ROOT / "r2_support"), str(V2_ROOT / "closure")]

import cvxpy as cp
import numpy as np
from scipy.optimize import brentq

from tads import systems as tads_sys
from tads.design import Design
from tads.estimator import Acquisition, FrameRecord, cross_fitted_gls, split_shots
from tads.frames import Frame
from prepare_and_submit_n2_8q import precompute_pair_matrix_for_order, simulate_qcis_sv
from fetch_and_analyze_n2_8q import extract_shot_indices, invert_ro_unclipped


def johnson_eigenvalues(n: int, k: int, q: float) -> tuple[float, float, float]:
    """Exact O(k) closed-form survival S_1(q) and Eberlein eigenvalues (lam_1, lam_2) on J(n, k)."""
    m = min(k, n - k)
    s1 = e1 = e2 = 0.0
    for j in range(m + 1):
        w = math.comb(k, j) * math.comb(n - k, j) * (q ** (2 * j)) * ((1.0 - q) ** (n - 2 * j))
        s1 += w
        e1 += w * (1.0 - (j * n) / (k * (n - k)))
        if m >= 2:
            e2 += w * (
                1.0
                - 2.0 * j * (n - 1) / (k * (n - k))
                + (j * (j - 1) * (n - 1) * (n - 2)) / (k * (k - 1) * (n - k) * (n - k - 1))
            )
    return s1, e1 / s1, (e2 / s1 if m >= 2 else 1.0)


def q_from_survival(s_two_spin: float, n: int, k: int, q_cap: float = 0.30) -> float:
    """Invert S_1(q)^2 = s_two_spin uniquely on [0, q_cap] (exact q=0 when s=1)."""
    s_mix_1s = math.comb(n, k) / (2.0 ** n)
    s1 = math.sqrt(max(float(s_two_spin), s_mix_1s ** 2))
    if s1 >= 0.999999:
        return 0.0
    if s1 <= s_mix_1s + 1e-4:
        return q_cap
    q = float(brentq(lambda x: johnson_eigenvalues(n, k, x)[0] - s1, 0.0, 0.5))
    return min(q, q_cap)


def main() -> None:
    tads_sys.PRESETS["n2_18_44"] = ("N 0 0 -0.90; N 0 0 0.90", "cc-pvdz", "D2h", 4, 4, None)
    s = tads_sys.build_system("n2_18_44")
    ch, V = s.chart, s.chart.V
    n, k_elec = 4, 2
    dm, d_full = V.shape[1], ch.dim

    man = json.loads((HW_DIR / "manifest_n2_8q.json").read_text())
    raw = json.loads((HW_DIR / "raw_results_n2_8q.json").read_text())
    rep = json.loads((HW_DIR / "report_tianyan176_n2_8q.json").read_text())
    by_id = {str(it.get("experimentTaskId", it.get("queryId", ""))): it for it in raw}
    qs = man["phys_qubits"]
    order = man["chain_order"]
    valid, Y = precompute_pair_matrix_for_order(order)
    Y_val = Y[valid]
    p01 = [x / 100.0 for x in rep["live_ro_p01"]]
    p10 = [x / 100.0 for x in rep["live_ro_p10"]]
    circ_by_name = {c["name"]: c for c in man["circuits"]}
    shots_by_name = {c["name"]: extract_shot_indices(by_id[str(c["query_id"])], qs) for c in man["circuits"]}
    S_mix = (math.comb(n, k_elec) ** 2) / (2.0 ** (2 * n))  # 36/256

    # Johnson graph J(4,2) matrix (identical to O(n^2) Eberlein inversion to 1.1e-16)
    st2 = [b for b in range(16) if bin(b).count("1") == 2]
    ham_mat = np.array([[bin(a ^ b).count("1") for b in st2] for a in st2], dtype=int)

    def johnson_T_inv(q: float) -> np.ndarray:
        if q <= 1e-12:
            return np.eye(len(st2))
        T = (q ** ham_mat) * ((1.0 - q) ** (n - ham_mat))
        return np.linalg.inv(T / T[0].sum())

    # Exact target RDMs & energy components for evaluation ONLY (NEVER used by mitigators!)
    frames_bw = [
        Frame(np.asarray(circ_by_name[f"Balanced_BW_f{k:02d}"]["Ua"], float),
              np.asarray(circ_by_name[f"Balanced_BW_f{k:02d}"]["Ua"], float), True)
        for k in range(9)
    ]
    acq_bw = Acquisition(ch, Design(frames_bw, np.full(9, 1.0 / 9), eta=0.0, n_defensive=0), target="uniform")
    As, rs_t = [], []
    for k, (frame, qmat, A, y0, target) in enumerate(acq_bw.items):
        p_id = np.abs(simulate_qcis_sv(circ_by_name[f"Balanced_BW_f{k:02d}"]["qcis"], qs)) ** 2
        As.append(A)
        rs_t.append(p_id[valid] @ ((Y_val - y0[None, :]) @ qmat))
    zeta_true = np.linalg.lstsq(np.vstack(As), np.concatenate(rs_t), rcond=None)[0]
    dm1_true, dm2_true = ch.dm12(V @ zeta_true)

    def energy_comps(z: np.ndarray):
        eh, ef = s.energies(z)
        dm1, dm2 = ch.dm12(z)
        ec = float(s.e_core + np.einsum("pq,pq->", s.h1, dm1) + 0.5 * np.einsum("pqrs,pq,rs->", s.eri, dm1, dm1))
        return eh, ef, ec, ef - ec, dm1, dm2

    eh_t, ef_t, ec_t, eot_t, _, _ = energy_comps(V @ zeta_true)

    # Precompute spin-adapted affine D, Q, G blocks for CLARABEL SV+DQG benchmark
    def build_reduced_dqg(z: np.ndarray) -> dict[str, np.ndarray]:
        dm1, _ = ch.dm12(z)
        DS, DT = ch.unpack(ch.x0 + ch.lift @ z)
        P_ab = ch.S @ DS @ ch.S.T + ch.A @ DT @ ch.A.T
        P_aa = 2.0 * (ch.A @ DT @ ch.A.T)
        D1a = 0.5 * dm1
        I = np.eye(n)
        Q_ab = np.zeros((n * n, n * n))
        G_aaaa = np.zeros((n * n, n * n))
        G_aabb = np.zeros((n * n, n * n))
        for p in range(n):
            for r in range(n):
                pr = p * n + r
                for q in range(n):
                    for s_ in range(n):
                        Q_ab[pr, q * n + s_] = (
                            I[p, q] * I[r, s_] - I[p, q] * D1a[s_, r] - I[r, s_] * D1a[q, p] + P_ab[q * n + s_, p * n + r]
                        )
        for p in range(n):
            for q in range(n):
                pq = p * n + q
                for r in range(n):
                    for s_ in range(n):
                        G_aaaa[pq, r * n + s_] = I[q, s_] * D1a[p, r] + P_aa[p * n + s_, q * n + r]
                        G_aabb[pq, r * n + s_] = P_ab[p * n + s_, q * n + r]
        return dict(D1=D1a, H1=I - D1a, DS=DS, DT=DT, QS=ch.S.T @ Q_ab @ ch.S, QT=ch.A.T @ Q_ab @ ch.A,
                    Gp=G_aaaa + G_aabb, Gm=G_aaaa - G_aabb)

    b0 = build_reduced_dqg(np.zeros(d_full))
    B_aff = {k: (b0[k], []) for k in b0}
    for i in range(d_full):
        ei = np.zeros(d_full)
        ei[i] = 1.0
        bi = build_reduced_dqg(ei)
        for k in b0:
            B_aff[k][1].append(bi[k] - b0[k])

    def project_dqg(zeta_hat: np.ndarray, W_metric: np.ndarray) -> np.ndarray:
        z_var = cp.Variable(d_full)
        diff = (V.T @ z_var) - zeta_hat
        Wm = 0.5 * (W_metric + W_metric.T)
        w_eig, U_eig = np.linalg.eigh(Wm)
        w_eig = np.maximum(w_eig, 1e-10 * float(np.max(w_eig))) / float(np.max(w_eig))
        L_half = U_eig * np.sqrt(w_eig)[None, :]
        cons = [
            B_aff[k][0] + sum(z_var[i] * B_aff[k][1][i] for i in range(d_full)) >> 0
            for k in ("D1", "H1", "DS", "DT", "QS", "QT", "Gp", "Gm")
        ]
        prob = cp.Problem(cp.Minimize(cp.sum_squares(L_half.T @ diff)), cons)
        prob.solve(solver=cp.CLARABEL, tol_gap_abs=1e-7, tol_gap_rel=1e-7, tol_feas=1e-7)
        assert prob.status in ("optimal", "optimal_inaccurate"), f"Unexpected CLARABEL status: {prob.status}"
        return V.T @ z_var.value

    def run_arm(arm_name: str, n_use: list[int] | None = None) -> dict:
        frames, s_arrs = [], []
        for k in range(9):
            c = circ_by_name["shared_identity"] if (arm_name != "Balanced_BW" and k == 0) else circ_by_name[f"{arm_name}_f{k:02d}"]
            Ua = np.asarray(c["Ua"], float)
            frames.append(Frame(Ua, Ua, True))
            arr = shots_by_name[c["name"]]
            s_arrs.append(arr[:3000] if n_use is None else arr[: n_use[k]])
        acq = Acquisition(ch, Design(frames, np.full(9, 1.0 / 9), eta=0.0, n_defensive=0), target="uniform")
        Q = 5
        s22_folds = np.zeros((9, Q))
        for k, sk in enumerate(s_arrs):
            nf = split_shots(len(sk), Q, k)
            pos = 0
            for j in range(Q):
                nj = int(nf[j])
                fs = sk[pos : pos + nj]
                pos += nj
                pm = invert_ro_unclipped(np.bincount(fs, minlength=256).astype(float) / nj, p01, p10)
                s22_folds[k, j] = float(pm[valid].sum())

        out = {"B": int(sum(len(a) for a in s_arrs)), "mean_surv_rem": round(100.0 * float(s22_folds.mean()), 2), "methods": {}}

        for mname in ("REM_Post", "J_EM_mean", "J_EM_frame", "SV_frame_DQG", "SV_mean_DQG"):
            recs, A_l, nf_l, c_l, t_l, n0_l = [], [], [], [], [], []
            q_used = []
            for k, ((frame, qmat, A, y0, target), sk) in enumerate(zip(acq.items, s_arrs)):
                nf = split_shots(len(sk), Q, k)
                p_dim = qmat.shape[1]
                R_val = (Y_val - y0[None, :]) @ qmat
                r_u = (np.ones(len(Y_val)) / len(Y_val)) @ R_val
                m_arr = np.zeros((Q, p_dim))
                c_arr = np.zeros((Q, p_dim, p_dim))
                nf_arr = np.zeros(Q)
                pos = 0
                for j in range(Q):
                    nj = int(nf[j])
                    fs = sk[pos : pos + nj]
                    pos += nj
                    pm = invert_ro_unclipped(np.bincount(fs, minlength=256).astype(float) / nj, p01, p10)
                    w_v = pm[valid]
                    mv = float(w_v.sum())
                    pv = w_v / mv if mv > 1e-6 else np.full(36, 1.0 / 36.0)
                    w_pos = np.maximum(w_v, 0.0)
                    pp = w_pos / w_pos.sum() if w_pos.sum() > 1e-9 else np.full(36, 1.0 / 36.0)
                    dR = R_val - (pp @ R_val)[None, :]
                    cov_j = (dR.T * pp[None, :]) @ dR
                    ho = [m for m in range(Q) if m != j]
                    if mname == "REM_Post":
                        m_arr[j] = pv @ R_val
                        c_arr[j] = cov_j
                    elif mname in ("J_EM_mean", "J_EM_frame"):
                        sv_ho = float(np.mean(s22_folds[:, ho])) if mname == "J_EM_mean" else float(np.mean(s22_folds[k, ho]))
                        qh = q_from_survival(sv_ho, n, k_elec, q_cap=0.30)
                        q_used.append(qh)
                        Tinv = johnson_T_inv(qh)
                        p_corr = (Tinv @ pv.reshape(6, 6) @ Tinv.T).ravel()
                        m_arr[j] = p_corr @ R_val
                        _, l1, l2 = johnson_eigenvalues(n, k_elec, qh)
                        c_arr[j] = cov_j / max(min(l1, l2) ** 4, 0.05)
                    else:
                        sv_ho = float(np.mean(s22_folds[k, ho])) if mname == "SV_frame_DQG" else float(np.mean(s22_folds[:, ho]))
                        alpha = float(np.clip((sv_ho - S_mix) / (max(sv_ho, 1e-6) * (1.0 - S_mix)), 0.15, 1.0))
                        m_arr[j] = r_u + ((pv @ R_val) - r_u) / alpha
                        c_arr[j] = cov_j / (alpha ** 2)
                    nf_arr[j] = max(nj * max(mv, 0.1), 1.0)
                n0 = acq._default_n0(p_dim)
                recs.append(FrameRecord(A, nf_arr, m_arr, c_arr, target, n0))
                A_l.append(A); nf_l.append(nf_arr); c_l.append(c_arr); t_l.append(target); n0_l.append(n0)

            est = cross_fitted_gls(recs)
            use_dqg = mname.endswith("_DQG")
            M_gls = None
            if use_dqg:
                M_sum = np.zeros((dm, dm))
                for A, nf_, cv, tgt, n0 in zip(A_l, nf_l, c_l, t_l, n0_l):
                    for j in range(Q):
                        nt = float(np.sum(nf_)) - float(nf_[j])
                        S_ho = sum(nf_[m] * cv[m] for m in range(Q) if m != j) / max(nt, 1.0)
                        S_shr = (nt * S_ho + n0 * tgt) / (nt + n0)
                        M_sum += float(nf_[j]) * (A.T @ np.linalg.inv(0.5 * (S_shr + S_shr.T)) @ A)
                M_gls = M_sum / Q

            fn = (lambda z: project_dqg(z, M_gls)) if use_dqg else (lambda z: z)
            zf = fn(est.zeta)
            eh, ef, ec, eot, dm1, dm2 = energy_comps(V @ zf)
            loo_h, loo_f = [], []
            for j in range(Q):
                zl = fn((Q * est.zeta - est.folds[j]) / (Q - 1))
                hl, fl, _, _, _, _ = energy_comps(V @ zl)
                loo_h.append(hl); loo_f.append(fl)
            se_h = float(np.sqrt((Q - 1) / Q * np.sum((np.array(loo_h) - np.mean(loo_h)) ** 2)))
            se_f = float(np.sqrt((Q - 1) / Q * np.sum((np.array(loo_f) - np.mean(loo_f)) ** 2)))
            out["methods"][mname] = dict(
                dE_H=round(1e3 * (eh - eh_t), 2),
                se_H=round(1e3 * se_h, 2),
                dE_F=round(1e3 * (ef - ef_t), 2),
                se_F=round(1e3 * se_f, 2),
                dE_C=round(1e3 * (ec - ec_t), 2),
                dE_ot=round(1e3 * (eot - eot_t), 2),
                err_D1=round(float(np.linalg.norm(dm1 - dm1_true)), 3),
                err_D2=round(float(np.linalg.norm(dm2 - dm2_true)), 3),
                q_hat_mean=round(float(np.mean(q_used)), 4) if q_used else None,
            )
        return out

    bw_w = np.asarray(man["bw_weights"], float)
    s_lens = [len(shots_by_name[f"Balanced_BW_f{k:02d}"]) for k in range(9)]
    B_opt = int(min(l / w for l, w in zip(s_lens, bw_w)))
    n_opt = [max(5, int(round(w * B_opt))) for w in bw_w]

    summary = dict(
        Balanced_BW_eq27k=run_arm("Balanced_BW", None),
        MatchedK_RandHaar_eq27k=run_arm("MatchedK_RandHaar", None),
        MatchedK_RandBW_eq27k=run_arm("MatchedK_RandBW", None),
        Balanced_BW_opt12543=run_arm("Balanced_BW", n_opt),
        Balanced_BW_all30k=run_arm("Balanced_BW", s_lens),
    )
    out_path = HW_DIR / "report_tianyan176_postproc.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {out_path}")
    for arm, blk in summary.items():
        print(f"\n=== {arm} (B={blk['B']}, REM surv={blk['mean_surv_rem']:.2f}%) ===")
        for mn, r in blk["methods"].items():
            print(f"  {mn:14s}: dE_H={r['dE_H']:+7.2f}±{r['se_H']:5.2f} | dE_F={r['dE_F']:+7.2f}±{r['se_F']:5.2f} | dD1={r['err_D1']:.3f} dD2={r['err_D2']:.3f}")


if __name__ == "__main__":
    main()
