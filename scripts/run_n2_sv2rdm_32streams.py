#!/usr/bin/env python3
"""Extend the column-space-projected sv2RDM 11-point N2 dissociation scan (120,000 shots,
K=30 random Haar O(8) circuits, D,Q,G nuclear-norm SDP, lambda=1, mu=0, MOSEK 1e-8)
from 8 streams (0..7, already cached) to 32 streams (0..31), adding 264 solves.

Uses the exact same seeding (d.production_seed(s_id)), column-space projection,
and 8-stream MeritSolver chunks (7 basis directions per chunk) as run_full_sv2rdm_projected.py,
with 3 spawn workers x 5 MOSEK threads and maxtasksperchild=1 for guaranteed OOM safety.
Saves every solve atomically into data/sv2rdm_leftnull_full_cache/ (resume-safe) and,
once all 352 solves exist, updates only n2_scan_120k.sv2RDM in results_literature_fcs_sv2rdm.json.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

from dataclasses import replace
import json
import multiprocessing as mp
import shutil
import sys
import time
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR.parent / "data"
FULL_CACHE = DATA_DIR / "sv2rdm_leftnull_full_cache"
FULL_CACHE.mkdir(parents=True, exist_ok=True)

R1_VERIF = Path(__file__).resolve().parent.parent / "r2_support"
LAMMU = Path(__file__).resolve().parent.parent / "analysis" / "guard15_lammu"
ORIG_BANDS = Path(__file__).resolve().parent.parent / "analysis" / "original_bands"
V2_ROOT = Path(__file__).resolve().parent.parent

sys.path[:0] = [str(SCRIPT_DIR), str(R1_VERIF), str(LAMMU), str(ORIG_BANDS), str(V2_ROOT)]

N2_BONDS = [0.80, 0.90, 1.00, 1.10, 1.25, 1.45, 1.60, 1.80, 2.00, 2.20, 2.50]
N_STREAMS = 32
B = 120000
LIT_JSON = DATA_DIR / "results_literature_fcs_sv2rdm.json"
BACKUP_8STR_JSON = DATA_DIR / "results_literature_fcs_sv2rdm_8str_backup.json"


def _compute_projector(c):
    B_all = np.vstack([np.asarray(b @ c.lift, dtype=float) for b in c.blocks])
    y0_all = np.concatenate([np.asarray(b @ c.theta0, dtype=float).ravel() for b in c.blocks])
    y_exact = np.concatenate([np.asarray(y, dtype=float).ravel() for y in c.exact_y])
    U, svals, _ = np.linalg.svd(B_all, full_matrices=False)
    rank = int(np.sum(svals > svals[0] * 1e-8))
    U_col = U[:, :rank]
    res_ex = float(np.linalg.norm((y_exact - y0_all) - U_col @ (U_col.T @ (y_exact - y0_all))))
    assert res_ex < 1e-6, f"exact_y not in col(B): {res_ex}"
    return y0_all, y_exact, U_col, rank


def _worker_n2_chunk(task: tuple[str, list[int], int]) -> str:
    tag, streams, threads = task
    pending = [
        s_id for s_id in streams
        if not (FULL_CACHE / f"{tag}_b{B}_r{s_id}.json").exists()
    ]
    if not pending:
        return f"[{tag} {streams[0]}..{streams[-1]}] all cached"

    t0 = time.perf_counter()
    import sdp_controls as sc_mod
    from merit_solver import MeritSolver
    from subset_measurements import selected_raw

    if tag == "n2_r110":
        eng = sc_mod.load_equilibrium()
        d, c = eng.context("n2")
    else:
        scan_mod = sc_mod.load_scan()
        d, c = scan_mod.context(tag)

    K = len(c.blocks)
    indices = np.arange(K, dtype=int)
    counts = np.full(K, B // K, dtype=int)
    y0_all, y_exact, U_col, rank = _compute_projector(c)

    proj_map = {}
    frac_list = []
    raw_ref_obj = None
    for s_id in pending:
        data = d.r.j._sample_outcomes(c.oracle, d.production_seed(s_id), counts)
        raw_obj = selected_raw(d, c, data, counts, indices)
        if raw_ref_obj is None:
            raw_ref_obj = raw_obj
        y_raw = np.asarray(raw_obj.values, dtype=float).copy()
        y_proj = y0_all + U_col @ (U_col.T @ (y_raw - y0_all))
        proj_map[s_id] = y_proj
        eps = y_raw - y_exact
        eps_perp = eps - U_col @ (U_col.T @ eps)
        frac_list.append(float(np.sum(eps_perp ** 2) / max(np.sum(eps ** 2), 1e-30)))
        del data

    origin = proj_map[pending[0]]
    if len(pending) > 1:
        dirs = np.column_stack([proj_map[s] - origin for s in pending[1:]])
        q_dirs, _ = np.linalg.qr(dirs, mode="reduced")
    else:
        q_dirs = np.zeros((len(origin), 1))
        q_dirs[0, 0] = 1.0

    proj_ref_obj = replace(
        raw_ref_obj,
        values=origin.copy(),
        lower_bounds=origin.copy(),
        upper_bounds=origin.copy(),
    )
    solver = MeritSolver(d, c, proj_ref_obj, q_dirs, threads=threads)
    print(
        f"[{tag} r{pending[0]}..r{pending[-1]}] MeritSolver built in {time.perf_counter()-t0:.1f}s | "
        f"pending={len(pending)}, rank={rank}, null_frac={100*np.mean(frac_list):.1f}%",
        flush=True,
    )

    for s_id in pending:
        ts = time.perf_counter()
        res = solver.solve(proj_map[s_id], 1.0, 0.0)
        dt = time.perf_counter() - ts
        sc = d.r.score(c, res)
        rec = {
            "tag": tag,
            "budget": B,
            "stream": int(s_id),
            "h_err": float(sc["h_error_meh"]),
            "f_err": float(sc["f_error_meh"]),
            "c_err": float(sc["f_non_ontop_meh"]),
            "ot_err": float(sc["f_on_top_meh"]),
            "d2_err": float(sc["d2_error"]),
            "gamma_err": float(sc["gamma_error"]),
            "tr_E": float(res.shadow_error_trace),
            "seconds": float(dt),
        }
        tmp = FULL_CACHE / f"{tag}_b{B}_r{s_id}.json.tmp"
        dst = FULL_CACHE / f"{tag}_b{B}_r{s_id}.json"
        tmp.write_text(json.dumps(rec, indent=2) + "\n")
        tmp.replace(dst)
        done_now = len(list(FULL_CACHE.glob(f"n2_r*_b{B}_r*.json")))
        print(
            f"  [{tag} r{s_id:02d}] {dt:5.1f}s | "
            f"dH={rec['h_err']:+6.2f}, dF={rec['f_err']:+6.2f}, TrE={rec['tr_E']:.3f} | "
            f"total_n2={done_now}/352",
            flush=True,
        )
    return f"[{tag} r{streams[0]}..r{streams[-1]}] solved {len(pending)} in {time.perf_counter()-t0:.1f}s"


def summarize_pes_arm(geoms_dict: dict, bonds: list[float]) -> dict:
    tags = [f"n2_r{int(round(b * 100)):03d}" for b in bonds]
    n_s = len(geoms_dict[tags[0]]["f_streams"])
    H_mat = np.array([geoms_dict[t]["h_streams"] for t in tags], dtype=float)
    F_mat = np.array([geoms_dict[t]["f_streams"] for t in tags], dtype=float)
    i_ref = int(np.argmin(np.abs(np.array(bonds) - 1.10)))
    i_250 = int(np.argmin(np.abs(np.array(bonds) - 2.50)))
    dH_rel = H_mat - H_mat[i_ref : i_ref + 1, :]
    dF_rel = F_mat - F_mat[i_ref : i_ref + 1, :]
    rel_per_R = {}
    for k, b in enumerate(bonds):
        if k == i_ref:
            continue
        rel_per_R[f"{b:.2f}"] = {
            "H_rel_rmse": float(np.sqrt(np.mean(dH_rel[k] ** 2))),
            "F_rel_rmse": float(np.sqrt(np.mean(dF_rel[k] ** 2))),
        }
    mask_ne = np.arange(len(bonds)) != i_ref
    npe_H = np.max(dH_rel, axis=0) - np.min(dH_rel, axis=0)
    npe_F = np.max(dF_rel, axis=0) - np.min(dF_rel, axis=0)
    return {
        "n_streams": n_s,
        "pooled_H_rmse": float(np.sqrt(np.mean(H_mat ** 2))),
        "pooled_F_rmse": float(np.sqrt(np.mean(F_mat ** 2))),
        "max_H_rmse": float(np.max(np.sqrt(np.mean(H_mat ** 2, axis=1)))),
        "max_F_rmse": float(np.max(np.sqrt(np.mean(F_mat ** 2, axis=1)))),
        "pooled_rel_H_rmse": float(np.sqrt(np.mean(dH_rel[mask_ne] ** 2))),
        "pooled_rel_F_rmse": float(np.sqrt(np.mean(dF_rel[mask_ne] ** 2))),
        "De_H_rmse": float(np.sqrt(np.mean(dH_rel[i_250] ** 2))),
        "De_F_rmse": float(np.sqrt(np.mean(dF_rel[i_250] ** 2))),
        "npe_H_mean": float(np.mean(npe_H)),
        "npe_F_mean": float(np.mean(npe_F)),
        "npe_H_streams": [float(x) for x in npe_H],
        "npe_F_streams": [float(x) for x in npe_F],
        "rel_per_R": rel_per_R,
    }


def aggregate_n2_32streams() -> None:
    if not BACKUP_8STR_JSON.exists():
        shutil.copy2(LIT_JSON, BACKUP_8STR_JSON)
    lit = json.loads(LIT_JSON.read_text())

    geoms = {}
    secs_all = []
    tr_all = []
    for bond in N2_BONDS:
        tag = f"n2_r{int(round(bond * 100)):03d}"
        rows = [
            json.loads((FULL_CACHE / f"{tag}_b{B}_r{s}.json").read_text())
            for s in range(N_STREAMS)
        ]
        hs = [r["h_err"] for r in rows]
        fs = [r["f_err"] for r in rows]
        secs_all.extend([r["seconds"] for r in rows])
        tr_all.extend([r["tr_E"] for r in rows])
        geoms[tag] = {
            "h_rmse": float(np.sqrt(np.mean(np.square(hs)))),
            "f_rmse": float(np.sqrt(np.mean(np.square(fs)))),
            "h_bias": float(np.mean(hs)),
            "f_bias": float(np.mean(fs)),
            "tr_E_mean": float(np.mean([r["tr_E"] for r in rows])),
            "h_streams": [float(x) for x in hs],
            "f_streams": [float(x) for x in fs],
        }
    summary = summarize_pes_arm(geoms, N2_BONDS)
    summary["mean_seconds"] = float(np.mean(secs_all))
    summary["tr_E_mean"] = float(np.mean(tr_all))
    lit["n2_scan_120k"]["sv2RDM"] = {
        "K": 30,
        "lambda": 1.0,
        "column_space_projected": True,
        "geometries": geoms,
        "summary": summary,
    }
    tmp = LIT_JSON.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(lit, indent=2) + "\n")
    tmp.replace(LIT_JSON)

    print("\n================ 32-STREAM N2 sv2RDM SUMMARY ================", flush=True)
    for bond in N2_BONDS:
        tag = f"n2_r{int(round(bond * 100)):03d}"
        g = geoms[tag]
        print(
            f"  R={bond:.2f} A: H={g['h_rmse']:5.2f} ({g['h_bias']:+5.2f}) "
            f"F={g['f_rmse']:5.2f} ({g['f_bias']:+5.2f}) TrE={g['tr_E_mean']:.3f}"
        )
    sm = summary
    print(
        f"  POOLED (32 str): H={sm['pooled_H_rmse']:.2f} F={sm['pooled_F_rmse']:.2f} "
        f"| max H/F={sm['max_H_rmse']:.2f}/{sm['max_F_rmse']:.2f} "
        f"| rel H/F={sm['pooled_rel_H_rmse']:.2f}/{sm['pooled_rel_F_rmse']:.2f} "
        f"| De H/F={sm['De_H_rmse']:.2f}/{sm['De_F_rmse']:.2f} "
        f"| NPE H/F={sm['npe_H_mean']:.2f}/{sm['npe_F_mean']:.2f} "
        f"| median NPE_F={float(np.median(sm['npe_F_streams'])):.2f} "
        f"| mean_s={sm['mean_seconds']:.1f}s",
        flush=True,
    )


def main():
    t0 = time.perf_counter()
    existing = len(list(FULL_CACHE.glob(f"n2_r*_b{B}_r*.json")))
    print(f"Starting 32-stream N2 sv2RDM extension | existing cache: {existing}/352", flush=True)

    # 3 chunks of 8 streams per geometry (8..15, 16..23, 24..31), plus 0..7 safety check
    # 3 workers x 4 MOSEK threads = 12 cores (leaving 4 cores free on 16-core host)
    chunks = [list(range(0, 8)), list(range(8, 16)), list(range(16, 24)), list(range(24, 32))]
    tasks = [
        (f"n2_r{int(round(b * 100)):03d}", ch, 4)
        for ch in chunks
        for b in N2_BONDS
    ]

    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=3, maxtasksperchild=1) as pool:
        for res in pool.imap_unordered(_worker_n2_chunk, tasks):
            print("DONE ->", res, flush=True)

    aggregate_n2_32streams()
    print(f"\nALL 352 N2 sv2RDM SOLVES COMPLETE in {(time.perf_counter()-t0)/60.0:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
