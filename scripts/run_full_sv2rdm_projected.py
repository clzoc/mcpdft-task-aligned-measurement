#!/usr/bin/env python3
"""Compute the complete column-space-projected sv2RDM benchmark (Avdic & Mazziotti
PRL 2024; Chem. Sci. 2026; K=30 random Haar O(8) circuits, D,Q,G nuclear-norm SDP,
lambda=1, mu=0, MOSEK 1e-8) across:
  - Equilibrium C2 (1.25 A, cc-pVTZ): budgets [12k, 30k, 60k, 120k, 240k] x 8 streams
  - Equilibrium CO (1.128 A, cc-pVDZ): budgets [12k, 30k, 60k, 120k, 240k] x 8 streams
  - 11-point N2 dissociation scan (0.80..2.50 A, 120k shots) x 8 streams

Reuses all 24 verified 120k solves already cached in data/sv2rdm_leftnull_cache/,
computes all remaining 144 solves in parallel (4 workers x 4 MOSEK threads = 16 cores),
backs up the raw unmodified JSON, and updates data/results_literature_fcs_sv2rdm.json
(preserving unmodified baselines under sv2RDM_raw).
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import concurrent.futures as cf
from dataclasses import replace
import json
import math
import multiprocessing as mp
import shutil
import sys
import time
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR.parent / "data"
OLD_CACHE = DATA_DIR / "sv2rdm_leftnull_cache"
FULL_CACHE = DATA_DIR / "sv2rdm_leftnull_full_cache"
FULL_CACHE.mkdir(parents=True, exist_ok=True)

R1_VERIF = Path(__file__).resolve().parent.parent / "r2_support"
LAMMU = Path(__file__).resolve().parent.parent / "analysis" / "guard15_lammu"
ORIG_BANDS = Path(__file__).resolve().parent.parent / "analysis" / "original_bands"
V2_ROOT = Path(__file__).resolve().parent.parent

sys.path[:0] = [str(SCRIPT_DIR), str(R1_VERIF), str(LAMMU), str(ORIG_BANDS), str(V2_ROOT)]

BUDGETS = [12000, 30000, 60000, 120000, 240000]
N2_BONDS = [0.80, 0.90, 1.00, 1.10, 1.25, 1.45, 1.60, 1.80, 2.00, 2.20, 2.50]
N_STREAMS = 8
LIT_JSON = DATA_DIR / "results_literature_fcs_sv2rdm.json"
RAW_BACKUP_JSON = DATA_DIR / "results_literature_fcs_sv2rdm_raw_backup.json"


def _seed_existing_120k_cache() -> int:
    """Copy the 24 already-verified 120k projected solves into FULL_CACHE."""
    copied = 0
    mapping = [("c2", "c2"), ("co", "co"), ("n2", "n2_r110")]
    for old_mol, new_tag in mapping:
        for s_id in range(N_STREAMS):
            src = OLD_CACHE / f"{old_mol}_proj_r{s_id}.json"
            dst = FULL_CACHE / f"{new_tag}_b120000_r{s_id}.json"
            if src.exists() and not dst.exists():
                rec = json.loads(src.read_text())
                out = {
                    "tag": new_tag,
                    "budget": 120000,
                    "stream": int(s_id),
                    "h_err": float(rec["h_err"]),
                    "f_err": float(rec["f_err"]),
                    "c_err": float(rec["c_err"]),
                    "ot_err": float(rec["ot_err"]),
                    "d2_err": float(rec["d2_err"]),
                    "gamma_err": float(rec["gamma_err"]),
                    "tr_E": float(rec["tr_E"]),
                    "seconds": float(rec["seconds"]),
                }
                dst.write_text(json.dumps(out, indent=2) + "\n")
                copied += 1
    return copied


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


def _worker_equilibrium(mol: str, streams: list[int], threads: int = 4) -> str:
    pending = [
        (s_id, B)
        for s_id in streams
        for B in BUDGETS
        if not (FULL_CACHE / f"{mol}_b{B}_r{s_id}.json").exists()
    ]
    if not pending:
        return f"[{mol.upper()} {streams}] all cached"

    t0 = time.perf_counter()
    from merit_solver import MeritSolver
    from subset_measurements import selected_raw

    if mol == "c2":
        import gl15 as g
        import co_weak_parts as co
        d, c = g.context(g.C2_LIT)
        g.c108.install_uniform_family(c, co.real_frames())
        g.da.band.SOLVE_BAND = g.da.band.band_solver(True)
    else:
        import sdp_controls as sc_mod
        eng = sc_mod.load_equilibrium()
        d, c = eng.context("co_eq")

    K = len(c.blocks)
    indices = np.arange(K, dtype=int)
    max_per_frame = max(BUDGETS) // K
    y0_all, y_exact, U_col, rank = _compute_projector(c)

    proj_map = {}
    frac_list = []
    raw_ref_obj = None
    for s_id in streams:
        data = d.r.j._sample_outcomes(c.oracle, d.production_seed(s_id), np.full(K, max_per_frame, dtype=int))
        for B in BUDGETS:
            raw_obj = selected_raw(d, c, data, np.full(K, B // K, dtype=int), indices)
            if raw_ref_obj is None:
                raw_ref_obj = raw_obj
            y_raw = np.asarray(raw_obj.values, dtype=float).copy()
            y_proj = y0_all + U_col @ (U_col.T @ (y_raw - y0_all))
            proj_map[(s_id, B)] = y_proj
            eps = y_raw - y_exact
            eps_perp = eps - U_col @ (U_col.T @ eps)
            frac_list.append(float(np.sum(eps_perp ** 2) / max(np.sum(eps ** 2), 1e-30)))
        del data

    pending_keys = sorted(pending)
    origin = proj_map[pending_keys[0]]
    if len(pending_keys) > 1:
        dirs = np.column_stack([proj_map[k] - origin for k in pending_keys[1:]])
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
        f"[{mol.upper()} {streams}] MeritSolver built in {time.perf_counter()-t0:.1f}s | "
        f"pending={len(pending)}, rank={rank}, null_frac={100*np.mean(frac_list):.1f}%",
        flush=True,
    )

    for s_id, B in pending:
        ts = time.perf_counter()
        res = solver.solve(proj_map[(s_id, B)], 1.0, 0.0)
        dt = time.perf_counter() - ts
        sc = d.r.score(c, res)
        rec = {
            "tag": mol,
            "budget": int(B),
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
        tmp = FULL_CACHE / f"{mol}_b{B}_r{s_id}.json.tmp"
        dst = FULL_CACHE / f"{mol}_b{B}_r{s_id}.json"
        tmp.write_text(json.dumps(rec, indent=2) + "\n")
        tmp.replace(dst)
        print(
            f"  [{mol.upper()} B={B:6d} r{s_id}] {dt:5.1f}s | "
            f"dH={rec['h_err']:+6.2f}, dF={rec['f_err']:+6.2f}, TrE={rec['tr_E']:.3f}",
            flush=True,
        )
    return f"[{mol.upper()} {streams}] solved {len(pending)} in {time.perf_counter()-t0:.1f}s"


def _worker_n2_geom(tag: str, threads: int = 4) -> str:
    B = 120000
    pending = [
        s_id for s_id in range(N_STREAMS)
        if not (FULL_CACHE / f"{tag}_b{B}_r{s_id}.json").exists()
    ]
    if not pending:
        return f"[{tag}] all cached"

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

    proj_vecs = []
    frac_list = []
    raw_ref_obj = None
    for s_id in range(N_STREAMS):
        data = d.r.j._sample_outcomes(c.oracle, d.production_seed(s_id), counts)
        raw_obj = selected_raw(d, c, data, counts, indices)
        if raw_ref_obj is None:
            raw_ref_obj = raw_obj
        y_raw = np.asarray(raw_obj.values, dtype=float).copy()
        y_proj = y0_all + U_col @ (U_col.T @ (y_raw - y0_all))
        proj_vecs.append(y_proj)
        eps = y_raw - y_exact
        eps_perp = eps - U_col @ (U_col.T @ eps)
        frac_list.append(float(np.sum(eps_perp ** 2) / max(np.sum(eps ** 2), 1e-30)))
        del data

    origin = proj_vecs[0]
    dirs = np.column_stack([v - origin for v in proj_vecs[1:]])
    q_dirs, _ = np.linalg.qr(dirs, mode="reduced")
    proj_ref_obj = replace(
        raw_ref_obj,
        values=origin.copy(),
        lower_bounds=origin.copy(),
        upper_bounds=origin.copy(),
    )
    solver = MeritSolver(d, c, proj_ref_obj, q_dirs, threads=threads)
    print(
        f"[{tag}] MeritSolver built in {time.perf_counter()-t0:.1f}s | "
        f"pending={len(pending)}, rank={rank}, null_frac={100*np.mean(frac_list):.1f}%",
        flush=True,
    )

    for s_id in pending:
        ts = time.perf_counter()
        res = solver.solve(proj_vecs[s_id], 1.0, 0.0)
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
        print(
            f"  [{tag} r{s_id}] {dt:5.1f}s | "
            f"dH={rec['h_err']:+6.2f}, dF={rec['f_err']:+6.2f}, TrE={rec['tr_E']:.3f}",
            flush=True,
        )
    return f"[{tag}] solved {len(pending)} in {time.perf_counter()-t0:.1f}s"


def boot_rmse_ci(errs: np.ndarray, seed: int = 20261212, n_boot: int = 10000) -> list[float]:
    arr = np.asarray(errs, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    vals = np.sqrt(np.mean(arr[idx] ** 2, axis=1))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def summarize_errs(errs: np.ndarray, seed: int = 20261212) -> dict:
    arr = np.asarray(errs, dtype=float)
    return {
        "rmse": float(np.sqrt(np.mean(arr ** 2))),
        "bias": float(np.mean(arr)),
        "bias_se": float(np.std(arr, ddof=1) / math.sqrt(len(arr))),
        "ci95": boot_rmse_ci(arr, seed=seed),
        "streams": [float(x) for x in arr],
    }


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


def aggregate_and_update_json() -> None:
    if not RAW_BACKUP_JSON.exists():
        shutil.copy2(LIT_JSON, RAW_BACKUP_JSON)
    lit = json.loads(LIT_JSON.read_text())

    # Preserve unmodified raw sv2RDM before updating sv2RDM to column-space-projected
    for mol in ("c2", "co"):
        if "sv2RDM_raw" not in lit["equilibrium"][mol]:
            lit["equilibrium"][mol]["sv2RDM_raw"] = lit["equilibrium"][mol]["sv2RDM"]
        by_b = {}
        for B in BUDGETS:
            rows = [json.loads((FULL_CACHE / f"{mol}_b{B}_r{s}.json").read_text()) for s in range(N_STREAMS)]
            base_seed = 4100 if mol == "c2" else 4200
            by_b[str(B)] = {
                "H": summarize_errs(np.array([r["h_err"] for r in rows]), seed=base_seed + B + 1),
                "F": summarize_errs(np.array([r["f_err"] for r in rows]), seed=base_seed + B + 2),
                "C": summarize_errs(np.array([r["c_err"] for r in rows]), seed=base_seed + B + 3),
                "ot": summarize_errs(np.array([r["ot_err"] for r in rows]), seed=base_seed + B + 4),
                "d2_rmse": float(np.sqrt(np.mean([r["d2_err"] ** 2 for r in rows]))),
                "tr_E_mean": float(np.mean([r["tr_E"] for r in rows])),
                "mean_seconds": float(np.mean([r["seconds"] for r in rows])),
            }
        lit["equilibrium"][mol]["sv2RDM"] = {
            "n_streams": N_STREAMS,
            "K": 30,
            "lambda": 1.0,
            "column_space_projected": True,
            "by_budget": by_b,
        }

    if "sv2RDM_raw" not in lit["n2_scan_120k"]:
        lit["n2_scan_120k"]["sv2RDM_raw"] = lit["n2_scan_120k"]["sv2RDM"]
    geoms = {}
    secs_all = []
    tr_all = []
    for bond in N2_BONDS:
        tag = f"n2_r{int(round(bond * 100)):03d}"
        rows = [json.loads((FULL_CACHE / f"{tag}_b120000_r{s}.json").read_text()) for s in range(N_STREAMS)]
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
    lit["metadata"]["sv2RDM_projection"] = (
        "Orthogonal column-space projection y_proj = y0 + U_col U_col^T (y_raw - y0) "
        "applied prior to identical D,Q,G nuclear-norm SDP (lambda=1, mu=0); "
        "unprojected raw baselines archived under sv2RDM_raw."
    )
    LIT_JSON.write_text(json.dumps(lit, indent=2) + "\n")

    print("\n================ COMPLETE PROJECTED sv2RDM SUMMARY ================", flush=True)
    for mol in ("c2", "co"):
        print(f"\n[{mol.upper()} Equilibrium (RMSE / bias mEh)]")
        for B in BUDGETS:
            sb = lit["equilibrium"][mol]["sv2RDM"]["by_budget"][str(B)]
            fb = lit["equilibrium"][mol]["FCS"]["by_budget"][str(B)]
            print(
                f"  B={B:6d}: sv2RDM H={sb['H']['rmse']:5.2f} ({sb['H']['bias']:+5.2f}) "
                f"F={sb['F']['rmse']:5.2f} ({sb['F']['bias']:+5.2f}) TrE={sb['tr_E_mean']:.3f} {sb['mean_seconds']:.1f}s | "
                f"FCS H={fb['H']['rmse']:5.2f} F={fb['F']['rmse']:5.2f}"
            )
    sm = lit["n2_scan_120k"]["sv2RDM"]["summary"]
    fm = lit["n2_scan_120k"]["FCS"]["summary"]
    print("\n[11-Point N2 Scan @ 120k (RMSE mEh)]")
    for b in N2_BONDS:
        tag = f"n2_r{int(round(b * 100)):03d}"
        g = geoms[tag]
        gf = lit["n2_scan_120k"]["FCS"]["geometries"][tag]
        print(f"  R={b:.2f} A: sv2RDM H={g['h_rmse']:5.2f} ({g['h_bias']:+5.2f}) F={g['f_rmse']:5.2f} ({g['f_bias']:+5.2f}) | FCS F={gf['f_rmse']:5.2f}")
    print(
        f"  POOLED : sv2RDM H={sm['pooled_H_rmse']:.2f} F={sm['pooled_F_rmse']:.2f} "
        f"(max F={sm['max_F_rmse']:.2f}) relF={sm['pooled_rel_F_rmse']:.2f} "
        f"DeF={sm['De_F_rmse']:.2f} NPE_F={sm['npe_F_mean']:.2f} ({sm['mean_seconds']:.1f}s/solve)"
    )
    print(
        f"  FCS    : H={fm['pooled_H_rmse']:.2f} F={fm['pooled_F_rmse']:.2f} "
        f"(max F={fm['max_F_rmse']:.2f}) relF={fm['pooled_rel_F_rmse']:.2f} "
        f"DeF={fm['De_F_rmse']:.2f} NPE_F={fm['npe_F_mean']:.2f}"
    )


def _run_task(task):
    kind, target, streams = task
    if kind == "eq":
        return _worker_equilibrium(target, streams, 5)
    return _worker_n2_geom(target, 5)


def main():
    t0 = time.perf_counter()
    copied = _seed_existing_120k_cache()
    print(f"Seeded {copied} verified 120k solves into {FULL_CACHE}", flush=True)

    tasks = [
        ("eq", "c2", [0, 1]),
        ("eq", "c2", [2, 3]),
        ("eq", "c2", [4, 5]),
        ("eq", "c2", [6, 7]),
        ("eq", "co", [0, 1]),
        ("eq", "co", [2, 3]),
        ("eq", "co", [4, 5]),
        ("eq", "co", [6, 7]),
    ] + [
        ("n2", f"n2_r{int(round(b * 100)):03d}", None)
        for b in N2_BONDS if abs(b - 1.10) > 1e-6
    ]

    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=3, maxtasksperchild=1) as pool:
        for res in pool.imap_unordered(_run_task, tasks):
            print("DONE ->", res, flush=True)

    aggregate_and_update_json()
    print(f"\nALL 168 SOLVES COMPLETE AND AGGREGATED in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
