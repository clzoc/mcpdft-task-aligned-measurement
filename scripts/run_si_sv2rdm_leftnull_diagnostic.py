#!/usr/bin/env python3
"""SI Diagnostic: Effect of orthogonal left-nullspace projection on published
sv2RDM (Avdic & Mazziotti PRL 2024; Chem. Sci. 2026) under independent
finite-shot bitstrings (B = 120,000, K = 30 random Haar O(8) circuits, 8 streams).

Tests C2 (1.25 A, cc-pVTZ), CO (1.128 A, cc-pVDZ), and N2 (1.10 A, cc-pVDZ)
on the exact same production seeds and MeritSolver (lambda=1, mu=0):
  - sv2RDM (raw)               : loaded from exact verified 8-stream 120k runs
  - sv2RDM (left-null removed) : exact orthogonal projection y_proj = y0 + U_col U_col^T (y_raw - y0)
                                 fed into the identical published D,Q,G band SDP
Persists verified summary to data/results_si_sv2rdm_leftnull.json.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import concurrent.futures as cf
from dataclasses import replace
import json
import sys
import time
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR.parent / "data"
CACHE_DIR = DATA_DIR / "sv2rdm_leftnull_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
R1_VERIF = Path(__file__).resolve().parent.parent / "r2_support"
LAMMU = Path(__file__).resolve().parent.parent / "analysis" / "guard15_lammu"
V2_ROOT = Path(__file__).resolve().parent.parent
EQ_DIR = Path(__file__).resolve().parent.parent / "analysis" / "guard15_equal_real30"

sys.path[:0] = [str(SCRIPT_DIR), str(R1_VERIF), str(LAMMU), str(V2_ROOT)]

BUDGET = 120000
N_STREAMS = 8
OUT_JSON = DATA_DIR / "results_si_sv2rdm_leftnull.json"


def _build_ctx(mol: str):
    if mol == "c2":
        import gl15 as g
        import co_weak_parts as co
        d, c = g.context(g.C2_LIT)
        g.c108.install_uniform_family(c, co.real_frames())
        g.da.band.SOLVE_BAND = g.da.band.band_solver(True)
        return d, c
    import sdp_controls as sc_mod
    eng = sc_mod.load_equilibrium()
    key = "co_eq" if mol == "co" else "n2"
    return eng.context(key)


def _load_raw_sv2rdm_120k(mol: str) -> dict:
    """Load exact verified 8-stream 120k unmodified sv2RDM (Uniform30, lambda=1, mu=0)."""
    if mol == "c2":
        rows = [
            json.loads((DATA_DIR / "sv2rdm_cache" / f"sv2rdm_c2_r{s}_b120000.json").read_text())
            for s in range(N_STREAMS)
        ]
        h = np.array([r["h_error_meh"] for r in rows])
        f = np.array([r["f_error_meh"] for r in rows])
        ec = np.array([r["c_error_meh"] for r in rows])
        ot = np.array([r["ot_error_meh"] for r in rows])
        d2 = np.array([r["d2_error"] for r in rows])
        return {
            "h_rmse": float(np.sqrt(np.mean(h ** 2))), "h_bias": float(np.mean(h)),
            "f_rmse": float(np.sqrt(np.mean(f ** 2))), "f_bias": float(np.mean(f)),
            "c_rmse": float(np.sqrt(np.mean(ec ** 2))), "c_bias": float(np.mean(ec)),
            "ot_rmse": float(np.sqrt(np.mean(ot ** 2))), "ot_bias": float(np.mean(ot)),
            "d2_rmse": float(np.sqrt(np.mean(d2 ** 2))),
        }
    key = "co_eq" if mol == "co" else "n2"
    rows = [
        json.loads((EQ_DIR / "runs" / key / f"uniform30_b120000_r{s}.json").read_text())
        for s in range(N_STREAMS)
    ]
    h = np.array([r["h_error_meh"] for r in rows])
    f = np.array([r["f_error_meh"] for r in rows])
    ec = np.array([r["f_non_ontop_meh"] for r in rows])
    ot = np.array([r["f_on_top_meh"] for r in rows])
    d2 = np.array([r["d2_error"] for r in rows])
    tr = np.array([r.get("shadow_error_trace", np.nan) for r in rows])
    out = {
        "h_rmse": float(np.sqrt(np.mean(h ** 2))), "h_bias": float(np.mean(h)),
        "f_rmse": float(np.sqrt(np.mean(f ** 2))), "f_bias": float(np.mean(f)),
        "c_rmse": float(np.sqrt(np.mean(ec ** 2))), "c_bias": float(np.mean(ec)),
        "ot_rmse": float(np.sqrt(np.mean(ot ** 2))), "ot_bias": float(np.mean(ot)),
        "d2_rmse": float(np.sqrt(np.mean(d2 ** 2))),
    }
    if np.all(np.isfinite(tr)):
        out["tr_E_mean"] = float(np.mean(tr))
    return out


def _solve_mol(mol: str) -> tuple[str, dict]:
    t0 = time.perf_counter()
    from merit_solver import MeritSolver
    from subset_measurements import selected_raw

    d, c = _build_ctx(mol)
    K = len(c.blocks)
    indices = np.arange(K, dtype=int)
    counts = np.full(K, BUDGET // K, dtype=int)

    B_all = np.vstack([np.asarray(b @ c.lift, dtype=float) for b in c.blocks])
    y0_all = np.concatenate([np.asarray(b @ c.theta0, dtype=float).ravel() for b in c.blocks])
    y_exact = np.concatenate([np.asarray(y, dtype=float).ravel() for y in c.exact_y])

    U, svals, _ = np.linalg.svd(B_all, full_matrices=False)
    rank = int(np.sum(svals > svals[0] * 1e-8))
    U_col = U[:, :rank]
    res_ex = np.linalg.norm((y_exact - y0_all) - U_col @ (U_col.T @ (y_exact - y0_all)))
    assert res_ex < 1e-7, f"{mol}: exact_y not in col(B): {res_ex}"

    proj_vecs = []
    frac_perp_list = []
    raw_ref_obj = None
    for s_id in range(N_STREAMS):
        data = d.r.j._sample_outcomes(c.oracle, d.production_seed(s_id), counts)
        raw_obj = selected_raw(d, c, data, counts, indices)
        if raw_ref_obj is None:
            raw_ref_obj = raw_obj
        y_raw = np.asarray(raw_obj.values, dtype=float).copy()
        y_proj = y0_all + U_col @ (U_col.T @ (y_raw - y0_all))

        eps = y_raw - y_exact
        eps_perp = eps - U_col @ (U_col.T @ eps)
        frac_perp_list.append(float(np.sum(eps_perp ** 2) / max(np.sum(eps ** 2), 1e-30)))
        proj_vecs.append(y_proj)
        del data

    pending = [s_id for s_id in range(N_STREAMS) if not (CACHE_DIR / f"{mol}_proj_r{s_id}.json").exists()]
    if pending:
        origin = proj_vecs[0]
        dirs = np.column_stack([v - origin for v in proj_vecs[1:]])
        q_dirs, _ = np.linalg.qr(dirs, mode="reduced")
        proj_ref_obj = replace(
            raw_ref_obj,
            values=origin.copy(),
            lower_bounds=origin.copy(),
            upper_bounds=origin.copy(),
        )
        solver = MeritSolver(d, c, proj_ref_obj, q_dirs, threads=8)
        print(
            f"[{mol.upper()}] MeritSolver ready in {time.perf_counter()-t0:.1f}s | "
            f"m={len(y0_all)}, rank={rank}, left-null frac={100*np.mean(frac_perp_list):.1f}%",
            flush=True,
        )
        for s_id in pending:
            ts = time.perf_counter()
            res = solver.solve(proj_vecs[s_id], 1.0, 0.0)
            dt = time.perf_counter() - ts
            sc = d.r.score(c, res)
            rec = {
                "stream": s_id,
                "h_err": float(sc["h_error_meh"]),
                "f_err": float(sc["f_error_meh"]),
                "c_err": float(sc["f_non_ontop_meh"]),
                "ot_err": float(sc["f_on_top_meh"]),
                "d2_err": float(sc["d2_error"]),
                "gamma_err": float(sc["gamma_error"]),
                "tr_E": float(res.shadow_error_trace),
                "seconds": float(dt),
            }
            (CACHE_DIR / f"{mol}_proj_r{s_id}.json").write_text(json.dumps(rec, indent=2) + "\n")
            print(
                f"  [{mol.upper()} proj r{s_id}] {dt:.1f}s | "
                f"dH={rec['h_err']:+6.2f}, dF={rec['f_err']:+6.2f}, Tr(E)={rec['tr_E']:.3f}",
                flush=True,
            )

    rows = [json.loads((CACHE_DIR / f"{mol}_proj_r{s}.json").read_text()) for s in range(N_STREAMS)]
    h = np.array([r["h_err"] for r in rows])
    f = np.array([r["f_err"] for r in rows])
    ec = np.array([r["c_err"] for r in rows])
    ot = np.array([r["ot_err"] for r in rows])
    d2 = np.array([r["d2_err"] for r in rows])
    tr = np.array([r["tr_E"] for r in rows])
    sec = np.array([r["seconds"] for r in rows])

    res_proj = {
        "h_rmse": float(np.sqrt(np.mean(h ** 2))), "h_bias": float(np.mean(h)),
        "f_rmse": float(np.sqrt(np.mean(f ** 2))), "f_bias": float(np.mean(f)),
        "c_rmse": float(np.sqrt(np.mean(ec ** 2))), "c_bias": float(np.mean(ec)),
        "ot_rmse": float(np.sqrt(np.mean(ot ** 2))), "ot_bias": float(np.mean(ot)),
        "d2_rmse": float(np.sqrt(np.mean(d2 ** 2))),
        "tr_E_mean": float(np.mean(tr)),
        "seconds_mean": float(np.mean(sec)),
        "streams": rows,
    }
    res_raw = _load_raw_sv2rdm_120k(mol)
    print(
        f"=== [{mol.upper()}] RAW H={res_raw['h_rmse']:.2f} F={res_raw['f_rmse']:.2f} -> "
        f"PROJ H={res_proj['h_rmse']:.2f} ({res_proj['h_bias']:+.2f}) "
        f"F={res_proj['f_rmse']:.2f} ({res_proj['f_bias']:+.2f}) Tr(E)={res_proj['tr_E_mean']:.3f} ===",
        flush=True,
    )
    return mol, {
        "budget": BUDGET,
        "K": K,
        "n_streams": N_STREAMS,
        "n_obs": int(len(y0_all)),
        "phys_rank": rank,
        "left_null_noise_frac_mean": float(np.mean(frac_perp_list)),
        "sv2rdm_raw": res_raw,
        "sv2rdm_leftnull_removed": res_proj,
    }


def main():
    t0 = time.perf_counter()
    results = {}
    with cf.ProcessPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(_solve_mol, m) for m in ("c2", "n2", "co")]
        for fut in cf.as_completed(futs):
            mol, rec = fut.result()
            results[mol] = rec
    ordered = {m: results[m] for m in ("c2", "n2", "co")}
    OUT_JSON.write_text(json.dumps(ordered, indent=2) + "\n")
    print(f"ALL DONE in {time.perf_counter()-t0:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
