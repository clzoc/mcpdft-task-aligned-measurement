#!/usr/bin/env python3
"""N2 sv2RDM fixed protocol, 32 independent streams at each of 11 geometries.
Keep original 1.10 A records. Other bonds use disjoint blocks of 32 seeds.
Run under WSL with the mind environment. Cache products are never mixed
with the original shared-seed experiment. Interruptions are resumable.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

from dataclasses import replace
import json
import multiprocessing as mp
import fcntl
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR.parent / "data"
FULL_CACHE = DATA_DIR / "sv2rdm_independent32"
FULL_CACHE.mkdir(parents=True, exist_ok=True)

R1_VERIF = Path(__file__).resolve().parent.parent / "r2_support"
LAMMU = Path(__file__).resolve().parent.parent / "analysis" / "guard15_lammu"
ORIG_BANDS = Path(__file__).resolve().parent.parent / "analysis" / "original_bands"
V2_ROOT = Path(__file__).resolve().parent.parent

sys.path[:0] = [str(SCRIPT_DIR), str(R1_VERIF), str(LAMMU), str(ORIG_BANDS), str(V2_ROOT)]

N2_BONDS = [0.80, 0.90, 1.00, 1.10, 1.25, 1.45, 1.60, 1.80, 2.00, 2.20, 2.50]
N_STREAMS = 32
B = 120000
def indexed_stream(tag, stream):
    # Preserve the original production_seed for the reference geometry.
    code = int(tag[4:])
    assert code in [round(b * 100) for b in N2_BONDS] and 0 <= stream < 32
    return stream if code == 110 else 32 * code + stream


def seed_for(tag, stream):
    return 202610018100 + 104729 * (200 + indexed_stream(tag, stream))


def _compute_projector(c):
    B_all = np.vstack([np.asarray(b @ c.lift, dtype=float) for b in c.blocks])
    y0_all = np.concatenate([np.asarray(b @ c.theta0, dtype=float).ravel() for b in c.blocks])
    y_exact = np.concatenate([np.asarray(y, dtype=float).ravel() for y in c.exact_y])
    U, svals, _ = np.linalg.svd(B_all, full_matrices=False)
    rank = int(np.sum(svals > svals[0] * 1e-8))
    U_col = U[:, :rank]
    res_ex = float(np.linalg.norm((y_exact - y0_all) - U_col @ (U_col.T @ (y_exact - y0_all))))
    assert res_ex < 1e-6, f"exact_y not in col(B): {res_ex}"
    return y0_all, y_exact, U_col, rank, res_ex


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
    assert K == 30 and B // K == 4000
    indices = np.arange(K, dtype=int)
    counts = np.full(K, B // K, dtype=int)
    y0_all, y_exact, U_col, rank, res_norm = _compute_projector(c)

    proj_map = {}
    frac_list = []
    raw_ref_obj = None
    for s_id in pending:
        seed = int(d.production_seed(indexed_stream(tag, s_id)))
        assert seed == seed_for(tag, s_id)
        data = d.r.j._sample_outcomes(c.oracle, seed, counts)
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
            "stream": int(s_id), "seed": seed_for(tag, s_id), "K": K,
            "rank": rank, "exact_residual": res_norm,
            "threads": threads, "status": "optimal", "source": "independent",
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


def main():
    lock = (FULL_CACHE / "run.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    tags = [f"n2_r{int(round(b*100)):03d}" for b in N2_BONDS]
    assert len({seed_for(t,i) for t in tags for i in range(32)}) == 352
    def validate(require_all):
        total=0
        for t in tags:
            for i in range(32):
                file=FULL_CACHE / f"{t}_b{B}_r{i}.json"
                if not file.exists() and not require_all and t!="n2_r110":continue
                rec=json.loads(file.read_text())
                assert (rec["tag"],rec["budget"],rec["K"],rec["stream"],rec["seed"])==(t,B,30,i,seed_for(t,i))
                assert rec["source"] == ("retained_r110" if t=="n2_r110" else "independent")
                assert all(np.isfinite(rec[k]) for k in ("f_err","h_err","c_err","ot_err","seconds","tr_E"))
                assert abs(rec["c_err"]+rec["ot_err"]-rec["f_err"]) < 1e-7
                total+=1
        return total
    print(f"Validated {validate(False)}/352, 3 workers x 4 solver threads",flush=True)
    tasks=[(t,list(range(j,j+8)),4) for j in range(0,32,8) for t in tags if t!="n2_r110"]
    with mp.get_context("spawn").Pool(processes=3,maxtasksperchild=1) as pool:
        for status in pool.imap_unordered(_worker_n2_chunk,tasks):
            print(status,flush=True)
    assert validate(True)==352
    print("COMPLETE: 352/352 validated. Ready to rebuild the manuscript.",flush=True)

if __name__=="__main__":
    main()
