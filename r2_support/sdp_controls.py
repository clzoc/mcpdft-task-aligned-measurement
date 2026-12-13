#!/usr/bin/env python3
"""New reconstruction controls requested by reviewer 1.

Uniform30 mu=2 reuses the archived occupation means. Random15 draws one
rank-preserving 15-frame subset and concentrates shots with the same budget
accounting and the same objective weights as Select15. Archived campaigns are
only read.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
from design_controls import SEED, choose_rank_preserving, reduced_designs  # noqa: E402

PKG = Path(__file__).resolve().parent.parent
EQ = PKG / "analysis/guard15_equal_real30"
SCAN = PKG / "analysis/guard15_equal_real30_n2_scan120k"
OUT = Path(__file__).resolve().parent.parent / "runs" / "sdp_controls"
EQ_BUDGETS = (30000, 60000, 120000, 240000)
SCAN_BUDGET = 120000


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")

    def convert(item):
        if isinstance(item, np.ndarray):
            return item.tolist()
        if isinstance(item, np.generic):
            return item.item()
        raise TypeError(type(item).__name__)

    temporary.write_text(json.dumps(value, indent=2, default=convert) + "\n")
    temporary.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def done(path):
    return path.exists() and path.with_suffix(".npz").exists()


def load_named(path, name):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_equilibrium():
    module = load_named(EQ / "experiment.py", "guard15_equilibrium_driver")
    from isolate import isolate_probability_cache
    isolate_probability_cache()
    return module


def load_scan():
    sys.path.insert(0, str(SCAN))
    module = load_named(SCAN / "scan.py", "guard15_scan_campaign")
    from isolate import isolate_probability_cache
    isolate_probability_cache()
    return module


def raw_from_values(d, c, values, indices, counts):
    from subset_measurements import selected_raw
    indices = np.asarray(indices, dtype=int)
    counts = np.asarray(counts, dtype=int)
    # selected_raw averages shot records. A one-row record equal to the archived
    # mean reproduces that mean exactly; the SDP reads the mean, not the hits.
    data = [None] * 30
    offset = 0
    for frame in indices:
        width = len(c.blocks[int(frame)])
        data[int(frame)] = values[offset:offset + width][None, :]
        offset += width
    if offset != len(values):
        raise RuntimeError(f"Value length {len(values)} does not match frame rows {offset}")
    raw = selected_raw(d, c, data, np.ones(30, dtype=int), indices)
    np.testing.assert_allclose(raw.values, values, atol=0, rtol=0)
    return raw


def solve_records(d, c, raws, budgets, arm, system, stream, mu_values, indices, counts_by_budget, provenance):
    from merit_solver import MeritSolver
    ordered = list(budgets)
    origin = raws[ordered[0]].values
    if len(ordered) == 1:
        directions = np.ones((len(origin), 1))
    else:
        directions = np.column_stack([raws[budget].values - origin for budget in ordered[1:]])
    solver = MeritSolver(d, c, raws[ordered[0]], directions, threads=int(os.environ.get("SDP_THREADS", "4")))
    for budget in ordered:
        counts = counts_by_budget[budget]
        for mu in mu_values:
            folder = "uniform_mu2" if arm == "uniform" else f"random15_mu{int(mu)}"
            path = OUT / folder / system / f"b{budget}_r{stream}.json"
            if done(path):
                print("SKIP", folder, system, stream, budget, flush=True)
                continue
            started = time.perf_counter()
            result = solver.solve(raws[budget].values, 1.0, float(mu))
            if result.status != "optimal":
                raise RuntimeError(result.status)
            scores = d.r.score(c, result)
            path.parent.mkdir(parents=True, exist_ok=True)
            record = dict(
                system=system, arm=folder, stream=stream, budget=int(budget),
                lambda_radius=1.0, mu_ftpbe=float(mu), status=result.status,
                indices=np.asarray(indices, dtype=int),
                counts=np.asarray(counts, dtype=int),
                fit_shots=int(np.asarray(counts)[np.asarray(indices, dtype=int)].sum()),
                charged_shots=int(np.asarray(counts).sum()),
                solver_stats=solver.stats,
                solve_seconds=time.perf_counter() - started,
                peak_rss_kib=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
                **provenance, **scores,
            )
            np.savez_compressed(
                path.with_suffix(".npz"), d2=result.d2, gamma=result.gamma,
                values=np.asarray(raws[budget].values), counts=np.asarray(counts),
                indices=np.asarray(indices, dtype=int))
            save_json(path, record)
            print("RESULT", folder, system, stream, budget, "mu", mu,
                  "H", scores["h_error_meh"], "F", scores["f_error_meh"], flush=True)


def subset_for(c, system):
    _full, reduced, _basis, rank, _singular = reduced_designs(c.blocks, c.lift)
    key = "co_eq" if system == "co_eq" else "n2"
    path = OUT / "subsets" / f"{key}.json"
    if path.exists():
        stored = json.loads(path.read_text())
        indices = np.asarray(stored["indices"], dtype=int)
        got = int(np.linalg.matrix_rank(np.vstack(reduced[indices]), tol=1e-9))
        if got == rank:
            return indices, rank, stored
        if system in ("n2", "co_eq"):
            raise RuntimeError(f"Stored subset does not preserve rank for {system}")
        indices, attempts, got = choose_rank_preserving(reduced, rank, SEED + 1)
        return indices, rank, dict(
            system=system, seed=SEED + 1, indices=indices.tolist(), pool_rank=int(rank),
            attempts=int(attempts), geometry_specific=True,
            shared_subset_rank=got, shared_subset_indices=stored["indices"])
    if system not in ("n2", "co_eq"):
        raise RuntimeError("The shared N2 subset file is missing")
    indices, attempts, got = choose_rank_preserving(reduced, rank, SEED)
    payload = dict(system=key, seed=SEED, indices=indices.tolist(), pool_rank=int(rank),
                   attempts=int(attempts),
                   rule="first rank-preserving 15-subset from numpy Generator PCG64(20261117)")
    save_json(path, payload)
    return indices, rank, payload


def uniform_equilibrium(system, stream, check_mu0):
    resource.setrlimit(resource.RLIMIT_AS, (22 * 1024**3, 22 * 1024**3))
    engine = load_equilibrium()
    d, c = engine.context(system)
    archived = {}
    for budget in EQ_BUDGETS:
        source = EQ / "results" / system / "uniform" / f"b{budget}_r{stream}.npz"
        meta = json.loads(source.with_suffix(".json").read_text())
        with np.load(source) as archive:
            archived[budget] = dict(
                values=np.array(archive["values"]), indices=np.array(archive["indices"]),
                counts=np.array(archive["counts"]), d2=np.array(archive["d2"]),
                sha256=sha256(source), meta=meta)
        if not np.array_equal(archived[budget]["indices"], np.arange(30)):
            raise RuntimeError("Archived uniform record is not the full pool")
    if check_mu0:
        check_uniform_mu0(d, c, system, stream, archived[120000])
    raws = {budget: raw_from_values(d, c, item["values"], item["indices"], item["counts"])
            for budget, item in archived.items()}
    provenance = dict(
        control="uniform30_mu2_same_observations",
        source_campaign="guard15_equal_real30",
        source_sha256={str(budget): archived[budget]["sha256"] for budget in EQ_BUDGETS},
    )
    solve_records(
        d, c, raws, EQ_BUDGETS, "uniform", system, stream, (2.0,),
        np.arange(30), {budget: archived[budget]["counts"] for budget in EQ_BUDGETS}, provenance)


def check_uniform_mu0(d, c, system, stream, item):
    from merit_solver import MeritSolver
    raw = raw_from_values(d, c, item["values"], item["indices"], item["counts"])
    solver = MeritSolver(d, c, raw, np.ones((len(raw.values), 1)),
                         threads=int(os.environ.get("SDP_THREADS", "4")))
    result = solver.solve(raw.values, 1.0, 0.0)
    scores = d.r.score(c, result)
    d2_gap = float(np.linalg.norm(result.d2 - item["d2"]))
    report = dict(
        system=system, stream=stream, budget=120000,
        archived_h_mEh=item["meta"]["h_error_meh"],
        archived_f_mEh=item["meta"]["f_error_meh"],
        refit_h_mEh=scores["h_error_meh"], refit_f_mEh=scores["f_error_meh"],
        h_difference_mEh=float(scores["h_error_meh"] - item["meta"]["h_error_meh"]),
        f_difference_mEh=float(scores["f_error_meh"] - item["meta"]["f_error_meh"]),
        d2_frobenius_difference=d2_gap, status=result.status,
    )
    save_json(OUT / "checks" / f"uniform_mu0_{system}_r{stream}.json", report)
    print("MU0_CHECK", report, flush=True)
    if max(abs(report["h_difference_mEh"]), abs(report["f_difference_mEh"])) > 1e-3 or d2_gap > 1e-4:
        raise RuntimeError("mu=0 refit does not reproduce the archived Uniform30 solution")


def uniform_scan(tag):
    if tag == "n2_r110":
        copy_equilibrium("uniform_mu2", "n2", tag)
        return
    resource.setrlimit(resource.RLIMIT_AS, (22 * 1024**3, 22 * 1024**3))
    campaign = load_scan()
    d, c = campaign.context(tag)
    for stream in range(8):
        source = SCAN / "results" / tag / "uniform" / f"b{SCAN_BUDGET}_r{stream}.npz"
        meta = json.loads(source.with_suffix(".json").read_text())
        with np.load(source) as archive:
            values = np.array(archive["values"])
            indices = np.array(archive["indices"])
            counts = np.array(archive["counts"])
        raw = raw_from_values(d, c, values, indices, counts)
        solve_records(
            d, c, {SCAN_BUDGET: raw}, (SCAN_BUDGET,), "uniform", tag, stream, (2.0,),
            indices, {SCAN_BUDGET: counts},
            dict(control="uniform30_mu2_same_observations", source_campaign="guard15_equal_real30_n2_scan120k",
                 source_sha256=sha256(source), archived_mu=meta["mu_ftpbe"]))


def select_counts(indices, budget):
    counts = np.full(30, 500, dtype=int)
    if (budget - 15000) % 15:
        raise RuntimeError("Budget is not divisible into the Select15 schedule")
    counts[np.asarray(indices, dtype=int)] += (budget - 15000) // 15
    if int(counts.sum()) != budget:
        raise RuntimeError("Shot accounting does not match the budget")
    return counts


def random_equilibrium(system, stream):
    resource.setrlimit(resource.RLIMIT_AS, (22 * 1024**3, 22 * 1024**3))
    engine = load_equilibrium()
    d, c = engine.context(system)
    indices, rank, subset = subset_for(c, system)
    counts_by_budget = {budget: select_counts(indices, budget) for budget in EQ_BUDGETS}
    maximum = np.maximum.reduce(list(counts_by_budget.values()))
    data = d.r.j._sample_outcomes(c.oracle, d.production_seed(stream), maximum)
    with np.load(EQ / "pilots" / system / f"r{stream}.npz") as archive:
        pilot = np.array(archive["samples"])
    for frame in range(30):
        np.testing.assert_array_equal(np.asarray(data[frame][:500]), pilot[frame])
    from subset_measurements import selected_raw
    raws = {budget: selected_raw(d, c, data, counts, indices) for budget, counts in counts_by_budget.items()}
    solve_records(
        d, c, raws, EQ_BUDGETS, "random", system, stream, (0.0, 2.0), indices, counts_by_budget,
        dict(control="random_rank_preserving_15", seed=SEED, pool_rank=int(rank),
             subset_indices=indices.tolist(), subset_attempts=subset.get("attempts"),
             pilot_prefix_matches_archive=True,
             shot_schedule="500 pilot shots on every frame; remaining shots equally on the random 15; discarded pilots charged"))


def random_scan(tag):
    if tag == "n2_r110":
        copy_equilibrium("random15_mu0", "n2", tag)
        copy_equilibrium("random15_mu2", "n2", tag)
        return
    resource.setrlimit(resource.RLIMIT_AS, (22 * 1024**3, 22 * 1024**3))
    campaign = load_scan()
    d, c = campaign.context(tag)
    indices, rank, subset = subset_for(c, tag)
    counts = select_counts(indices, SCAN_BUDGET)
    from subset_measurements import selected_raw
    for stream in range(8):
        data = d.r.j._sample_outcomes(c.oracle, d.production_seed(stream), counts)
        with np.load(SCAN / "pilots" / tag / f"r{stream}.npz") as archive:
            pilot = np.array(archive["samples"])
        for frame in range(30):
            np.testing.assert_array_equal(np.asarray(data[frame][:500]), pilot[frame])
        raw = selected_raw(d, c, data, counts, indices)
        solve_records(
            d, c, {SCAN_BUDGET: raw}, (SCAN_BUDGET,), "random", tag, stream, (2.0,),
            indices, {SCAN_BUDGET: counts},
            dict(control="random_rank_preserving_15", seed=SEED, pool_rank=int(rank),
                 subset_indices=indices.tolist(), subset_attempts=subset.get("attempts"),
                 pilot_prefix_matches_archive=True))


def copy_equilibrium(folder, source_system, target):
    for stream in range(8):
        source = OUT / folder / source_system / f"b{SCAN_BUDGET}_r{stream}.json"
        if not done(source):
            raise RuntimeError(f"Missing equilibrium result required for 1.10 A: {source}")
        target_path = OUT / folder / target / source.name
        if done(target_path):
            continue
        record = json.loads(source.read_text())
        record.update(system=target, bond_angstrom=1.10, reused_from=str(source),
                      no_new_solve=True, source_result_sha256=sha256(source))
        target_path.parent.mkdir(parents=True, exist_ok=True)
        import shutil
        shutil.copyfile(source.with_suffix(".npz"), target_path.with_suffix(".npz"))
        save_json(target_path, record)
        print("COPIED", target_path, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("uniform-eq", "uniform-scan", "random-eq", "random-scan"))
    parser.add_argument("--system", required=True)
    parser.add_argument("--stream", type=int)
    parser.add_argument("--check-mu0", action="store_true")
    args = parser.parse_args()
    started = time.time()
    if args.mode == "uniform-eq":
        uniform_equilibrium(args.system, args.stream, args.check_mu0)
    elif args.mode == "uniform-scan":
        uniform_scan(args.system)
    elif args.mode == "random-eq":
        random_equilibrium(args.system, args.stream)
    else:
        random_scan(args.system)
    print("JOB_SECONDS", args.mode, args.system, args.stream, time.time() - started, flush=True)


if __name__ == "__main__":
    main()
