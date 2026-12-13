#!/usr/bin/env python3
"""Paired shoot-out of covariance estimates S for the weights W = S^-1 of the cross-fitted GLS estimator (tads).

    python shootout.py run      SYSTEM [--design PKL] [--budgets 12000 120000] [--reps 200] [--n-workers 4] [--out JSON]
    python shootout.py selftest SYSTEM [--design PKL] [--budget 120000]      # consistency checks (single process)
    python shootout.py diagnose SYSTEM [--budgets 12000 120000] [--reps 5]   # calibration of the covariances of the arms
    python shootout.py synth    SYSTEM                                       # synthesize + cache the default design
    python shootout.py tables   JSON [JSON ...] [--into REPORT.md]           # markdown tables from result files

SYSTEM is ``name`` or ``name@bond``: n2@1.10, n2@2.4, co, h2o, h4, h6, n2_c1 (tads.systems.build_system) or
c2, h2o2_c1_10e8o, c2h3f_c1_8e8o, o3_12e10o, naph_10e10o, cr2_r168_12e12o, cr2_r240_12e12o
(closure/04_v2_10mol_24q_benchmark.build_tads_system_for_r16).

Every repetition simulates the shots of all frames once (same shots for all arms).  The shots of a frame are
i.i.d. draws from the exact outcome distribution, split into 5 consecutive folds with tads' ``split_shots``.
The pair statistics y of the *distinct sampled outcomes* (Ia, Ib) are built from the per-string tables of the
oracle, so nothing of size n_det^2 x n_stat is formed (24 qubits: n_det^2 = 853 776).  For a held-out fold f of
frame k every arm builds a covariance S from the other four folds only and the fold estimate solves
[sum_k n_kf A_k^T S^-1 A_k] zeta_f = sum_k n_kf A_k^T S^-1 rbar_kf; the estimate is the mean of the five folds.
"""
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import ast
import hashlib
import importlib.util
import json
import math
import multiprocessing as mp
import pickle
import sys
import time
import zlib
from pathlib import Path

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "closure"), str(ROOT / "validation")]

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular

from tads.design import synthesize_design, task_variances
from tads.estimator import FrameRecord, cross_fitted_gls, split_shots
from tads.frames import LayeredFamily, statistics_basis
from tads.reference import perfect_pairing_reference
from tads.systems import PRESETS, build_system
from geminal_covariance import PolynomialDesignModel

LARGE_SYSTEMS = ("c2", "h2o2_c1_10e8o", "c2h3f_c1_8e8o", "o3_12e10o", "naph_10e10o",
                 "cr2_r168_12e12o", "cr2_r240_12e12o")

F = 5                                        # folds, as in tads
ORACLE_FLOOR = 1e-9                          # eigenvalue floor (relative) of the exact covariance (oracle_true)
N0_GRID = (1, 2, 5, 20, 80, 320)             # sref_n0_<c>: n0 = c p pseudo-shots (c = 1 is needed by sref_cv only)
CV_GRID = (1, 5, 20, 80, 320, math.inf)      # candidates of sref_cv (multiples of p)
BASELINE = "sref_n0_20"
FIXED_ARMS = ("oracle_true", "sref_fixed")   # weights that do not depend on the data
DATA_ARMS = tuple(f"sref_n0_{c}" for c in N0_GRID) + (
    "iso_lw", "iso_20p", "diagr_lw_tiny", "diagy_lw_tiny", "diagy_lw_jeff", "diagy_n0", "wls_jeff")
ALL_ARMS = ("oracle_true",) + tuple(f"sref_n0_{c}" for c in N0_GRID) + (
    "sref_fixed", "sref_cv", "iso_lw", "iso_20p", "diagr_lw_tiny", "diagy_lw_tiny", "diagy_lw_jeff", "diagy_n0",
    "wls_jeff")
NONLINEAR_ARMS = ("sref_n0_20", "sref_fixed", "diagy_n0", "diagy_lw_jeff", "iso_lw", "oracle_true")
ERRORBAR_ARMS = ("sref_n0_20", "sref_fixed", "diagy_n0", "diagy_lw_jeff")
EXTRA_PAIRS = (("iso_lw", "iso_20p"), ("diagy_lw_jeff", "diagy_n0"),          # adaptive / fixed intensity, same target
               ("wls_jeff", "sref_fixed"), ("diagy_n0", "iso_20p"),          # target against target
               ("sref_n0_5", "sref_n0_80"), ("sref_cv", "sref_n0_5"))        # further paired MSE ratios a / b
N_BOOT = 2000
LAM_BINS = (0.0, 2.0, 10.0)                  # lower edges of the bins of n_tr / p in the intensity diagnostics
DEN_ZERO = 1e-18                             # denominators of the shrinkage intensities below this are zero (0 / 0)
VERSION = 2                                  # of the per-repetition records; other versions are not resumed

CTX = {}                                     # filled by the parent before the worker pools are forked


# ====================================================================== problem, design
def system_tag(spec: str) -> str:
    return spec.replace("@", "_")


def build_problem(spec: str, eps: float = 0.05):
    """System, PP reference, polynomial design model, exact-state task rows and the brick-wall family."""
    name, _, bond = spec.partition("@")
    if name in PRESETS:
        system = build_system(name, float(bond) if bond else None)
    elif name in LARGE_SYSTEMS:
        if bond:
            raise ValueError(f"{name} has a fixed geometry")
        mod_spec = importlib.util.spec_from_file_location("b04", str(Path(__file__).resolve().parent / "04_v2_10mol_24q_benchmark.py"))
        b04 = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(b04)
        system = b04.build_tads_system_for_r16(name)
    else:
        raise ValueError(f"unknown system {spec!r}")
    M, n = system.n_orb, system.n_alpha
    ref = perfect_pairing_reference(system.h1, system.eri, n, system.e_core)
    chart = system.chart
    tasks_ref = np.vstack([system.h_vec, system.gradient_pdft(ref.dm1, ref.dm2)])
    tasks = np.vstack([system.h_vec, system.gradient_pdft(system.dm1, system.dm2)])
    model = PolynomialDesignModel(chart, ref, chart.z_from_dm2(ref.dm2), tasks_ref, eps=eps)
    family = LayeredFamily.brickwall(M, ref.chain_order(M))
    return system, ref, model, tasks, family


def load_or_synthesize_design(spec: str, model, family, path=None, seed: int = 0):
    """Design from a pickle (a ``Design`` or a dict with key ``design``); the default design (polynomial model,
    eps = 0.05, brick-wall family, seed 0, all defaults) is synthesized and cached in designs/<tag>.pkl if absent."""
    path = Path(path) if path else HERE / "designs" / f"{system_tag(spec)}.pkl"
    if path.exists():
        with open(path, "rb") as fh:
            obj = pickle.load(fh)
        design = obj["design"] if isinstance(obj, dict) else obj
        print(f"[{spec}] design loaded from {path}: K={len(design.frames)}", flush=True)
        return design, path
    print(f"[{spec}] synthesizing the default design (seed {seed}) ...", flush=True)
    t0 = time.time()
    design = synthesize_design(model, family, seed=seed)
    sec = time.time() - t0
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(dict(spec=spec, design=design, seed=seed, eps=model.eps, family="brickwall",
                         n_layers=family.n_layers, order=list(family.order), synth_sec=sec), fh)
    os.replace(tmp, path)
    print(f"[{spec}] design synthesized in {sec:.0f} s: K={len(design.frames)}, "
          f"model criterion 1e6*Phi/120000 = {1e6 * design.criterion / 120000:.3f}, "
          f"efficiency bound {design.efficiency_bound:.3f}, converged={design.converged} -> {path}", flush=True)
    return design, path


def design_hash(design) -> str:
    h = hashlib.sha1()
    h.update(np.ascontiguousarray(design.weights, dtype=float).tobytes())
    for fr in design.frames:
        h.update(np.ascontiguousarray(fr.Ua, dtype=float).tobytes())
        h.update(np.ascontiguousarray(fr.Ub, dtype=float).tobytes())
    return h.hexdigest()[:16]


def load_r16_ledoit_wolf():
    """R16's ``ledoit_wolf_iso_from_stats``, taken verbatim from algorithm-exploration/r16_0_clean_core.py.

    The definition is extracted from the source file and compiled on its own: importing the module would run
    the module-level code of a dozen R16 scripts (cvxpy, ``mkdir`` of result folders outside our folder).
    """
    path = ROOT.parent / "algorithm-exploration" / "r16_0_clean_core.py"
    source = path.read_text()
    for node in ast.parse(source).body:
        if isinstance(node, ast.FunctionDef) and node.name == "ledoit_wolf_iso_from_stats":
            namespace = {"np": np}
            code = "from __future__ import annotations\n" + ast.get_source_segment(source, node)
            exec(compile(code, str(path), "exec"), namespace)
            return namespace["ledoit_wolf_iso_from_stats"]
    raise ImportError("ledoit_wolf_iso_from_stats not found in " + str(path))


R16_LW = load_r16_ledoit_wolf()


# ====================================================================== statistics of sampled outcomes
def outcome_statistics(oracle, ia, ib):
    """Pair statistics y (len(ia), n_stat) of the outcomes (Ia, Ib) from the per-string tables of the oracle.

    Layout of FrameOracle.statistics_table / .moments: alpha-alpha pairs, beta-beta pairs, alpha-beta M x M.
    """
    M, na = oracle.n_orb, oracle.n_anti
    y = np.empty((len(ia), oracle.n_stat))
    y[:, :na] = oracle._pair[ia]
    y[:, na:2 * na] = oracle._pair[ib]
    y[:, 2 * na:] = (oracle.occ[ia][:, :, None] * oracle.occ[ib][:, None, :]).reshape(len(ia), M * M)
    return y


def sample_frame(cdf, sizes, rng, oracle):
    """Shots of one frame: distinct outcomes (statistics Y, one row each) and their counts C[f] in every fold.

    The shots are i.i.d. (inverse-CDF sampling) and the folds are consecutive blocks of the shot sequence.
    """
    n = int(sizes.sum())
    idx = np.searchsorted(cdf, rng.random(n), side="right")
    np.minimum(idx, len(cdf) - 1, out=idx)
    uniq, inv = np.unique(idx, return_inverse=True)
    C = np.zeros((F, len(uniq)))
    start = 0
    for f in range(F):
        if sizes[f]:
            C[f] = np.bincount(inv[start:start + sizes[f]], minlength=len(uniq))
        start += sizes[f]
    ia, ib = np.divmod(uniq, oracle.n_det)
    return outcome_statistics(oracle, ia, ib), C, uniq


class FrameData:
    """Fold-wise sufficient statistics of one frame in one repetition."""

    def __init__(self, Y, C, sizes, Q, y0):
        self.Y, self.C, self.sizes, self.Q = Y, C, sizes, Q
        n_stat, p = Q.shape
        self.s1 = C @ Y                                   # (F, n_stat): shots with y_i = 1
        self.s2 = np.zeros((F, n_stat, n_stat))           # (F, n_stat, n_stat): sum of y y^T
        self.mean = np.zeros((F, p))                      # fold means of r = Q^T (y - y0)
        self.cov = np.zeros((F, p, p))                    # fold covariances of r about the fold mean (1/n)
        for f in range(F):
            nf = sizes[f]
            if nf == 0:
                continue
            sel = C[f] > 0
            Yw = Y[sel] * np.sqrt(C[f, sel])[:, None]
            self.s2[f] = Yw.T @ Yw
            ybar = self.s1[f] / nf
            self.mean[f] = Q.T @ (ybar - y0)
            self.cov[f] = Q.T @ (self.s2[f] / nf - np.outer(ybar, ybar)) @ Q
        self.m2 = self.cov + np.einsum("fi,fj->fij", self.mean, self.mean)      # second moments about zero
        self.R = (Y - y0) @ Q                             # reduced statistics of the distinct outcomes
        self.s1_tot, self.s2_tot, self.C_tot = self.s1.sum(axis=0), self.s2.sum(axis=0), C.sum(axis=0)


_USE = [np.arange(F) != f for f in range(F)]


def training_covariances(fd: FrameData, T, f: int, want):
    """Covariances S (p, p) of all data-dependent arms for the held-out fold ``f``, from the other folds only.

    Returns (dict arm -> S, dict of diagnostics).  ``T`` is the model target T_ref in the reduced basis.
    """
    Q, sizes = fd.Q, fd.sizes
    p = Q.shape[1]
    use = _USE[f]
    n = sizes[use].astype(float)
    n_tr = float(n.sum())
    eye = np.eye(p)
    out, diag = {}, dict(n_tr=n_tr, lam_iso=math.nan, lam_diagr=math.nan, lam_diagy=math.nan, fallback=n_tr < 2.0,
                         n_distinct=0)
    kcount = fd.s1_tot - fd.s1[f]                                   # training shots with y_i = 1
    q_j = (kcount + 0.5) / (n_tr + 1.0)
    T_J = (Q.T * (q_j * (1.0 - q_j))) @ Q                           # Jeffreys-smoothed Bernoulli variances
    T_J = 0.5 * (T_J + T_J.T)
    if n_tr < 2.0:                                                  # fall back as tads does (never in this study)
        for c in N0_GRID:
            out[f"sref_n0_{c}"] = T if n_tr == 0.0 else 0.5 * (c * p * T + (c * p * T).T) / (n_tr + c * p)
        out["iso_20p"] = 0.25 * eye if n_tr == 0.0 else (20.0 * p * 1e-12 / (n_tr + 20.0 * p)) * eye
        out["iso_lw"] = out["diagr_lw_tiny"] = out["diagy_lw_tiny"] = 0.25 * eye
        out["diagy_lw_jeff"] = out["wls_jeff"] = T_J
        out["diagy_n0"] = 20.0 * p * T_J / (n_tr + 20.0 * p)
        return {a: s for a, s in out.items() if a in want}, diag

    # --- empirical covariance of r: the same arithmetic as tads.estimator._train_covariance
    mean = (n[:, None] * fd.mean[use]).sum(axis=0) / n_tr
    second = (n[:, None, None] * fd.m2[use]).sum(axis=0) / n_tr
    fac = n_tr / max(n_tr - 1.0, 1.0)
    S_emp = (second - np.outer(mean, mean)) * fac
    for c in N0_GRID:
        name = f"sref_n0_{c}"
        if name in want:
            S = (n_tr * S_emp + c * p * T) / (n_tr + c * p)
            out[name] = 0.5 * (S + S.T)
    n0 = 20.0 * p
    if "iso_20p" in want:                                           # tads without a model target
        S = (n_tr * S_emp + n0 * (np.trace(S_emp) / p + 1e-12) * eye) / (n_tr + n0)
        out["iso_20p"] = 0.5 * (S + S.T)
    S_sym = 0.5 * (S_emp + S_emp.T)
    c_tr = fd.C_tot - fd.C[f]                                       # training counts of the distinct outcomes
    diag["n_distinct"] = int(np.count_nonzero(c_tr))                # 1: no fluctuation at all in the training shots

    # --- fourth moments in the reduced basis: Ledoit-Wolf (isotropic) and Schaefer-Strimmer (diagonal).
    # Intensity lam = sum_{i != j} Var^(s_ij) / sum_{i != j} s_ij^2, clipped to [0, 1]; a vanishing denominator
    # (0 / 0: e.g. all training shots identical) gives lam = 1 as in Schaefer & Strimmer's corpcor package.  The
    # statistics are O(1), so "vanishing" is DEN_ZERO = 1e-18 (the threshold of R16's Ledoit-Wolf function).
    if "iso_lw" in want or "diagr_lw_tiny" in want:
        sq = (fd.R - mean) ** 2
        rn2 = sq.sum(axis=1)
        sum_r4 = float(c_tr @ (rn2 * rn2))
        if "iso_lw" in want:
            out["iso_lw"] = R16_LW(S_sym, sum_r4, int(round(n_tr)))
            nn = float(max(int(round(n_tr)), 2))                    # the intensity used inside R16_LW
            S_b = S_sym * ((nn - 1.0) / nn)
            fro = float(np.sum(S_b * S_b))
            delta2 = max(fro - p * (np.trace(S_b) / p) ** 2, 0.0)
            b2 = max((sum_r4 / nn - fro) / nn, 0.0)
            diag["lam_iso"] = 1.0 if delta2 <= 1e-18 else float(np.clip(b2 / delta2, 0.0, 1.0))
        if "diagr_lw_tiny" in want:
            W = S_sym / fac
            offd = float(np.sum(W * W) - np.sum(np.diag(W) ** 2))
            num = (float(c_tr @ (rn2 * rn2 - (sq * sq).sum(axis=1))) - n_tr * offd) * n_tr / (n_tr - 1.0) ** 3
            lam = 1.0 if fac * fac * offd <= DEN_ZERO else float(np.clip(num / (fac * fac * offd), 0.0, 1.0))
            diag["lam_diagr"] = lam
            S = (1.0 - lam) * S_sym + lam * np.diag(np.diag(S_sym))
            out["diagr_lw_tiny"] = S + max(1e-7 * np.trace(S) / p, 1e-10) * eye

    # --- raw statistics basis y (Bernoulli variables)
    if "diagy_lw_tiny" in want or "diagy_lw_jeff" in want:
        ybar = kcount / n_tr
        W = (fd.s2_tot - fd.s2[f]) / n_tr - np.outer(ybar, ybar)    # biased covariance of y
        offd = float(np.sum(W * W) - np.sum(np.diag(W) ** 2))
        sq = (fd.Y - ybar) ** 2
        rn2 = sq.sum(axis=1)
        num = (float(c_tr @ (rn2 * rn2 - (sq * sq).sum(axis=1))) - n_tr * offd) * n_tr / (n_tr - 1.0) ** 3
        lam = 1.0 if fac * fac * offd <= DEN_ZERO else float(np.clip(num / (fac * fac * offd), 0.0, 1.0))
        diag["lam_diagy"] = lam
        if "diagy_lw_tiny" in want:
            D = (Q.T * (fac * ybar * (1.0 - ybar))) @ Q             # Q^T diag(Cov_emp(y)) Q
            S = (1.0 - lam) * S_sym + lam * 0.5 * (D + D.T)
            out["diagy_lw_tiny"] = S + max(1e-7 * np.trace(S) / p, 1e-10) * eye
        if "diagy_lw_jeff" in want:
            S = (1.0 - lam) * S_sym + lam * T_J
            out["diagy_lw_jeff"] = S + 1e-12 * (np.trace(S) / p) * eye
    if "diagy_n0" in want:
        out["diagy_n0"] = (n_tr * S_sym + n0 * T_J) / (n_tr + n0)
    if "wls_jeff" in want:
        out["wls_jeff"] = T_J
    return out, diag


def cv_scores(fd: FrameData, LT, logdetT):
    """Contribution of one frame to the held-out Gaussian quasi-likelihood of sref_cv: array (F, len(CV_GRID)).

    Row o belongs to the outer fold o and uses the other four folds only: for every inner fold j != o the
    covariance S_(-j)(n0) = (n S_emp + n0 T)/(n + n0) of the remaining three folds is scored on the second
    moment Sigma_j of fold j about the mean of those three: -(n_j/2) [log det S + tr(S^-1 Sigma_j)].
    With T = L L^T and L^-1 S_emp L^-T = U diag(d) U^T all candidates share one eigen-decomposition.
    """
    sizes, p = fd.sizes, fd.Q.shape[1]
    out = np.zeros((F, len(CV_GRID)))
    t1 = sizes[:, None] * fd.mean
    t2 = sizes[:, None, None] * fd.m2
    T1, T2, n_tot = t1.sum(axis=0), t2.sum(axis=0), float(sizes.sum())
    n0 = np.array([c * p for c in CV_GRID])                        # last entry: inf
    skipped = 0
    for a in range(F):
        for b in range(a + 1, F):
            if sizes[a] == 0 and sizes[b] == 0:
                continue
            n3 = n_tot - sizes[a] - sizes[b]
            if n3 < 2.0:
                skipped += 1
                continue
            m3 = (T1 - t1[a] - t1[b]) / n3
            S3 = ((T2 - t2[a] - t2[b]) / n3 - np.outer(m3, m3)) * (n3 / (n3 - 1.0))
            X = solve_triangular(LT, 0.5 * (S3 + S3.T), lower=True, check_finite=False)
            Mw = solve_triangular(LT, X.T, lower=True, check_finite=False)
            dval, U = np.linalg.eigh(0.5 * (Mw + Mw.T))
            dval = np.maximum(dval, 0.0)
            V = solve_triangular(LT, U, lower=True, trans="T", check_finite=False)       # L^-T U
            lam = np.ones((len(CV_GRID), p))
            lam[:-1] = (n3 * dval[None, :] + n0[:-1, None]) / (n3 + n0[:-1, None])        # eigenvalues of L^-1 S L^-T
            logdet = logdetT + np.log(lam).sum(axis=1)
            for outer, held in ((a, b), (b, a)):
                if sizes[held] == 0:
                    continue
                dm = fd.mean[held] - m3
                Sig = fd.cov[held] + np.outer(dm, dm)
                g = ((Sig @ V) * V).sum(axis=0)
                out[outer] += -0.5 * sizes[held] * (logdet + (g[None, :] / lam).sum(axis=1))
    return out, skipped


# ====================================================================== per-frame and per-budget setup
def _frame_setup(k):
    system, model, frame = CTX["system"], CTX["model"], CTX["design"].frames[k]
    chart, oracle = system.chart, system.oracle
    Q = CTX["Q"][frame.coupled]
    B, y0 = chart.frame_design(frame.Ua, frame.Ub, measurable=True)
    A = Q.T @ B
    T = Q.T @ model.frame_covariance(frame) @ Q                      # as tads.estimator.Acquisition
    P = oracle.probabilities(frame.Ua, frame.Ub)
    mu, cov = oracle.moments(P)
    S_true = Q.T @ cov @ Q
    S_true = 0.5 * (S_true + S_true.T)
    cdf = np.cumsum(P.ravel())
    cdf /= cdf[-1]
    ev, U = np.linalg.eigh(S_true)
    floor = ORACLE_FLOOR * ev[-1]
    Wh = (U / np.sqrt(np.maximum(ev, floor))).T                       # S_true^-1 = Wh^T Wh (floored)
    Aw_o = Wh @ A
    LT = np.linalg.cholesky(T)
    Aw_t = solve_triangular(LT, A, lower=True, check_finite=False)
    fixed = {"oracle_true": (Aw_o, Wh.T @ Aw_o),                      # (S^-1/2 A, S^-1 A)
             "sref_fixed": (Aw_t, solve_triangular(LT, Aw_t, lower=True, trans="T", check_finite=False))}
    return dict(coupled=frame.coupled, A=A, y0=y0, T=T, LT=LT, logdetT=2.0 * float(np.log(np.diag(LT)).sum()),
                cdf=cdf, S_true=S_true, n_floor=int(np.sum(ev < floor)), mu_r=Q.T @ (mu - y0), fixed=fixed,
                cond_T=float(np.linalg.cond(T)), ev_true=(float(ev[0]), float(ev[-1])))


def gls_variances_from_items(items, weights, Cm, rtol: float = 1e-9):
    """Copy of tads.design.task_variances that uses the exact frame covariances computed in the setup."""
    d = Cm.shape[1]
    M = np.zeros((d, d))
    exact = []
    for it, w in zip(items, weights):
        if w <= 0.0:
            continue
        ev, U = np.linalg.eigh(it["S_true"])
        keep = ev > rtol * ev[-1]
        L = (U[:, keep] / np.sqrt(ev[keep])).T @ it["A"]
        M += w * (L.T @ L)
        if not keep.all():
            exact.append(U[:, ~keep].T @ it["A"])
    if exact:
        _, sv, Vt = np.linalg.svd(np.vstack(exact), full_matrices=True)
        Z = Vt[int(np.sum(sv > 1e-8)):].T
        M, Cm = Z.T @ M @ Z, Cm @ Z
    ev = np.linalg.eigvalsh(M)
    if ev[0] <= 1e-12 * ev[-1]:
        return np.full(Cm.shape[0], math.inf)
    return np.einsum("td,dt->t", Cm, np.linalg.solve(M, Cm.T))


def setup_context(spec, design_path=None, n_workers: int = 1, arms=None, seed: int = 20261207, check_bound=None):
    """Build the problem and all static per-frame quantities; fills CTX (inherited by forked workers)."""
    t0 = time.time()
    system, ref, model, tasks, family = build_problem(spec)
    design, design_path = load_or_synthesize_design(spec, model, family, design_path)
    chart, oracle = system.chart, system.oracle
    V = chart.V
    arms = list(ALL_ARMS) if not arms else [a for a in ALL_ARMS if a in set(arms) | {BASELINE}]
    if "sref_cv" in arms:
        need = [f"sref_n0_{c}" for c in CV_GRID if not math.isinf(c)] + ["sref_fixed"]
        arms = [a for a in ALL_ARMS if a in set(arms) | set(need)]
    CTX.clear()
    CTX.update(spec=spec, tag=system_tag(spec), system=system, model=model, design=design, tasks=tasks,
               Q={c: statistics_basis(chart.n_orb, chart.n_alpha, c) for c in (True, False)},
               d=chart.dim_meas, Cm=tasks @ V, zeta_exact=V.T @ system.z_exact, arms=arms,
               data_arms=[a for a in DATA_ARMS if a in arms], fixed_arms=[a for a in FIXED_ARMS if a in arms],
               nl_arms=[a for a in NONLINEAR_ARMS if a in arms], seed=int(seed),
               tag_hash=zlib.crc32(system_tag(spec).encode()), budgets={},
               exact=dict(E_H=float(system.e_casci), E_PDFT=float(system.energy_pdft(system.dm1, system.dm2))))
    K = len(design.frames)
    if n_workers > 1 and K > 1:
        with mp.get_context("fork").Pool(min(n_workers, K)) as pool:
            items = pool.map(_frame_setup, range(K), chunksize=1)
    else:
        items = [_frame_setup(k) for k in range(K)]
    CTX["items"] = items
    var = gls_variances_from_items(items, design.weights, CTX["Cm"])
    if check_bound is None:
        check_bound = oracle.n_det <= 300
    if check_bound:                                                   # the briefing's definition of the bound
        var_tads = task_variances(chart, design.frames, design.weights, oracle, tasks)
        if not np.allclose(var, var_tads, rtol=1e-8, atol=0.0):
            raise RuntimeError(f"GLS bound mismatch: {var} vs task_variances {var_tads}")
        var = var_tads
    CTX["var_per_shot"] = var
    p = [it["A"].shape[0] for it in items]
    CTX["meta"] = dict(system=spec, tag=CTX["tag"], version=VERSION, design_path=str(design_path), design_hash=design_hash(design),
                       K=K, d_meas=int(chart.dim_meas), n_orb=int(system.n_orb), n_alpha=int(system.n_alpha),
                       n_det=int(oracle.n_det), n_stat=int(oracle.n_stat), p_min=int(min(p)), p_max=int(max(p)),
                       n_coupled=int(sum(it["coupled"] for it in items)), seed=int(seed), arms=arms,
                       n0_grid=list(N0_GRID), cv_grid=[c if not math.isinf(c) else "inf" for c in CV_GRID],
                       baseline=BASELINE, n_folds=F, oracle_floor=ORACLE_FLOOR,
                       frames_with_floored_directions=int(sum(it["n_floor"] > 0 for it in items)),
                       floored_directions_total=int(sum(it["n_floor"] for it in items)),
                       cond_T_max=float(max(it["cond_T"] for it in items)),
                       gls_var_per_shot=[float(v) for v in var], bound_checked_against_task_variances=bool(check_bound),
                       model_criterion=float(design.criterion), exact=CTX["exact"],
                       setup_sec=round(time.time() - t0, 1))
    return CTX


def setup_budget(budget: int):
    design, items, d = CTX["design"], CTX["items"], CTX["d"]
    shots = design.shots(int(budget))
    sizes = np.array([split_shots(int(n), F, k) for k, n in enumerate(shots)])
    Gfix = {arm: np.zeros((F, d, d)) for arm in CTX["fixed_arms"]}
    for k, it in enumerate(items):
        for arm in CTX["fixed_arms"]:
            Aw = it["fixed"][arm][0]
            g = Aw.T @ Aw
            for f in range(F):
                if sizes[k, f]:
                    Gfix[arm][f] += sizes[k, f] * g
    bound = 1e3 * np.sqrt(CTX["var_per_shot"] / budget)
    p = np.array([it["A"].shape[0] for it in items])
    CTX["budgets"][int(budget)] = dict(shots=shots, sizes=sizes, Gfix=Gfix, bound=bound)
    return dict(bound_H=float(bound[0]), bound_F=float(bound[1]), shots_min=int(shots.min()),
                shots_median=float(np.median(shots)), shots_max=int(shots.max()),
                train_over_p_min=float((0.8 * shots / p).min()), train_over_p_median=float(np.median(0.8 * shots / p)),
                train_over_p_max=float((0.8 * shots / p).max()))


# ====================================================================== one repetition
def _whiten(S, Ar):
    """S^-1/2 applied to the columns of Ar (Cholesky); eigenvalue flooring only if the factorization fails."""
    try:
        return solve_triangular(np.linalg.cholesky(S), Ar, lower=True, check_finite=False), False
    except np.linalg.LinAlgError:
        ev, U = np.linalg.eigh(0.5 * (S + S.T))
        ev = np.maximum(ev, 1e-12 * max(float(np.mean(ev)), 1e-300))
        return np.asfortranarray((U / np.sqrt(ev)).T @ Ar), True


def _solve_folds(G, b):
    out, failed = np.empty_like(b), 0
    for f in range(F):
        try:
            out[f] = cho_solve(cho_factor(G[f], lower=True), b[f])
        except (np.linalg.LinAlgError, ValueError):
            failed += 1
            try:
                out[f] = np.linalg.lstsq(G[f], b[f], rcond=None)[0]
            except (np.linalg.LinAlgError, ValueError):
                out[f] = np.nan
    return out, failed


def _estimate(G, b):
    """Fold estimates, their mean, and errors / the two tads error bars of the two tasks (mEh)."""
    Cm, zeta_exact = CTX["Cm"], CTX["zeta_exact"]
    folds, failed = _solve_folds(G, b)
    zeta = folds.mean(axis=0)
    err = 1e3 * (Cm @ (zeta - zeta_exact))
    vals = folds @ Cm.T
    bar_fold = 1e3 * vals.std(axis=0, ddof=1) / math.sqrt(F)          # Estimate.linear
    try:                                                              # Estimate.model_stderr
        X = cho_solve(cho_factor(G.sum(axis=0), lower=True), Cm.T)
        bar_model = 1e3 * np.sqrt(np.maximum(np.einsum("td,dt->t", Cm, X), 0.0))
    except (np.linalg.LinAlgError, ValueError):
        bar_model = np.full(2, np.nan)
    return zeta, folds, [float(err[0]), float(err[1]), float(bar_fold[0]), float(bar_fold[1]),
                         float(bar_model[0]), float(bar_model[1])], failed


def run_rep(budget: int, rep: int, debug=None):
    """One paired repetition: all arms on the same simulated shots.  Returns a dict of plain floats / lists."""
    t0 = time.time()
    c, bc = CTX, CTX["budgets"][int(budget)]
    system, items, Qs, d = c["system"], c["items"], c["Q"], c["d"]
    oracle = system.oracle
    data_arms, fixed_arms, arms = c["data_arms"], c["fixed_arms"], c["arms"]
    want = set(data_arms)
    rng = np.random.default_rng(np.random.SeedSequence([c["seed"], c["tag_hash"], int(budget), int(rep)]))
    GG = {a: np.zeros((F, d + 1, d + 1)) for a in data_arms}          # [[G, b], [b^T, .]] per fold
    bfix = {a: np.zeros((F, d)) for a in fixed_arms}
    do_cv = "sref_cv" in arms
    cv = np.zeros((F, len(CV_GRID)))
    lam_sum = {k: 0.0 for k in ("lam_iso", "lam_diagr", "lam_diagy")}
    lam_wsum = dict(lam_sum)
    lam_bin = {k: np.zeros(len(LAM_BINS)) for k in lam_sum}            # by training shots per dimension n_tr / p
    n_bin = np.zeros(len(LAM_BINS))
    n_ff = w_ff = 0.0
    chol_fail = {a: 0 for a in data_arms}
    n_fallback = cv_skipped = n_distinct = n_const = n_lam0 = 0
    for k, it in enumerate(items):
        sizes = bc["sizes"][k]
        if not sizes.any():
            continue
        Q, A, T = Qs[it["coupled"]], it["A"], it["T"]
        p = A.shape[0]
        Y, C, uniq = sample_frame(it["cdf"], sizes, rng, oracle)
        fd = FrameData(Y, C, sizes, Q, it["y0"])
        n_distinct += len(uniq)
        if debug is not None:
            debug.setdefault("fd", {})[k] = fd
            debug.setdefault("uniq", {})[k] = uniq
        if do_cv:
            contrib, skipped = cv_scores(fd, it["LT"], it["logdetT"])
            cv += contrib
            cv_skipped += skipped
            if debug is not None:
                debug.setdefault("cv", {})[k] = contrib
        Ar = np.empty((p, d + 1), order="F")
        Ar[:, :d] = A
        for f in range(F):
            nf = int(sizes[f])
            if nf == 0:
                continue
            rbar = fd.mean[f]
            for arm in fixed_arms:
                bfix[arm][f] += nf * (rbar @ it["fixed"][arm][1])
            Ar[:, d] = rbar
            covs, diag = training_covariances(fd, T, f, want)
            n_fallback += int(diag["fallback"])
            if not diag["fallback"]:
                n_ff += 1.0
                w_ff += nf
                n_const += int(diag["n_distinct"] == 1)                   # all training shots identical: S_emp = 0
                n_lam0 += int(diag["lam_diagy"] == 0.0)                   # no shrinkage at all (NaN: arm not run)
                ibin = int(np.searchsorted(LAM_BINS, diag["n_tr"] / p, side="right")) - 1
                n_bin[ibin] += 1.0
                for key in lam_sum:
                    if not math.isnan(diag[key]):
                        lam_sum[key] += diag[key]
                        lam_wsum[key] += nf * diag[key]
                        lam_bin[key][ibin] += diag[key]
            if debug is not None:
                debug.setdefault("covs", {})[(k, f)] = (covs, diag)
            for arm in data_arms:
                W, failed = _whiten(covs[arm], Ar)
                chol_fail[arm] += int(failed)
                GG[arm][f] += nf * (W.T @ W)
    # ---- fold estimates
    res, zetas, solve_fail = {}, {}, {}
    for arm in data_arms:
        zetas[arm], folds, res[arm], solve_fail[arm] = _estimate(GG[arm][:, :d, :d], GG[arm][:, :d, d])
        if debug is not None:
            debug.setdefault("folds", {})[arm] = folds
            debug.setdefault("info", {})[arm] = GG[arm][:, :d, :d].sum(axis=0)
    for arm in fixed_arms:
        zetas[arm], folds, res[arm], solve_fail[arm] = _estimate(bc["Gfix"][arm], bfix[arm])
        if debug is not None:
            debug.setdefault("folds", {})[arm] = folds
            debug.setdefault("bfix", {})[arm] = bfix[arm]
    out = dict(rep=int(rep))
    if do_cv:
        choice = cv.argmax(axis=1)
        G, b = np.empty((F, d, d)), np.empty((F, d))
        for f in range(F):
            cmul = CV_GRID[choice[f]]
            if math.isinf(cmul):
                G[f], b[f] = bc["Gfix"]["sref_fixed"][f], bfix["sref_fixed"][f]
            else:
                G[f], b[f] = GG[f"sref_n0_{cmul}"][f, :d, :d], GG[f"sref_n0_{cmul}"][f, :d, d]
        zetas["sref_cv"], _, res["sref_cv"], solve_fail["sref_cv"] = _estimate(G, b)
        out["cv_choice"] = [int(i) for i in choice]
        n_train = float(bc["sizes"].sum()) - bc["sizes"].sum(axis=0)             # inner held-out shots per outer fold
        out["cv_score_rel"] = [float(x) for x in ((cv - cv.max(axis=1, keepdims=True)) / n_train[:, None]).mean(axis=0)]
        if debug is not None:
            debug["cv_total"] = cv
    # ---- exact nonlinear plug-in E_PDFT for selected arms
    nl = {}
    V, exact_F = system.chart.V, c["exact"]["E_PDFT"]
    for arm in c["nl_arms"]:
        try:
            with np.errstate(all="ignore"):
                nl[arm] = float(1e3 * (system.energies(V @ zetas[arm])[1] - exact_F))
        except Exception:                                             # noqa: BLE001  (unphysical 2-RDM)
            nl[arm] = math.nan
    out.update(arms={a: res[a] for a in arms}, nl=nl,
               lam={k: (lam_sum[k] / n_ff if n_ff else math.nan) for k in lam_sum},
               lamw={k: (lam_wsum[k] / w_ff if w_ff else math.nan) for k in lam_wsum},
               lam_bin={k: [float(v / m) if m else math.nan for v, m in zip(lam_bin[k], n_bin)] for k in lam_bin},
               n_bin=[int(m) for m in n_bin],
               chol_fail=chol_fail, solve_fail=solve_fail, n_fallback=n_fallback, cv_skipped=cv_skipped,
               n_distinct=n_distinct, n_const=n_const, n_lam0=n_lam0, sec=round(time.time() - t0, 3))
    if debug is not None:
        debug["zetas"] = zetas
    return out


def _work(task):
    budget, reps = task
    return budget, [run_rep(budget, r) for r in reps]


# ====================================================================== statistics over repetitions
def _rmse(x):
    return float(np.sqrt(np.mean(np.square(x))))


def summarize(per_rep, bound_H, bound_F, arms, n_boot: int = N_BOOT):
    """Summary statistics of one budget from the per-repetition records (list of dicts from run_rep).

    A repetition in which an arm has no finite estimate (numerical breakdown of its weights) is counted in
    ``n_failed`` and left out of the statistics of that arm; a paired ratio uses the repetitions in which both
    arms have an estimate.  All bootstrap statistics resample the repetitions (the same resamples for all arms).
    """
    R = len(per_rep)
    arr = {a: np.array([r["arms"][a] for r in per_rep], dtype=float) for a in arms}          # (R, 6)
    good = {a: np.isfinite(arr[a][:, 0]) & np.isfinite(arr[a][:, 1]) for a in arms}
    rng = np.random.default_rng(20261207)
    idx = rng.integers(0, R, size=(n_boot, R)) if R > 1 else np.zeros((1, 1), dtype=int)

    def ratio_ci(num, den, ok):
        num, den = np.where(ok, num, 0.0), np.where(ok, den, 0.0)
        if den.sum() <= 0.0:
            return [math.nan, math.nan, math.nan]
        ratio = float(num.sum() / den.sum())
        if R < 2:
            return [ratio, math.nan, math.nan]
        with np.errstate(all="ignore"):
            boot = num[idx].sum(axis=1) / den[idx].sum(axis=1)
        lo, hi = np.nanpercentile(boot, [2.5, 97.5])
        return [ratio, float(lo), float(hi)]

    def mse_ratios(a, b):
        """Paired MSE ratios a / b of E_H, E_PDFT(linearised) and of their sum: [ratio, lo, hi] each."""
        ok, xa, xb = good[a] & good[b], arr[a], arr[b]
        with np.errstate(all="ignore"):
            aH, aF, bH, bF = xa[:, 0] ** 2, xa[:, 1] ** 2, xb[:, 0] ** 2, xb[:, 1] ** 2
        return dict(H=ratio_ci(aH, bH, ok), F=ratio_ci(aF, bF, ok), sum=ratio_ci(aH + aF, bH + bF, ok))

    summary = {}
    for a in arms:
        x, ok = arr[a], good[a]
        n_ok = int(ok.sum())
        s = dict(n=R, n_failed=R - n_ok)
        for key, col, bound in (("H", 0, bound_H), ("F", 1, bound_F)):
            e = x[ok, col]
            if n_ok == 0:
                continue
            mse = float(np.mean(e ** 2))
            s[f"rmse_{key}"] = math.sqrt(mse)
            s[f"rmse_{key}_se"] = float(np.std(e ** 2, ddof=1) / math.sqrt(n_ok) / (2.0 * math.sqrt(mse))) if n_ok > 1 and mse > 0 else math.nan
            s[f"bias_{key}"] = float(e.mean())
            s[f"bias_{key}_se"] = float(e.std(ddof=1) / math.sqrt(n_ok)) if n_ok > 1 else math.nan
            s[f"over_bound_{key}"] = math.sqrt(mse) / bound
            s[f"max_abs_{key}"] = float(np.abs(e).max())
            s[f"median_abs_{key}"] = float(np.median(np.abs(e)))
            q = np.percentile(np.abs(e) / bound, [50.0, 90.0, 95.0, 99.0])
            s[f"tail_{key}"] = dict(q50=float(q[0]), q90=float(q[1]), q95=float(q[2]), q99=float(q[3]),
                                    max=float(np.abs(e).max() / bound), frac_gt3=float(np.mean(np.abs(e) > 3.0 * bound)))
        r = mse_ratios(a, BASELINE)
        s["mse_ratio_H"], s["mse_ratio_F"], s["mse_ratio_sum"] = r["H"], r["F"], r["sum"]
        for key, col, cf, cm in (("H", 0, 2, 4), ("F", 1, 3, 5)):                               # the two error bars
            for kind, cb in (("fold", cf), ("model", cm)):
                e, bar = x[:, col], x[:, cb]
                okb = ok & np.isfinite(bar)
                d = dict(n=int(okb.sum()))
                if okb.any():
                    eb, bb = e[okb], bar[okb]
                    rm = _rmse(eb)
                    d.update(mean_over_rmse=float(bb.mean() / rm), rms_over_rmse=float(_rmse(bb) / rm),
                             cover1=float(np.mean(np.abs(eb) <= bb)), cover2=float(np.mean(np.abs(eb) <= 2.0 * bb)))
                    if R > 1:                                         # mean(bar) / rmse = sum(bar) / sqrt(n sum(e^2))
                        bw, ew, cw = np.where(okb, bar, 0.0), np.where(okb, e * e, 0.0), okb.astype(float)
                        with np.errstate(all="ignore"):
                            boot = bw[idx].sum(axis=1) / np.sqrt(ew[idx].sum(axis=1) * cw[idx].sum(axis=1))
                        d["mean_over_rmse_se"] = float(np.nanstd(boot))
                s[f"bar_{kind}_{key}"] = d
        nl = np.array([r["nl"].get(a, math.nan) for r in per_rep], dtype=float)
        if a in per_rep[0]["nl"]:
            okn = np.isfinite(nl) & ok
            d = dict(n=int(okn.sum()))
            if okn.any():
                eF = x[okn, 1]
                d.update(rmse=_rmse(nl[okn]), bias=float(nl[okn].mean()),
                         bias_se=float(nl[okn].std(ddof=1) / math.sqrt(okn.sum())) if okn.sum() > 1 else math.nan,
                         over_bound=_rmse(nl[okn]) / bound_F, linearised_over_bound=_rmse(eF) / bound_F,
                         remainder_rms=_rmse(nl[okn] - eF), remainder_mean=float(np.mean(nl[okn] - eF)),
                         remainder_median_abs=float(np.median(np.abs(nl[okn] - eF))))
            s["nl"] = d
        s["chol_fail"] = int(sum(r["chol_fail"].get(a, 0) for r in per_rep))
        s["solve_fail"] = int(sum(r["solve_fail"].get(a, 0) for r in per_rep))
        summary[a] = s
    diag = dict(n_fallback=int(sum(r["n_fallback"] for r in per_rep)),
                cv_skipped=int(sum(r["cv_skipped"] for r in per_rep)),
                sec_per_rep=float(np.mean([r["sec"] for r in per_rep])),
                distinct_outcomes_summed_over_frames=float(np.mean([r["n_distinct"] for r in per_rep])),
                const_train_frame_folds_per_rep=float(np.mean([r.get("n_const", math.nan) for r in per_rep])),
                reps_with_const_train=float(np.mean([r.get("n_const", math.nan) > 0 for r in per_rep])),
                lam0_frame_folds_per_rep=float(np.mean([r.get("n_lam0", math.nan) for r in per_rep])),
                extra_pairs={f"{a}/{b}": mse_ratios(a, b) for a, b in EXTRA_PAIRS if a in arr and b in arr})
    for key in ("lam_iso", "lam_diagr", "lam_diagy"):
        v = np.array([r["lam"][key] for r in per_rep], dtype=float)
        w = np.array([r["lamw"][key] for r in per_rep], dtype=float)
        diag[key] = dict(mean=float(np.nanmean(v)) if np.isfinite(v).any() else math.nan,
                         sd_over_reps=float(np.nanstd(v)) if np.isfinite(v).any() else math.nan,
                         shot_weighted_mean=float(np.nanmean(w)) if np.isfinite(w).any() else math.nan)
        bins = np.array([r["lam_bin"][key] for r in per_rep], dtype=float)                   # (R, n_bins)
        diag[key]["by_train_shots_per_dim"] = [float(np.nanmean(col)) if np.isfinite(col).any() else None for col in bins.T]
    diag["frame_folds_by_train_shots_per_dim"] = [float(x) for x in np.mean([r["n_bin"] for r in per_rep], axis=0)]
    diag["train_shots_per_dim_bins"] = list(LAM_BINS)
    if "cv_choice" in per_rep[0]:
        ch = np.array([r["cv_choice"] for r in per_rep])
        diag["cv_choice_fraction"] = {("inf" if math.isinf(c) else str(c)): float(np.mean(ch == i))
                                      for i, c in enumerate(CV_GRID)}
        diag["cv_score_rel_per_shot"] = {("inf" if math.isinf(c) else str(c)): float(np.mean([r["cv_score_rel"][i] for r in per_rep]))
                                         for i, c in enumerate(CV_GRID)}
    return summary, diag


# ====================================================================== commands
def _write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj))
    os.replace(tmp, path)


def cmd_run(args):
    t0 = time.time()
    out_path = Path(args.out) if args.out else HERE / "results" / f"{system_tag(args.system)}.json"
    setup_context(args.system, args.design, args.n_workers, args.arms, args.seed)
    meta, arms = CTX["meta"], CTX["arms"]
    print(f"[{args.system}] setup {meta['setup_sec']} s: K={meta['K']} d_meas={meta['d_meas']} p={meta['p_min']}..{meta['p_max']} "
          f"n_det={meta['n_det']} frames with floored directions: {meta['frames_with_floored_directions']} "
          f"(total {meta['floored_directions_total']}); arms: {' '.join(arms)}", flush=True)
    result = dict(meta=meta, budgets={})
    if out_path.exists():                                             # resume: keep repetitions of the same setting
        old = json.loads(out_path.read_text())
        same = all(old.get("meta", {}).get(k) == meta[k] for k in ("system", "version", "design_hash", "seed", "arms"))
        if same:
            result["budgets"] = old["budgets"]
            print(f"[{args.system}] resuming from {out_path}: "
                  + ", ".join(f"B={b}: {len(v['per_rep'])} reps" for b, v in old["budgets"].items()), flush=True)
        else:
            print(f"[{args.system}] {out_path} belongs to another setting and will be overwritten", flush=True)
    tasks = []
    for budget in args.budgets:
        info = setup_budget(budget)
        entry = result["budgets"].setdefault(str(budget), dict(per_rep=[]))
        entry.update(info)
        done = {r["rep"] for r in entry["per_rep"]}
        todo = [r for r in range(args.reps) if r not in done]
        chunk = args.chunk or (4 if budget <= 300_000 else 2)
        tasks += [(budget, todo[i:i + chunk]) for i in range(0, len(todo), chunk)]
        print(f"[{args.system}] B={budget}: bound H/F = {info['bound_H']:.3f}/{info['bound_F']:.3f} mEh, shots per frame "
              f"{info['shots_min']}..{info['shots_max']} (median {info['shots_median']:.0f}), {len(todo)} reps to run", flush=True)

    def absorb(budget, records):
        entry = result["budgets"][str(budget)]
        entry["per_rep"] = sorted(entry["per_rep"] + records, key=lambda r: r["rep"])
        entry["summary"], entry["diagnostics"] = summarize(entry["per_rep"], entry["bound_H"], entry["bound_F"], arms)
        result["meta"]["elapsed_sec"] = round(time.time() - t0, 1)
        _write_json(out_path, result)
        s, o = entry["summary"][BASELINE], entry["summary"].get("oracle_true")
        print(f"[{args.system}] B={budget} reps={len(entry['per_rep']):4d} t={time.time() - t0:7.0f}s "
              f"{entry['diagnostics']['sec_per_rep']:.2f} s/rep | {BASELINE}: RMSE/bound H {s['over_bound_H']:.3f} F {s['over_bound_F']:.3f}"
              + (f" | oracle_true: {o['over_bound_H']:.3f} {o['over_bound_F']:.3f}" if o else ""), flush=True)

    if tasks:
        if args.n_workers > 1:
            with mp.get_context("fork").Pool(args.n_workers) as pool:
                for budget, records in pool.imap_unordered(_work, tasks):
                    absorb(budget, records)
        else:
            for task in tasks:
                absorb(*_work(task))
    else:                                                             # nothing to run: refresh the summaries
        for budget in args.budgets:
            absorb(budget, [])
    print(f"[{args.system}] done in {time.time() - t0:.0f} s -> {out_path}", flush=True)


def cmd_synth(args):
    system, ref, model, tasks, family = build_problem(args.system)
    load_or_synthesize_design(args.system, model, family, args.design)


def cmd_selftest(args):
    """Consistency checks of the generic statistics, of every arm against brute force, and against tads."""
    ok_all = True

    def check(label, value, tol):
        nonlocal ok_all
        ok = bool(value <= tol)
        ok_all &= ok
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}: {value:.3e} (tol {tol:.0e})", flush=True)

    setup_context(args.system, args.design, 1, None, args.seed, check_bound=True)
    c = CTX
    system, items, design, Qs, d = c["system"], c["items"], c["design"], c["Q"], c["d"]
    oracle, chart = system.oracle, system.chart
    meta = c["meta"]
    print(f"[{args.system}] K={meta['K']} d_meas={d} p={meta['p_min']}..{meta['p_max']} n_det={meta['n_det']} "
          f"n_stat={meta['n_stat']}; floored directions: {meta['floored_directions_total']} in "
          f"{meta['frames_with_floored_directions']} frames; cond(T_ref) max {meta['cond_T_max']:.2e}", flush=True)
    info = setup_budget(args.budget)
    bc = c["budgets"][args.budget]
    print(f"  bound H/F at B={args.budget}: {info['bound_H']:.4f}/{info['bound_F']:.4f} mEh (task_variances; the copy "
          f"from the setup agrees to 1e-8); training shots / p: {info['train_over_p_min']:.1f}..{info['train_over_p_max']:.1f}")

    # (a) statistics of outcomes against the full table
    if oracle.n_det <= 100:
        table = oracle.statistics_table()
        ia, ib = np.divmod(np.arange(oracle.n_det ** 2), oracle.n_det)
        check("outcome_statistics vs oracle.statistics_table() (all outcomes)",
              float(np.abs(outcome_statistics(oracle, ia, ib) - table).max()), 0.0)
    # (b) measurement model (limited by the symmetry purity of the CASCI vector of the system builder: co 3e-9)
    check("max_k |A_k zeta_exact - E[r_k]| (exact means of the oracle)",
          max(float(np.abs(it["A"] @ c["zeta_exact"] - it["mu_r"]).max()) for it in items), 1e-7)
    # (c) one repetition with all internals: the first one in which every frame-fold has fluctuating training shots.
    # (If all training shots of a frame-fold are identical, S_emp = 0 and the arms with a data-driven scale weight
    # that frame-fold 1e10 - 1e12 times too much; their normal equations are then too ill-conditioned for a
    # comparison with tads to 1e-10.)
    def tads_records(dbg, target=True):
        return [FrameRecord(items[k]["A"], np.asarray(bc["sizes"][k]), dbg["fd"][k].mean, dbg["fd"][k].cov,
                            items[k]["T"] if target else None) for k in range(len(items)) if bc["sizes"][k].any()]

    rep = 0
    while True:
        dbg = {}
        t0 = time.time()
        out = run_rep(args.budget, rep, debug=dbg)
        if out["n_const"] == 0 or rep == 20:
            break
        diff = float(np.abs(dbg["zetas"]["iso_20p"] - cross_fitted_gls(tads_records(dbg, False)).zeta).max())
        print(f"  repetition {rep}: {out['n_const']} frame-fold(s) with identical training shots; iso_20p vs tads(no target): "
              f"max |zeta diff| {diff:.1e}, cond(pooled information) {np.linalg.cond(dbg['info']['iso_20p']):.1e} vs "
              f"{np.linalg.cond(dbg['info']['sref_n0_20']):.1e} for sref_n0_20; errors of E_H (mEh): "
              + ", ".join(f"{a} {out['arms'][a][0]:+.1f}" for a in ("sref_n0_20", "iso_lw", "iso_20p", "diagr_lw_tiny", "diagy_lw_tiny",
                                                                 "diagy_lw_jeff", "diagy_n0", "wls_jeff")) + " -> next repetition")
        rep += 1
    print(f"  repetition {rep}: {time.time() - t0:.2f} s (of which nonlinear E_PDFT for {len(c['nl_arms'])} arms); "
          f"distinct outcomes per frame {out['n_distinct'] / len(items):.0f}; fallbacks {out['n_fallback']}; "
          f"Cholesky failures {sum(out['chol_fail'].values())}; solve failures {sum(out['solve_fail'].values())}")
    worst_m = worst_c = 0.0
    for k in list(dbg["fd"])[:8]:
        fd, it, Q = dbg["fd"][k], items[k], Qs[items[k]["coupled"]]
        for f in range(F):
            if fd.sizes[f] == 0:
                continue
            cnt = np.zeros(oracle.n_det ** 2)
            cnt[dbg["uniq"][k]] = fd.C[f]
            mu, sig = oracle.moments(cnt.reshape(oracle.n_det, oracle.n_det) / fd.sizes[f])   # as Acquisition.simulate
            worst_m = max(worst_m, float(np.abs(Q.T @ (mu - it["y0"]) - fd.mean[f]).max()))
            worst_c = max(worst_c, float(np.abs(Q.T @ sig @ Q - fd.cov[f]).max()))
    check("fold means vs oracle.moments(counts / n) (8 frames)", worst_m, 1e-12)
    check("fold covariances vs oracle.moments(counts / n) (8 frames)", worst_c, 1e-12)

    # (d) tads on the same records
    records = tads_records(dbg)
    Cm = c["Cm"]
    est = cross_fitted_gls(records)
    z = dbg["zetas"]
    check("sref_n0_20 vs tads.cross_fitted_gls: max |zeta - zeta_tads|", float(np.abs(z["sref_n0_20"] - est.zeta).max()), 1e-10)
    check("sref_n0_20 vs tads: max |fold estimates|", float(np.abs(dbg["folds"]["sref_n0_20"] - est.folds).max()), 1e-10)
    check("sref_n0_20 vs tads: |E_H - E_H,tads| (Eh)", abs(float(Cm[0] @ (z["sref_n0_20"] - est.zeta))), 1e-10)
    check("sref_n0_20 vs tads: relative error of the pooled information",
          float(np.abs(dbg["info"]["sref_n0_20"] - est.information).max() / np.abs(est.information).max()), 1e-10)
    r = out["arms"]["sref_n0_20"]
    check("fold-scatter bar of E_H vs Estimate.linear (mEh)", abs(r[2] - 1e3 * est.linear(Cm[0])[1]), 1e-9)
    check("model bar of E_H vs Estimate.model_stderr (mEh)", abs(r[4] - 1e3 * est.model_stderr(Cm[0])), 1e-9)
    for cmul in N0_GRID:
        p_all = {it["A"].shape[0] for it in items}
        if len(p_all) == 1:
            e2 = cross_fitted_gls(records, pseudo_shots=cmul * p_all.pop())
            check(f"sref_n0_{cmul} vs tads(pseudo_shots={cmul} p): max |zeta diff|",
                  float(np.abs(z[f"sref_n0_{cmul}"] - e2.zeta).max()), 1e-10)
    e3 = cross_fitted_gls(records, mode="target")
    check("sref_fixed vs tads(mode='target'): max |zeta diff|", float(np.abs(z["sref_fixed"] - e3.zeta).max()), 1e-10)
    rec_iso = [FrameRecord(rr.A, rr.n, rr.mean, rr.cov, None) for rr in records]
    e4 = cross_fitted_gls(rec_iso)
    check("iso_20p vs tads(no target): max |zeta diff|", float(np.abs(z["iso_20p"] - e4.zeta).max()), 1e-10)

    # (e) brute force on explicit per-shot arrays: empirical covariance, intensities, targets
    worst = {k: 0.0 for k in ("S_emp", "sum_r4/LW", "lam_diagr", "lam_diagy", "diagr_lw_tiny", "diagy_lw_tiny",
                              "diagy_lw_jeff", "diagy_n0", "wls_jeff", "iso_lw_lam")}
    frames_bf = sorted(dbg["fd"], key=lambda k: bc["shots"][k])
    frames_bf = frames_bf[:3] + frames_bf[-2:]                       # smallest and largest frames
    for k in frames_bf:
        fd, it, Q = dbg["fd"][k], items[k], Qs[items[k]["coupled"]]
        p = Q.shape[1]
        for f in (0, 3):
            covs, diag = dbg["covs"][(k, f)]
            c_tr = (fd.C_tot - fd.C[f]).astype(int)
            Ys = np.repeat(fd.Y, c_tr, axis=0)                       # one row per training shot
            Rs = (Ys - it["y0"]) @ Q
            n = len(Ys)
            S_r = np.cov(Rs.T, bias=False)
            S_y = np.cov(Ys.T, bias=False)
            worst["S_emp"] = max(worst["S_emp"], float(np.abs(covs["sref_n0_1"] * (n + p) - p * 0.5 * (it["T"] + it["T"].T) - n * S_r).max()) / n)

            def schaefer_strimmer(X):
                Xc = X - X.mean(axis=0)
                num = den = 0.0
                S = np.cov(X.T, bias=False)
                for i in range(X.shape[1]):
                    w = Xc[:, i:i + 1] * Xc                         # (n, dim): w_kij for fixed i
                    var = n / (n - 1.0) ** 3 * np.sum((w - w.mean(axis=0)) ** 2, axis=0)
                    var[i] = 0.0
                    num += var.sum()
                    den += np.sum(S[i] ** 2) - S[i, i] ** 2
                return float(np.clip(num / den, 0.0, 1.0))

            lam_r, lam_y = schaefer_strimmer(Rs), schaefer_strimmer(Ys)
            worst["lam_diagr"] = max(worst["lam_diagr"], abs(lam_r - diag["lam_diagr"]))
            worst["lam_diagy"] = max(worst["lam_diagy"], abs(lam_y - diag["lam_diagy"]))
            eye = np.eye(p)
            S = (1 - lam_r) * S_r + lam_r * np.diag(np.diag(S_r))
            worst["diagr_lw_tiny"] = max(worst["diagr_lw_tiny"], float(np.abs(S + max(1e-7 * np.trace(S) / p, 1e-10) * eye - covs["diagr_lw_tiny"]).max()))
            S = Q.T @ ((1 - lam_y) * S_y + lam_y * np.diag(np.diag(S_y))) @ Q
            worst["diagy_lw_tiny"] = max(worst["diagy_lw_tiny"], float(np.abs(S + max(1e-7 * np.trace(S) / p, 1e-10) * eye - covs["diagy_lw_tiny"]).max()))
            qj = (Ys.sum(axis=0) + 0.5) / (n + 1.0)
            vj = qj * (1 - qj)
            S = Q.T @ ((1 - lam_y) * S_y + lam_y * np.diag(vj)) @ Q
            worst["diagy_lw_jeff"] = max(worst["diagy_lw_jeff"], float(np.abs(S + 1e-12 * np.trace(S) / p * eye - covs["diagy_lw_jeff"]).max()))
            TJ = Q.T @ np.diag(vj) @ Q
            worst["diagy_n0"] = max(worst["diagy_n0"], float(np.abs((n * S_r + 20 * p * TJ) / (n + 20 * p) - covs["diagy_n0"]).max()))
            worst["wls_jeff"] = max(worst["wls_jeff"], float(np.abs(TJ - covs["wls_jeff"]).max()))
            Xc = Rs - Rs.mean(axis=0)
            sum_r4 = float(np.sum(np.sum(Xc * Xc, axis=1) ** 2))
            S_lw = R16_LW(0.5 * (S_r + S_r.T), sum_r4, n)
            worst["sum_r4/LW"] = max(worst["sum_r4/LW"], float(np.abs(S_lw - covs["iso_lw"]).max()))
            # textbook Ledoit-Wolf (2004) intensity from the per-shot data: b^2 / d^2
            Sb = Xc.T @ Xc / n
            mu = np.trace(Sb) / p
            d2 = np.sum((Sb - mu * eye) ** 2)
            b2 = sum(np.sum((np.outer(x, x) - Sb) ** 2) for x in Xc) / n ** 2
            worst["iso_lw_lam"] = max(worst["iso_lw_lam"], abs(min(b2 / d2, 1.0) - diag["lam_iso"]))
    print(f"  brute force on per-shot arrays, frames {frames_bf} (shots {[int(bc['shots'][k]) for k in frames_bf]}), folds 0 and 3:")
    for key, val in worst.items():
        check(f"    {key}: max abs deviation", val, 1e-9)

    # (f) brute-force CV score
    worst_cv = 0.0
    for k in frames_bf:
        fd, it = dbg["fd"][k], items[k]
        p = it["A"].shape[0]
        T = 0.5 * (it["T"] + it["T"].T)
        brute = np.zeros((F, len(CV_GRID)))
        for o in range(F):
            for j in range(F):
                if j == o or fd.sizes[j] == 0:
                    continue
                three = [x for x in range(F) if x not in (o, j)]
                c3 = fd.C[three].sum(axis=0).astype(int)
                R3 = np.repeat(fd.R, c3, axis=0)
                Rj = np.repeat(fd.R, fd.C[j].astype(int), axis=0)
                n3, m3 = len(R3), R3.mean(axis=0)
                S3 = np.cov(R3.T, bias=False)
                Sig = (Rj - m3).T @ (Rj - m3) / len(Rj)
                for i, cmul in enumerate(CV_GRID):
                    S = T if math.isinf(cmul) else (n3 * S3 + cmul * p * T) / (n3 + cmul * p)
                    brute[o, i] += -0.5 * len(Rj) * (np.linalg.slogdet(S)[1] + np.trace(np.linalg.solve(S, Sig)))
        worst_cv = max(worst_cv, float(np.abs(brute - dbg["cv"][k]).max() / np.abs(brute).max()))
    check("CV quasi-likelihood vs brute force (relative)", worst_cv, 1e-9)
    print(f"  CV choice of repetition {rep} per outer fold (multiples of p): {[CV_GRID[i] for i in out['cv_choice']]}")

    # (f2) degenerate training sample (all training shots identical: S_emp = 0, intensities 0 / 0 -> 1)
    k0 = frames_bf[0]
    fd, it, Q = dbg["fd"][k0], items[k0], Qs[items[k0]["coupled"]]
    p = Q.shape[1]
    Cd = np.zeros((F, 2))
    Cd[:, 0] = 8.0
    Cd[0] = (4.0, 4.0)                                               # the second outcome occurs in fold 0 only
    fdd = FrameData(fd.Y[:2], Cd, Cd.sum(axis=1).astype(int), Q, it["y0"])
    covs, diag = training_covariances(fdd, it["T"], 0, set(DATA_ARMS))
    qj = (32.0 * fd.Y[0] + 0.5) / 33.0
    TJ = (Q.T * (qj * (1.0 - qj))) @ Q
    check("degenerate training sample: |lam - 1| of iso_lw, diagr, diagy",
          max(abs(diag[key] - 1.0) for key in ("lam_iso", "lam_diagr", "lam_diagy")), 0.0)
    check("degenerate training sample: diagy_lw_jeff = Jeffreys target", float(np.abs(covs["diagy_lw_jeff"] - TJ).max()), 1e-12)
    check("degenerate training sample: tiny-floor arms and iso_lw equal 1e-10 I",
          max(float(np.abs(covs[a] - 1e-10 * np.eye(p)).max()) for a in ("iso_lw", "diagr_lw_tiny", "diagy_lw_tiny")), 1e-14)
    n_bad = 0
    for a, S in covs.items():
        try:
            np.linalg.cholesky(S)
        except np.linalg.LinAlgError:
            n_bad += 1
    check("degenerate training sample: arms whose S is not positive definite", n_bad, 0)
    print(f"    (weights of this frame-fold relative to sref_n0_20, tr(S_sref^-1)^-1 tr(S^-1): "
          + ", ".join(f"{a} {np.trace(np.linalg.inv(covs[a])) / np.trace(np.linalg.inv(covs['sref_n0_20'])):.1e}"
                      for a in ("iso_lw", "iso_20p", "diagr_lw_tiny", "diagy_lw_tiny", "diagy_lw_jeff", "diagy_n0", "wls_jeff")) + ")")

    # (g) oracle_true: normal equations (Cholesky) vs least squares on the stacked whitened system
    f = 0
    rows, rhs = [], []
    for k, it in enumerate(items):
        nf = bc["sizes"][k][f]
        if nf:
            ev, U = np.linalg.eigh(it["S_true"])
            Wh = (U / np.sqrt(np.maximum(ev, ORACLE_FLOOR * ev[-1]))).T
            rows.append(math.sqrt(nf) * Wh @ it["A"])
            rhs.append(math.sqrt(nf) * Wh @ dbg["fd"][k].mean[f])
    zls = np.linalg.lstsq(np.vstack(rows), np.concatenate(rhs), rcond=None)[0]
    check("oracle_true fold 0: Cholesky of the normal equations vs lstsq, |Delta(E_H, E_PDFT)| (mEh)",
          float(np.abs(1e3 * Cm @ (dbg["folds"]["oracle_true"][f] - zls)).max()), 1e-5)
    # (h) nonlinear plug-in at the exact state
    t0 = time.time()
    e = system.energies(chart.V @ c["zeta_exact"])
    print(f"  system.energies: {time.time() - t0:.3f} s per call")
    check("E_H(V zeta_exact) - E_CASCI (Eh)", abs(e[0] - c["exact"]["E_H"]), 1e-9)
    check("E_PDFT(V zeta_exact) - E_PDFT(exact) (Eh)", abs(e[1] - c["exact"]["E_PDFT"]), 1e-9)
    print(f"  errors of repetition {rep} (mEh): " + ", ".join(f"{a}: {out['arms'][a][0]:+.2f}/{out['arms'][a][1]:+.2f}" for a in c["arms"]))
    print(f"  mean intensities of repetition {rep}: {out['lam']}")
    print("SELFTEST " + ("PASSED" if ok_all else "FAILED"), flush=True)
    return ok_all


def cmd_diagnose(args):
    """Why arms fail: concentration of the outcome distributions and calibration of the covariances S of the arms.

    For every frame-fold of a few repetitions, the generalized eigenvalues g of (S_true, S) are the ratios of the true
    to the assumed variance of the held-out statistics along the principal directions: g = 1 is a calibrated weight,
    g >> 1 a direction that is weighted g times too much.  (Single process.)
    """
    setup_context(args.system, args.design, 1, None, args.seed)
    c = CTX
    items = c["items"]
    pmax = np.array([float(np.diff(it["cdf"], prepend=0.0).max()) for it in items])
    for budget in args.budgets:
        setup_budget(budget)
        shots = c["budgets"][budget]["shots"]
        n_tr = np.floor(0.8 * shots)
        p_const = pmax ** n_tr
        print(f"[{args.system}] B={budget}: largest outcome probability of a frame: median {np.median(pmax):.3f}, max {pmax.max():.3f}; "
              f"expected number of frame-folds per repetition whose training shots are all identical: {F * p_const.sum():.3g}; "
              "most concentrated frames: " + "; ".join(f"frame {k}: P_max {pmax[k]:.3f}, {int(shots[k])} shots, P(training shots "
                                                         f"identical) {p_const[k]:.2g}" for k in np.argsort(-pmax)[:3]), flush=True)
        arms = [a for a in ALL_ARMS if a in c["data_arms"] or a == "sref_fixed"]
        gmax, gmean, bad = {a: [] for a in arms}, {a: [] for a in arms}, {a: 0 for a in arms}
        for rep in range(args.reps):
            dbg = {}
            run_rep(budget, rep, debug=dbg)
            for (k, f), (covs, _) in dbg["covs"].items():
                S_true = items[k]["S_true"]
                for a in arms:
                    try:
                        L = np.linalg.cholesky(items[k]["T"] if a == "sref_fixed" else covs[a])
                    except np.linalg.LinAlgError:
                        bad[a] += 1
                        continue
                    X = solve_triangular(L, S_true, lower=True, check_finite=False)
                    g = np.linalg.eigvalsh(solve_triangular(L, X.T, lower=True, check_finite=False))
                    gmax[a].append(g[-1])
                    gmean[a].append(g.mean())
        print(f"  ratio g of the true to the assumed variance over {len(gmax[BASELINE])} frame-folds of {args.reps} repetitions\n"
              "  | arm | largest g of a frame-fold: median | 90% | max | mean g of a frame-fold: median | max | S not pos. def. |\n"
              "  |---|---|---|---|---|---|---|")
        for a in arms:
            q = np.percentile(gmax[a], [50, 90, 100])
            print(f"  | {a} | {q[0]:.3g} | {q[1]:.3g} | {q[2]:.3g} | {np.median(gmean[a]):.3g} | {np.max(gmean[a]):.3g} | {bad[a]} |", flush=True)


# ---------------------------------------------------------------------- tables
ARM_LABEL = {"sref_n0_1": "sref_n0, n0/p = 1 (aux)", "sref_n0_2": "sref_n0, n0/p = 2", "sref_n0_5": "sref_n0, n0/p = 5",
             "sref_n0_20": "sref_n0, n0/p = 20 (baseline)", "sref_n0_80": "sref_n0, n0/p = 80", "sref_n0_320": "sref_n0, n0/p = 320"}


def _num(x, signed: bool = False) -> str:
    """Compact number without exponent: two decimals below 10, one below 100, none above."""
    if x is None or not math.isfinite(x):
        return "nan"
    ax = abs(x)
    return format(x, ("+" if signed else "") + (".0f" if ax >= 99.5 else ".1f" if ax >= 9.95 else ".2f"))


def split_ratio(per_rep, a, mask, n_boot: int = N_BOOT) -> str:
    """Paired MSE ratio a / baseline of MSE(E_H) + MSE(E_PDFT) over the repetitions of ``mask``, as text with a 95%
    percentile-bootstrap CI (resampling these repetitions; no CI below 10 repetitions; "–" without repetitions)."""
    xa = np.array([r["arms"][a][:2] for r in per_rep], dtype=float)[mask]
    xb = np.array([r["arms"][BASELINE][:2] for r in per_rep], dtype=float)[mask]
    ok = np.isfinite(xa).all(axis=1) & np.isfinite(xb).all(axis=1)
    num, den = np.square(xa[ok]).sum(axis=1), np.square(xb[ok]).sum(axis=1)
    n = len(num)
    if n == 0:
        return "–"
    text = _num(float(num.sum() / den.sum()))
    if n >= 10:
        idx = np.random.default_rng(20261207).integers(0, n, size=(n_boot, n))
        lo, hi = np.percentile(num[idx].sum(axis=1) / den[idx].sum(axis=1), [2.5, 97.5])
        text += f" [{_num(float(lo))}, {_num(float(hi))}]"
    return text


def build_tables(files):
    """Markdown tables (list of lines) from result files; a system is a column of a budget it was run at.
    A column marked with * was run with a design given by --design (not the cached default design of the system)."""
    data = [json.loads(Path(p).read_text()) for p in files]
    budgets = sorted({int(b) for dset in data for b, e in dset["budgets"].items() if "summary" in e})
    arms = [a for a in ALL_ARMS if any(a in dset["meta"]["arms"] for dset in data)]
    out = []

    def entry(dset, B):
        e = dset["budgets"].get(str(B))
        return e if e is not None and "summary" in e else None

    def other_design(dset):
        return Path(dset["meta"]["design_path"]).name != dset["meta"]["tag"] + ".pkl"

    def col(dset):
        return dset["meta"]["tag"] + ("*" if other_design(dset) else "")

    def table(title, head, rows, B, fn):
        """``rows``: list of (list of row labels, key); ``fn(entry, key)`` -> cell text (KeyError / None: no entry)."""
        dsets = [dset for dset in data if entry(dset, B) is not None]
        out.append(f"\n{title}\n")
        out.append("| " + " | ".join(list(head) + [col(dset) for dset in dsets]) + " |")
        out.append("|" + "---|" * (len(head) + len(dsets)))
        for labels, key in rows:
            cells = []
            for dset in dsets:
                try:
                    text = fn(entry(dset, B), key)
                except KeyError:
                    text = None
                cells.append("–" if text is None else text)
            out.append("| " + " | ".join(list(labels) + cells) + " |")

    arm_rows = [([ARM_LABEL.get(a, a)], a) for a in arms]
    failed = lambda s: f" †{s['n_failed']}" if s.get("n_failed") else ""                    # noqa: E731

    out.append("### Setting\n")
    out.append("| system | K | d_meas | p | budget | GLS bound E_H / E_PDFT (mEh) | baseline RMSE ± s.e. E_H / E_PDFT (mEh) | "
               "shots per frame min / median / max | training shots / p: min / median | frame-folds with n_tr/p < 2, 2–10, ≥ 10 | reps | s/rep |")
    out.append("|" + "---|" * 12)
    for dset in data:
        m = dset["meta"]
        for B in budgets:
            e = entry(dset, B)
            if e is None:
                continue
            s = e["summary"][BASELINE]
            out.append(f"| {col(dset)} | {m['K']} | {m['d_meas']} | {m['p_max']} | {B} | {e['bound_H']:.3f} / {e['bound_F']:.3f} | "
                       f"{s['rmse_H']:.3f} ± {s['rmse_H_se']:.3f} / {s['rmse_F']:.3f} ± {s['rmse_F_se']:.3f} | "
                       f"{e['shots_min']} / {e['shots_median']:.0f} / {e['shots_max']} | {e['train_over_p_min']:.1f} / {e['train_over_p_median']:.1f} | "
                       + ", ".join(f"{x:.0f}" for x in e["diagnostics"]["frame_folds_by_train_shots_per_dim"])
                       + f" | {len(e['per_rep'])} | {e['diagnostics']['sec_per_rep']:.1f} |")
    for dset in data:
        if other_design(dset):
            out.append(f"\n\\* {dset['meta']['tag']}: run with the design `{dset['meta']['design_path']}` given by --design, "
                       "not with the default brick-wall design of the system.")

    def f_rmse(e, a):
        s = e["summary"][a]
        return f"{_num(s['over_bound_H'])} / {_num(s['over_bound_F'])}" + failed(s)

    for B in budgets:
        table(f"### RMSE / GLS bound at B = {B}: E_H / E_PDFT(linearised)   (†n: no finite estimate in n repetitions, left out)",
              ["arm"], arm_rows, B, f_rmse)

    def f_ratio(key):
        def fn(e, a):
            s = e["summary"][a]
            r = s[f"mse_ratio_{key}"]
            return f"{_num(r[0])} [{_num(r[1])}, {_num(r[2])}]" + failed(s)
        return fn

    for B in budgets:
        for key, name in (("sum", "MSE(E_H) + MSE(E_PDFT)"), ("H", "E_H"), ("F", "E_PDFT(linearised)")):
            table(f"### Paired MSE ratio to the baseline sref_n0(20) at B = {B}: {name} [95% bootstrap CI]",
                  ["arm"], [r for r in arm_rows if r[1] != BASELINE], B, f_ratio(key))

    pair_rows = [([f"{a} / {b}"], f"{a}/{b}") for a, b in EXTRA_PAIRS]
    for B in budgets:
        table(f"### Further paired MSE ratios (MSE(E_H) + MSE(E_PDFT)) at B = {B} [95% bootstrap CI]", ["pair"], pair_rows, B,
              lambda e, key: (lambda r: f"{_num(r[0])} [{_num(r[1])}, {_num(r[2])}]")(e["diagnostics"]["extra_pairs"][key]["sum"]))

    def f_split(e, a):
        const = np.array([r.get("n_const", 0) for r in e["per_rep"]]) > 0
        if a is None:
            return f"{int((~const).sum())} // {int(const.sum())}"
        return f"{split_ratio(e['per_rep'], a, ~const)} // {split_ratio(e['per_rep'], a, const)}"

    for B in budgets:                                                 # only budgets at which such repetitions occur
        if any(entry(dset, B) is not None and entry(dset, B)["diagnostics"]["reps_with_const_train"] > 0 for dset in data):
            table(f"### Paired MSE ratio to the baseline (MSE(E_H) + MSE(E_PDFT)) at B = {B}, separately for the repetitions "
                  "without // with a frame-fold whose training shots are all identical [95% bootstrap CI; none below 10 repetitions]",
                  ["arm"], [(["number of repetitions"], None)] + [r for r in arm_rows if r[1] != BASELINE], B, f_split)

    def f_bias(e, a):
        s = e["summary"][a]
        return (f"{_num(s['bias_H'], True)} ± {_num(s['bias_H_se'])} / {_num(s['bias_F'], True)} ± {_num(s['bias_F_se'])}"
                + failed(s))

    for B in budgets:
        table(f"### Bias ± s.e. (mEh) at B = {B}: E_H / E_PDFT(linearised)", ["arm"], arm_rows, B, f_bias)

    def f_bar(e, key):
        a, kind = key
        d = e["summary"][a][f"bar_{kind}_H"]
        if not d["n"]:
            return "no bar"
        return (f"{d['mean_over_rmse']:.2f} ± {d['mean_over_rmse_se']:.2f} ({d['rms_over_rmse']:.2f}); "
                f"{100 * d['cover1']:.0f} / {100 * d['cover2']:.0f}" + (f" (n={d['n']})" if d["n"] != len(e["per_rep"]) else ""))

    for B in budgets:
        table(f"### Error bars of E_H at B = {B}: mean bar / RMSE ± bootstrap s.e. (rms bar / RMSE); coverage of ±1 bar / ±2 bars in %",
              ["arm", "bar"], [([a, kind], (a, kind)) for a in ERRORBAR_ARMS if a in arms for kind in ("fold", "model")], B, f_bar)

    def f_nl(e, a):
        d = e["summary"][a]["nl"]
        if not d["n"]:
            return "no estimate"
        return (f"{_num(d['over_bound'])} ({_num(d['linearised_over_bound'])}); {_num(d['bias'], True)} ± {_num(d['bias_se'])}; "
                f"{d['remainder_median_abs']:.3f}" + (f" (n={d['n']})" if d["n"] != len(e["per_rep"]) else ""))

    for B in budgets:
        table(f"### Exact nonlinear plug-in E_PDFT at B = {B}: RMSE / bound (linearised, same repetitions); bias ± s.e. (mEh); "
              "median |nonlinear − linearised| (mEh)", ["arm"], [([a], a) for a in NONLINEAR_ARMS if a in arms], B, f_nl)

    def f_lam(e, key):
        d = e["diagnostics"]
        if key == "const":
            return f"{100 * d['reps_with_const_train']:.1f}% ({d['const_train_frame_folds_per_rep']:.3f})"
        if key == "lam0":
            return f"{d['lam0_frame_folds_per_rep']:.3f}"
        d = d[key]
        return f"{d['mean']:.3f} (" + ", ".join("–" if x is None else f"{x:.3f}" for x in d["by_train_shots_per_dim"]) + ")"

    def f_cv(e, key):
        kind, ck = key
        d = e["diagnostics"]
        return f"{100 * d['cv_choice_fraction'][ck]:.1f}%" if kind == "choice" else f"{d['cv_score_rel_per_shot'][ck]:.3f}"

    cv_keys = ["inf" if math.isinf(c) else str(c) for c in CV_GRID]
    for B in budgets:
        rows = [([f"mean intensity lam of {name} (by n_tr/p: < 2, 2–10, ≥ 10)"], key) for key, name in
                (("lam_iso", "iso_lw"), ("lam_diagr", "diagr_lw_tiny"), ("lam_diagy", "diagy_lw_tiny / diagy_lw_jeff"))]
        rows += [(["repetitions with a frame-fold whose training shots are all identical (such frame-folds per repetition)"], "const"),
                 (["frame-folds per repetition with lam = 0 (diagy_lw arms)"], "lam0")]
        table(f"### Shrinkage intensities at B = {B} (mean over frames, folds, repetitions)", ["quantity"], rows, B, f_lam)
        rows = [([f"sref_cv chooses n0/p = {ck} (fraction of outer folds)"], ("choice", ck)) for ck in cv_keys]
        rows += [([f"quasi-likelihood per held-out shot minus the best candidate, n0/p = {ck}"], ("score", ck)) for ck in cv_keys]
        table(f"### n0 chosen by sref_cv at B = {B}", ["quantity"], rows, B, f_cv)

    def f_tail(e, a):
        s = e["summary"][a]
        t = s["tail_H"]
        fails = [f"†{s['n_failed']}"] if s["n_failed"] else []
        fails += [f"chol {s['chol_fail']}"] if s["chol_fail"] else []
        fails += [f"solve {s['solve_fail']}"] if s["solve_fail"] else []
        return f"{_num(t['q50'])} / {_num(t['q95'])} / {_num(t['max'])}; {100 * t['frac_gt3']:.1f}%" + ("; " + ", ".join(fails) if fails else "")

    for B in budgets:
        table(f"### Tails of |error of E_H| / bound at B = {B}: median / 95% quantile / maximum; repetitions beyond 3 bounds; failures "
              "(†: repetitions without estimate, chol: frame-fold covariances that were not positive definite, solve: singular fold systems)",
              ["arm"], arm_rows, B, f_tail)
    return out


def cmd_tables(args):
    lines = build_tables(args.files)
    if not args.into:
        print("\n".join(lines))
        return
    path = Path(args.into)                                            # replace the block between the two markers
    text = path.read_text()
    begin, end = "<!-- TABLES:BEGIN -->", "<!-- TABLES:END -->"
    i, j = text.index(begin) + len(begin), text.index(end)
    path.write_text(text[:i] + "\n" + "\n".join(lines) + "\n\n" + text[j:])
    print(f"tables written into {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    for name, fn in (("run", cmd_run), ("selftest", cmd_selftest), ("synth", cmd_synth), ("diagnose", cmd_diagnose)):
        sp = sub.add_parser(name)
        sp.add_argument("system", help="name or name@bond, e.g. n2@1.10, co, h2o, h6, cr2_r168_12e12o")
        sp.add_argument("--design", default=None, help="pickled design (default: designs/<tag>.pkl, synthesized if absent)")
        sp.add_argument("--seed", type=int, default=20261207)
        sp.set_defaults(fn=fn)
    sp = sub.choices["run"]
    sp.add_argument("--budgets", type=int, nargs="+", default=[12_000, 120_000])
    sp.add_argument("--reps", type=int, default=200)
    sp.add_argument("--n-workers", type=int, default=4)
    sp.add_argument("--out", default=None, help="output JSON (default: results/<tag>.json); existing repetitions are kept")
    sp.add_argument("--arms", nargs="+", default=None, choices=ALL_ARMS, help="subset of arms (default: all)")
    sp.add_argument("--chunk", type=int, default=0, help="repetitions per work unit")
    sub.choices["selftest"].add_argument("--budget", type=int, default=120_000)
    sub.choices["diagnose"].add_argument("--budgets", type=int, nargs="+", default=[12_000, 120_000])
    sub.choices["diagnose"].add_argument("--reps", type=int, default=5)
    sp = sub.add_parser("tables")
    sp.add_argument("files", nargs="+")
    sp.add_argument("--into", default=None, help="markdown file: replace the block between <!-- TABLES:BEGIN --> and <!-- TABLES:END -->")
    sp.set_defaults(fn=cmd_tables)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
