"""Locally optimal design of frames and shot fractions.

Model.  A shot in frame ``x`` returns reduced pair statistics ``r = Q_x^T (y - y0_x)`` with
``E[r] = A_x zeta`` (``zeta``: measurable chart coordinates) and covariance ``S_x``.  The Fisher-type
information of the generalised least-squares (GLS) problem is ``J_x = A_x^T S_x^{-1} A_x`` per shot,
and a design ``xi = {(x_k, w_k)}`` (frames and shot fractions) has ``M(xi) = sum_k w_k J_x_k``.

Criterion.  For target energies with gradients ``c_t`` (rows of ``C``, in Hartree) the summed
GLS variance at a budget of ``B`` shots is ``Phi(xi) / B`` with ``Phi = tr(C M^{-1} C^T)``
(L-optimality).  ``S_x`` and ``c_t`` depend on the unknown state, so they are evaluated at a
classical reference state, mixed with weight ``eps`` with the maximally mixed state of the
particle-number sector (locally optimal design).

Algorithm.  ``Phi`` is convex in the design measure.  With the sensitivity
``phi(x) = tr(C M^{-1} J_x M^{-1} C^T)`` the design is optimal iff ``max_x phi(x) = Phi``, and in
general ``Phi_opt / Phi >= Phi / max_x phi(x)``.  We therefore alternate (i) re-optimisation of the
weights on the frames found so far and (ii) a search for frames with ``phi(x) > (1 + delta) Phi``,
which are added (column generation), and stop when the search finds none.

Scope of the efficiency bound.  The weights are optimal for the frames in hand (convex problem, the
optimality condition is tested).  The maximisation over frames is not convex: every bound reported
here is relative to the frame search that produced it, to the frame family, and to the design model
(reference state); it is not a statement about the true state.
"""
from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import time
from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import minimize

from .frames import Frame, HaarFamily, LayeredFamily, haar_frame, identity_frame, statistics_basis
from .moments import moment_provider, uniform_sector_moments


# ---------------------------------------------------------------------- model
class DesignModel:
    """Reference-state model of the frame statistics and of the task gradients.

    Parameters
    ----------
    chart : SingletChart
    reference : the classical reference state.  A :class:`tads.reference.PairingReference` (moments at
        polynomial cost, the default route), a :class:`tads.oracle.FrameOracle` built from any CI vector
        (exponential cost; tests and controls), or any object with ``second_moments(Ua, Ub)``
        (see :mod:`tads.moments`).
    z_ref : chart coordinates of the reference 2-RDM (only used by ``covariance="diagonal"``; may be None
        if ``reference`` has an attribute ``dm2``)
    tasks : array (t, d); rows are energy gradients with respect to chart coordinates (Hartree).  The
        criterion is the sum of the task variances; to weight the tasks, scale the rows by the square
        roots of the weights.
    eps : weight of the maximally mixed sector state in the reference mixture (must be > 0)
    covariance : ``"reference"`` (exact covariance of the mixture) or ``"diagonal"`` (independent
        Bernoulli statistics with the mixture means; needs only the reference 2-RDM; for comparison)
    """

    def __init__(self, chart, reference, z_ref, tasks, eps: float = 0.05, covariance: str = "reference"):
        if not eps > 0.0:
            raise ValueError("eps must be positive")
        if covariance not in ("reference", "diagonal"):
            raise ValueError(covariance)
        self.chart, self.reference, self.eps, self.covariance = chart, reference, float(eps), covariance
        self.moments = moment_provider(reference, chart.n_orb, chart.n_alpha)
        tasks = np.atleast_2d(np.asarray(tasks, dtype=float))
        leak = np.linalg.norm(tasks @ chart.N) / np.linalg.norm(tasks) if chart.N.shape[1] else 0.0
        if leak > 1e-8:
            raise ValueError("task gradient has a component in the unmeasurable sector")
        self.C = tasks @ chart.V                                   # (t, d_meas)
        if z_ref is None:
            z_ref = chart.z_from_dm2(reference.dm2)
        self.x_ref = chart.x0 + chart.lift @ np.asarray(z_ref)
        self.Q = {c: statistics_basis(chart.n_orb, chart.n_alpha, c) for c in (True, False)}
        self.mu_unif, self.E2_unif = uniform_sector_moments(chart.n_orb, chart.n_alpha)

    # -- per-frame quantities
    def frame_covariance(self, frame: Frame):
        """Model covariance (n_stat, n_stat) of the pair statistics of one shot."""
        if self.covariance == "reference":
            mu, E2 = self.moments.second_moments(frame.Ua, frame.Ub)
            mu = (1.0 - self.eps) * mu + self.eps * self.mu_unif
            cov = (1.0 - self.eps) * E2 + self.eps * self.E2_unif - np.outer(mu, mu)
            return 0.5 * (cov + cov.T)
        y = self.chart.frame_means(frame.Ua, frame.Ub, self.x_ref)[:, 0]
        y = (1.0 - self.eps) * np.clip(y, 0.0, 1.0) + self.eps * self.mu_unif
        return np.diag(y * (1.0 - y))

    def _whitener(self, frame: Frame):
        Q = self.Q[frame.coupled]
        S = Q.T @ self.frame_covariance(frame) @ Q
        return Q, np.linalg.cholesky(0.5 * (S + S.T))

    def factor(self, frame: Frame):
        """Whitened design factor ``L`` (p, d_meas) with ``L^T L = J_x``."""
        Q, chol = self._whitener(frame)
        B, _ = self.chart.frame_design(frame.Ua, frame.Ub, measurable=True)
        return solve_triangular(chol, Q.T @ B, lower=True, check_finite=False)

    def sensitivity(self, frame: Frame, X_raw):
        """``phi(x) = || S_x^{-1/2} A_x X ||_F^2`` for raw directions ``X_raw = lift_meas @ M^{-1} C^T``."""
        Q, chol = self._whitener(frame)
        R = Q.T @ self.chart.frame_means(frame.Ua, frame.Ub, X_raw)
        return float(np.sum(solve_triangular(chol, R, lower=True, check_finite=False) ** 2))


# ---------------------------------------------------------------------- criterion and weights
def information(factors, weights):
    """``M(xi) = sum_k w_k L_k^T L_k``."""
    d = factors[0].shape[1]
    M = np.zeros((d, d))
    for w, L in zip(weights, factors):
        if w > 0.0:
            M += w * (L.T @ L)
    return M


def criterion(factors, weights, C):
    """``Phi = tr(C M^{-1} C^T)``; returns (Phi, X) with ``X = M^{-1} C^T``.  Infinite if M is singular."""
    M = information(factors, weights)
    try:
        cf = cho_factor(M, lower=True, check_finite=False)
    except np.linalg.LinAlgError:
        return math.inf, None
    X = cho_solve(cf, C.T, check_finite=False)
    return float(np.sum(C.T * X)), X


def optimal_weights(J, C, v0=None, M0=None, eta: float = 0.0, tol: float = 1e-3, max_iter: int = 20000):
    """Minimise ``Phi = tr(C M^{-1} C^T)`` with ``M = M0 + (1 - eta) sum_k v_k J_k`` over the simplex.

    ``J`` is the stack (K, d, d) of frame information matrices and ``M0`` an optional fixed part
    (the defensive design, already multiplied by its shot fraction ``eta``).  The problem is convex.
    With ``phi'_k = tr(C M^{-1} (M0 + (1 - eta) J_k) M^{-1} C^T)`` one has ``sum_k v_k phi'_k = Phi`` and
    ``v`` is optimal iff ``max_k phi'_k = Phi``; the returned point satisfies
    ``max_k phi'_k <= (1 + tol) Phi``, which certifies an efficiency of at least ``1 / (1 + tol)`` on this
    set of frames.  A sequential quadratic programme provides the bulk of the convergence and the
    multiplicative update ``v_k <- v_k sqrt(phi'_k / Phi)`` (renormalised) is iterated until the
    certificate, which is tested explicitly, holds.  Returns (v, Phi, X, phi') with ``X = M^{-1} C^T``.
    """
    K = len(J)
    v = np.full(K, 1.0 / K) if v0 is None else np.asarray(v0, dtype=float) / np.sum(v0)

    def evaluate(v):
        M = (1.0 - eta) * np.tensordot(v, J, axes=1)
        if M0 is not None:
            M = M + M0
        X = cho_solve(cho_factor(M, lower=True, check_finite=False), C.T, check_finite=False)
        phi = float(np.sum(C.T * X))
        sens = (1.0 - eta) * np.tensordot(J, X @ X.T, axes=2)
        if M0 is not None:
            sens = sens + float(np.sum(X * (M0 @ X)))
        return phi, X, sens

    if K > 1 and M0 is not None:                   # M stays positive definite on the whole simplex
        scale = evaluate(v)[0]

        def objective(u):
            u = np.clip(u, 0.0, None)
            phi, _, sens = evaluate(u / u.sum())
            return phi / scale, -sens / scale

        res = minimize(objective, v, jac=True, method="SLSQP", bounds=[(0.0, 1.0)] * K,
                       constraints=[dict(type="eq", fun=lambda u: u.sum() - 1.0, jac=lambda u: np.ones(K))],
                       options=dict(ftol=1e-13, maxiter=500))
        u = np.clip(res.x, 1e-12, None)
        u /= u.sum()
        if evaluate(u)[0] <= evaluate(v)[0]:
            v = u
    for _ in range(max_iter):
        phi, X, sens = evaluate(v)
        if sens.max() <= (1.0 + tol) * phi:
            break
        v = v * np.sqrt(sens / phi)
        v /= v.sum()
    return v, phi, X, sens


# ---------------------------------------------------------------------- frame search
SEARCH_STEPS = tuple(math.pi / k for k in (4, 8, 16, 32, 64))


def _refine(model, family, frame, score, X_raw, steps=SEARCH_STEPS, max_sweeps: int = 3):
    """Coordinate pattern search over the rotation angles of a layered frame.

    Returns the refined frame, its sensitivity and the number of sensitivity evaluations.
    """
    theta = family.angles(frame).copy()
    n_eval = 0
    for step in steps:
        for _ in range(max_sweeps):
            improved = False
            for i in range(len(theta)):
                for sign in (1.0, -1.0):
                    trial = theta.copy()
                    trial[i] += sign * step
                    cand = family.with_angles(frame, trial)
                    s = model.sensitivity(cand, X_raw)
                    n_eval += 1
                    if s > score:
                        theta, frame, score, improved = trial, cand, s, True
                        break
            if not improved:
                break
    return frame, score, n_eval


_WORKER: dict = {}


def _worker_init(model, family):
    _WORKER["model"], _WORKER["family"] = model, family


def _worker_sensitivities(args):
    frames, X_raw = args
    model = _WORKER["model"]
    return [model.sensitivity(f, X_raw) for f in frames]


def _worker_refine(args):
    frame, score, X_raw = args
    return _refine(_WORKER["model"], _WORKER["family"], frame, score, X_raw)


class FrameSearch:
    """Sensitivity evaluations and local refinements, serially or on ``n_jobs`` forked worker processes.

    The results do not depend on ``n_jobs``.  Use as a context manager (the worker pool is closed on exit).
    """

    def __init__(self, model, family, n_jobs: int | None = None):
        if n_jobs is None:                                        # default of all functions of this module
            n_jobs = os.environ.get("TADS_JOBS", "1")
        self.model, self.family, self.n_jobs = model, family, max(1, int(n_jobs))
        self.pool = None
        # serial inside a worker process of the caller (such processes cannot have children) and without fork
        if self.n_jobs > 1 and "fork" in mp.get_all_start_methods() and not mp.current_process().daemon:
            self.pool = mp.get_context("fork").Pool(self.n_jobs, initializer=_worker_init, initargs=(model, family))
        else:
            self.n_jobs = 1

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        if self.pool is not None:
            self.pool.close()
            self.pool.join()
            self.pool = None

    def sensitivities(self, frames, X_raw):
        if self.pool is None:
            return np.array([self.model.sensitivity(f, X_raw) for f in frames])
        parts = [c for c in np.array_split(np.arange(len(frames)), min(len(frames), 4 * self.n_jobs)) if len(c)]
        out = self.pool.map(_worker_sensitivities, [([frames[i] for i in c], X_raw) for c in parts], chunksize=1)
        return np.array([s for part in out for s in part])

    def refine(self, items, X_raw):
        """``[(frame, score), ...] -> [(frame, score, n_eval), ...]`` in the same order."""
        if self.pool is None:
            return [_refine(self.model, self.family, f, s, X_raw) for f, s in items]
        return self.pool.map(_worker_refine, [(f, s, X_raw) for f, s in items], chunksize=1)

    def random_search(self, X_raw, rng, n_random: int = 512, n_refine: int = 8, snap: float = 0.5):
        """Approximate maximisers of ``phi(x)`` over the family: random starts plus local refinement.

        The sensitivity has narrow maxima at frames that leave part of the reference orbitals intact (there
        the reference predicts nearly deterministic outcomes), which uniform sampling of the angles misses.
        Half of the angles of every random start are therefore set to 0 or pi/2 (``snap``).  Returns the
        refined frames and their sensitivities, best first, and the number of sensitivity evaluations.
        """
        cands = [self.family.sample(rng, snap) for _ in range(n_random)]
        scores = self.sensitivities(cands, X_raw)
        best = np.argsort(scores)[::-1][:n_refine]
        refined = self.refine([(cands[i], scores[i]) for i in best], X_raw)
        n_eval = n_random + sum(r[2] for r in refined)
        refined = sorted(refined, key=lambda fs: -fs[1])
        return [r[0] for r in refined], np.array([r[1] for r in refined]), n_eval


def search_frame(model, family, X_raw, rng, n_random: int = 512, n_refine: int = 8, snap: float = 0.5):
    """Serial :meth:`FrameSearch.random_search`; returns the refined frames and their sensitivities."""
    frames, scores, _ = FrameSearch(model, family).random_search(X_raw, rng, n_random, n_refine, snap)
    return frames, scores


def _member(family, frame: Frame):
    """Layered frame with the depth of ``family`` (so that its angles can be refined within the family)."""
    return bool(frame.layers_a) and len(frame.layers_a) == family.n_layers


def _same_frame(f: Frame, g: Frame, atol: float = 0.05):
    """Frames whose rotated orbitals agree up to signs (and small changes of the angles)."""
    return (np.abs(np.abs(f.Ua) - np.abs(g.Ua)).max() < atol) and (np.abs(np.abs(f.Ub) - np.abs(g.Ub)).max() < atol)


# ---------------------------------------------------------------------- designs
def _frame_to_dict(frame: Frame):
    def layers(ls):
        return None if ls is None else [[[list(map(int, pr)) for pr in pairs], [float(t) for t in thetas]] for pairs, thetas in ls]
    out = dict(coupled=bool(frame.coupled), label=frame.label, Ua=np.asarray(frame.Ua).tolist(), layers_a=layers(frame.layers_a))
    if not frame.coupled:
        out.update(Ub=np.asarray(frame.Ub).tolist(), layers_b=layers(frame.layers_b))
    return out


def _frame_from_dict(d):
    def layers(ls):
        return None if ls is None else [([tuple(pr) for pr in pairs], np.asarray(thetas, dtype=float)) for pairs, thetas in ls]
    Ua = np.asarray(d["Ua"], dtype=float)
    la = layers(d.get("layers_a"))
    if d["coupled"]:
        return Frame(Ua, Ua, True, la, la, d.get("label", ""))
    return Frame(Ua, np.asarray(d["Ub"], dtype=float), False, la, layers(d.get("layers_b")), d.get("label", ""))


@dataclass
class Design:
    frames: list
    weights: np.ndarray                    # shot fractions (sum to one)
    criterion: float = math.nan            # Phi under the design model: summed variance x shots (Eh^2)
    efficiency_bound: float = math.nan     # lower bound on Phi_opt / Phi (relative to the frame search and the model)
    eta: float = 0.0                       # shot fraction of the defensive design
    n_defensive: int = 0                   # the first n_defensive frames form the defensive design
    history: list = field(default_factory=list)
    converged: bool = True                 # False if the iteration or time limit stopped the synthesis
    unpruned: "Design | None" = None       # design before frames with negligible shares were removed
    n_evaluations: int = 0                 # sensitivity evaluations spent by the synthesis
    seconds: float = 0.0                   # wall time of the synthesis

    def shots(self, budget: int):
        """Integer shot allocation with the given total (largest-remainder rounding)."""
        raw = self.weights * budget
        n = np.floor(raw).astype(int)
        for i in np.argsort(raw - n)[::-1][: budget - n.sum()]:
            n[i] += 1
        return n

    def predicted_rmse(self, budget: int):
        """Combined RMSE of the target energies under the design model.

        The model is the reference state mixed with the maximally mixed state, whose statistics fluctuate more
        than those of a molecular state; the value is a conservative guide (a factor 1.3-3.3 above the RMSE found
        for the exact state in our tests), not a prediction.
        """
        return math.sqrt(self.criterion / budget)

    # -- archive: a design is the complete specification of the measurement and must be kept with the data
    def to_dict(self):
        out = dict(format="tads-design-1", frames=[_frame_to_dict(f) for f in self.frames],
                   weights=np.asarray(self.weights, dtype=float).tolist(), criterion=float(self.criterion),
                   efficiency_bound=float(self.efficiency_bound), eta=float(self.eta), n_defensive=int(self.n_defensive),
                   history=[{k: (v if isinstance(v, (bool, str)) else float(v)) for k, v in h.items()} for h in self.history],
                   converged=bool(self.converged), n_evaluations=int(self.n_evaluations), seconds=float(self.seconds))
        if self.unpruned is not None:
            out["unpruned"] = self.unpruned.to_dict()
        return out

    @classmethod
    def from_dict(cls, d):
        if d.get("format") != "tads-design-1":
            raise ValueError("not a tads design")
        return cls([_frame_from_dict(f) for f in d["frames"]], np.asarray(d["weights"], dtype=float), d["criterion"],
                   d["efficiency_bound"], d["eta"], d["n_defensive"], d["history"], d["converged"],
                   cls.from_dict(d["unpruned"]) if "unpruned" in d else None, d.get("n_evaluations", 0), d.get("seconds", 0.0))

    def save(self, path):
        """Write the design (frames as orbital rotations and Givens layers, shot fractions, certificate) as JSON."""
        with open(path, "w") as fh:
            json.dump(self.to_dict(), fh)

    @classmethod
    def load(cls, path):
        with open(path) as fh:
            return cls.from_dict(json.load(fh))


def defensive_frames(model: DesignModel, family, rng, n_frames: int, max_extra: int = 256, rcond: float = 1e-9):
    """Unrotated frame plus random frames of ``family``, extended until the measurable sector is identified.

    "Identified" means that the smallest eigenvalue of the summed information exceeds ``rcond`` times the
    largest.  Sixteen Haar-random rotations exceed this threshold by several orders of magnitude.  Random
    frames of a brick-wall family of minimal depth are complete in the algebraic sense only: components of
    the 2-RDM that connect distant orbitals of the chain are reached with tiny amplitudes, more than a hundred
    frames are needed at 12 orbitals to pass the threshold, and the resulting design determines the 2-RDM
    several orders of magnitude worse than the Haar frames do (see :func:`synthesize_design`).
    """
    frames = [identity_frame(model.chart.n_orb)] + [family.sample(rng) for _ in range(max(n_frames - 1, 0))]
    factors = [model.factor(f) for f in frames]
    for _ in range(max_extra + 1):
        ev = np.linalg.eigvalsh(information(factors, np.ones(len(factors))))
        if ev[0] > rcond * ev[-1]:
            return frames, factors
        frames.append(family.sample(rng))
        factors.append(model.factor(frames[-1]))
    raise ValueError("the frame family does not identify the measurable sector; "
                     "pass a tomographically complete defensive_family")


def _total(v, eta, n_def):
    """Shot fractions from the optimised shares ``v`` and the defensive fraction."""
    w = (1.0 - eta) * np.asarray(v, dtype=float)
    if eta > 0.0:
        w[:n_def] += eta / n_def
    return w


def _prune(J, C, M0, eta, n_keep, v, v_min=None, tau=None, guard: float = 0.01, tol: float = 1e-4):
    """Remove frames with small shares; returns (indices kept, shares, Phi).  The first ``n_keep`` frames stay."""
    idx = np.arange(len(J))
    v = np.asarray(v, dtype=float).copy()

    def solve(idx, v):
        if len(idx) == 0:
            return v, math.inf
        v0 = None if float(np.sum(v)) <= 0.0 else v
        try:
            return optimal_weights(J[idx], C, v0, M0, eta, tol)[:2]
        except np.linalg.LinAlgError:
            return v, math.inf

    def fixed(idx, v):                                        # criterion for given shares (rescaled to one)
        if len(idx) == 0:
            return math.inf
        s = float(np.sum(v))
        u = np.full(len(idx), 1.0 / len(idx)) if s <= 0.0 else v / s
        M = (1.0 - eta) * np.tensordot(u, J[idx], axes=1)
        if M0 is not None:
            M = M + M0
        try:
            cf = cho_factor(M, lower=True, check_finite=False)
        except np.linalg.LinAlgError:
            return math.inf
        return float(np.sum(C.T * cho_solve(cf, C.T, check_finite=False)))

    phi = None
    phi_start = fixed(idx, v)                                 # criterion of the unpruned design
    if v_min is not None:
        v_min = max(v_min, 1e-9)
        idx1, v1, phi1 = idx, v, math.inf
        while True:                                           # re-optimisation can push further shares below v_min
            keep = (v1 >= v_min) | (idx1 < n_keep)
            if not keep.any():
                phi1 = math.inf
                break
            idx1 = idx1[keep]
            v1, phi1 = solve(idx1, v1[keep])
            if not math.isfinite(phi1) or keep.all():
                break
        if phi1 <= (1.0 + guard) * phi_start:
            idx, v, phi = idx1, v1, phi1
        else:                                                 # some of these frames are indispensable (see prune_design):
            while True:                                       # remove the others one at a time, smallest shares first
                keep = np.ones(len(idx), dtype=bool)
                for k in np.argsort(v):
                    if v[k] >= v_min:
                        break
                    if idx[k] < n_keep or int(keep.sum()) <= 1:
                        continue
                    keep[k] = False
                    if fixed(idx[keep], v[keep]) > (1.0 + guard) * phi_start:
                        keep[k] = True
                if keep.all():
                    break
                v_new, phi_new = solve(idx[keep], v[keep])
                if not math.isfinite(phi_new) or phi_new > (1.0 + guard) * phi_start:
                    break
                idx, v, phi = idx[keep], v_new, phi_new
    if phi is None:
        v, phi = solve(idx, v)
    while tau is not None:                                    # drop the smallest shares; halve the step on failure
        free = np.flatnonzero(idx >= n_keep)                  # positions of removable frames
        step, accepted = max(1, len(free) // 8), False
        while step >= 1 and len(free):
            keep = np.ones(len(idx), dtype=bool)
            keep[free[np.argsort(v[free])[:step]]] = False
            v_new, phi_new = solve(idx[keep], v[keep])
            if phi_new <= (1.0 + tau) * phi_start:
                idx, v, phi, accepted = idx[keep], v_new, phi_new, True
                break
            step //= 2
        if not accepted:
            break
    return idx, v, phi


def prune_design(model: DesignModel, design: Design, v_min: float | None = None, tau: float | None = None,
                 guard: float = 0.01) -> Design:
    """Remove optimised frames with small shares from a design and re-optimise the weights.

    The rules are applied to the unpruned design (``design.unpruned`` if present) in this order:
    ``v_min``  drop the frames whose share of the optimised part is below ``v_min`` (repeated until none is),
               provided the criterion stays within a factor ``1 + guard``; otherwise drop them one at a time,
               smallest shares first, and keep those whose removal would violate this limit;
    ``tau``    drop frames, smallest shares first, as long as the criterion stays within a factor ``1 + tau``.
    Defensive frames are never removed.  With ``Phi_0`` and ``top_0`` the criterion and the largest ``phi'``
    of the unpruned design, the returned ``efficiency_bound`` is ``Phi_0^2 / (top_0 Phi)``, a lower bound on
    ``Phi_opt / Phi`` of the returned design (the first-order bound of the returned design itself is weaker,
    because removing a frame with a tiny share restores its narrow maximum of ``phi'``).

    A small share does not mean that a frame is dispensable: a frame in which the reference state gives nearly
    deterministic outcomes measures some combinations so precisely that a few shots suffice, and it can be
    the only frame of the design that determines them well.  This happens with single-determinant references
    of strongly correlated states (there the removal of all shares below ``2e-3``, 1 % of the shots in total,
    raised the criterion fifteenfold); ``guard`` protects against it.  With the default reference the shares
    below ``2e-3`` cost less than 0.2 % of the criterion in all our tests.

    The criterion is that of the design model.  Frames with small shares matter more for the true state than
    the model suggests: in our tests (8-24 qubits) ``v_min = 2e-3`` raised the summed variance for the exact
    state by at most 1.4 % and ``v_min = 5e-3`` by at most 3.3 %, whereas ``tau = 0.01``, a loss of 1 % in the
    model, cost 3-11 % (8-16 qubits).  Check a larger ``v_min`` or ``tau`` with :func:`task_variances` on a test
    state before use.
    """
    base = design.unpruned or design
    eta, n_def = base.eta, base.n_defensive
    J = np.stack([(lambda L: L.T @ L)(model.factor(f)) for f in base.frames])
    M0 = (eta / n_def) * J[:n_def].sum(axis=0) if eta > 0.0 else None
    n_keep = n_def if eta > 0.0 else 0
    w = np.asarray(base.weights, dtype=float).copy()
    if eta > 0.0:
        w[:n_def] -= eta / n_def
    v = np.clip(w, 0.0, None)
    v_init = v / v.sum() if v.sum() > 0.0 else np.full(len(v), 1.0 / len(v))
    idx, v, phi = _prune(J, model.C, M0, eta, n_keep, v_init, v_min, tau, guard)
    bound = base.criterion * base.efficiency_bound / phi          # Phi_0^2 / (top_0 Phi)
    return Design([base.frames[i] for i in idx], _total(v, eta, n_def) if eta > 0.0 else v, phi, bound, eta, n_keep,
                  base.history, base.converged, base, base.n_evaluations, base.seconds)


def synthesize_design(model: DesignModel, family: LayeredFamily, seed: int = 0, delta: float = 0.05,
                      eta: float = 0.1, n_defensive: int = 16, defensive_family=None, v_min: float | None = 2e-3,
                      n_random: int = 512, n_refine: int = 8, n_add: int = 4,
                      snap: float = 0.5, refine_support: bool = True, max_iter: int = 500, max_stage: int = 3,
                      n_jobs: int | None = None, time_limit: float | None = None, callback=None,
                      verbose: bool = False) -> Design:
    """Column-generation synthesis of a locally L-optimal design over a frame family.

    A fraction ``eta`` of the shots is reserved for a tomographically complete *defensive* design with equal
    shares: the unrotated frame and ``n_defensive - 1`` Haar-random orbital rotations (:class:`HaarFamily`).
    Then ``M >= eta M_def`` whatever the reference state suggests, i.e. the variance of *any* linear functional
    of the 2-RDM in *any* state is at most ``1 / eta`` times its variance under the defensive design alone,
    which is a uniform design of the kind used as baseline.  The defensive frames are general orbital rotations
    and therefore twice as deep as the frames of the default brick-wall family; pass ``defensive_family=family``
    to draw them from the frame family instead (all circuits then have the depth of the family, but a shallow
    family needs many more defensive frames to be complete, and the bound above becomes very weak).

    The remaining fraction is optimised by alternating (i) the optimal weights on the frames found so far and (ii) a search for
    frames with ``phi'(x) > (1 + delta) Phi``, of which at most ``n_add`` are added per iteration; frames
    whose weight has dropped to zero are discarded.  The search proceeds in three stages and moves to the
    next one only if nothing was found: ``n_random`` random starts; local refinement of every frame of the
    current design (largest shares first); ``4 n_random`` random starts.  The iteration stops when all three
    fail; then ``Phi / max phi' >= 1 / (1 + delta)`` relative to these searches.  (``snap=0``,
    ``refine_support=False`` and ``max_stage < 3`` weaken the search; they exist for comparison only.)

    Finally optimised frames whose share is below ``v_min`` are removed and the weights re-optimised
    (:func:`prune_design`, which offers further rules and can be applied to the result).

    ``n_jobs`` worker processes share the sensitivity evaluations; the result does not depend on ``n_jobs``
    (default: the environment variable ``TADS_JOBS``, or one process).
    ``callback(info)`` is called after every iteration with a dictionary (iteration, frames, shot fractions,
    criterion, bound, stage, evaluation counters, time), e.g. to store the trajectory.  ``time_limit``
    (seconds) stops the search early (``converged=False``).
    """
    t0 = time.time()
    rng = np.random.default_rng(seed)
    C, lift = model.C, model.chart.lift_meas
    if defensive_family is None:
        defensive_family = HaarFamily(model.chart.n_orb, getattr(family, "order", None))
    frames, factors = defensive_frames(model, defensive_family, rng, n_defensive)
    n_def = len(frames)
    J = [L.T @ L for L in factors]
    M0 = (eta / n_def) * sum(J) if eta > 0.0 else None
    v = np.full(n_def, 1.0 / n_def)
    n_eval = np.zeros(4, dtype=np.int64)                      # sensitivity evaluations of the stages 1-3
    t_weights = 0.0

    def solve(v, tol):
        return optimal_weights(np.stack(J), C, v, M0, eta, tol)

    history, converged = [], False
    with FrameSearch(model, family, n_jobs) as search:
        batch = search.n_jobs
        for it in range(max_iter):
            tw = time.time()
            v, phi, X, sens = solve(v, min(1e-2, 0.2 * delta))
            t_weights += time.time() - tw
            if eta > 0.0:                                         # discard frames switched off by the weights
                keep = (v > 1e-7) | (np.arange(len(frames)) < n_def)
                frames, J = [f for f, k in zip(frames, keep) if k], [j for j, k in zip(J, keep) if k]
                v, sens = v[keep] / v[keep].sum(), sens[keep]
            X_raw = lift @ X
            phi0 = float(np.sum(X * (M0 @ X))) if eta > 0.0 else 0.0     # phi' = phi0 + (1 - eta) phi
            new, top, stage = [], float(sens.max()), 0

            def consider(frame, score):
                nonlocal top
                top = max(top, phi0 + (1.0 - eta) * score)
                if (phi0 + (1.0 - eta) * score > (1.0 + delta) * phi and len(new) < n_add
                        and not any(_same_frame(frame, g) for g in new)):
                    new.append(frame)

            while not new and stage < max_stage:
                stage += 1
                if stage == 2:                                    # the frames in use as starting points
                    todo = [k for k in np.argsort(-v) if _member(family, frames[k])] if refine_support else []
                    pos = 0
                    while pos < len(todo) and len(new) < n_add:
                        part = todo[pos:pos + batch]
                        for frame, score, ne in search.refine([(frames[k], (sens[k] - phi0) / (1.0 - eta)) for k in part], X_raw):
                            n_eval[2] += ne
                            if len(new) < n_add:                  # the serial algorithm stops refining here
                                consider(frame, score)
                        pos += len(part)
                else:
                    scale = 1 if stage == 1 else 4
                    found, scores, ne = search.random_search(X_raw, rng, scale * n_random, min(scale, 2) * n_refine, snap)
                    n_eval[stage] += ne
                    for frame, score in zip(found, scores):
                        consider(frame, score)
            seconds = time.time() - t0
            history.append(dict(n_frames=len(frames), criterion=phi, bound=phi / top, stage=stage,
                                n_evaluations=int(n_eval.sum()), seconds=seconds))
            if callback is not None:
                callback(dict(iteration=it, frames=list(frames), weights=_total(v, eta, n_def), shares=v.copy(),
                              criterion=phi, top=top, bound=phi / top, stage=stage, n_new=len(new),
                              n_evaluations=n_eval[1:].copy(), seconds=seconds, seconds_weights=t_weights,
                              n_defensive=n_def, eta=eta))
            if verbose:
                print(f"  it={it:3d} frames={len(frames):3d}  Phi={phi:.5e}  bound={phi / top:.3f}  stage={stage}  "
                      f"added={len(new)}  evaluations={int(n_eval.sum())}  t={seconds:.0f}s", flush=True)
            if not new:
                converged = True
                break
            if time_limit is not None and seconds > time_limit:
                break
            frames += new
            J += [(lambda L: L.T @ L)(model.factor(f)) for f in new]
            share = len(new) / len(frames)
            v = np.append(v * (1.0 - share), np.full(len(new), share / len(new)))

    if not converged:                                             # weights for the frames added last
        v, phi, X, sens = solve(v, min(1e-2, 0.2 * delta))
        top = max(top, float(sens.max()))
    cost = dict(n_evaluations=int(n_eval.sum()), seconds=time.time() - t0)
    full = Design(frames, _total(v, eta, n_def), phi, phi / top, eta, n_def, history, converged, None, **cost)
    if v_min is None:
        return full
    n_keep = n_def if eta > 0.0 else 0                           # the defensive frames are never removed
    idx, v, phi_final = _prune(np.stack(J), C, M0, eta, n_keep, v, v_min)
    cost["seconds"] = time.time() - t0
    return Design([frames[i] for i in idx], _total(v, eta, n_def) if eta > 0.0 else v, phi_final,
                  phi * phi / (top * phi_final), eta, n_keep, history, converged, full, **cost)


def design_criterion(model: DesignModel, design: Design):
    """``Phi`` of an arbitrary design under the design model (inf if the design is not complete)."""
    return criterion([model.factor(f) for f in design.frames], design.weights, model.C)[0]


def model_task_variances(model: DesignModel, design: Design):
    """Per-shot variances of the individual tasks under the design model (their sum is ``Phi``)."""
    phi, X = criterion([model.factor(f) for f in design.frames], design.weights, model.C)
    return np.full(len(model.C), math.inf) if X is None else np.einsum("td,dt->t", model.C, X)


def efficiency_bound(model: DesignModel, family: LayeredFamily, design: Design, seed: int = 1,
                     n_random: int = 2048, n_refine: int = 16, n_jobs: int | None = None):
    """Independent evaluation of the lower bound on ``Phi_opt / Phi`` of a design.

    For any design ``b`` with the same defensive part, ``Phi_opt >= Phi_b^2 / max_x phi'_b(x)``.  The bound is
    evaluated for ``b = design.unpruned`` if available (see :func:`synthesize_design`) and for the design itself
    otherwise.  The maximum is taken over a fresh random search and over local refinements of all frames of
    ``b``; it holds up to the quality of this (non-convex) maximisation, over ``family``, and under the design
    model.
    """
    base = design.unpruned or design
    factors = [model.factor(f) for f in base.frames]
    phi, X = criterion(factors, base.weights, model.C)
    sens = np.array([float(np.sum((L @ X) ** 2)) for L in factors])
    eta, nd = base.eta, base.n_defensive
    phi0 = eta * float(np.mean(sens[:nd])) if nd else 0.0
    X_raw = model.chart.lift_meas @ X
    with FrameSearch(model, family, n_jobs) as search:
        best = max(sens.max(), search.random_search(X_raw, np.random.default_rng(seed), n_random, n_refine)[1][0])
        members = [(f, s) for f, s in zip(base.frames, sens) if _member(family, f)]
        if members:
            best = max(best, max(r[1] for r in search.refine(members, X_raw)))
    return phi * phi / ((phi0 + (1.0 - eta) * best) * (phi if base is design else design_criterion(model, design)))


def haar_design(n_orb: int, n_frames: int, seed: int = 0, coupled: bool = True) -> Design:
    """Baseline: Haar-random orbital rotations with equal shot fractions."""
    rng = np.random.default_rng(seed)
    frames = [haar_frame(n_orb, rng, coupled) for _ in range(n_frames)]
    return Design(frames, np.full(n_frames, 1.0 / n_frames))


# ---------------------------------------------------------------------- evaluation under a given state
def task_variances(chart, frames, weights, oracle, tasks, rtol: float = 1e-9):
    """Per-shot GLS variances ``c_t^T M^{-1} c_t`` of the tasks when the statistics follow ``oracle``.

    This is the variance of the best linear unbiased estimator for the state held by ``oracle`` (the true
    state in simulations), a lower bound for every estimator that is linear in the frame means.  Statistic
    combinations that do not fluctuate in this state (for instance because of a symmetry that the chart does
    not impose) determine their expectation values exactly; they enter as linear constraints on the
    coordinates rather than through ``M``.
    """
    Q = {c: statistics_basis(chart.n_orb, chart.n_alpha, c) for c in (True, False)}
    M = np.zeros((chart.dim_meas, chart.dim_meas))
    exact = []                                    # combinations of coordinates that are known without error
    for frame, w in zip(frames, weights):
        if w <= 0.0:
            continue
        q = Q[frame.coupled]
        S = q.T @ oracle.moments(oracle.probabilities(frame.Ua, frame.Ub))[1] @ q
        ev, U = np.linalg.eigh(0.5 * (S + S.T))
        keep = ev > rtol * ev[-1]
        A = q.T @ chart.frame_design(frame.Ua, frame.Ub, measurable=True)[0]
        L = (U[:, keep] / np.sqrt(ev[keep])).T @ A
        M += w * (L.T @ L)
        if not keep.all():
            exact.append(U[:, ~keep].T @ A)
    C = np.atleast_2d(tasks) @ chart.V
    if exact:
        _, sv, Vt = np.linalg.svd(np.vstack(exact), full_matrices=True)
        Z = Vt[int(np.sum(sv > 1e-8)):].T         # coordinates that the exact combinations leave open
        M, C = Z.T @ M @ Z, C @ Z
    ev = np.linalg.eigvalsh(M)
    if ev[0] <= 1e-12 * ev[-1]:
        return np.full(C.shape[0], math.inf)
    return np.einsum("td,dt->t", C, np.linalg.solve(M, C.T))
