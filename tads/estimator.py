"""Cross-fitted generalised least squares (GLS) for the measurable 2-RDM coordinates.

For every frame ``k`` the shots are split into ``F`` folds.  The estimate of fold ``f`` solves the
weighted normal equations

    [sum_k n_kf A_k^T W_k^(-f) A_k] zeta_f = sum_k n_kf A_k^T W_k^(-f) rbar_kf ,

where ``rbar_kf`` is the mean of the reduced statistics in fold ``f`` and the weight matrix
``W_k^(-f)`` is the inverse of a covariance estimate that uses only the *other* folds, shrunk towards
a target (the design-stage model covariance) that counts as ``pseudo_shots`` prior shots:
``S = (n S_emp + n0 T) / (n + n0)``.  Conditional on
the other folds ``zeta_f`` is a linear function of independent data with mean ``zeta``, hence it is
exactly unbiased for every shot number; the reported estimate is the average over folds.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.stats import t as student_t

from .frames import statistics_basis
from .moments import uniform_sector_moments

PSEUDO_SHOTS_PER_DIM = 20.0          # default prior strength for S_ref: 20 shots per statistic
UNIFORM_PSEUDO_SHOTS_PER_DIM = 5.0   # default prior strength for prior-free uniform-sector target: 5 shots per statistic


def uniform_target(n_orb: int, n_alpha: int, coupled: bool = True) -> np.ndarray:
    """Reduced covariance of the maximally mixed particle-number sector.

    Frame-independent, strictly positive definite, and requires no classical reference state
    (equivalent to ``S_ref`` with contamination ``eps = 1``).
    """
    mu, E2 = uniform_sector_moments(n_orb, n_alpha)
    Q = statistics_basis(n_orb, n_alpha, coupled)
    S = Q.T @ (E2 - np.outer(mu, mu)) @ Q
    return 0.5 * (S + S.T)


@dataclass
class FrameRecord:
    """Design matrix and fold-wise sufficient statistics of one frame."""
    A: np.ndarray                    # (p, d_meas): E[r] = A zeta for the reduced statistics r = Q^T (y - y0)
    n: np.ndarray                    # (F,) shots per fold
    mean: np.ndarray                 # (F, p) fold means of r
    cov: np.ndarray                  # (F, p, p) fold covariances of r about the fold mean (1/n normalisation)
    target: np.ndarray | None = None  # (p, p) shrinkage target; isotropic if None
    pseudo_shots: float | None = None  # optional per-record default prior strength n0 (overridden by caller)


@dataclass
class Estimate:
    zeta: np.ndarray                 # (d_meas,) measurable coordinates
    folds: np.ndarray                # (F, d_meas) single-fold estimates
    information: np.ndarray          # (d_meas, d_meas) pooled weighted information (inverse ~ covariance)

    def z(self, chart):
        """Full chart coordinates; the unmeasurable sector is set to zero."""
        return chart.V @ self.zeta

    def linear(self, c_meas):
        """Value and standard error of a linear functional ``c . zeta`` (fold-to-fold scatter).

        The standard error rests on ``F - 1`` degrees of freedom; use :meth:`interval` for confidence intervals
        (``value +- 2 stderr`` covers only about 88 % for five folds).
        """
        vals = self.folds @ c_meas
        return float(self.zeta @ c_meas), float(np.std(vals, ddof=1) / math.sqrt(len(vals)))

    def interval(self, c_meas, level: float = 0.95):
        """Confidence interval of ``c . zeta``: Student t with ``F - 1`` degrees of freedom on the fold scatter."""
        value, stderr = self.linear(c_meas)
        half = float(student_t.ppf(0.5 + 0.5 * level, len(self.folds) - 1)) * stderr
        return value - half, value + half

    def model_stderr(self, c_meas):
        """Standard error from the pooled information matrix (asymptotic GLS formula)."""
        return math.sqrt(float(c_meas @ np.linalg.solve(self.information, c_meas)))

    def jackknife(self, fn):
        """Plug-in value, delete-one-fold jackknife value and standard error of ``fn(zeta)``."""
        F = len(self.folds)
        plug = fn(self.zeta)
        loo = np.array([fn((F * self.zeta - self.folds[f]) / (F - 1)) for f in range(F)])
        corrected = F * plug - (F - 1) * loo.mean()
        stderr = math.sqrt((F - 1) / F * np.sum((loo - loo.mean()) ** 2))
        return float(plug), float(corrected), float(stderr)


def _train_covariance(rec: FrameRecord, fold, pseudo_shots, mode):
    """Covariance used to weight fold ``fold`` of a frame."""
    p = rec.A.shape[0]
    if mode == "target":
        return rec.target
    use = np.ones(len(rec.n), dtype=bool)
    if mode == "cross":
        use[fold] = False
    n = rec.n[use].astype(float)
    n_tr = n.sum()
    if pseudo_shots is not None:
        n0 = float(pseudo_shots)
    elif rec.pseudo_shots is not None:
        n0 = float(rec.pseudo_shots)
    else:
        n0 = PSEUDO_SHOTS_PER_DIM * p
    if n_tr < 2.0:                   # fewer than two training shots: sample variance undefined; use prior alone
        return rec.target if rec.target is not None else 0.25 * np.eye(p)
    mean = (n[:, None] * rec.mean[use]).sum(axis=0) / n_tr
    second = (n[:, None, None] * (rec.cov[use] + np.einsum("fi,fj->fij", rec.mean[use], rec.mean[use]))).sum(axis=0) / n_tr
    S = (second - np.outer(mean, mean)) * (n_tr / max(n_tr - 1.0, 1.0))
    target = rec.target if rec.target is not None else (np.trace(S) / p + 1e-12) * np.eye(p)
    S = (n_tr * S + n0 * target) / (n_tr + n0)
    return 0.5 * (S + S.T)


def cross_fitted_gls(records, pseudo_shots=None, mode: str = "cross") -> Estimate:
    """Estimate the measurable chart coordinates from frame records.

    ``mode`` selects the weights: ``"cross"`` (default; covariance from the other folds),
    ``"pooled"`` (covariance from all folds, the usual feasible GLS, not exactly unbiased) or
    ``"target"`` (fixed target covariance, no data-dependent weights).
    """
    if mode not in ("cross", "pooled", "target"):
        raise ValueError(mode)
    F, d = len(records[0].n), records[0].A.shape[1]
    G = np.zeros((F, d, d))
    b = np.zeros((F, d))
    for rec in records:
        if not np.any(rec.n):
            continue
        shared = None if mode == "cross" else np.linalg.cholesky(_train_covariance(rec, 0, pseudo_shots, mode))
        for f in range(F):
            if rec.n[f] == 0:
                continue
            chol = shared if shared is not None else np.linalg.cholesky(_train_covariance(rec, f, pseudo_shots, mode))
            Aw = solve_triangular(chol, rec.A, lower=True, check_finite=False)
            rw = solve_triangular(chol, rec.mean[f], lower=True, check_finite=False)
            G[f] += rec.n[f] * (Aw.T @ Aw)
            b[f] += rec.n[f] * (Aw.T @ rw)
    try:
        folds = np.array([cho_solve(cho_factor(G[f], lower=True), b[f]) for f in range(F)])
    except np.linalg.LinAlgError as err:
        raise ValueError("the frames with shots in one of the folds do not determine all measurable coordinates "
                         "(too few shots, or an incomplete set of frames)") from err
    return Estimate(folds.mean(axis=0), folds, G.sum(axis=0))


# ---------------------------------------------------------------------- data acquisition
def split_shots(n_shots: int, n_folds: int, offset: int = 0):
    """Fold sizes of a frame with ``n_shots`` shots (consecutive blocks whose sizes differ by at most one).

    The ``n_shots % n_folds`` larger folds start at fold ``offset``; cycling ``offset`` over the frames keeps
    the folds balanced when frames have fewer shots than folds.
    """
    base, extra = divmod(int(n_shots), n_folds)
    sizes = np.full(n_folds, base)
    sizes[(offset + np.arange(extra)) % n_folds] += 1
    return sizes


class Acquisition:
    """Per-frame operators of a design (reduction basis, design matrix, offset, shrinkage target).

    ``target`` selects the shrinkage target for :func:`cross_fitted_gls`:
    ``"reference"`` (default; frame covariances of ``model`` if given, otherwise isotropic),
    ``"uniform"`` (combinatorial covariance of the maximally mixed particle-number sector; no reference state),
    or ``"isotropic"`` (data-driven isotropic target ``(tr S_emp / p) I``).
    """

    def __init__(self, chart, design, model=None, target: str = "reference"):
        if target not in ("reference", "uniform", "isotropic"):
            raise ValueError(f"unknown target {target!r}")
        self.chart, self.design, self.target_mode = chart, design, target
        self._pseudo_shots_per_dim = UNIFORM_PSEUDO_SHOTS_PER_DIM if target == "uniform" else None
        Q = {c: statistics_basis(chart.n_orb, chart.n_alpha, c) for c in (True, False)}
        unif = ({c: uniform_target(chart.n_orb, chart.n_alpha, c) for c in (True, False)}
                if target == "uniform" else None)
        self.items = []
        for frame in design.frames:
            q = Q[frame.coupled]
            B, y0 = chart.frame_design(frame.Ua, frame.Ub, measurable=True)
            if target == "uniform":
                tmat = unif[frame.coupled]
            elif target == "reference" and model is not None:
                tmat = q.T @ model.frame_covariance(frame) @ q
            else:
                tmat = None
            self.items.append((frame, q, q.T @ B, y0, tmat))
        self._probabilities = {}

    def _default_n0(self, p: int):
        return None if self._pseudo_shots_per_dim is None else self._pseudo_shots_per_dim * p

    def simulate(self, oracle, budget: int, rng, n_folds: int = 5):
        """Simulate ``budget`` shots on the state held by ``oracle``; returns the frame records."""
        if id(oracle) not in self._probabilities:
            self._probabilities[id(oracle)] = [oracle.probabilities(f.Ua, f.Ub) for f, *_ in self.items]
        records = []
        for k, ((frame, q, A, y0, target), P, n_shots) in enumerate(zip(self.items, self._probabilities[id(oracle)],
                                                                        self.design.shots(budget))):
            n = split_shots(n_shots, n_folds, k)
            mean = np.zeros((n_folds, q.shape[1]))
            cov = np.zeros((n_folds, q.shape[1], q.shape[1]))
            for f in range(n_folds):
                if n[f]:
                    mu, sig = oracle.moments(oracle.sample_counts(P, n[f], rng) / n[f])
                    mean[f], cov[f] = q.T @ (mu - y0), q.T @ sig @ q
            records.append(FrameRecord(A, n, mean, cov, target, self._default_n0(q.shape[1])))
        return records

    def record(self, k: int, occ_alpha, occ_beta, n_folds: int = 5) -> FrameRecord:
        """Record of frame ``k`` of the design from measured occupation bits (arrays of shape (n_shots, n_orb))."""
        frame, q, _, _, target = self.items[k]
        rec = record_from_shots(self.chart, frame, occ_alpha, occ_beta, n_folds, target, offset=k)
        rec.pseudo_shots = self._default_n0(q.shape[1])
        return rec

    def exact(self, oracle, n_folds: int = 5):
        """Noise-free records (exact means and covariances), e.g. for consistency checks."""
        records = []
        for frame, q, A, y0, target in self.items:
            mu, sig = oracle.moments(oracle.probabilities(frame.Ua, frame.Ub))
            records.append(FrameRecord(A, np.ones(n_folds, dtype=int), np.tile(q.T @ (mu - y0), (n_folds, 1)),
                                       np.tile(q.T @ sig @ q, (n_folds, 1, 1)), target, self._default_n0(q.shape[1])))
        return records


def record_from_shots(chart, frame, occ_alpha, occ_beta, n_folds: int = 5, target=None, offset: int = 0) -> FrameRecord:
    """Build a frame record from measured occupation bits (arrays of shape (n_shots, n_orb)).

    The shots are divided into folds in the order given; pass the index of the frame as ``offset``
    (see :func:`split_shots`).
    """
    oa, ob = np.asarray(occ_alpha, dtype=float), np.asarray(occ_beta, dtype=float)
    M = chart.n_orb
    ap = np.array([p for p, _ in chart.anti_pairs])
    aq = np.array([q for _, q in chart.anti_pairs])
    y = np.hstack([oa[:, ap] * oa[:, aq], ob[:, ap] * ob[:, aq], (oa[:, :, None] * ob[:, None, :]).reshape(len(oa), M * M)])
    q = statistics_basis(M, chart.n_alpha, frame.coupled)
    B, y0 = chart.frame_design(frame.Ua, frame.Ub, measurable=True)
    r = (y - y0) @ q
    n = split_shots(len(r), n_folds, offset)
    parts = np.split(np.arange(len(r)), np.cumsum(n)[:-1])
    mean = np.array([r[idx].mean(axis=0) if len(idx) else np.zeros(q.shape[1]) for idx in parts])
    cov = np.array([np.atleast_2d(np.cov(r[idx].T, bias=True)) if len(idx) > 1
                    else np.zeros((q.shape[1],) * 2) for idx in parts])
    return FrameRecord(q.T @ B, n, mean, cov, target)
