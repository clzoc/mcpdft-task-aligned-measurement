"""Exact outcome statistics of a CI state measured in rotated orbital frames.

A frame ``(Ua, Ub)`` rotates the alpha and beta orbitals (column ``a`` of ``U`` is rotated
orbital ``a``) and reads out all occupation numbers.  For a state ``|psi> = sum C[Ia, Ib] |Ia Ib>``
the oracle returns the exact outcome distribution ``P[Ia, Ib]``, the exact mean and covariance of
the pair-occupation statistics (layout of :class:`tads.chart.SingletChart`), and multinomial samples.
"""
from __future__ import annotations

import math

import numpy as np
from pyscf.fci import cistring


def givens_steps(U):
    """Factor a real orthogonal ``U`` into adjacent Givens rotations.

    Returns ``[(p, q, theta), ...]`` such that applying the rotations in order (as row operations
    on ``(p, q)``) reduces ``U`` to a diagonal matrix of signs.
    """
    W = np.array(U, dtype=float)
    M = W.shape[0]
    steps = []
    for col in range(M):
        for row in range(M - 1, col, -1):
            b = W[row, col]
            if abs(b) < 1e-14:
                continue
            th = math.atan2(b, W[row - 1, col])
            c, s = math.cos(th), math.sin(th)
            r1, r2 = W[row - 1].copy(), W[row].copy()
            W[row - 1], W[row] = c * r1 + s * r2, -s * r1 + c * r2
            steps.append((row - 1, row, th))
    return steps


class FrameOracle:
    """Exact frame statistics for a state given by its CI matrix ``ci[Ia, Ib]`` (PySCF string order)."""

    def __init__(self, ci, n_orb: int, n_alpha: int):
        self.n_orb, self.n_alpha = int(n_orb), int(n_alpha)
        M = self.n_orb
        self.ci = np.asarray(ci, dtype=float)
        strs = [int(s) for s in cistring.make_strings(range(M), self.n_alpha)]
        self.n_det = len(strs)
        assert self.ci.shape == (self.n_det, self.n_det)
        self._strs = strs
        self._index = {s: i for i, s in enumerate(strs)}
        self.occ = np.array([[(s >> p) & 1 for p in range(M)] for s in strs], dtype=float)
        self._ap = np.array([p for p in range(M) for q in range(p + 1, M)], dtype=int)
        self._aq = np.array([q for p in range(M) for q in range(p + 1, M)], dtype=int)
        self.n_anti = len(self._ap)
        self._pair = self.occ[:, self._ap] * self.occ[:, self._aq]                # (n_det, n_anti)
        self._pair2 = (self.occ[:, :, None] * self.occ[:, None, :]).reshape(self.n_det, M * M)
        self.n_stat = 2 * self.n_anti + M * M
        self._moves = {}

    # ------------------------------------------------------------------ state rotation
    def _move(self, p, q):
        """Index maps of the excitation p -> q (p < q) on single-spin strings, with fermionic signs."""
        if (p, q) not in self._moves:
            bp, bq = 1 << p, 1 << q
            between = ((1 << q) - 1) ^ ((1 << (p + 1)) - 1)
            src, dst, sgn = [], [], []
            for i, s in enumerate(self._strs):
                if (s & bp) and not (s & bq):
                    src.append(i)
                    dst.append(self._index[(s ^ bp) | bq])
                    sgn.append(-1.0 if bin(s & between).count("1") % 2 else 1.0)
            self._moves[(p, q)] = (np.array(src), np.array(dst), np.array(sgn))
        return self._moves[(p, q)]

    def _rotate_axis(self, C, U, axis):
        out = np.array(C, dtype=float)
        if axis == 1:
            out = out.T.copy()
        for p, q, th in givens_steps(U):
            src, dst, sgn = self._move(p, q)
            c, s = math.cos(th), math.sin(th)
            va, vb = out[src].copy(), out[dst].copy()
            out[src] = c * va + s * sgn[:, None] * vb
            out[dst] = -s * sgn[:, None] * va + c * vb
        return out.T if axis == 1 else out

    def probabilities(self, Ua, Ub):
        """Outcome distribution ``P[Ia, Ib]`` of the frame ``(Ua, Ub)``."""
        C = self._rotate_axis(self._rotate_axis(self.ci, Ua, 0), Ub, 1)
        P = C * C
        return P / P.sum()

    # ------------------------------------------------------------------ statistics
    def moments(self, P):
        """Mean and covariance of the pair-occupation statistics under the outcome weights ``P``."""
        M, na = self.n_orb, self.n_anti
        A, A2, occ = self._pair, self._pair2, self.occ
        pa, pb = P.sum(axis=1), P.sum(axis=0)
        aa, bb, ab = slice(0, na), slice(na, 2 * na), slice(2 * na, self.n_stat)
        mu = np.empty(self.n_stat)
        mu[aa], mu[bb], mu[ab] = pa @ A, pb @ A, (occ.T @ P @ occ).ravel()
        E2 = np.empty((self.n_stat, self.n_stat))
        E2[aa, aa] = (A.T * pa) @ A
        E2[bb, bb] = (A.T * pb) @ A
        E2[aa, bb] = A.T @ P @ A
        E2[bb, aa] = E2[aa, bb].T
        # <n_pa n_qb n_ra n_sb>: statistic (p, q) against statistic (r, s)
        E2[ab, ab] = (A2.T @ P @ A2).reshape(M, M, M, M).transpose(0, 2, 1, 3).reshape(M * M, M * M)
        p_occ_b = P @ occ            # [Ia, s]
        p_occ_a = P.T @ occ          # [Ib, r]
        e_aa_ab = np.empty((na, M, M))
        e_bb_ab = np.empty((na, M, M))
        for r in range(M):
            e_aa_ab[:, r, :] = (A * occ[:, r:r + 1]).T @ p_occ_b
            e_bb_ab[:, :, r] = (A * occ[:, r:r + 1]).T @ p_occ_a
        E2[aa, ab] = e_aa_ab.reshape(na, M * M)
        E2[bb, ab] = e_bb_ab.reshape(na, M * M)
        E2[ab, aa] = E2[aa, ab].T
        E2[ab, bb] = E2[bb, ab].T
        cov = E2 - np.outer(mu, mu)
        return mu, 0.5 * (cov + cov.T)

    def sample_counts(self, P, n_shots: int, rng):
        """Multinomial outcome counts (n_det, n_det) for ``n_shots`` independent shots."""
        return rng.multinomial(int(n_shots), P.ravel()).reshape(P.shape)

    def statistics_table(self):
        """Pair statistics of every outcome: array (n_det * n_det, n_stat). Small systems only."""
        nd, M = self.n_det, self.n_orb
        out = np.empty((nd, nd, self.n_stat))
        out[:, :, : self.n_anti] = self._pair[:, None, :]
        out[:, :, self.n_anti: 2 * self.n_anti] = self._pair[None, :, :]
        out[:, :, 2 * self.n_anti:] = (self.occ[:, None, :, None] * self.occ[None, :, None, :]).reshape(nd, nd, M * M)
        return out.reshape(nd * nd, self.n_stat)
