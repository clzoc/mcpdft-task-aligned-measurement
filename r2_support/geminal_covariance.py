#!/usr/bin/env python3
"""Exact polynomial-cost pair-occupation moments (mean & full covariance) for any perfect-pairing
(strongly orthogonal geminal) reference state |Psi_ref> and its epsilon-contaminated mixture with
the particle-number-sector maximally mixed state P_unif.

Resolves the open implementation noted in method-v2/paper/si-theory.tex Section S4 (line 83):
    "Because the covariance of pair products involves at most four-electron RDMs, which factorize
    over geminals for the state (5), a polynomial-cost evaluation is possible for active spaces
    beyond exact simulation; we have not implemented it."

Complexity: O(n_g^2 n^4) with zero determinant enumeration (vs O(C(n, n_a)^2) in FrameOracle),
enabling exact-covariance DesignModel synthesis at 20-24+ qubits (M = 10, 12, ...).

Strictly a new file inside method-v2/closure/; touches zero existing files.
"""
from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"
sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from scipy.linalg import solve_triangular

from tads.frames import Frame, statistics_basis


def uniform_sector_moments(n_orb: int, n_alpha: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact mean and second-moment matrix E2 of pair-occupation statistics under the uniform
    distribution over all (n_alpha, n_alpha) occupation bitstrings (frame-independent, O(n^4)).
    """
    M, n = int(n_orb), int(n_alpha)
    anti = [(p, q) for p in range(M) for q in range(p + 1, M)]
    na = len(anti)
    n_stat = 2 * na + M * M

    def mk(k: int) -> float:
        if k > n:
            return 0.0
        val = 1.0
        for j in range(k):
            val *= (n - j) / (M - j)
        return val

    m = [mk(k) for k in range(5)]
    ap = np.array([p for p, _ in anti], dtype=int)
    aq = np.array([q for _, q in anti], dtype=int)

    mu = np.empty(n_stat, dtype=float)
    mu[:na] = m[2]
    mu[na:2 * na] = m[2]
    mu[2 * na:] = m[1] * m[1]

    E2 = np.empty((n_stat, n_stat), dtype=float)
    # Same-spin x same-spin: count union size of {p,q} U {r,s} in {2, 3, 4}
    # overlap = (p==r) + (p==s) + (q==r) + (q==s)
    ov = (
        (ap[:, None] == ap[None, :]).astype(int)
        + (ap[:, None] == aq[None, :]).astype(int)
        + (aq[:, None] == ap[None, :]).astype(int)
        + (aq[:, None] == aq[None, :]).astype(int)
    )
    m_arr = np.array(m, dtype=float)
    same_blk = m_arr[4 - ov]
    E2[:na, :na] = same_blk
    E2[na:2 * na, na:2 * na] = same_blk
    E2[:na, na:2 * na] = m[2] * m[2]
    E2[na:2 * na, :na] = m[2] * m[2]

    # aa x ab: pair (p<q) in alpha, (r, s) in (alpha, beta) -> union size in alpha is 3 - (r in {p,q}), beta has 1
    in_ab = ((ap[:, None] == np.arange(M)[None, :]) | (aq[:, None] == np.arange(M)[None, :])).astype(int)  # (na, M)
    e_aa_ab = np.broadcast_to((m_arr[3 - in_ab] * m[1])[:, :, None], (na, M, M)).reshape(na, M * M)
    e_bb_ab = np.broadcast_to((m_arr[3 - in_ab] * m[1])[:, None, :], (na, M, M)).reshape(na, M * M)
    E2[:na, 2 * na:] = e_aa_ab
    E2[2 * na:, :na] = e_aa_ab.T
    E2[na:2 * na, 2 * na:] = e_bb_ab
    E2[2 * na:, na:2 * na] = e_bb_ab.T

    # ab x ab: (a, b) vs (c, d) -> alpha union size = 2 - (a==c), beta union size = 2 - (b==d)
    eq = np.eye(M, dtype=int)
    ma = m_arr[2 - eq]  # (M, M)
    E2[2 * na:, 2 * na:] = np.einsum("ac,bd->abcd", ma, ma).reshape(M * M, M * M)
    return mu, E2


class GeminalMomentEngine:
    """Exact polynomial-time moment/covariance engine for a perfect-pairing state |Psi_ref>.

    Computes exact (mean, E2, cov) of the SingletChart pair-occupation statistics in any real
    orthogonal frame (Ua, Ub), matching FrameOracle.moments(FrameOracle.probabilities(Ua, Ub))
    to machine precision (< 1e-13) with NO determinant-space rotation.
    """

    def __init__(self, n_orb: int, n_alpha: int, ref):
        self.n_orb = int(n_orb)
        self.n_alpha = int(n_alpha)
        self.pairs = [(int(p), int(q)) for p, q in ref.pairs]
        self.amplitudes = [(float(c0), float(c1)) for c0, c1 in ref.amplitudes]
        self.closed = [int(i) for i in ref.closed]
        self.n_gem = len(self.pairs)

        M = self.n_orb
        self.anti_pairs = [(p, q) for p in range(M) for q in range(p + 1, M)]
        self.n_anti = len(self.anti_pairs)
        self.n_stat = 2 * self.n_anti + M * M
        self.ap = np.array([p for p, _ in self.anti_pairs], dtype=int)
        self.aq = np.array([q for _, q in self.anti_pairs], dtype=int)
        self.pair_idx = {(p, q): i for i, (p, q) in enumerate(self.anti_pairs)}

        # Geminal scalar statistics
        self.c0 = np.array([c0 for c0, _ in self.amplitudes], dtype=float)
        self.c1 = np.array([c1 for _, c1 in self.amplitudes], dtype=float)
        self.w1 = self.c1 ** 2
        self.w0 = self.c0 ** 2
        self.sig2 = self.w0 * self.w1                     # Var(xi_g) = c0^2 c1^2
        self.gamma = self.w0 - self.w1                    # 1 - 2 w1 = c0^2 - c1^2
        self.c01 = self.c0 * self.c1                      # off-diagonal amplitude product

        # Precompute distinct-pair and triple index tables for fast vectorized evaluation
        # Pair-pair overlap classification for aa-aa (n_anti, n_anti)
        ap, aq = self.ap, self.aq
        self._same_eq = np.eye(self.n_anti, dtype=bool)
        # For 3-index overlap (1 shared index) and 4-index disjoint pairs:
        i3_r, i3_c, i3_a, i3_b, i3_d = [], [], [], [], []
        i4_r, i4_c, i4_a, i4_b, i4_d, i4_e = [], [], [], [], [], []
        for r in range(self.n_anti):
            a, b = self.anti_pairs[r]
            for c in range(r + 1, self.n_anti):
                x, y = self.anti_pairs[c]
                u = sorted({a, b, x, y})
                if len(u) == 3:
                    i3_r.append(r); i3_c.append(c)
                    i3_a.append(u[0]); i3_b.append(u[1]); i3_d.append(u[2])
                elif len(u) == 4:
                    i4_r.append(r); i4_c.append(c)
                    i4_a.append(u[0]); i4_b.append(u[1]); i4_d.append(u[2]); i4_e.append(u[3])
        self._i3_r = np.array(i3_r, dtype=int)
        self._i3_c = np.array(i3_c, dtype=int)
        self._i3_trip = (np.array(i3_a, dtype=int), np.array(i3_b, dtype=int), np.array(i3_d, dtype=int))
        self._i4_r = np.array(i4_r, dtype=int)
        self._i4_c = np.array(i4_c, dtype=int)
        self._i4_quad = (np.array(i4_a, dtype=int), np.array(i4_b, dtype=int), np.array(i4_d, dtype=int), np.array(i4_e, dtype=int))

        # Precompute unique 3-element subsets and their maps for (aa-ab)
        self._triples = [(a, b, c) for a in range(M) for b in range(a + 1, M) for c in range(b + 1, M)]
        self._trip_idx = {t: i for i, t in enumerate(self._triples)}
        self._ta = np.array([t[0] for t in self._triples], dtype=int)
        self._tb = np.array([t[1] for t in self._triples], dtype=int)
        self._tc = np.array([t[2] for t in self._triples], dtype=int)
        # Map (pair_idx r, orb o) -> triple index (if o not in pair r) or -1
        p_orb_to_trip = np.full((self.n_anti, M), -1, dtype=int)
        for r, (a, b) in enumerate(self.anti_pairs):
            for o in range(M):
                if o != a and o != b:
                    t = tuple(sorted((a, b, o)))
                    p_orb_to_trip[r, o] = self._trip_idx[t]
        self._p_orb_to_trip = p_orb_to_trip
        self._p_orb_in = (ap[:, None] == np.arange(M)[None, :]) | (aq[:, None] == np.arange(M)[None, :])

        # Precompute geminal pair indices g < h
        self._gh_g = np.array([g for g in range(self.n_gem) for h in range(g + 1, self.n_gem)], dtype=int)
        self._gh_h = np.array([h for g in range(self.n_gem) for h in range(g + 1, self.n_gem)], dtype=int)
        self.mu_unif, self.E2_unif = uniform_sector_moments(M, self.n_alpha)

    def _spin_precomp(self, U: np.ndarray) -> dict:
        """Per-spin O(n_g n^2) precomputations from orbital rotation U (n, n)."""
        M, ng = self.n_orb, self.n_gem
        ap, aq = self.ap, self.aq
        U = np.asarray(U, dtype=float)

        # Mean 1-RDM Pbar = sum_{i closed} u_i u_i^T + sum_g (w0 u_p u_p^T + w1 u_q u_q^T)
        occ = np.zeros(M, dtype=float)
        if self.closed:
            occ[self.closed] = 1.0
        for g, (p, q) in enumerate(self.pairs):
            occ[p] = self.w0[g]
            occ[q] = self.w1[g]
        Pbar = (U.T * occ[None, :]) @ U  # (M, M)

        if ng == 0:
            return dict(
                Pbar=Pbar, up=np.zeros((0, M)), uq=np.zeros((0, M)),
                D=np.zeros((0, M, M)), w=np.zeros((0, M, M)),
                P_excl=np.zeros((0, M, M)),
            )

        p_idx = np.array([p for p, _ in self.pairs], dtype=int)
        q_idx = np.array([q for _, q in self.pairs], dtype=int)
        up = U[p_idx]                                             # (ng, M)
        uq = U[q_idx]                                             # (ng, M)
        up_out = up[:, :, None] * up[:, None, :]                  # (ng, M, M)
        uq_out = uq[:, :, None] * uq[:, None, :]                  # (ng, M, M)
        D = uq_out - up_out                                       # (ng, M, M), rank 2
        w = up[:, :, None] * uq[:, None, :] - up[:, None, :] * uq[:, :, None]  # (ng, M, M), antisymmetric
        P_excl = Pbar[None, :, :] - (self.w0[:, None, None] * up_out + self.w1[:, None, None] * uq_out)

        # 2-body orthogonal Walsh-Fourier expansion on anti_pairs: f(s; a,b) = mu2 + sum_g L2_g xi_g + sum_{g<h} Q2_gh xi_g xi_h
        Pbar_aa = Pbar[ap, ap]
        Pbar_bb = Pbar[aq, aq]
        Pbar_ab = Pbar[ap, aq]
        w_ab = w[:, ap, aq]                                       # (ng, na)
        mu2 = (Pbar_aa * Pbar_bb - Pbar_ab * Pbar_ab) - (self.sig2 @ (w_ab * w_ab))  # (na,)

        D_aa = D[:, ap, ap]                                       # (ng, na)
        D_bb = D[:, aq, aq]
        D_ab = D[:, ap, aq]
        L2 = (Pbar_aa[None, :] * D_bb + Pbar_bb[None, :] * D_aa - 2.0 * Pbar_ab[None, :] * D_ab) - (self.gamma[:, None] * (w_ab * w_ab))

        if len(self._gh_g):
            g_i, h_i = self._gh_g, self._gh_h
            Q2 = D_aa[g_i] * D_bb[h_i] + D_bb[g_i] * D_aa[h_i] - 2.0 * D_ab[g_i] * D_ab[h_i]  # (n_gh, na)
        else:
            Q2 = np.zeros((0, self.n_anti), dtype=float)

        # 1-body Walsh-Fourier: P(s)_{a,a} = Pbar_{a,a} + sum_g D_{g,a,a} xi_g
        mu1 = np.diag(Pbar)                                       # (M,)
        L1 = np.diagonal(D, axis1=1, axis2=2)                     # (ng, M)

        # Transition helper vw_diag[g, a] = up[g, a] * uq[g, a], vw_sym[g, a, b] = up[g,a]*uq[g,b] + up[g,b]*uq[g,a]
        vw_diag = up * uq                                         # (ng, M)
        vw_sym = up[:, :, None] * uq[:, None, :] + up[:, None, :] * uq[:, :, None]  # (ng, M, M)

        # r=1 2-body helper psi_g(M; a,b) = M_aa (v_b w_b) + M_bb (v_a w_a) - M_ab (v_a w_b + v_b w_a)
        psi_Pexcl = (
            P_excl[:, ap, ap] * vw_diag[:, aq]
            + P_excl[:, aq, aq] * vw_diag[:, ap]
            - P_excl[:, ap, aq] * vw_sym[:, ap, aq]
        )                                                         # (ng, na)
        # psi_g(D_h; a,b) shape (ng, ng, na)
        psi_D = (
            D[None, :, ap, ap] * vw_diag[:, None, aq]
            + D[None, :, aq, aq] * vw_diag[:, None, ap]
            - D[None, :, ap, aq] * vw_sym[:, None, ap, aq]
        )
        # zero diagonal g == h
        idx_g = np.arange(ng)
        psi_D[idx_g, idx_g, :] = 0.0

        # r=2 2-body transition products for g1 < g2:
        if len(self._gh_g):
            g1, g2 = self._gh_g, self._gh_h
            # (0,0)<->(1,1): t_{p1,p2}(a,b) * t_{q1,q2}(a,b)
            t_pp = up[g1][:, ap] * up[g2][:, aq] - up[g1][:, aq] * up[g2][:, ap]
            t_qq = uq[g1][:, ap] * uq[g2][:, aq] - uq[g1][:, aq] * uq[g2][:, ap]
            r2_same = t_pp * t_qq                                 # (n_gh, na)
            # (0,1)<->(1,0): t_{p1,q2}(a,b) * t_{q1,p2}(a,b)
            t_pq = up[g1][:, ap] * uq[g2][:, aq] - up[g1][:, aq] * uq[g2][:, ap]
            t_qp = uq[g1][:, ap] * up[g2][:, aq] - uq[g1][:, aq] * up[g2][:, ap]
            r2_swap = t_pq * t_qp                                 # (n_gh, na)
        else:
            r2_same = np.zeros((0, self.n_anti), dtype=float)
            r2_swap = np.zeros((0, self.n_anti), dtype=float)

        return dict(
            Pbar=Pbar, up=up, uq=uq, D=D, w=w, P_excl=P_excl,
            mu1=mu1, L1=L1, mu2=mu2, L2=L2, Q2=Q2,
            vw_diag=vw_diag, vw_sym=vw_sym, psi_Pexcl=psi_Pexcl, psi_D=psi_D,
            r2_same=r2_same, r2_swap=r2_swap,
        )

    def _same_spin_block(self, sp: dict) -> np.ndarray:
        """Exact E2[aa, aa] (n_anti, n_anti) for one spin sector."""
        na, ng = self.n_anti, self.n_gem
        B = sp["Pbar"]
        w = sp["w"]
        out = np.zeros((na, na), dtype=float)
        np.fill_diagonal(out, sp["mu2"])

        # 3-index entries (all unique triples of orbitals)
        if len(self._i3_r):
            a, b, c = self._i3_trip
            B3 = np.empty((len(a), 3, 3), dtype=float)
            B3[:, 0, 0] = B[a, a]; B3[:, 0, 1] = B[a, b]; B3[:, 0, 2] = B[a, c]
            B3[:, 1, 0] = B[b, a]; B3[:, 1, 1] = B[b, b]; B3[:, 1, 2] = B[b, c]
            B3[:, 2, 0] = B[c, a]; B3[:, 2, 1] = B[c, b]; B3[:, 2, 2] = B[c, c]
            val3 = np.linalg.det(B3)
            if ng:
                # w_vec[g, m] = (w_g(b,c), w_g(c,a), w_g(a,b))
                wv = np.stack([w[:, b, c], w[:, c, a], w[:, a, b]], axis=-1)  # (ng, n3, 3)
                c2 = np.einsum("gmi,mij,gmj->gm", wv, B3, wv)
                val3 = val3 - (self.sig2 @ c2)
            out[self._i3_r, self._i3_c] = val3
            out[self._i3_c, self._i3_r] = val3

        # 4-index entries (disjoint pairs -> 4 distinct orbitals a < b < c < d)
        if len(self._i4_r):
            a, b, c, d = self._i4_quad
            n4 = len(a)
            idx4 = np.stack([a, b, c, d], axis=-1)                 # (n4, 4)
            B4 = B[idx4[:, :, None], idx4[:, None, :]]             # (n4, 4, 4)
            val4 = np.linalg.det(B4)
            if ng:
                # 6 exterior components (01, 02, 03, 12, 13, 23)
                p1 = (0, 0, 0, 1, 1, 2)
                p2 = (1, 2, 3, 2, 3, 3)
                # Build B4^{\wedge 2} (n4, 6, 6): 2x2 minors det(B4[{i1,i2}, {j1,j2}])
                i1 = np.array(p1); i2 = np.array(p2)
                B_w2 = (
                    B4[:, i1[:, None], i1[None, :]] * B4[:, i2[:, None], i2[None, :]]
                    - B4[:, i1[:, None], i2[None, :]] * B4[:, i2[:, None], i1[None, :]]
                )                                                   # (n4, 6, 6)
                # W_g[g, m, 6] = [w(a,b), w(a,c), w(a,d), w(b,c), w(b,d), w(c,d)]
                W = np.stack([w[:, a, b], w[:, a, c], w[:, a, d], w[:, b, c], w[:, b, d], w[:, c, d]], axis=-1)  # (ng, n4, 6)
                # Hodge dual *W = [+w(c,d), -w(b,d), +w(b,c), +w(a,d), -w(a,c), +w(a,b)]
                Wt = np.stack([W[:, :, 5], -W[:, :, 4], W[:, :, 3], W[:, :, 2], -W[:, :, 1], W[:, :, 0]], axis=-1)
                c2_4 = np.einsum("gmi,mij,gmj->gm", Wt, B_w2, Wt)   # (ng, n4)
                val4 = val4 - (self.sig2 @ c2_4)
                if len(self._gh_g):
                    g1, g2 = self._gh_g, self._gh_h
                    # C_{2,2}(g1, g2) = (Wt[g1] . W[g2])^2
                    dot_gh = np.einsum("kmi,kmi->km", Wt[g1], W[g2])
                    w_gh = self.sig2[g1] * self.sig2[g2]
                    val4 = val4 + (w_gh @ (dot_gh * dot_gh))
            out[self._i4_r, self._i4_c] = val4
            out[self._i4_c, self._i4_r] = val4
        return out

    def _triple_moments_and_linear(self, sp: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """For all unique triples (a<b<c) in one spin sector, compute:
          - mu3 (n_trip,): E[n_a n_b n_c]
          - L3  (ng, n_trip): E[n_a n_b n_c | s_g=1] - E[n_a n_b n_c | s_g=0] (degree-1 Walsh coeff)
          - r1_3 (ng, n_trip): E_{s_{!=g}}[ w_A^T adj(P_{\\g}(s)_A) v_A ] (r=1 transition expectation)
        """
        ng = self.n_gem
        nt = len(self._triples)
        if nt == 0:
            return np.zeros(0), np.zeros((ng, 0)), np.zeros((ng, 0))
        a, b, c = self._ta, self._tb, self._tc
        idx3 = np.stack([a, b, c], axis=-1)                        # (nt, 3)
        B = sp["Pbar"]
        B3 = B[idx3[:, :, None], idx3[:, None, :]]                 # (nt, 3, 3)
        mu3 = np.linalg.det(B3)
        if ng == 0:
            return mu3, np.zeros((0, nt)), np.zeros((0, nt))

        w = sp["w"]
        D = sp["D"]
        up, uq = sp["up"], sp["uq"]
        P_excl = sp["P_excl"]

        wv = np.stack([w[:, b, c], w[:, c, a], w[:, a, b]], axis=-1)  # (ng, nt, 3)
        c2 = np.einsum("gmi,mij,gmj->gm", wv, B3, wv)              # (ng, nt)
        mu3 = mu3 - (self.sig2 @ c2)

        # Degree-1 Walsh coeff L3[g, m]:
        #   0-flip part: det(P_excl[g] + uq uq^T)_A - det(P_excl[g] + up up^T)_A
        #              = (uq_A^T adj(P_excl_A) uq_A) - (up_A^T adj(P_excl_A) up_A)
        #   2-flip part: - sum_{h != g} sig2[h] * wv[h]^T D[g]_A wv[h]
        Pex3 = P_excl[:, idx3[:, :, None], idx3[:, None, :]]       # (ng, nt, 3, 3)
        # Analytic 3x3 adjugate (symmetric) of Pex3:
        m00 = Pex3[:, :, 1, 1] * Pex3[:, :, 2, 2] - Pex3[:, :, 1, 2] ** 2
        m11 = Pex3[:, :, 0, 0] * Pex3[:, :, 2, 2] - Pex3[:, :, 0, 2] ** 2
        m22 = Pex3[:, :, 0, 0] * Pex3[:, :, 1, 1] - Pex3[:, :, 0, 1] ** 2
        m01 = -(Pex3[:, :, 1, 0] * Pex3[:, :, 2, 2] - Pex3[:, :, 1, 2] * Pex3[:, :, 2, 0])
        m02 = Pex3[:, :, 1, 0] * Pex3[:, :, 2, 1] - Pex3[:, :, 1, 1] * Pex3[:, :, 2, 0]
        m12 = -(Pex3[:, :, 0, 0] * Pex3[:, :, 2, 1] - Pex3[:, :, 0, 1] * Pex3[:, :, 2, 0])

        def quad_adj(x, y):
            return (
                m00 * x[:, :, 0] * y[:, :, 0]
                + m11 * x[:, :, 1] * y[:, :, 1]
                + m22 * x[:, :, 2] * y[:, :, 2]
                + m01 * (x[:, :, 0] * y[:, :, 1] + x[:, :, 1] * y[:, :, 0])
                + m02 * (x[:, :, 0] * y[:, :, 2] + x[:, :, 2] * y[:, :, 0])
                + m12 * (x[:, :, 1] * y[:, :, 2] + x[:, :, 2] * y[:, :, 1])
            )

        up3 = up[:, idx3]                                          # (ng, nt, 3)
        uq3 = uq[:, idx3]                                          # (ng, nt, 3)
        L3_0 = quad_adj(uq3, uq3) - quad_adj(up3, up3)             # (ng, nt)
        # wv[h]^T D[g]_A wv[h] = (wv[h] . uq3[g])^2 - (wv[h] . up3[g])^2 !
        dot_hq = np.einsum("hmi,gmi->hgm", wv, uq3)                # (ng, ng, nt)
        dot_hp = np.einsum("hmi,gmi->hgm", wv, up3)                # (ng, ng, nt)
        diff_sq = dot_hq * dot_hq - dot_hp * dot_hp
        # Note for h == g, wv[g] = up3[g] x uq3[g] is orthogonal to both up3[g] and uq3[g], so diff_sq[g,g] == 0 automatically!
        L3 = L3_0 - np.einsum("h,hgm->gm", self.sig2, diff_sq)

        # r=1 transition: w_A^T adj(P_excl[g]_A) v_A - sum_{h != g} sig2[h] (wv[h].up3[g])(wv[h].uq3[g])
        r1_0 = quad_adj(up3, uq3)                                  # (ng, nt)
        r1_3 = r1_0 - np.einsum("h,hgm->gm", self.sig2, dot_hp * dot_hq)
        return mu3, L3, r1_3

    def _cross_aa_ab_block(self, sp_main: dict, sp_other: dict, flip_ab: bool = False) -> np.ndarray:
        """Exact E2[aa, ab] (if flip_ab=False) or E2[bb, ab] (if flip_ab=True), shape (n_anti, M*M).

        For flip_ab=False: <n_{a,a} n_{b,a} n_{r,a} n_{s,b}> with (a<b) in main(alpha), r in main(alpha), s in other(beta).
        For flip_ab=True:  <n_{a,b} n_{b,b} n_{r,a} n_{s,b}> with (a<b) in main(beta), s in main(beta), r in other(alpha).
        """
        M, na, ng = self.n_orb, self.n_anti, self.n_gem
        mu3, L3, r1_3 = self._triple_moments_and_linear(sp_main)

        # Build (na, M) arrays for the 3-body-in-main operator (which reduces to 2-body when r in {a, b})
        mu_m = np.empty((na, M), dtype=float)
        L_m = np.empty((ng, na, M), dtype=float)
        r1_m = np.empty((ng, na, M), dtype=float)

        in_mask = self._p_orb_in
        out_mask = ~in_mask
        t_idx = self._p_orb_to_trip[out_mask]

        # When r in {a, b}: reduces to 2-body (a, b)
        mu_m[in_mask] = np.broadcast_to(sp_main["mu2"][:, None], (na, M))[in_mask]
        mu_m[out_mask] = mu3[t_idx]
        if ng:
            L_m[:, in_mask] = np.broadcast_to(sp_main["L2"][:, :, None], (ng, na, M))[:, in_mask]
            L_m[:, out_mask] = L3[:, t_idx]
            r1_m[:, in_mask] = np.broadcast_to(sp_main["psi_Pexcl"][:, :, None], (ng, na, M))[:, in_mask]
            r1_m[:, out_mask] = r1_3[:, t_idx]

        # Combine with 1-body in other spin: n_{s, other} -> mu1[s], L1[g, s], r1 = vw_diag[g, s]
        # Shape: (na, M_main, M_other)
        res = mu_m[:, :, None] * sp_other["mu1"][None, None, :]
        if ng:
            res = res + np.einsum("g,gpr,gs->prs", self.sig2, L_m, sp_other["L1"])
            res = res + np.einsum("g,gpr,gs->prs", 2.0 * self.c01, r1_m, sp_other["vw_diag"])

        if flip_ab:
            # res is indexed (pair_bb, s_beta, r_alpha); transpose to (pair_bb, r_alpha, s_beta)
            res = res.transpose(0, 2, 1)
        return res.reshape(na, M * M)

    def _cross_22_matrix(self, sp_a: dict, sp_b: dict) -> np.ndarray:
        """Exact <n_{a,alpha} n_{b,alpha} n_{c,beta} n_{d,beta}> for all a<b and c<d, shape (na, na)."""
        ng = self.n_gem
        res = np.outer(sp_a["mu2"], sp_b["mu2"])
        if ng == 0:
            return res
        # r = 0
        res = res + (sp_a["L2"].T * self.sig2[None, :]) @ sp_b["L2"]
        if len(self._gh_g):
            w_gh = self.sig2[self._gh_g] * self.sig2[self._gh_h]
            res = res + (sp_a["Q2"].T * w_gh[None, :]) @ sp_b["Q2"]
        # r = 1
        res = res + (sp_a["psi_Pexcl"].T * (2.0 * self.c01)[None, :]) @ sp_b["psi_Pexcl"]
        # sum_{g, h != g} 2 c01[g] sig2[h] psi_D_a[g, h, p] psi_D_b[g, h, q]
        w_gh1 = (2.0 * self.c01)[:, None] * self.sig2[None, :]     # (ng, ng)
        res = res + np.einsum("gh,ghp,ghq->pq", w_gh1, sp_a["psi_D"], sp_b["psi_D"])
        # r = 2
        if len(self._gh_g):
            w_r2 = 2.0 * self.c01[self._gh_g] * self.c01[self._gh_h]
            res = res + (sp_a["r2_same"].T * w_r2[None, :]) @ sp_b["r2_same"]
            res = res + (sp_a["r2_swap"].T * w_r2[None, :]) @ sp_b["r2_swap"]
        return res

    def _cross_11_matrix(self, sp_a: dict, sp_b: dict) -> np.ndarray:
        """Exact <n_{a,alpha} n_{b,beta}> shape (M, M)."""
        res = np.outer(sp_a["mu1"], sp_b["mu1"])
        if self.n_gem:
            res = res + (sp_a["L1"].T * self.sig2[None, :]) @ sp_b["L1"]
            res = res + (sp_a["vw_diag"].T * (2.0 * self.c01)[None, :]) @ sp_b["vw_diag"]
        return res

    def _cross_21_matrix(self, sp_2: dict, sp_1: dict) -> np.ndarray:
        """Exact <n_{a,s1} n_{b,s1} n_{c,s2}> for a<b and all c, shape (na, M)."""
        res = np.outer(sp_2["mu2"], sp_1["mu1"])
        if self.n_gem:
            res = res + (sp_2["L2"].T * self.sig2[None, :]) @ sp_1["L1"]
            res = res + (sp_2["psi_Pexcl"].T * (2.0 * self.c01)[None, :]) @ sp_1["vw_diag"]
        return res

    def moments(self, Ua: np.ndarray, Ub: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Exact (mu, E2, cov) of the pair-occupation statistics in frame (Ua, Ub)."""
        M, na = self.n_orb, self.n_anti
        coupled = (Ua is Ub) or np.allclose(Ua, Ub, atol=1e-14)
        sp_a = self._spin_precomp(Ua)
        sp_b = sp_a if coupled else self._spin_precomp(Ub)

        mu = np.empty(self.n_stat, dtype=float)
        mu[:na] = sp_a["mu2"]
        mu[na:2 * na] = sp_b["mu2"]
        mu_ab = self._cross_11_matrix(sp_a, sp_b)                  # (M, M)
        mu[2 * na:] = mu_ab.ravel()

        E2 = np.empty((self.n_stat, self.n_stat), dtype=float)
        aa, bb, ab = slice(0, na), slice(na, 2 * na), slice(2 * na, self.n_stat)

        e_aa = self._same_spin_block(sp_a)
        E2[aa, aa] = e_aa
        E2[bb, bb] = e_aa if coupled else self._same_spin_block(sp_b)

        e_aabb = self._cross_22_matrix(sp_a, sp_b)                 # (na, na)
        E2[aa, bb] = e_aabb
        E2[bb, aa] = e_aabb.T

        e_aa_ab = self._cross_aa_ab_block(sp_a, sp_b, flip_ab=False)
        E2[aa, ab] = e_aa_ab
        E2[ab, aa] = e_aa_ab.T
        if coupled:
            # By spin exchange symmetry: E2[bb, (r,s)] = E2[aa, (s,r)]
            e_bb_ab = e_aa_ab.reshape(na, M, M).transpose(0, 2, 1).reshape(na, M * M)
        else:
            e_bb_ab = self._cross_aa_ab_block(sp_b, sp_a, flip_ab=True)
        E2[bb, ab] = e_bb_ab
        E2[ab, bb] = e_bb_ab.T

        # Build ab x ab: <n_{a,alpha} n_{b,beta} n_{c,alpha} n_{d,beta}>
        # 4 cases: (a==c, b==d) -> mu_ab[a,b]; (a!=c, b==d) -> e_21_ab; (a==c, b!=d) -> e_12_ab; (a!=c, b!=d) -> e_aabb!
        e_abab = np.empty((M, M, M, M), dtype=float)               # indexed (a, b, c, d)
        idx_m = np.arange(M)
        e_abab[idx_m[:, None], idx_m[None, :], idx_m[:, None], idx_m[None, :]] = mu_ab

        e_21 = self._cross_21_matrix(sp_a, sp_b)                   # (na, M): (a<c, b)
        e_12 = e_21 if coupled else self._cross_21_matrix(sp_b, sp_a)  # (na, M): (b<d, a)
        ap, aq = self.ap, self.aq

        # a != c, b == d:
        e_abab[ap[:, None], idx_m[None, :], aq[:, None], idx_m[None, :]] = e_21
        e_abab[aq[:, None], idx_m[None, :], ap[:, None], idx_m[None, :]] = e_21

        # a == c, b != d:
        e_abab[idx_m[None, :], ap[:, None], idx_m[None, :], aq[:, None]] = e_12
        e_abab[idx_m[None, :], aq[:, None], idx_m[None, :], ap[:, None]] = e_12

        # a != c, b != d:
        e_abab[ap[:, None], ap[None, :], aq[:, None], aq[None, :]] = e_aabb
        e_abab[aq[:, None], ap[None, :], ap[:, None], aq[None, :]] = e_aabb
        e_abab[ap[:, None], aq[None, :], aq[:, None], ap[None, :]] = e_aabb
        e_abab[aq[:, None], aq[None, :], ap[:, None], ap[None, :]] = e_aabb

        E2[ab, ab] = e_abab.reshape(M * M, M * M)
        cov = E2 - np.outer(mu, mu)
        return mu, E2, 0.5 * (cov + cov.T)

    def contaminated_covariance(self, Ua: np.ndarray, Ub: np.ndarray, eps: float = 0.05) -> np.ndarray:
        """Exact covariance of (1 - eps) P_ref,f + eps P_unif without determinant enumeration."""
        mu_ref, E2_ref, _ = self.moments(Ua, Ub)
        mu = (1.0 - eps) * mu_ref + eps * self.mu_unif
        E2 = (1.0 - eps) * E2_ref + eps * self.E2_unif
        cov = E2 - np.outer(mu, mu)
        return 0.5 * (cov + cov.T)


class PolynomialDesignModel:
    """Drop-in replacement for tads.design.DesignModel using exact polynomial geminal 4-RDM
    covariances (scales to 20-24+ qubits with ZERO determinant-space rotation).

    Compatible with tads.design.synthesize_design, efficiency_bound, and Acquisition!
    """

    def __init__(self, chart, ref, z_ref, tasks, eps: float = 0.05, covariance: str = "reference"):
        if not eps > 0.0:
            raise ValueError("eps must be positive")
        if covariance not in ("reference", "diagonal"):
            raise ValueError(covariance)
        self.chart = chart
        self.ref = ref
        self.eps = float(eps)
        self.covariance = covariance
        tasks = np.atleast_2d(np.asarray(tasks, dtype=float))
        leak = np.linalg.norm(tasks @ chart.N) / np.linalg.norm(tasks) if chart.N.shape[1] else 0.0
        if leak > 1e-8:
            raise ValueError("task gradient has a component in the unmeasurable sector")
        self.C = tasks @ chart.V
        self.x_ref = chart.x0 + chart.lift @ np.asarray(z_ref)
        self.Q = {c: statistics_basis(chart.n_orb, chart.n_alpha, c) for c in (True, False)}
        self.engine = GeminalMomentEngine(chart.n_orb, chart.n_alpha, ref)
        self.mu_unif = self.engine.mu_unif

    def frame_covariance(self, frame: Frame) -> np.ndarray:
        if self.covariance == "reference":
            return self.engine.contaminated_covariance(frame.Ua, frame.Ub, self.eps)
        y = self.chart.frame_means(frame.Ua, frame.Ub, self.x_ref)[:, 0]
        y = (1.0 - self.eps) * np.clip(y, 0.0, 1.0) + self.eps * self.mu_unif
        return np.diag(y * (1.0 - y))

    def _whitener(self, frame: Frame):
        Q = self.Q[frame.coupled]
        S = Q.T @ self.frame_covariance(frame) @ Q
        return Q, np.linalg.cholesky(0.5 * (S + S.T))

    def factor(self, frame: Frame):
        Q, chol = self._whitener(frame)
        B, _ = self.chart.frame_design(frame.Ua, frame.Ub, measurable=True)
        return solve_triangular(chol, Q.T @ B, lower=True, check_finite=False)

    def sensitivity(self, frame: Frame, X_raw):
        Q, chol = self._whitener(frame)
        R = Q.T @ self.chart.frame_means(frame.Ua, frame.Ub, X_raw)
        return float(np.sum(solve_triangular(chol, R, lower=True, check_finite=False) ** 2))


def run_self_tests():
    """Verify exact machine-precision agreement (< 1e-13) against FrameOracle across H4, H2O, H6, N2
    for both coupled and decoupled frames, plus timing benchmarks at M = 8, 10, 12 (up to 24 qubits).
    """
    from tads.design import DesignModel
    from tads.frames import haar_frame
    from tads.oracle import FrameOracle
    from tads.reference import PairingReference, perfect_pairing_reference
    from tads.systems import build_system

    print("=== POLYNOMIAL GEMINAL 4-RDM COVARIANCE SELF-TEST ===", flush=True)
    rng = np.random.default_rng(20261207)
    for name, bond in (("h4", None), ("h2o", None), ("h6", None), ("n2", 1.10), ("n2", 2.40)):
        sys_obj = build_system(name, bond)
        M, n = sys_obj.n_orb, sys_obj.n_alpha
        ref = perfect_pairing_reference(sys_obj.h1, sys_obj.eri, n, sys_obj.e_core)
        oracle = FrameOracle(ref.ci(M, n), M, n)
        tasks = np.vstack([sys_obj.h_vec, sys_obj.gradient_pdft(ref.dm1, ref.dm2)])
        dm_exact = DesignModel(sys_obj.chart, oracle, sys_obj.chart.z_from_dm2(ref.dm2), tasks, eps=0.05)
        dm_poly = PolynomialDesignModel(sys_obj.chart, ref, sys_obj.chart.z_from_dm2(ref.dm2), tasks, eps=0.05)
        eng = dm_poly.engine

        max_err_mu, max_err_cov, max_err_mix, max_err_sens = 0.0, 0.0, 0.0, 0.0
        X_raw = sys_obj.chart.lift_meas @ rng.standard_normal((sys_obj.chart.dim_meas, 2))
        for coupled in (True, False):
            for _ in range(3):
                f = haar_frame(M, rng, coupled=coupled)
                mu_ex, cov_ex = oracle.moments(oracle.probabilities(f.Ua, f.Ub))
                mu_po, _, cov_po = eng.moments(f.Ua, f.Ub)
                mix_ex = dm_exact.frame_covariance(f)
                mix_po = dm_poly.frame_covariance(f)
                s_ex = dm_exact.sensitivity(f, X_raw)
                s_po = dm_poly.sensitivity(f, X_raw)
                max_err_mu = max(max_err_mu, float(np.max(np.abs(mu_ex - mu_po))))
                max_err_cov = max(max_err_cov, float(np.max(np.abs(cov_ex - cov_po))))
                max_err_mix = max(max_err_mix, float(np.max(np.abs(mix_ex - mix_po))))
                max_err_sens = max(max_err_sens, abs(s_ex - s_po) / max(abs(s_ex), 1.0))

        # Speed comparison for 20 coupled frames
        frames20 = [haar_frame(M, rng, coupled=True) for _ in range(20)]
        t0 = time.perf_counter()
        for f in frames20:
            dm_exact.frame_covariance(f)
        t_ex = (time.perf_counter() - t0) / 20.0 * 1e3
        t0 = time.perf_counter()
        for f in frames20:
            dm_poly.frame_covariance(f)
        t_po = (time.perf_counter() - t0) / 20.0 * 1e3

        print(
            f"  {name:4s} (M={M}, ng={len(ref.pairs)}, closed={len(ref.closed)}): "
            f"max|d_mu|={max_err_mu:.2e} max|d_cov|={max_err_cov:.2e} max|d_mix|={max_err_mix:.2e} rel|d_sens|={max_err_sens:.2e} | "
            f"Oracle={t_ex:6.2f} ms vs Poly={t_po:5.2f} ms ({t_ex/t_po:.2f}x)",
            flush=True,
        )
        assert max_err_mu < 1e-12 and max_err_cov < 1e-12 and max_err_mix < 1e-12 and max_err_sens < 1e-11

    # Scaling benchmark at M = 10 (20q) and M = 12 (24q, Cr2) and M = 16 (32q)!
    print("\n=== POLYNOMIAL SCALING BENCHMARK (M = 10, 12, 16; impossible for FrameOracle!) ===", flush=True)
    for M, n in ((10, 5), (10, 6), (12, 6), (16, 8)):
        ng = min(n, M - n)
        n_cl = n - ng
        closed = list(range(n_cl))
        pairs = [(n_cl + 2 * g, n_cl + 2 * g + 1) for g in range(ng)]
        amps = [(math.cos(0.4 + 0.05 * g), -math.sin(0.4 + 0.05 * g)) for g in range(ng)]
        dummy_ref = PairingReference(pairs, amps, closed, 0.0, np.zeros((M, M)), np.zeros((M, M, M, M)), 1, True)
        eng = GeminalMomentEngine(M, n, dummy_ref)
        frames = [haar_frame(M, rng, coupled=True) for _ in range(10)]
        t0 = time.perf_counter()
        for f in frames:
            S = eng.contaminated_covariance(f.Ua, f.Ub, eps=0.05)
        ms = (time.perf_counter() - t0) / 10.0 * 1e3
        ev_min = float(np.linalg.eigvalsh(S)[0])
        print(f"  M={M:2d} ({2*M:2d}q, n_a={n}, ng={ng}): {ms:6.2f} ms/frame | cov shape {S.shape} | min_eig={ev_min:+.2e}", flush=True)
        # Also verify M=10 against exact 2^ng=32-det small-CI sanity check? Wait: n_det=C(10,5)=252 -> 63k, fast enough!
        if M == 10 and n == 5:
            orc10 = FrameOracle(dummy_ref.ci(M, n), M, n)
            f0 = frames[0]
            mu_e, cov_e = orc10.moments(orc10.probabilities(f0.Ua, f0.Ub))
            mu_p, _, cov_p = eng.moments(f0.Ua, f0.Ub)
            err10 = float(np.max(np.abs(cov_e - cov_p)))
            print(f"    -> M=10 (20q) exact FrameOracle cross-check: max|d_cov| = {err10:.2e}", flush=True)
            assert err10 < 1e-12

    print("ALL POLYNOMIAL GEMINAL 4-RDM COVARIANCE SELF-TESTS PASSED!", flush=True)


if __name__ == "__main__":
    run_self_tests()
