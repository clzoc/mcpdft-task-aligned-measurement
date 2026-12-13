"""Moments of the pair statistics of a frame for model states (used at the design stage).

One shot in a frame ``(Ua, Ub)`` returns the occupation bits of the rotated spin orbitals and, from them, the
pair statistics ``y`` (products of two occupation numbers: alpha-alpha pairs, beta-beta pairs, alpha-beta pairs;
see :mod:`tads.chart`).  The design needs their mean ``mu = E[y]`` and second moments ``E2 = E[y y^T]`` in a
classical model state.  A *moment provider* is any object with a method

    second_moments(Ua, Ub) -> (mu, E2)

Providers
---------
GeminalMoments          perfect-pairing reference (product of singlet-coupled orbital pairs, Eq. (5) of the SI).
                        Second moments of pair statistics are elements of the 3- and 4-particle RDMs, which
                        factorise over the pairs; the cost is O(n_g^2 M^4) per frame and no determinant is
                        enumerated, so the design stage scales to active spaces beyond exact simulation.
OracleMoments           any CI vector through :class:`tads.oracle.FrameOracle` (exponential cost; tests, controls).
uniform_sector_moments  maximally mixed state of the particle-number sector (frame independent, closed form).

``GeminalMoments`` agrees with ``OracleMoments`` for the same reference to rounding error
(``tests/test_moments.py``).

Derivation in brief.  A perfect-pairing state is ``prod_g (c0_g a+_{p_g,a} a+_{p_g,b} + c1_g a+_{q_g,a} a+_{q_g,b})``
on top of closed orbitals.  In the basis of the pair occupations ``s in {0,1}^{n_g}`` every spin sector is a
determinant with one-particle density ``P(s)`` (diagonal in the reference orbitals), so that occupation
products in the rotated frame are minors of ``U P(s) U^T``; a product of alpha and beta operators can change
``s`` in at most two pairs.  Writing the minors as polynomials in ``xi_g = s_g - <s_g>`` (variance
``sig2_g = c0_g^2 c1_g^2``) and collecting, per number ``r = 0, 1, 2`` of changed pairs, the terms that survive
the average over ``s`` gives closed expressions in the quantities prepared by ``_spin_precomp``.
"""
from __future__ import annotations

import numpy as np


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


class GeminalMoments:
    """Exact moments of the pair statistics of a perfect-pairing state in any real orbital frame.

    ``ref`` is a :class:`tads.reference.PairingReference` (only ``pairs``, ``amplitudes`` and ``closed`` are used).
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

    def second_moments(self, Ua: np.ndarray, Ub: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Mean ``mu`` (n_stat,) and second moments ``E2`` (n_stat, n_stat) of the pair statistics in frame (Ua, Ub)."""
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
        return mu, E2

    def moments(self, Ua: np.ndarray, Ub: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Mean and covariance of the pair statistics (same convention as ``FrameOracle.moments``)."""
        mu, E2 = self.second_moments(Ua, Ub)
        cov = E2 - np.outer(mu, mu)
        return mu, 0.5 * (cov + cov.T)


class OracleMoments:
    """Moment provider for an arbitrary CI vector (cost grows with the number of determinants)."""

    def __init__(self, oracle):
        self.oracle = oracle
        self.n_orb, self.n_alpha = oracle.n_orb, oracle.n_alpha

    def second_moments(self, Ua, Ub):
        mu, cov = self.oracle.moments(self.oracle.probabilities(Ua, Ub))
        return mu, cov + np.outer(mu, mu)

    def moments(self, Ua, Ub):
        return self.oracle.moments(self.oracle.probabilities(Ua, Ub))


def moment_provider(reference, n_orb: int, n_alpha: int):
    """Provider for ``reference``: a perfect-pairing reference, a ``FrameOracle``, or a provider itself."""
    if hasattr(reference, "second_moments"):
        return reference
    if hasattr(reference, "pairs") and hasattr(reference, "amplitudes"):
        return GeminalMoments(n_orb, n_alpha, reference)
    if hasattr(reference, "probabilities") and hasattr(reference, "moments"):
        return OracleMoments(reference)
    raise TypeError("reference must be a PairingReference, a FrameOracle or an object with second_moments(Ua, Ub)")
