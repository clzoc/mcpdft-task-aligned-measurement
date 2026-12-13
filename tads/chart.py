"""Affine chart of real spin-singlet two-electron reduced density matrices (2-RDMs).

Conventions
-----------
* ``M`` spatial orbitals, ``n`` alpha electrons and ``n`` beta electrons (``N = 2n``).
* Spin blocks (physicist ordering)::

      D^{aa}_{pr;qs} = <a+_{p,a} a+_{r,a} a_{s,a} a_{q,a}>      (p < r, q < s)
      D^{ab}_{pr;qs} = <a+_{p,a} a+_{r,b} a_{s,b} a_{q,a}>

  For a real singlet state ``D^{bb} = D^{aa} =: D_T`` (a symmetric matrix on antisymmetric
  orbital pairs) and ``D^{ab} = S D_S S^T + A D_T A^T``, where ``D_S`` is a symmetric matrix on
  symmetric orbital pairs and ``S`` (``A``) is the isometry from symmetric (antisymmetric) pairs
  to ordered pairs.
* The spin-free 2-RDM in PySCF (chemist) convention is
  ``dm2[p, q, r, s] = <E_pq E_rs> - delta_qr <E_ps> = 2 D^{aa}_{pr;qs} + 2 D^{ab}_{pr;qs}``.
* Raw coordinates ``x`` are the symmetry-allowed upper-triangular entries of ``D_S`` and ``D_T``.
  The trace conditions and the contraction-consistency conditions (both spin blocks must
  contract to the same one-electron RDM) are linear, so admissible 2-RDMs form an affine set
  ``x = x0 + lift @ z`` with ``z`` in ``R^d``.
* A measurement frame is a pair of orbital rotations ``(Ua, Ub)``; column ``a`` of ``U`` is the
  rotated orbital ``a``.  The frame statistics are the pair occupations
  ``[n_a n_b (alpha-alpha, a<b), n_a n_b (beta-beta, a<b), n_{a,alpha} n_{b,beta} (all a, b)]``.
"""
from __future__ import annotations

import itertools
import math

import numpy as np
from scipy.linalg import null_space


class SingletChart:
    """Exact affine parameterisation of real spin-singlet 2-RDMs with abelian point-group symmetry."""

    def __init__(self, n_orb: int, n_alpha: int, irreps=None):
        if n_alpha < 2 or n_alpha > n_orb:
            raise ValueError("need 2 <= n_alpha <= n_orb")
        M, n = int(n_orb), int(n_alpha)
        self.n_orb, self.n_alpha = M, n
        self.irreps = [0] * M if irreps is None else [int(i) for i in irreps]

        self.sym_pairs = [(p, q) for p in range(M) for q in range(p, M)]
        self.anti_pairs = [(p, q) for p in range(M) for q in range(p + 1, M)]
        n_sym, n_anti = len(self.sym_pairs), len(self.anti_pairs)
        sym_irrep = [self.irreps[p] ^ self.irreps[q] for p, q in self.sym_pairs]
        anti_irrep = [self.irreps[p] ^ self.irreps[q] for p, q in self.anti_pairs]

        # Raw variables: symmetry-allowed upper triangles of D_S and D_T.
        self.s_vars = [(i, j) for i in range(n_sym) for j in range(i, n_sym) if sym_irrep[i] == sym_irrep[j]]
        self.t_vars = [(i, j) for i in range(n_anti) for j in range(i, n_anti) if anti_irrep[i] == anti_irrep[j]]
        self.n_s, self.n_t = len(self.s_vars), len(self.t_vars)
        self.n_raw = self.n_s + self.n_t
        self._s_i = np.array([i for i, _ in self.s_vars], dtype=int)
        self._s_j = np.array([j for _, j in self.s_vars], dtype=int)
        self._t_i = np.array([i for i, _ in self.t_vars], dtype=int)
        self._t_j = np.array([j for _, j in self.t_vars], dtype=int)
        # A symmetric matrix entry (i, j), i != j, appears twice in every quadratic form.
        self._s_mult = np.where(self._s_i == self._s_j, 1.0, 2.0)
        self._t_mult = np.where(self._t_i == self._t_j, 1.0, 2.0)

        # Isometries from (anti)symmetric pairs to ordered pairs (p, q) -> p * M + q.
        r2 = 1.0 / math.sqrt(2.0)
        self.S = np.zeros((M * M, n_sym))
        for col, (p, q) in enumerate(self.sym_pairs):
            if p == q:
                self.S[p * M + q, col] = 1.0
            else:
                self.S[p * M + q, col] = self.S[q * M + p, col] = r2
        self.A = np.zeros((M * M, n_anti))
        for col, (p, q) in enumerate(self.anti_pairs):
            self.A[p * M + q, col] = r2
            self.A[q * M + p, col] = -r2

        # Contractions raw -> one-electron RDM of one spin, from the ab block and from the aa block.
        S3, A3 = self.S.reshape(M, M, n_sym), self.A.reshape(M, M, n_anti)
        c_ab = np.zeros((M, M, self.n_raw))
        c_aa = np.zeros((M, M, self.n_raw))
        for k, (i, j) in enumerate(self.s_vars):
            m_ij = S3[:, :, i] @ S3[:, :, j].T
            c_ab[:, :, k] = (m_ij if i == j else m_ij + m_ij.T) / n
        for k, (i, j) in enumerate(self.t_vars):
            m_ij = A3[:, :, i] @ A3[:, :, j].T
            m_ij = m_ij if i == j else m_ij + m_ij.T
            c_ab[:, :, self.n_s + k] = m_ij / n
            c_aa[:, :, self.n_s + k] = 2.0 * m_ij / (n - 1)

        # Linear equality constraints E x = b.
        rows, rhs = [], []
        row = np.zeros(self.n_raw)
        row[: self.n_s][self._s_i == self._s_j] = 1.0
        rows.append(row)
        rhs.append(n * (n + 1) / 2.0)                 # Tr D_S
        row = np.zeros(self.n_raw)
        row[self.n_s:][self._t_i == self._t_j] = 1.0
        rows.append(row)
        rhs.append(n * (n - 1) / 2.0)                 # Tr D_T
        for p in range(M):
            for q in range(p, M):
                if self.irreps[p] == self.irreps[q]:
                    diff = c_ab[p, q] - c_aa[p, q]
                    if np.linalg.norm(diff) > 1e-13:
                        rows.append(diff)
                        rhs.append(0.0)
        E, b = np.vstack(rows), np.asarray(rhs)
        u, s, vt = np.linalg.svd(E, full_matrices=True)
        rank = int(np.sum(s > s[0] * 1e-10))
        self.lift = vt[rank:].T                                   # (n_raw, d), orthonormal columns
        self.x0 = vt[:rank].T @ ((u[:, :rank].T @ b) / s[:rank])  # minimum-norm particular solution
        self.dim = self.lift.shape[1]
        self._gamma_raw = 2.0 * c_ab.reshape(M * M, self.n_raw)   # raw -> spin-summed 1-RDM

        # Statistic layout of one frame.
        self.n_stat = 2 * n_anti + M * M
        self.sl_aa = slice(0, n_anti)
        self.sl_bb = slice(n_anti, 2 * n_anti)
        self.sl_ab = slice(2 * n_anti, self.n_stat)
        self._ap = np.array([p for p, _ in self.anti_pairs], dtype=int)
        self._aq = np.array([q for _, q in self.anti_pairs], dtype=int)

        # Unmeasurable (Lambda^4) sector and its orthogonal complement.
        lam_raw = self.lambda4_raw()
        self.N = self.lift.T @ lam_raw / math.sqrt(3.0) if lam_raw.shape[1] else np.zeros((self.dim, 0))
        if lam_raw.shape[1]:
            assert np.allclose(self.lift @ self.N * math.sqrt(3.0), lam_raw, atol=1e-10)
            self.V = null_space(self.N.T)
        else:
            self.V = np.eye(self.dim)
        self.dim_meas = self.V.shape[1]
        self.lift_meas = self.lift @ self.V                       # raw <- measurable coordinates

    # ------------------------------------------------------------------ conversions
    def unpack(self, x):
        """Raw vector -> symmetric matrices (D_S, D_T)."""
        ds = np.zeros((len(self.sym_pairs),) * 2)
        dt = np.zeros((len(self.anti_pairs),) * 2)
        ds[self._s_i, self._s_j] = ds[self._s_j, self._s_i] = x[: self.n_s]
        dt[self._t_i, self._t_j] = dt[self._t_j, self._t_i] = x[self.n_s:]
        return ds, dt

    def raw_from_dm2(self, dm2):
        """Spin-free chemist 2-RDM -> raw vector (assumes a real singlet 2-RDM)."""
        M = self.n_orb
        g = np.asarray(dm2).transpose(0, 2, 1, 3).reshape(M * M, M * M)
        ds = 0.5 * (self.S.T @ g @ self.S)
        dt = (self.A.T @ g @ self.A) / 6.0
        ds, dt = 0.5 * (ds + ds.T), 0.5 * (dt + dt.T)
        return np.concatenate([ds[self._s_i, self._s_j], dt[self._t_i, self._t_j]])

    def dm12_from_raw(self, x):
        """Raw vector -> spin-free (dm1, dm2) in PySCF convention."""
        M = self.n_orb
        ds, dt = self.unpack(x)
        g = 2.0 * (self.S @ ds @ self.S.T) + 6.0 * (self.A @ dt @ self.A.T)
        dm2 = g.reshape(M, M, M, M).transpose(0, 2, 1, 3)
        dm1 = (self._gamma_raw @ x).reshape(M, M)
        return 0.5 * (dm1 + dm1.T), dm2

    def dm12(self, z):
        """Chart coordinates -> spin-free (dm1, dm2)."""
        return self.dm12_from_raw(self.x0 + self.lift @ z)

    def z_from_dm2(self, dm2):
        return self.lift.T @ (self.raw_from_dm2(dm2) - self.x0)

    def gradient(self, grad_dm1, grad_dm2):
        """Chain rule: derivatives with respect to (dm1, dm2) -> derivative with respect to z."""
        M = self.n_orb
        g = np.asarray(grad_dm2).transpose(0, 2, 1, 3).reshape(M * M, M * M)
        gs = 2.0 * (self.S.T @ g @ self.S)
        gt = 6.0 * (self.A.T @ g @ self.A)
        gs, gt = 0.5 * (gs + gs.T), 0.5 * (gt + gt.T)
        gx = np.concatenate([self._s_mult * gs[self._s_i, self._s_j], self._t_mult * gt[self._t_i, self._t_j]])
        gx += self._gamma_raw.T @ np.asarray(grad_dm1).ravel()
        return self.lift.T @ gx

    # ------------------------------------------------------------------ measurement model
    def _frame_factors(self, Ua, Ub):
        M = self.n_orb
        ap, aq = self._ap, self._aq
        wa = Ua[ap][:, ap] * Ua[aq][:, aq] - Ua[aq][:, ap] * Ua[ap][:, aq]      # exterior square
        wb = Ub[ap][:, ap] * Ub[aq][:, aq] - Ub[aq][:, ap] * Ub[ap][:, aq]
        v = np.einsum("pa,rb->prab", Ua, Ub).reshape(M * M, M * M)              # column (a, b): u_a (x) w_b
        return wa, wb, self.S.T @ v, self.A.T @ v

    def frame_design_raw(self, Ua, Ub):
        """Design matrix (n_stat, n_raw): expected pair occupations are ``B_raw @ x``."""
        wa, wb, sv, av = self._frame_factors(np.asarray(Ua), np.asarray(Ub))
        ti, tj, si, sj = self._t_i, self._t_j, self._s_i, self._s_j
        B = np.zeros((self.n_stat, self.n_raw))
        B[self.sl_aa, self.n_s:] = self._t_mult * np.real(wa[ti].T * np.conj(wa[tj].T))
        B[self.sl_bb, self.n_s:] = self._t_mult * np.real(wb[ti].T * np.conj(wb[tj].T))
        B[self.sl_ab, : self.n_s] = self._s_mult * np.real(sv[si].T * np.conj(sv[sj].T))
        B[self.sl_ab, self.n_s:] = self._t_mult * np.real(av[ti].T * np.conj(av[tj].T))
        return B

    def frame_design(self, Ua, Ub, measurable=False):
        """Affine measurement model of one frame: ``E[y] = B @ z + y0``.

        With ``measurable=True`` the columns refer to the measurable coordinates ``V^T z``.
        """
        B_raw = self.frame_design_raw(Ua, Ub)
        return B_raw @ (self.lift_meas if measurable else self.lift), B_raw @ self.x0

    def frame_means(self, Ua, Ub, X_raw):
        """Expected statistics ``B_raw @ X_raw`` for raw vectors ``X_raw`` (n_raw, t), without forming ``B_raw``."""
        wa, wb, sv, av = self._frame_factors(np.asarray(Ua, dtype=float), np.asarray(Ub, dtype=float))
        X_raw = np.asarray(X_raw).reshape(self.n_raw, -1)
        out = np.empty((self.n_stat, X_raw.shape[1]))
        for t in range(X_raw.shape[1]):
            ds, dt = self.unpack(X_raw[:, t])
            out[self.sl_aa, t] = np.sum(wa * (dt @ wa), axis=0)
            out[self.sl_bb, t] = np.sum(wb * (dt @ wb), axis=0)
            out[self.sl_ab, t] = np.sum(sv * (ds @ sv), axis=0) + np.sum(av * (dt @ av), axis=0)
        return out

    # ------------------------------------------------------------------ sectors
    def lambda4_raw(self):
        """Raw-coordinate basis of the totally antisymmetric (Lambda^4) component of D_T.

        One vector per orbital quadruple p<q<r<s with trivial irrep product:
        ``D_T[(pq),(rs)] = +1, D_T[(pr),(qs)] = -1, D_T[(ps),(qr)] = +1``.
        """
        anti = {pr: i for i, pr in enumerate(self.anti_pairs)}
        tvar = {ij: k for k, ij in enumerate(self.t_vars)}
        cols = []
        for p, q, r, s in itertools.combinations(range(self.n_orb), 4):
            if self.irreps[p] ^ self.irreps[q] ^ self.irreps[r] ^ self.irreps[s]:
                continue
            v = np.zeros(self.n_raw)
            for (a, b), (c, d), sign in (((p, q), (r, s), 1.0), ((p, r), (q, s), -1.0), ((p, s), (q, r), 1.0)):
                v[self.n_s + tvar[(anti[(a, b)], anti[(c, d)])]] = sign
            cols.append(v)
        return np.array(cols).T if cols else np.zeros((self.n_raw, 0))
