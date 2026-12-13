"""Perfect-pairing reference state: the classical prior used at the design stage.

In a fixed orbital basis the reference is a product of strongly orthogonal two-orbital geminals
and doubly occupied orbitals,

    |Phi_0> = prod_g (c_g a+_{p_g,a} a+_{p_g,b} + c'_g a+_{q_g,a} a+_{q_g,b}) prod_{i closed} a+_{i,a} a+_{i,b} |0>,

i.e. the perfect-pairing (GVB-PP / APSG-type) wavefunction without orbital optimisation.  Its
energy is variational, so both the pairing structure (which orbitals form geminals, which stay
doubly occupied or empty) and the amplitudes are fixed by energy minimisation: structures are
enumerated exhaustively when feasible, and amplitudes are solved self-consistently (each geminal
is the ground state of its 2x2 Hamiltonian in the mean field of the others).  The cost is
polynomial in the number of orbitals for a given structure.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np
from pyscf.fci import cistring


@dataclass
class PairingReference:
    pairs: list           # [(p, q), ...]  geminal orbitals, dominant orbital first
    amplitudes: list      # [(c_p, c_q), ...]
    closed: list          # doubly occupied orbitals
    energy: float         # <Phi_0|H|Phi_0> including the core energy
    dm1: np.ndarray       # spin-free 1-RDM
    dm2: np.ndarray       # spin-free 2-RDM (PySCF convention)
    n_structures: int     # number of pairing structures examined
    exhaustive: bool

    def chain_order(self, n_orb: int):
        """Orbital order with geminal partners adjacent (closed orbitals first, empty orbitals last)."""
        used = set(self.closed) | {p for pair in self.pairs for p in pair}
        return list(self.closed) + [p for pair in self.pairs for p in pair] + [p for p in range(n_orb) if p not in used]

    def ci(self, n_orb: int, n_alpha: int):
        """CI matrix of the reference (seniority-zero determinants) in PySCF string order."""
        n_det = cistring.num_strings(n_orb, n_alpha)
        ci = np.zeros((n_det, n_det))
        base = sum(1 << i for i in self.closed)
        for choice in itertools.product((0, 1), repeat=len(self.pairs)):
            string, amp = base, 1.0
            for pick, pair, c in zip(choice, self.pairs, self.amplitudes):
                string |= 1 << pair[pick]
                amp *= c[pick]
            addr = cistring.str2addr(n_orb, n_alpha, string)
            ci[addr, addr] = amp
        return ci


class _PairingModel:
    """Energy of perfect-pairing states in terms of h_pp, J_pq = (pp|qq) and K_pq = (pq|qp)."""

    def __init__(self, h1, eri, e_core):
        self.h = np.diag(h1).copy()
        self.J = np.einsum("ppqq->pq", eri)
        self.K = np.einsum("pqqp->pq", eri)
        self.G = self.J - 0.5 * self.K        # mean-field interaction between different blocks
        self.U = np.diag(self.J).copy()       # (pp|pp)
        self.e_core = e_core
        self.n_orb = len(self.h)

    def solve(self, pairs, closed, tol=1e-11, max_sweeps=500):
        """Self-consistent geminal amplitudes for a pairing structure. Returns (energy, amplitudes)."""
        h, G, U, K = self.h, self.G, self.U, self.K
        occ = np.zeros(self.n_orb)
        occ[list(closed)] = 2.0
        amps = [(1.0, 0.0) if h[p] <= h[q] else (0.0, 1.0) for p, q in pairs]
        for (p, q), (cp, cq) in zip(pairs, amps):
            occ[p], occ[q] = 2 * cp * cp, 2 * cq * cq
        for _ in range(max_sweeps):
            change = 0.0
            for k, (p, q) in enumerate(pairs):
                field = occ.copy()
                field[p] = field[q] = 0.0
                ep = 2.0 * (h[p] + field @ G[p]) + U[p]
                eq = 2.0 * (h[q] + field @ G[q]) + U[q]
                # ground state of [[ep, K_pq], [K_pq, eq]]
                low = 0.5 * (ep + eq) - math.hypot(0.5 * (ep - eq), K[p, q])
                vp, vq = K[p, q], low - ep
                if abs(vp) + abs(vq) < 1e-300:
                    vp, vq = (1.0, 0.0) if ep <= eq else (0.0, 1.0)
                norm = math.hypot(vp, vq)
                cp, cq = vp / norm, vq / norm
                if (cp if abs(cp) >= abs(cq) else cq) < 0:
                    cp, cq = -cp, -cq
                change = max(change, abs(abs(cp) - abs(amps[k][0])), abs(abs(cq) - abs(amps[k][1])))
                amps[k] = (cp, cq)
                occ[p], occ[q] = 2 * cp * cp, 2 * cq * cq
            if change < tol:
                break
        energy = self.e_core + occ @ h + 0.5 * occ @ G @ occ
        for i in closed:                      # replace intra-block mean field by the exact block energy
            energy += U[i] - 0.5 * occ[i] * G[i, i] * occ[i]
        for (p, q), (cp, cq) in zip(pairs, amps):
            blk = [p, q]
            energy -= 0.5 * occ[blk] @ G[np.ix_(blk, blk)] @ occ[blk]
            energy += cp * cp * U[p] + cq * cq * U[q] + 2 * cp * cq * K[p, q]
        return float(energy), amps


def _matchings(items):
    if not items:
        yield []
        return
    first = items[0]
    for j in range(1, len(items)):
        for rest in _matchings(items[1:j] + items[j + 1:]):
            yield [(first, items[j])] + rest


def pairing_structures(n_orb: int, n_alpha: int):
    """All structures: (pairs, closed) with min(n, M-n) geminals; remaining orbitals closed or empty."""
    n_gem = min(n_alpha, n_orb - n_alpha)
    n_closed, n_empty = n_alpha - n_gem, n_orb - n_alpha - n_gem
    for closed in itertools.combinations(range(n_orb), n_closed):
        rest = [p for p in range(n_orb) if p not in closed]
        for empty in itertools.combinations(rest, n_empty):
            active = [p for p in rest if p not in empty]
            for pairs in _matchings(active):
                yield pairs, list(closed)


def n_pairing_structures(n_orb: int, n_alpha: int) -> int:
    n_gem = min(n_alpha, n_orb - n_alpha)
    n_closed, n_empty = n_alpha - n_gem, n_orb - n_alpha - n_gem
    double_factorial = math.prod(range(2 * n_gem - 1, 0, -2))
    return math.comb(n_orb, n_closed) * math.comb(n_orb - n_closed, n_empty) * double_factorial


def _local_search(model, pairs, closed, n_orb):
    """Steepest-descent over partner swaps and pair/closed/empty exchanges (large active spaces)."""
    energy, _ = model.solve(pairs, closed, tol=1e-9)
    n_eval = 1
    while True:
        used = {p for pr in pairs for p in pr} | set(closed)
        empty = [p for p in range(n_orb) if p not in used]
        moves = []
        for a in range(len(pairs)):
            (p, q) = pairs[a]
            others = pairs[:a] + pairs[a + 1:]
            for b in range(a + 1, len(pairs)):
                (r, s) = pairs[b]
                rest = [pr for k, pr in enumerate(pairs) if k not in (a, b)]
                moves += [(rest + [(p, r), (q, s)], closed), (rest + [(p, s), (q, r)], closed)]
            for keep, out in ((p, q), (q, p)):
                for x in closed:
                    moves.append((others + [(keep, x)], [y for y in closed if y != x] + [out]))
                for x in empty:
                    moves.append((others + [(keep, x)], closed))
        for c in closed:
            for e in empty:
                moves.append((pairs, [y for y in closed if y != c] + [e]))
        best = None
        for new_pairs, new_closed in moves:
            e, _ = model.solve(new_pairs, new_closed, tol=1e-9)
            n_eval += 1
            if e < energy - 1e-10 and (best is None or e < best[0]):
                best = (e, new_pairs, new_closed)
        if best is None:
            return energy, pairs, closed, n_eval
        energy, pairs, closed = best


def perfect_pairing_reference(h1, eri, n_alpha: int, e_core: float = 0.0, max_structures: int = 200_000):
    """Minimal-energy perfect-pairing state in the given orbital basis.

    All pairing structures are enumerated if there are at most ``max_structures`` of them; otherwise
    a local search is started from the structure that pairs the first ``n_alpha`` orbitals with the
    remaining ones by maximal exchange integrals (a heuristic that is not guaranteed to be optimal).
    """
    n_orb = h1.shape[0]
    model = _PairingModel(np.asarray(h1), np.asarray(eri), e_core)
    total = n_pairing_structures(n_orb, n_alpha)
    exhaustive = total <= max_structures
    if exhaustive:
        best = None
        for pairs, closed in pairing_structures(n_orb, n_alpha):
            e, _ = model.solve(pairs, closed, tol=1e-9)
            if best is None or e < best[0] - 1e-10:
                best = (e, pairs, closed)
        _, pairs, closed = best
        n_examined = total
    else:
        from scipy.optimize import linear_sum_assignment
        occ, vir = list(range(n_alpha)), list(range(n_alpha, n_orb))
        rows, cols = linear_sum_assignment(-model.K[np.ix_(occ, vir)])
        pairs = [(occ[i], vir[j]) for i, j in zip(rows, cols)]
        closed = [i for i in occ if i not in {p for p, _ in pairs}]
        _, pairs, closed, n_examined = _local_search(model, pairs, closed, n_orb)
    energy, amps = model.solve(pairs, closed)
    ordered = [((p, q), (cp, cq)) if abs(cp) >= abs(cq) else ((q, p), (cq, cp))
               for (p, q), (cp, cq) in zip(pairs, amps)]
    ordered.sort()
    pairs, amps = [o[0] for o in ordered], [o[1] for o in ordered]
    closed = sorted(closed)

    # Closed-form RDMs of a product of strongly orthogonal blocks.
    occ = np.zeros(n_orb)
    occ[closed] = 2.0
    block = {i: -1 - k for k, i in enumerate(closed)}
    for g, ((p, q), (cp, cq)) in enumerate(zip(pairs, amps)):
        occ[p], occ[q] = 2 * cp * cp, 2 * cq * cq
        block[p] = block[q] = g
    dm1 = np.diag(occ)
    dm2 = np.zeros((n_orb,) * 4)
    for p in block:
        for q in block:
            if block[p] != block[q]:
                dm2[p, p, q, q] = occ[p] * occ[q]
                dm2[p, q, q, p] = -0.5 * occ[p] * occ[q]
    for i in closed:
        dm2[i, i, i, i] = 2.0
    for (p, q), (cp, cq) in zip(pairs, amps):
        dm2[p, p, p, p], dm2[q, q, q, q] = 2 * cp * cp, 2 * cq * cq
        dm2[p, q, p, q] = dm2[q, p, q, p] = 2 * cp * cq
    return PairingReference(pairs, amps, closed, energy, dm1, dm2, n_examined, exhaustive)
