"""Measurement frames: orbital rotations followed by occupation-number readout.

A frame is a pair ``(Ua, Ub)`` of real orthogonal matrices acting on the alpha and beta orbitals.
A *layered* frame is a product of Givens layers; each layer rotates disjoint orbital pairs.
"""
from __future__ import annotations

import functools
import math
from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import null_space

CZ_PER_GIVENS = 2      # a Givens rotation between Jordan-Wigner neighbours
CZ_PER_FSWAP = 2       # a fermionic swap between Jordan-Wigner neighbours


def givens_layer(n_orb: int, pairs, thetas):
    """Orthogonal matrix of simultaneous Givens rotations on disjoint orbital pairs."""
    U = np.eye(n_orb)
    for (p, q), th in zip(pairs, thetas):
        c, s = math.cos(th), math.sin(th)
        U[p, p], U[p, q], U[q, p], U[q, q] = c, -s, s, c
    return U


def layers_matrix(n_orb: int, layers):
    """Product ``G_L ... G_1`` of the Givens layers ``[(pairs, thetas), ...]``."""
    U = np.eye(n_orb)
    for pairs, thetas in layers:
        U = givens_layer(n_orb, pairs, thetas) @ U
    return U


@dataclass
class Frame:
    Ua: np.ndarray
    Ub: np.ndarray
    coupled: bool                       # True: Ua == Ub and spin-symmetrised statistics
    layers_a: list | None = None        # [(pairs, thetas), ...] if the frame is layered
    layers_b: list | None = None
    label: str = ""


def identity_frame(n_orb: int) -> Frame:
    eye = np.eye(n_orb)
    return Frame(eye, eye, True, [], [], "identity")


def haar_orthogonal(n_orb: int, rng):
    q, r = np.linalg.qr(rng.standard_normal((n_orb, n_orb)))
    return q * np.sign(np.diag(r))


def haar_frame(n_orb: int, rng, coupled: bool = True) -> Frame:
    Ua = haar_orthogonal(n_orb, rng)
    return Frame(Ua, Ua if coupled else haar_orthogonal(n_orb, rng), coupled, label="haar")


def givens_network(U, order=None):
    """Brick-wall network of nearest-neighbour Givens rotations for a general orbital rotation ``U``.

    Returns layers ``[(pairs, thetas), ...]`` of rotations between neighbours of the chain ``order``: at most
    ``n_orb`` layers, which alternate between the two bond parities, and ``n_orb (n_orb - 1) / 2`` rotations
    in total, with ``layers_matrix(n_orb, layers) = U D`` for a diagonal matrix ``D`` of signs.  The measured
    orbitals are the columns of ``U``; their signs do not affect the occupation statistics.  (Rectangular
    scheme of Clements et al., Optica 3, 1460 (2016), for real orthogonal matrices.)
    """
    U = np.asarray(U, dtype=float)
    N = len(U)
    order = list(range(N)) if order is None else [int(o) for o in order]
    W = U.T[np.ix_(order, order)].copy()                   # U^T with rows and columns in chain positions

    def rot(th):
        c, s = math.cos(th), math.sin(th)
        return np.array([[c, -s], [s, c]])

    right, left = [], []                                   # (position, angle), in the order of elimination
    for i in range(N - 1):
        for j in range(i + 1):
            if i % 2 == 0:                                 # zero W[r, c] by a rotation of the columns (c, c + 1)
                r, c = N - 1 - j, i - j
                th = math.atan2(-W[r, c], W[r, c + 1])
                W[:, c:c + 2] = W[:, c:c + 2] @ rot(th)
                right.append((c, th))
            else:                                          # zero W[r, c] by a rotation of the rows (r - 1, r)
                r, c = N - 1 - i + j, j
                th = math.atan2(-W[r, c], W[r - 1, c])
                W[r - 1:r + 1, :] = rot(th) @ W[r - 1:r + 1, :]
                left.append((r - 1, th))
    # L_k ... L_1 U^T R_1 ... R_m = D, hence U D = R_1 ... R_m (D L_k D) ... (D L_1 D): the rotations of the
    # product G_L ... G_1 are, first to last, D L_1 D, ..., D L_k D, R_m, ..., R_1
    d = np.sign(np.diag(W))
    sequence = [(i, th * d[i] * d[i + 1]) for i, th in left] + right[::-1]
    last = [-1] * N                                        # schedule: every rotation as early as possible
    layers: list = []
    for i, th in sequence:
        k = max(last[i], last[i + 1]) + 1
        last[i] = last[i + 1] = k
        if k == len(layers):
            layers.append([])
        a, b = order[i], order[i + 1]
        layers[k].append(((a, b), th) if a < b else ((b, a), -th))
    return [([pr for pr, _ in sorted(layer)], np.array([th for _, th in sorted(layer)])) for layer in layers]


class HaarFamily:
    """Haar-random orbital rotations, the same for both spins: a tomographically complete family.

    Every frame comes with its brick-wall network of nearest-neighbour Givens rotations along ``order``
    (:func:`givens_network`): ``n_orb`` layers, twice the default depth of :meth:`LayeredFamily.brickwall`,
    and no fermionic swaps.
    """

    def __init__(self, n_orb: int, order=None):
        self.n_orb = int(n_orb)
        self.order = list(range(self.n_orb)) if order is None else [int(o) for o in order]

    def sample(self, rng, snap: float = 0.0) -> Frame:
        layers = givens_network(haar_orthogonal(self.n_orb, rng), self.order)
        U = layers_matrix(self.n_orb, layers)
        return Frame(U, U, True, layers, layers, "haar")


class LayeredFamily:
    """Frames made of ``n_layers`` layers of Givens rotations on disjoint orbital pairs.

    ``spin`` selects the admissible frames: ``"coupled"`` (same rotation for both spins),
    ``"decoupled"`` (independent rotations) or ``"both"``.

    ``topology`` selects the admissible pairs: ``"all"`` (any perfect matching in every layer) or
    ``"chain"`` (brick-wall layers of nearest neighbours along ``order``, alternating between the two
    bond parities; such frames need no routing on a linear chain in Jordan-Wigner order ``order``).
    """

    def __init__(self, n_orb: int, n_layers: int = 2, spin: str = "coupled", topology: str = "all", order=None):
        if spin not in ("coupled", "decoupled", "both"):
            raise ValueError(spin)
        if topology not in ("all", "chain"):
            raise ValueError(topology)
        self.n_orb, self.n_layers, self.spin, self.topology = int(n_orb), int(n_layers), spin, topology
        self.order = list(range(self.n_orb)) if order is None else [int(o) for o in order]
        self.n_pairs = self.n_orb // 2

    @classmethod
    def brickwall(cls, n_orb: int, order=None, n_layers: int | None = None, spin: str = "coupled"):
        """Nearest-neighbour brick-wall frames along ``order``.

        The default depth ``ceil(n_orb / 2)`` is the smallest one for which the family identifies every
        measurable 2-RDM component (half the depth of a general orbital rotation).
        """
        return cls(n_orb, -(-int(n_orb) // 2) if n_layers is None else n_layers, spin, "chain", order)

    def _random_layers(self, rng, snap: float = 0.0):
        layers = []
        parity = int(rng.integers(2))
        for layer in range(self.n_layers):
            if self.topology == "chain":
                start = (parity + layer) % 2
                pairs = [tuple(sorted((self.order[i], self.order[i + 1]))) for i in range(start, self.n_orb - 1, 2)]
            else:
                perm = rng.permutation(self.n_orb).tolist()
                pairs = sorted(tuple(sorted(perm[2 * i:2 * i + 2])) for i in range(self.n_pairs))
            thetas = rng.uniform(0.0, math.pi, len(pairs))
            if snap > 0.0:
                u = rng.random(len(pairs))
                thetas[u < 0.5 * snap] = 0.0                                  # no rotation
                thetas[(u >= 0.5 * snap) & (u < snap)] = 0.5 * math.pi        # exchange of the two orbitals
            layers.append((pairs, thetas))
        return layers

    def build(self, layers_a, layers_b=None) -> Frame:
        Ua = layers_matrix(self.n_orb, layers_a)
        if layers_b is None:
            return Frame(Ua, Ua, True, layers_a, layers_a, "layered")
        return Frame(Ua, layers_matrix(self.n_orb, layers_b), False, layers_a, layers_b, "layered")

    def sample(self, rng, snap: float = 0.0) -> Frame:
        """Random member: rotation angles uniform in [0, pi).

        With ``snap > 0`` every angle is, with probability ``snap``, replaced by 0 or pi/2 (equal odds), so that
        part of the original orbitals is left intact or merely permuted.
        """
        coupled = self.spin == "coupled" or (self.spin == "both" and rng.random() < 0.5)
        return self.build(self._random_layers(rng, snap), None if coupled else self._random_layers(rng, snap))

    @staticmethod
    def angles(frame: Frame):
        """Flat vector of the continuous parameters of a layered frame."""
        parts = [th for _, th in frame.layers_a]
        if not frame.coupled:
            parts += [th for _, th in frame.layers_b]
        return np.concatenate(parts) if parts else np.zeros(0)

    def with_angles(self, frame: Frame, angles) -> Frame:
        """Same matchings as ``frame`` with new rotation angles."""
        def fill(layers, offset):
            out = []
            for pairs, th in layers:
                out.append((pairs, np.asarray(angles[offset:offset + len(th)], dtype=float)))
                offset += len(th)
            return out, offset
        layers_a, offset = fill(frame.layers_a, 0)
        if frame.coupled:
            return self.build(layers_a)
        layers_b, _ = fill(frame.layers_b, offset)
        return self.build(layers_a, layers_b)


# ---------------------------------------------------------------------- statistics
def statistics_basis(n_orb: int, n_alpha: int, coupled: bool):
    """Orthonormal basis ``Q`` (n_stat, p) of the informative pair-statistic combinations.

    Removed are the combinations that are fixed by particle-number conservation, and, for coupled
    frames measured on singlet states, the combinations that are odd under alpha <-> beta exchange
    (their mean vanishes and they are uncorrelated with the even combinations).
    """
    M, n = n_orb, n_alpha
    anti = {pr: i for i, pr in enumerate((p, q) for p in range(M) for q in range(p + 1, M))}
    na = len(anti)
    m = 2 * na + M * M
    aa = lambda p, q: anti[(min(p, q), max(p, q))]
    bb = lambda p, q: na + anti[(min(p, q), max(p, q))]
    ab = lambda p, q: 2 * na + p * M + q
    rows = []
    for p in range(M):
        # n_p (N_same - n_p) / (n - 1) - n_p N_opp / n = 0 for each spin orbital
        row_a, row_b = np.zeros(m), np.zeros(m)
        for q in range(M):
            if q != p:
                row_a[aa(p, q)] = row_b[bb(p, q)] = 1.0 / (n - 1)
            row_a[ab(p, q)] = row_b[ab(q, p)] = -1.0 / n
        rows += [row_a, row_b]
    for sl in (slice(0, na), slice(na, 2 * na), slice(2 * na, m)):
        row = np.zeros(m)
        row[sl] = 1.0
        rows.append(row)
    if n == M - 1:
        # Single hole per spin: (1 - n_p)(1 - n_q) = 0 fixes n_p n_q = n_p + n_q - 1 in every shot
        for p in range(M):
            for q in range(p + 1, M):
                row_a, row_b = np.zeros(m), np.zeros(m)
                row_a[aa(p, q)] = row_b[bb(p, q)] = 1.0
                for r in range(M):
                    row_a[ab(p, r)] -= 1.0 / n
                    row_a[ab(q, r)] -= 1.0 / n
                    row_b[ab(r, p)] -= 1.0 / n
                    row_b[ab(r, q)] -= 1.0 / n
                rows += [row_a, row_b]
    if coupled:
        for p in range(M):
            for q in range(p + 1, M):
                row = np.zeros(m)
                row[aa(p, q)], row[bb(p, q)] = 1.0, -1.0
                rows.append(row)
                row = np.zeros(m)
                row[ab(p, q)], row[ab(q, p)] = 1.0, -1.0
                rows.append(row)
    return null_space(np.vstack(rows))


# ---------------------------------------------------------------------- gate counts
def _route(order, pairs):
    """Target order in which every pair is adjacent, minimising adjacent transpositions from ``order``.

    Returns ``(n_swaps, target)``.  The number of adjacent transpositions between two orders is their number
    of inversions, which is a sum over pairs of blocks (a block is a rotated pair or an idle orbital) and does
    not depend on the order inside a block.  An optimal target keeps the idle orbitals in their relative
    order, so the minimum is found by dynamic programming over (set of placed pairs, number of placed idle
    orbitals): ``2^P (S + 1)`` states for ``P`` pairs and ``S`` idle orbitals.
    """
    position = {orb: i for i, orb in enumerate(order)}
    pairs = [tuple(sorted(pr, key=position.get)) for pr in pairs]
    if all(position[b] - position[a] == 1 for a, b in pairs):
        return 0, list(order)
    paired = {o for pr in pairs for o in pr}
    blocks = [list(pr) for pr in pairs] + [[o] for o in order if o not in paired]
    P, B = len(pairs), len(blocks)
    # cross[x][y]: inversions if block x precedes block y
    cross = [[sum(1 for a in X for b in Y if position[a] > position[b]) for Y in blocks] for X in blocks]

    @functools.lru_cache(maxsize=None)
    def best(mask, s):
        if mask == (1 << P) - 1 and P + s == B:
            return 0, ()
        placed = [i for i in range(P) if mask >> i & 1] + list(range(P, P + s))
        options = [(sum(cross[x][i] for x in placed), i, mask | 1 << i, s) for i in range(P) if not mask >> i & 1]
        if P + s < B:
            options.append((sum(cross[x][P + s] for x in placed), P + s, mask, s + 1))
        out = None
        for cost, block, m, t in options:
            rest, tail = best(m, t)
            if out is None or cost + rest < out[0]:
                out = (cost + rest, (block,) + tail)
        return out

    swaps, sequence = best(0, 0)
    return swaps, [o for b in sequence for o in blocks[b]]


def layered_gate_count(layers, n_orb: int, order=None):
    """Two-qubit gate count of one spin sector of a layered frame, in Jordan-Wigner order ``order``.

    A Givens rotation of Jordan-Wigner neighbours takes ``CZ_PER_GIVENS`` gates; a rotation of orbitals that
    are ``s`` positions apart carries a string and takes ``2 (s - 1)`` gates more.  The circuit applies the
    last layer of ``U = G_L ... G_1`` first; the final order is not restored (it only relabels the outcomes).

    ``cz_linear``       linear chain: before each layer the orbitals are permuted by nearest-neighbour
                        fermionic swaps until every pair is adjacent (fewest swaps);
    ``cz_all_to_all``   all-to-all connectivity: each layer either as above or in place with its strings,
                        whichever makes the frame cheapest;
    ``cz_givens_only``  the rotations alone.  This is a lower bound, reached by nearest-neighbour layers
                        (then the three counts agree), by hardware with native fermionic two-orbital gates,
                        and approximately if the Jordan-Wigner order may be chosen anew for every frame.
    """
    order = list(range(n_orb)) if order is None else list(order)
    active = [[pr for pr, th in zip(pairs, thetas) if abs(math.sin(th)) > 1e-12] for pairs, thetas in reversed(list(layers))]
    active = [pairs for pairs in active if pairs]
    n_givens, n_fswap, line = sum(len(pairs) for pairs in active), 0, order
    for pairs in active:
        swaps, line = _route(line, pairs)
        n_fswap += swaps

    @functools.lru_cache(maxsize=None)
    def cheapest(k, current):                       # layers k, k + 1, ... on all-to-all qubits in the order `current`
        if k == len(active):
            return 0
        swaps, target = _route(list(current), active[k])
        routed = CZ_PER_FSWAP * swaps + CZ_PER_GIVENS * len(active[k]) + cheapest(k + 1, tuple(target))
        if swaps == 0:
            return routed
        position = {orb: i for i, orb in enumerate(current)}
        strings = sum(CZ_PER_GIVENS + 2 * (abs(position[a] - position[b]) - 1) for a, b in active[k])
        return min(routed, strings + cheapest(k + 1, current))

    return dict(givens=n_givens, fswaps=n_fswap, cz_givens_only=CZ_PER_GIVENS * n_givens,
                cz_linear=CZ_PER_GIVENS * n_givens + CZ_PER_FSWAP * n_fswap, cz_all_to_all=cheapest(0, tuple(order)))


def frame_gate_count(frame: Frame, n_orb: int, order=None):
    """Two-qubit gate counts of a frame, summed over the two spin sectors.

    A frame without layer structure is counted as a general orbital rotation (:func:`dense_gate_count`),
    unless it only permutes the orbitals up to signs (no gate is needed, the outcomes are relabelled).
    """
    def one(layers, U):
        if layers is None:
            trivial = np.allclose(np.sort(np.abs(U), axis=1)[:, -1], 1.0, atol=1e-12)
            return {k: 0 for k in dense_gate_count(n_orb)} if trivial else dense_gate_count(n_orb)
        return layered_gate_count(layers, n_orb, order)
    a, b = one(frame.layers_a, frame.Ua), one(frame.layers_b, frame.Ub)
    return {k: a[k] + b[k] for k in a}


def dense_gate_count(n_orb: int):
    """A generic orbital rotation: M(M-1)/2 nearest-neighbour Givens rotations per spin sector."""
    n_givens = n_orb * (n_orb - 1) // 2
    cz = CZ_PER_GIVENS * n_givens
    return dict(givens=n_givens, fswaps=0, cz_givens_only=cz, cz_linear=cz, cz_all_to_all=cz)
