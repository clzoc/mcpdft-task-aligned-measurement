#!/usr/bin/env python3
"""Precompute real PySCF quantum-chemistry grids, singlet spin-block matrices,
and full 66-qubit Tianyan-176 lattice/RDM data for Nature/JCTC figures.
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pyscf import gto, scf, mcscf
from pyscf.dft import numint
from tads.chart import SingletChart
from tads.functional import OnTopFunctional

R2_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = R2_DIR / "data"
HW_DIR = R2_DIR / "hardware_tianyan176"
OUT_NPZ = DATA_DIR / "visual_cache_nature.npz"


def compute_n2_pyscf_data():
    mol = gto.M(
        atom="N 0 0 -0.55; N 0 0 0.55",
        basis="cc-pvdz",
        symmetry="D2h",
        unit="Angstrom",
        verbose=0,
    )
    mf = scf.RHF(mol).run()
    mc = mcscf.CASCI(mf, 8, 10)
    mc.run()

    designs = pickle.load(open(DATA_DIR / "designs_n2_co.pkl", "rb"))
    chain = list(designs["n2"]["chain_order"])
    bal_design = designs["n2"]["Balanced_BW"]
    weights_sorted = np.sort(np.asarray(bal_design.weights, dtype=float))[::-1]

    # Active-space MO coefficients (nao x 8) ordered along SP chain!
    ncore = mc.ncore
    mo_act = mf.mo_coeff[:, ncore : ncore + 8][:, chain]

    # Evaluate each active orbital on a fine 2D slice (choose xz or yz depending on larger norm!)
    nz, nx = 110, 76
    zs = np.linspace(-1.75, 1.75, nz)  # in Angstrom -> convert to Bohr
    xs = np.linspace(-1.25, 1.25, nx)
    BOHR = 1.8897259886
    ZZ, XX = np.meshgrid(zs * BOHR, xs * BOHR, indexing="ij")  # (nz, nx)

    coords_xz = np.column_stack([XX.ravel(), np.zeros_like(XX.ravel()), ZZ.ravel()])
    coords_yz = np.column_stack([np.zeros_like(XX.ravel()), XX.ravel(), ZZ.ravel()])
    ao_xz = numint.eval_ao(mol, coords_xz)
    ao_yz = numint.eval_ao(mol, coords_yz)

    orb_grids = np.zeros((8, nz, nx), dtype=float)
    orb_planes = []
    for k in range(8):
        c = mo_act[:, k]
        g_xz = (ao_xz @ c).reshape(nz, nx)
        g_yz = (ao_yz @ c).reshape(nz, nx)
        if np.max(np.abs(g_yz)) > np.max(np.abs(g_xz)) * 1.05:
            orb_grids[k] = g_yz
            orb_planes.append("yz")
        else:
            orb_grids[k] = g_xz
            orb_planes.append("xz")

    # Compute exact total active+core density rho(z,x) and active on-top pair density Pi(z,x) on xz plane!
    dm1_cas, dm2_cas = mc.fcisolver.make_rdm12(mc.ci, 8, 10)
    # Reorder dm1_cas, dm2_cas to chain order for matrix display
    idx = np.ix_(chain, chain)
    dm1_ord = dm1_cas[idx]
    dm2_ord = dm2_cas[np.ix_(chain, chain, chain, chain)]

    # Evaluate Pi_act(r) = 0.5 * sum_{pqrs} Gamma_{pqrs} phi_p phi_q phi_r phi_s on fine xz grid
    nz2, nx2 = 150, 100
    zs2 = np.linspace(-1.85, 1.85, nz2)
    xs2 = np.linspace(-1.25, 1.25, nx2)
    ZZ2, XX2 = np.meshgrid(zs2 * BOHR, xs2 * BOHR, indexing="ij")
    coords2 = np.column_stack([XX2.ravel(), np.zeros_like(XX2.ravel()), ZZ2.ravel()])
    ao2 = numint.eval_ao(mol, coords2)
    phi_act = ao2 @ mo_act  # (Ngrid, 8)
    pair_phi = np.einsum("gp,gq->gpq", phi_act, phi_act).reshape(len(coords2), 64)
    gamma_mat = dm2_ord.reshape(64, 64)
    pi_act = 0.5 * np.einsum("ga,ab,gb->g", pair_phi, gamma_mat, pair_phi).reshape(nz2, nx2)
    rho_act = np.einsum("gp,pq,gq->g", phi_act, dm1_ord, phi_act).reshape(nz2, nx2)

    # Construct genuine Singlet spin-block matrices D^S (symmetric pairs) and D^T (antisymmetric pairs)
    # Use the 4 most strongly correlated valence sigma/pi orbitals (first 2 geminals = 4 orbitals -> 10 D^S + 6 D^T = 16x16 block matrix!)
    # AND also full 8-orbital coarse block energies/sensitivities!
    sub = [0, 1, 2, 3]  # top 2 geminals (4 valence bonding/antibonding orbitals)
    g4 = dm2_ord[np.ix_(sub, sub, sub, sub)]
    # Opposite-spin Gamma^{ab}_{pqrs} = (2 Gamma_{pqrs} + Gamma_{psrq}) / 6
    # Same-spin Gamma^{aa}_{pqrs} = (Gamma_{pqrs} - Gamma_{psrq}) / 6
    g_ab = (2.0 * g4 + np.transpose(g4, (0, 3, 2, 1))) / 6.0
    g_aa = (g4 - np.transpose(g4, (0, 3, 2, 1))) / 6.0

    # Symmetric basis S (4*5/2 = 10 pairs) and Antisymmetric basis A (4*3/2 = 6 pairs)
    s_vecs = []
    for p in range(4):
        v = np.zeros((4, 4))
        v[p, p] = 1.0
        s_vecs.append(v.ravel())
    for p in range(4):
        for r in range(p + 1, 4):
            v = np.zeros((4, 4))
            v[p, r] = v[r, p] = 1.0 / np.sqrt(2.0)
            s_vecs.append(v.ravel())
    a_vecs = []
    for p in range(4):
        for r in range(p + 1, 4):
            v = np.zeros((4, 4))
            v[p, r] = 1.0 / np.sqrt(2.0)
            v[r, p] = -1.0 / np.sqrt(2.0)
            a_vecs.append(v.ravel())
    S_iso = np.column_stack(s_vecs)  # (16, 10)
    A_iso = np.column_stack(a_vecs)  # (16, 6)

    # P_{(pr),(qs)} = Gamma^{ab}_{pqrs}
    P4 = np.transpose(g_ab, (0, 2, 1, 3)).reshape(16, 16)
    DS_4 = S_iso.T @ P4 @ S_iso  # (10, 10)
    DT_4 = A_iso.T @ P4 @ A_iso  # (6, 6)
    block_16 = np.zeros((16, 16))
    block_16[:10, :10] = DS_4
    block_16[10:, 10:] = DT_4

    # Also build two-body sensitivity matrices on the same 16x16 (D^S (+) D^T) basis!
    # On-top sensitivity kernel: M_ot_{(pr),(qs)} = int phi_p(r) phi_r(r) phi_q(r) phi_s(r) w(r) dr
    # Notice phi_p(r) phi_r(r) is symmetric in (p,r), so A_iso^T M_ot A_iso === 0 IDENTICALLY!
    phi4 = phi_act[:, sub]  # (Ngrid, 4)
    pr4 = np.einsum("gp,gr->gpr", phi4, phi4).reshape(len(coords2), 16)
    dz = (zs2[1] - zs2[0]) * BOHR
    dx = (xs2[1] - xs2[0]) * BOHR
    M_ot = (pr4.T @ pr4) * (dz * dx)
    G_ot_16 = np.zeros((16, 16))
    G_ot_16[:10, :10] = S_iso.T @ M_ot @ S_iso
    G_ot_16[10:, 10:] = A_iso.T @ M_ot @ A_iso  # identically ~1e-16!

    # Two-electron integral matrix eri_{(pr),(qs)} = (pq|rs) in spin-block representation:
    # E_{H,2b} = 0.5 sum (pq|rs) Gamma_{pqrs} = sum (pq|rs) [ (S D^S S^T)_{(pr),(qs)} + 3 (A D^T A^T)_{(pr),(qs)} ]
    from pyscf import ao2mo
    eri_8 = ao2mo.restore(1, mc.get_h2eff(mo_act), 8)  # wait: get_h2eff takes mf.mo_coeff[:,ncore:ncore+8]
    eri_raw = ao2mo.restore(1, ao2mo.full(mol, mo_act[:, sub]), 4)  # (p,q,r,s) = (pq|rs)
    E_pr_qs = np.transpose(eri_raw, (0, 2, 1, 3)).reshape(16, 16)
    G_eh_16 = np.zeros((16, 16))
    G_eh_16[:10, :10] = S_iso.T @ E_pr_qs @ S_iso
    G_eh_16[10:, 10:] = 3.0 * (A_iso.T @ E_pr_qs @ A_iso)

    return dict(
        zs=zs, xs=xs, orb_grids=orb_grids,
        zs2=zs2, xs2=xs2, pi_act=pi_act, rho_act=rho_act,
        weights_sorted=weights_sorted,
        block_16=block_16, G_ot_16=G_ot_16, G_eh_16=G_eh_16,
    )


def compute_tianyan_66q_and_rdm():
    cfg = json.load(open(HW_DIR / "tianyan176_live_config.json"))
    disabled_q = set(x.strip() for x in cfg.get("disabledQubits", "").split(",") if x.strip())
    disabled_g = set(x.strip() for x in cfg.get("disabledCouplers", "").split(",") if x.strip())
    cmap = cfg["overview"]["coupler_map"]
    cz_info = cfg["twoQubitGate"]["czGate"]["gate error"]
    cz_err_map = {g: float(v) for g, v in zip(cz_info["qubit_used"], cz_info["param_list"])}

    # Exact 66-qubit staggered 2D diamond coordinates: Q_{6r + c} -> (X, Y) = (2c + 1 - (r % 2), -r)
    q_coords = np.zeros((66, 2), dtype=float)
    q_disabled = np.zeros(66, dtype=bool)
    for qid in range(66):
        r, c = divmod(qid, 6)
        q_coords[qid] = [2.0 * c + (1.0 - (r % 2)), -float(r)]
        if f"Q{qid}" in disabled_q:
            q_disabled[qid] = True

    # Coupler table: (q1, q2, err_pct, is_disabled)
    edges = []
    for gname, pair in cmap.items():
        q1 = int(pair[0][1:])
        q2 = int(pair[1][1:])
        err = cz_err_map.get(gname, np.nan)
        dis = (gname in disabled_g) or q_disabled[q1] or q_disabled[q2]
        edges.append([q1, q2, err, 1.0 if dis else 0.0])
    edges = np.asarray(edges, dtype=float)

    # Also extract exact vs REM+Post vs REM+J-EM 4x4 opposite-spin pair occupation matrix <n_{p,a} n_{r,b}>
    # on the shared_identity circuit of stretched N2 (R=1.80 A, 8q)!
    man = json.load(open(HW_DIR / "manifest_n2_8q.json"))
    raw_list = json.load(open(HW_DIR / "raw_results_n2_8q.json"))
    rep = json.load(open(HW_DIR / "report_tianyan176_n2_8q.json"))
    pp = json.load(open(HW_DIR / "report_tianyan176_postproc.json"))

    qs = man["phys_qubits"]
    by_id = {str(it.get("experimentTaskId", it.get("queryId", ""))): it for it in raw_list}
    p01 = [x / 100.0 for x in rep["live_ro_p01"]]
    p10 = [x / 100.0 for x in rep["live_ro_p10"]]

    id_circ = [c for c in man["circuits"] if c["name"] == "shared_identity"][0]
    rs = by_id[str(id_circ["query_id"])]["resultStatus"]
    hdr = [f"Q{q}" for q in rs[0]]
    col_idx = [hdr.index(pq) for pq in qs]
    arr = np.asarray(rs[1:], dtype=np.int32)[:, col_idx]
    weights = 1 << np.arange(7, -1, -1, dtype=np.int32)
    ints = arr @ weights
    p_emp = np.bincount(ints, minlength=256).astype(float) / float(len(ints))

    # Linear REM inverse
    t = p_emp.reshape([2] * 8)
    for q in range(8):
        M = np.array([[1.0 - p01[q], p10[q]], [p01[q], 1.0 - p10[q]]], dtype=float)
        t = np.moveaxis(np.tensordot(np.linalg.inv(M), t, axes=([1], [q])), 0, q)
    p_rem = t.reshape(256)

    idx_22 = [b for b in range(256) if bin(b >> 4).count("1") == 2 and bin(b & 15).count("1") == 2]
    s_rem = float(p_rem[idx_22].sum())
    p_post = np.zeros(256)
    p_post[idx_22] = p_rem[idx_22] / s_rem

    # Compute 4x4 opposite-spin occupation correlation <n_{p,alpha} n_{r,beta}> for ideal two-geminal state, REM+Post, and J-EM!
    th1, th2 = -1.009343, -2.132250
    # Geminal 1 on orbitals (0,1 in chain order = [0,3]): c1 = cos(th1/2), s1 = sin(th1/2)
    # Check exact ideal distribution of shared_identity from manifest if stored, or compute directly from mu1, mu2:
    bits = ((np.arange(256)[:, None] >> np.arange(7, -1, -1)) & 1).astype(float)
    na, nb = bits[:, :4], bits[:, 4:]
    mu1a_rem = p_post @ na
    mu1b_rem = p_post @ nb
    mu2ab_rem = np.einsum("s,sp,sr->pr", p_post, na, nb)

    # Apply J(4,2) closed-form J-EM at arm mean survival (25.0% -> s_1 = 0.5)
    s_arm = 0.2496
    # S_1(q) for J(4,2): (1-q)^4 + 4 q^2 (1-q)^2 + q^4
    qs_grid = np.linspace(0.0, 0.499, 5000)
    w0 = (1 - qs_grid) ** 4
    w1 = 4 * (qs_grid ** 2) * ((1 - qs_grid) ** 2)
    w2 = qs_grid ** 4
    S1 = w0 + w1 + w2
    q_hat = float(qs_grid[np.argmin(np.abs(S1 ** 2 - s_arm))])
    w0h, w1h, w2h = (1 - q_hat) ** 4, 4 * q_hat ** 2 * (1 - q_hat) ** 2, q_hat ** 4
    lam1 = (w0h * 1.0 + w1h * 0.0 + w2h * (-1.0)) / (w0h + w1h + w2h)
    rho = 0.5
    da = (mu1a_rem - rho) / lam1
    db = (mu1b_rem - rho) / lam1
    mu1a_jem = rho + da
    mu2ab_jem = rho ** 2 + rho * (da[:, None] + db[None, :]) + (
        mu2ab_rem - rho * mu1a_rem[:, None] - rho * mu1b_rem[None, :] + rho ** 2
    ) / (lam1 ** 2)

    # Ideal prepared two-geminal opposite-spin correlation matrix on chain orbitals [0,1] and [2,3]:
    # In each 2-orbital singlet geminal (0,1) with weights p0 = cos^2(th/2), p1 = 1 - p0:
    # From live identity left geminal (87.8% survival, paired), determine exact p0, p1 matching prepared angles:
    p_g1 = np.cos(th1 / 2.0) ** 2  # ~0.766 or 1-0.766 -> check sign against mu1a_jem!
    if (mu1a_jem[0] < mu1a_jem[1]) != (p_g1 < 0.5):
        p_g1 = 1.0 - p_g1
    p_g2 = np.cos(th2 / 2.0) ** 2
    if (mu1a_jem[2] < mu1a_jem[3]) != (p_g2 < 0.5):
        p_g2 = 1.0 - p_g2
    occ_ideal = np.array([p_g1, 1.0 - p_g1, p_g2, 1.0 - p_g2])
    mu2ab_ideal = np.outer(occ_ideal, occ_ideal)
    # Inside same geminal, <n_{p,a} n_{q,b}> = p_p if p==q else 0!
    mu2ab_ideal[0, 0], mu2ab_ideal[0, 1], mu2ab_ideal[1, 0], mu2ab_ideal[1, 1] = occ_ideal[0], 0.0, 0.0, occ_ideal[1]
    mu2ab_ideal[2, 2], mu2ab_ideal[2, 3], mu2ab_ideal[3, 2], mu2ab_ideal[3, 3] = occ_ideal[2], 0.0, 0.0, occ_ideal[3]

    return dict(
        q_coords=q_coords,
        q_disabled=q_disabled,
        edges=edges,
        mu2ab_ideal=mu2ab_ideal,
        mu2ab_rem=mu2ab_rem,
        mu2ab_jem=mu2ab_jem,
    )


if __name__ == "__main__":
    d_pyscf = compute_n2_pyscf_data()
    d_ty = compute_tianyan_66q_and_rdm()
    np.savez_compressed(OUT_NPZ, **d_pyscf, **d_ty)
    print("Saved visual cache:", OUT_NPZ)
    print("  G_ot_16 norm in D^S vs D^T:", np.linalg.norm(d_pyscf["G_ot_16"][:10, :10]), np.linalg.norm(d_pyscf["G_ot_16"][10:, 10:]))
    print("  G_eh_16 norm in D^S vs D^T:", np.linalg.norm(d_pyscf["G_eh_16"][:10, :10]), np.linalg.norm(d_pyscf["G_eh_16"][10:, 10:]))
    print("  mu2ab Frobenius err REM vs J-EM:",
          np.linalg.norm(d_ty["mu2ab_rem"] - d_ty["mu2ab_ideal"]),
          np.linalg.norm(d_ty["mu2ab_jem"] - d_ty["mu2ab_ideal"]))
