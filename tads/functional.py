"""MC-PDFT energy of an active-space 2-RDM and its analytic derivatives.

    E_PDFT[dm1, dm2] = V_nn + Tr(h D) + 1/2 Tr(D J[D]) + E_ot[rho, Pi],

where ``D`` is the total (core + active) one-electron density, ``rho`` its real-space density and
``Pi`` the on-top pair density.  The translated functional is evaluated with PySCF on a numerical
grid.  Derivatives with respect to the active-space ``dm1`` and ``dm2`` (spin-free, PySCF
convention) are accumulated grid block by grid block.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from pyscf import dft
from pyscf.mcpdft.otfnal import get_transfnal


@dataclass
class FunctionalValue:
    energy: float
    grad_dm1: np.ndarray | None = None
    grad_dm2: np.ndarray | None = None


class OnTopFunctional:
    def __init__(self, mol, mf, mo_coeff, ncore: int, ncas: int, otxc: str = "ftPBE", grid_level: int = 1,
                 blksize: int = 1024):
        self.mf, self.n_orb, self.blksize = mf, int(ncas), int(blksize)
        core = np.asarray(mo_coeff[:, :ncore])
        self.active = np.asarray(mo_coeff[:, ncore:ncore + ncas])
        self.e_nuc = float(mol.energy_nuc())
        self.hcore = np.asarray(mf.get_hcore())
        self.dm_core = 2.0 * core @ core.T
        grids = dft.gen_grid.Grids(mol)
        grids.level = int(grid_level)
        grids.build()
        self.weights = np.asarray(grids.weights)
        ng, M = len(self.weights), self.n_orb
        self.phi = np.empty((ng, M))                 # active orbitals on the grid
        self.dphi = np.empty((ng, 3, M))             # and their gradients
        self.rho_core = np.zeros(ng)
        self.drho_core = np.zeros((ng, 3))
        for s in range(0, ng, self.blksize):
            e = min(s + self.blksize, ng)
            ao = mol.eval_gto("GTOval_sph_deriv1", grids.coords[s:e])
            self.phi[s:e] = ao[0] @ self.active
            self.dphi[s:e] = np.einsum("xga,ap->gxp", ao[1:4], self.active)
            if ncore:
                cv = ao[0] @ core
                cg = np.einsum("xga,ai->gxi", ao[1:4], core)
                self.rho_core[s:e] = 2.0 * np.einsum("gi,gi->g", cv, cv)
                self.drho_core[s:e] = 4.0 * np.einsum("gi,gxi->gx", cv, cg)
        self.otfnal = get_transfnal(mol, otxc)

    def evaluate(self, dm1, dm2, gradient: bool = True) -> FunctionalValue:
        M = self.n_orb
        dm1 = 0.5 * (np.asarray(dm1) + np.asarray(dm1).T)
        dm2_mat = np.asarray(dm2).reshape(M * M, M * M)
        dm_ao = self.dm_core + self.active @ dm1 @ self.active.T
        j_ao = self.mf.get_j(dm=dm_ao)
        energy = self.e_nuc + np.einsum("uv,uv->", self.hcore, dm_ao) + 0.5 * np.einsum("uv,uv->", dm_ao, j_ao)
        g1 = np.zeros((M, M))
        g2 = np.zeros((M * M, M * M))
        rho_rows = 1 if self.otfnal.dens_deriv == 0 else 4
        pi_rows = 1 if self.otfnal.Pi_deriv == 0 else 4
        for s in range(0, len(self.weights), self.blksize):
            e = min(s + self.blksize, len(self.weights))
            p, dp, w = self.phi[s:e], self.dphi[s:e], self.weights[s:e]
            rc, drc = self.rho_core[s:e], self.drho_core[s:e]
            # active density and on-top pair density with gradients
            p_dm1 = p @ dm1
            rho_a = np.einsum("gp,gp->g", p_dm1, p)
            drho_a = 2.0 * np.einsum("gp,gxp->gx", p_dm1, dp)
            p2 = (p[:, :, None] * p[:, None, :]).reshape(e - s, M * M)
            t = (p2 @ dm2_mat).reshape(e - s, M, M)
            pi_a = 0.5 * np.einsum("gpq,gp,gq->g", t, p, p)
            dpi_a = 2.0 * np.einsum("gpq,gxp,gq->gx", 0.5 * (t + t.transpose(0, 2, 1)), dp, p)
            # add the closed-shell core
            rho, drho = rc + rho_a, drc + drho_a
            pi = pi_a + 0.5 * rc * rho_a + 0.25 * rc * rc
            dpi = dpi_a + 0.5 * (rho_a[:, None] * drc + rc[:, None] * drho_a) + 0.5 * rc[:, None] * drc
            rho4 = np.vstack([rho[None], drho.T])
            pi4 = np.vstack([pi[None], dpi.T])
            spin_rho = np.stack([0.5 * rho4, 0.5 * rho4])
            eot, pots, _ = self.otfnal.eval_ot(spin_rho[:, :rho_rows], pi4[:pi_rows],
                                               dderiv=1 if gradient else 0, weights=w)
            energy += float(w @ np.asarray(eot))
            if not gradient:
                continue
            wvr = w[None] * np.asarray(pots[0])       # d e_ot / d (rho, grad rho)
            wvp = w[None] * np.asarray(pots[1])       # d e_ot / d (Pi, grad Pi)
            c0 = wvr[0] + 0.5 * rc * wvp[0]
            cx = np.zeros((3, e - s))
            if wvr.shape[0] > 1:
                cx += wvr[1:4]
            if wvp.shape[0] > 1:
                c0 = c0 + 0.5 * np.einsum("xg,gx->g", wvp[1:4], drc)
                cx += 0.5 * wvp[1:4] * rc[None]
            g1 += (p.T * c0[None]) @ p
            term = np.einsum("xg,gxp,gq->pq", cx, dp, p)
            g1 += term + term.T
            g2 += 0.5 * (p2.T * wvp[0][None]) @ p2
            if wvp.shape[0] > 1:
                wdp = np.einsum("xg,gxp->gp", wvp[1:4], dp)
                wdp2 = (wdp[:, :, None] * p[:, None, :] + p[:, :, None] * wdp[:, None, :]).reshape(e - s, M * M)
                cross = wdp2.T @ p2
                g2 += 0.5 * (cross + cross.T)
        if not gradient:
            return FunctionalValue(float(energy))
        g1 += self.active.T @ (self.hcore + j_ao) @ self.active
        g2 = g2.reshape(M, M, M, M)
        return FunctionalValue(float(energy), 0.5 * (g1 + g1.T), 0.5 * (g2 + g2.transpose(2, 3, 0, 1)))
