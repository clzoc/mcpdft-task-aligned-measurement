"""Molecular active-space test systems (PySCF) with exact CASCI reference data."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from pyscf import ao2mo, gto, mcscf, scf, symm

from .chart import SingletChart
from .functional import OnTopFunctional
from .oracle import FrameOracle

PRESETS = {
    # name: (atom template, basis, point group, n_active_orbitals, n_active_electrons, default bond length / A)
    "n2": ("N 0 0 {a}; N 0 0 {b}", "cc-pvdz", "D2h", 8, 10, 1.10),
    "n2_c1": ("N 0 0 {a}; N 0 0 {b}", "cc-pvdz", None, 8, 10, 1.10),
    "co": ("C 0 0 {a}; O 0 0 {b}", "cc-pvdz", "C2v", 8, 10, 1.128),
    "h2o": ("O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", "6-31g", None, 6, 6, None),
    "h4": ("H 0 0 0; H 0 0 1.2; H 0 0 2.4; H 0 0 3.6", "sto-3g", None, 4, 4, None),
    "h6": ("; ".join(f"H 0 0 {1.3 * i}" for i in range(6)), "sto-3g", None, 6, 6, None),
}


@dataclass
class System:
    """Active-space problem: integrals, exact singlet ground state, chart, functional and oracle."""
    name: str
    mol: object
    mf: object
    mo_coeff: np.ndarray
    ncore: int
    n_orb: int
    n_alpha: int
    irreps: list
    h1: np.ndarray            # effective one-electron integrals (active space)
    eri: np.ndarray           # two-electron integrals (pq|rs), full array
    e_core: float
    ci: np.ndarray            # exact CASCI vector
    dm1: np.ndarray
    dm2: np.ndarray
    e_casci: float
    chart: SingletChart
    functional: OnTopFunctional
    oracle: FrameOracle

    @property
    def z_exact(self):
        return self.chart.z_from_dm2(self.dm2)

    @property
    def h_vec(self):
        """Gradient of the Hamiltonian energy with respect to chart coordinates (constant)."""
        return self.chart.gradient(self.h1, 0.5 * self.eri)

    def energy_h(self, dm1, dm2):
        return self.e_core + np.einsum("pq,pq->", self.h1, dm1) + 0.5 * np.einsum("pqrs,pqrs->", self.eri, dm2)

    def energy_pdft(self, dm1, dm2):
        return self.functional.evaluate(dm1, dm2, gradient=False).energy

    def energies(self, z):
        """(E_H, E_PDFT) of the 2-RDM with chart coordinates ``z``."""
        dm1, dm2 = self.chart.dm12(z)
        return self.energy_h(dm1, dm2), self.energy_pdft(dm1, dm2)

    def gradient_pdft(self, dm1, dm2):
        val = self.functional.evaluate(dm1, dm2, gradient=True)
        return self.chart.gradient(val.grad_dm1, val.grad_dm2)


def build_system(name: str = "n2", bond_length: float | None = None, orbitals: str = "rhf", otxc: str = "ftPBE",
                 grid_level: int = 1) -> System:
    """Build a preset system.

    ``bond_length`` (Angstrom) applies to the diatomics and defaults to the preset value.  ``orbitals`` is
    ``"rhf"`` (canonical RHF orbitals, CASCI) or ``"casscf"`` (CASSCF-optimised orbitals).
    """
    atom, basis, group, ncas, nelecas, default_length = PRESETS[name]
    if default_length is None:
        if bond_length is not None:
            raise ValueError(f"preset {name!r} has a fixed geometry")
    else:
        bond_length = default_length if bond_length is None else float(bond_length)
        atom = atom.format(a=-0.5 * bond_length, b=0.5 * bond_length)
    mol = gto.M(atom=atom, basis=basis, symmetry=group or False, spin=0, verbose=0)
    mf = scf.RHF(mol).run()
    if orbitals == "casscf":
        mc0 = mcscf.CASSCF(mf, ncas, nelecas)
        mc0.kernel()
        mo = mc0.mo_coeff
    elif orbitals == "rhf":
        mo = mf.mo_coeff
    else:
        raise ValueError(orbitals)
    mc = mcscf.CASCI(mf, ncas, nelecas)
    mc.fcisolver.spin = 0
    if group:
        mc.fcisolver.wfnsym = "A1" if group == "C2v" else "Ag"
    mc.fcisolver.conv_tol = 1e-12
    e_casci = float(mc.kernel(mo)[0])
    ncore, n_alpha = mc.ncore, nelecas // 2
    h1, e_core = mc.get_h1eff(mo)
    eri = ao2mo.restore(1, mc.get_h2eff(mo), ncas)
    if group:
        irreps = [int(i) for i in symm.label_orb_symm(mol, mol.irrep_id, mol.symm_orb, mo[:, ncore:ncore + ncas])]
    else:
        irreps = [0] * ncas
    dm1, dm2 = mc.fcisolver.make_rdm12(mc.ci, ncas, nelecas)
    return System(
        name=name, mol=mol, mf=mf, mo_coeff=mo, ncore=ncore, n_orb=ncas, n_alpha=n_alpha, irreps=irreps,
        h1=np.asarray(h1), eri=np.asarray(eri), e_core=float(e_core), ci=np.asarray(mc.ci), dm1=dm1, dm2=dm2,
        e_casci=e_casci, chart=SingletChart(ncas, n_alpha, irreps),
        functional=OnTopFunctional(mol, mf, mo, ncore, ncas, otxc=otxc, grid_level=grid_level),
        oracle=FrameOracle(mc.ci, ncas, n_alpha),
    )
