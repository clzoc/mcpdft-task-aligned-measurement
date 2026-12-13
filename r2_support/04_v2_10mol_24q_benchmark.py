#!/usr/bin/env python3
"""Extension Benchmark 04: Scale method-v2 (tads) to ALL 10 Round-16 Benchmark Molecules (16-24 Qubits!)
using our exact polynomial-cost geminal 4-RDM covariance engine (`PolynomialDesignModel`).

Runs the 7 remaining R16 molecules not yet benchmarked in `02_r16_vs_v2_benchmark.py`:
  - Suite A (16q):       c2 (cc-pVTZ AVAS, D2h, CAS(8e,8o), B=120k)
  - Suite B (16q C1):    h2o2_c1_10e8o (cc-pVDZ, C1, d=1035/d_m=965, B=240k)
                         c2h3f_c1_8e8o (6-31G, C1, d=1035/d_m=965, B=240k)
  - Suite C (20-24q!):   o3_12e10o (cc-pVDZ, C2v, 20q, CAS(12e,10o), B=240k)
                         naph_10e10o (6-31G, D2h, 20q, CAS(10e,10o), B=240k)
                         cr2_r168_12e12o (def2-SVP, D2h, 24q, CAS(12e,12o), B=240k)
                         cr2_r240_12e12o (def2-SVP, D2h, 24q, CAS(12e,12o), B=240k)

For each molecule:
  1. Exact variational perfect_pairing_reference (exhaustive even for 24q Cr2: 10,395 structures < 1 s).
  2. Full method-v2 brick-wall L=ceil(M/2) design with EXACT polynomial geminal 4-RDM covariance.
  3. Direct exact GLS variance comparison against:
       - R16 saved `Clean_SP_ContSynth_D2` (`clean_sp_rots_{name}.npz`)
       - R16 saved `Dense_Haar_SP_Select` (`haar_sp_rots_{name}.npz`)
       - Uniform spin-coupled Haar-100 control
       - Diagonal covariance fallback (`v2_diag`) on 20q O3 and 24q Cr2(1.68A)
  4. 16 finite-shot cross-fitted GLS streams at R16's exact budget (including exact Cr2 binding
     energy Delta E = E(1.68A) - E(2.40A), where CASSCF = +54.62 mEh unbound vs ftPBE = -9.59 mEh bound!).

Strictly read-only with respect to all existing files. Writes outputs solely inside closure/.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
import sys
import time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"
sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parent.parent
CLOSURE = Path(__file__).resolve().parent
R16_DIR = ROOT.parent / "algorithm-exploration"
R16_RES = R16_DIR / "round16_clean_zero_patch_results"
R12_RES = R16_DIR / "round12_results"
R9_RES = R16_DIR / "round9_mcpdft_molecules" / "results"
GUARD_CODE = ROOT.parent.parent / "analysis" / "mcpdft_measurement_revision" / "guarded_mcpdft_shadow_protocol" / "code"
VENDOR_CODE = ROOT.parent.parent / "Reducing-Measurment-Cost" / "pilot-shadow-derandomized-for-QC-MC-PDFT" / "code" / "vendor"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(CLOSURE))
sys.path.insert(0, str(GUARD_CODE))
sys.path.insert(0, str(VENDOR_CODE))

import numpy as np
from pyscf import ao2mo, gto, scf, symm

from geminal_covariance import PolynomialDesignModel
from tads.chart import SingletChart
from tads.design import Design, haar_design, synthesize_design, task_variances
from tads.estimator import Acquisition, cross_fitted_gls
from tads.frames import Frame, LayeredFamily, dense_gate_count
from tads.functional import OnTopFunctional
from tads.oracle import FrameOracle
from tads.reference import perfect_pairing_reference
from tads.systems import System


def build_tads_system_for_r16(name: str) -> System:
    """Build exact tads.systems.System matching the cached R16 PySCF CASSCF/CASCI reference."""
    if name == "c2":
        import mcpdft_derandomization as md
        mol, mf, mc, mo_coeff, _ = md._build_c2_active_space(1.25, "cc-pvtz", None)
        e_casci = float(mc.kernel(mo_coeff)[0])
        ncore, ncas, nelecas = int(mc.ncore), 8, 8
        h1, e_core = mc.get_h1eff(mo_coeff)
        eri = ao2mo.restore(1, mc.get_h2eff(mo_coeff), ncas)
        ci = np.asarray(mc.ci, dtype=float)
        dm1, dm2 = mc.fcisolver.make_rdm12(ci, ncas, nelecas)
        irreps = [int(i) for i in symm.label_orb_symm(mol, mol.irrep_id, mol.symm_orb, mo_coeff[:, ncore:ncore + ncas])]
    elif name in ("h2o2_c1_10e8o", "c2h3f_c1_8e8o"):
        if name == "h2o2_c1_10e8o":
            rOO = 1.85
            r1, a1 = 0.96, math.radians(100.0)
            r2, a2, phi = 1.04, math.radians(108.0), math.radians(112.0)
            h1c = (r1 * math.sin(a1), 0.0, r1 * math.cos(a1))
            h2c = (r2 * math.sin(a2) * math.cos(phi), r2 * math.sin(a2) * math.sin(phi), rOO - r2 * math.cos(a2))
            atom = f"O 0 0 0; O 0 0 {rOO:.6f}; H {h1c[0]:.6f} {h1c[1]:.6f} {h1c[2]:.6f}; H {h2c[0]:.6f} {h2c[1]:.6f} {h2c[2]:.6f}"
            basis, ncas, nelecas = "cc-pvdz", 8, 10
        else:
            rCC = 1.42
            th = math.radians(75.0)
            atom = (
                f"C 0 0 0; C 0 0 {rCC:.6f}; "
                f"H 0.94 0.0 -0.54; H -0.96 0.12 -0.58; "
                f"F {1.18*math.cos(th):.6f} {1.18*math.sin(th):.6f} {rCC+0.66:.6f}; "
                f"H {-0.93*math.cos(th):.6f} {-0.93*math.sin(th):.6f} {rCC+0.52:.6f}"
            )
            basis, ncas, nelecas = "6-31g", 8, 8
        mol = gto.M(atom=atom, basis=basis, symmetry=False, spin=0, verbose=0)
        mf = scf.RHF(mol).run()
        z = np.load(R12_RES / f"ref_{name}.npz")
        mo_coeff = np.asarray(z["mo_coeff"], dtype=float)
        ci = np.asarray(z["ci"], dtype=float)
        e_casci = float(z["e_cas"])
        ncore = int(z["ncore"])
        h1 = np.asarray(z["h1eff"], dtype=float)
        e_core = float(z["ecore"])
        eri = np.asarray(z["eri"], dtype=float)
        dm1 = np.asarray(z["dm1_ex"], dtype=float)
        dm2 = np.asarray(z["dm2_ex"], dtype=float)
        irreps = [0] * ncas
    else:
        if name == "o3_12e10o":
            r, ang = 1.272, math.radians(116.8 / 2.0)
            y, zc = r * math.sin(ang), r * math.cos(ang)
            mol = gto.M(atom=f"O 0 0 0; O 0 {y:.6f} {zc:.6f}; O 0 {-y:.6f} {zc:.6f}", basis="cc-pvdz", symmetry="C2v", spin=0, verbose=0)
            ncas, nelecas = 10, 12
        elif name == "naph_10e10o":
            coords = """
            C  0.000000  0.710000  0.000000; C  0.000000 -0.710000  0.000000
            C  1.243000  1.402000  0.000000; C  1.243000 -1.402000  0.000000
            C -1.243000  1.402000  0.000000; C -1.243000 -1.402000  0.000000
            C  2.429000  0.708000  0.000000; C  2.429000 -0.708000  0.000000
            C -2.429000  0.708000  0.000000; C -2.429000 -0.708000  0.000000
            H  1.245000  2.490000  0.000000; H  1.245000 -2.490000  0.000000
            H -1.245000  2.490000  0.000000; H -1.245000 -2.490000  0.000000
            H  3.373000  1.246000  0.000000; H  3.373000 -1.246000  0.000000
            H -3.373000  1.246000  0.000000; H -3.373000 -1.246000  0.000000
            """
            mol = gto.M(atom=coords, basis="6-31g", symmetry="D2h", spin=0, verbose=0)
            ncas, nelecas = 10, 10
        elif name == "cr2_r168_12e12o":
            mol = gto.M(atom="Cr 0 0 -0.84; Cr 0 0 0.84", basis="def2-svp", symmetry="D2h", spin=0, verbose=0)
            ncas, nelecas = 12, 12
        elif name == "cr2_r240_12e12o":
            mol = gto.M(atom="Cr 0 0 -1.20; Cr 0 0 1.20", basis="def2-svp", symmetry="D2h", spin=0, verbose=0)
            ncas, nelecas = 12, 12
        else:
            raise ValueError(name)
        mf = scf.RHF(mol).run()
        z = np.load(R9_RES / f"ref_{name}.npz")
        mo_coeff = np.asarray(z["mo_coeff"], dtype=float)
        ci = np.asarray(z["ci"], dtype=float)
        e_casci = float(z["e_cas"])
        ncore = int(z["ncore"])
        h1 = np.asarray(z["h1eff"], dtype=float)
        e_core = float(z["ecore"])
        eri = np.asarray(z["eri"], dtype=float)
        dm1 = np.asarray(z["dm1_ex"], dtype=float)
        dm2 = np.asarray(z["dm2_ex"], dtype=float)
        irreps = [int(i) for i in symm.label_orb_symm(mol, mol.irrep_id, mol.symm_orb, mo_coeff[:, ncore:ncore + ncas])]

    n_alpha = nelecas // 2
    return System(
        name=name, mol=mol, mf=mf, mo_coeff=mo_coeff, ncore=ncore, n_orb=ncas, n_alpha=n_alpha, irreps=irreps,
        h1=np.asarray(h1, dtype=float), eri=np.asarray(eri, dtype=float), e_core=float(e_core),
        ci=ci, dm1=dm1, dm2=dm2, e_casci=e_casci,
        chart=SingletChart(ncas, n_alpha, irreps),
        functional=OnTopFunctional(mol, mf, mo_coeff, ncore, ncas, otxc="ftPBE", grid_level=1),
        oracle=FrameOracle(ci, ncas, n_alpha),
    )


def brickwall_cz_count(frame: Frame, M: int) -> int:
    """Exact linear-chain CZ count of a brick-wall frame (0 FSWAPs: every pair is adjacent along order)."""
    if frame.layers_a is None:
        return 2 * dense_gate_count(M)["cz_linear"]
    n_g_a = sum(1 for _, ths in frame.layers_a for th in ths if abs(math.sin(th)) > 1e-12)
    n_g_b = n_g_a if frame.coupled else sum(1 for _, ths in frame.layers_b for th in ths if abs(math.sin(th)) > 1e-12)
    return 2 * (n_g_a + n_g_b)


def load_r16_saved_design(npz_path: Path) -> Design:
    z = np.load(npz_path)
    rots = np.asarray(z["rots"])
    frames = []
    for k in range(len(rots)):
        Ua = np.real(rots[k, 0]).astype(float)
        Ub = np.real(rots[k, 1]).astype(float)
        coupled = bool(np.allclose(Ua, Ub, atol=1e-12))
        frames.append(Frame(Ua, Ub, coupled, None, None, "r16"))
    return Design(frames, np.full(len(frames), 1.0 / len(frames)))


def run_one_molecule(spec: tuple[str, int, bool]) -> tuple[str, dict]:
    name, budget, run_diag_ablation = spec
    cache_p = CLOSURE / f"cache_04_{name}.json"
    if cache_p.exists():
        dat = json.loads(cache_p.read_text())
        print(f"[CACHE {name:16s}] loaded", flush=True)
        return name, dat

    t0 = time.time()
    system = build_tads_system_for_r16(name)
    chart, M, n = system.chart, system.n_orb, system.n_alpha
    V = chart.V

    e_h_exact = float(system.e_casci)
    e_f_exact = float(system.energy_pdft(system.dm1, system.dm2))

    # 1. Exhaustive variational PP reference
    t_ref = time.time()
    ref = perfect_pairing_reference(system.h1, system.eri, n, system.e_core)
    ref_sec = time.time() - t_ref
    e_h_ref = float(ref.energy)
    e_f_ref = float(system.energy_pdft(ref.dm1, ref.dm2))

    tasks_ref = np.vstack([system.h_vec, system.gradient_pdft(ref.dm1, ref.dm2)])
    tasks_exact = np.vstack([system.h_vec, system.gradient_pdft(system.dm1, system.dm2)])
    g_ref, g_ex = tasks_ref[1] @ V, tasks_exact[1] @ V
    cos_g = float(g_ref @ g_ex / (np.linalg.norm(g_ref) * np.linalg.norm(g_ex)))

    # 2. Exact polynomial geminal 4-RDM covariance DesignModel!
    model_poly = PolynomialDesignModel(chart, ref, chart.z_from_dm2(ref.dm2), tasks_ref, eps=0.05, covariance="reference")
    order = ref.chain_order(M)
    family = LayeredFamily.brickwall(M, order)

    # Synthesize method-v2 brick-wall design (exact unmodified v2 parameters!)
    t_syn = time.time()
    des_v2 = synthesize_design(model_poly, family, seed=0)
    synth_sec = time.time() - t_syn

    cz_v2 = np.array([brickwall_cz_count(f, M) for f in des_v2.frames], dtype=float)
    mean_cz_v2 = float(des_v2.weights @ cz_v2)
    max_cz_v2 = int(cz_v2.max())

    def score_gls(des: Design) -> dict:
        v = 1e6 * task_variances(chart, des.frames, des.weights, system.oracle, tasks_exact) / budget
        return dict(
            K=len(des.frames),
            var_H=float(v[0]),
            var_F=float(v[1]),
            var_sum=float(v.sum()),
            bound_H_mEh=float(math.sqrt(v[0])),
            bound_F_mEh=float(math.sqrt(v[1])),
        )

    gls_v2 = score_gls(des_v2)
    gls_v2["mean_cz_linear"] = mean_cz_v2
    gls_v2["max_cz_linear"] = max_cz_v2
    gls_v2["efficiency_bound"] = float(des_v2.efficiency_bound)
    gls_v2["n_iters"] = len(des_v2.history)
    gls_v2["synth_sec"] = round(synth_sec, 1)

    # Optional diagonal covariance fallback ablation (proves exact geminal 4-RDM advantage at 20-24q!)
    gls_v2_diag = None
    if run_diag_ablation:
        model_diag = PolynomialDesignModel(chart, ref, chart.z_from_dm2(ref.dm2), tasks_ref, eps=0.05, covariance="diagonal")
        td0 = time.time()
        des_diag = synthesize_design(model_diag, family, seed=0)
        gls_v2_diag = score_gls(des_diag)
        gls_v2_diag["synth_sec"] = round(time.time() - td0, 1)
        gls_v2_diag["efficiency_bound"] = float(des_diag.efficiency_bound)

    # Score saved R16 designs + Uniform Haar-100 on the EXACT SAME exact state & GLS metric!
    des_r16_d2 = load_r16_saved_design(R16_RES / f"clean_sp_rots_{name}.npz")
    des_r16_hsp = load_r16_saved_design(R16_RES / f"haar_sp_rots_{name}.npz")
    des_haar100 = haar_design(M, 100, seed=0, coupled=True)

    gls_r16_d2 = score_gls(des_r16_d2)
    gls_r16_hsp = score_gls(des_r16_hsp)
    gls_haar100 = score_gls(des_haar100)

    # 3. Finite-shot evaluation (16 streams at R16's exact budget, cross-fitted GLS with S_ref!)
    n_streams = 16
    acq = Acquisition(chart, des_v2, model_poly)
    rng = np.random.default_rng(20261207 + sum(ord(ch) for ch in name))
    h_errs, f_errs, bar_h, bar_f = [], [], [], []
    h_meas = tasks_exact[0] @ V
    for _ in range(n_streams):
        est = cross_fitted_gls(acq.simulate(system.oracle, budget, rng))
        z = est.z(chart)
        eh, ef = system.energies(z)
        _, se_h = est.linear(h_meas)
        _, _, se_f = est.jackknife(lambda zeta: system.energies(V @ zeta)[1])
        h_errs.append(1e3 * (eh - e_h_exact))
        f_errs.append(1e3 * (ef - e_f_exact))
        bar_h.append(1e3 * se_h)
        bar_f.append(1e3 * se_f)
    ha, fa = np.array(h_errs), np.array(f_errs)
    finite_shot = dict(
        budget=budget,
        n_streams=n_streams,
        h_rmse=float(np.sqrt(np.mean(ha ** 2))),
        f_rmse=float(np.sqrt(np.mean(fa ** 2))),
        h_bias=float(np.mean(ha)),
        f_bias=float(np.mean(fa)),
        h_bias_se=float(np.std(ha, ddof=1) / math.sqrt(n_streams)),
        f_bias_se=float(np.std(fa, ddof=1) / math.sqrt(n_streams)),
        mean_bar_H=float(np.mean(bar_h)),
        mean_bar_F=float(np.mean(bar_f)),
        h_streams=[float(x) for x in ha],
        f_streams=[float(x) for x in fa],
    )

    # Pull cached R16.3 finite-shot results for direct comparison
    r16_fs = None
    r16_3_path = R16_RES / "r16_3_full_2x2_benchmark.json"
    if r16_3_path.exists():
        r16_3 = json.loads(r16_3_path.read_text())
        if name in r16_3:
            r16_fs = {
                arm: dict(h_rmse=v["h_rmse"], f_rmse=v["f_rmse"], K=v["K"], mean_cz=v["mean_cz"])
                for arm, v in r16_3[name]["arms"].items()
            }

    out = dict(
        name=name,
        n_orb=M,
        n_qubits=2 * M,
        n_elec=2 * n,
        d_chart=chart.dim,
        d_meas=chart.dim_meas,
        budget=budget,
        e_h_exact_ha=e_h_exact,
        e_f_exact_ha=e_f_exact,
        ref_err_mEh=dict(H=1e3 * (e_h_ref - e_h_exact), F=1e3 * (e_f_ref - e_f_exact)),
        ref_n_structures=ref.n_structures,
        ref_exhaustive=ref.exhaustive,
        ref_sec=round(ref_sec, 2),
        cos_g_ref=cos_g,
        brickwall_L=family.n_layers,
        dense_cz_linear=2 * dense_gate_count(M)["cz_linear"],
        gls_exact=dict(
            v2_BrickWall_PolyExact=gls_v2,
            v2_BrickWall_DiagFallback=gls_v2_diag,
            R16_Clean_SP_D2=gls_r16_d2,
            R16_Dense_Haar_SP=gls_r16_hsp,
            Uniform_Haar_100=gls_haar100,
        ),
        v2_finite_shot_16st=finite_shot,
        r16_3_cached_finite_shot=r16_fs,
        total_sec=round(time.time() - t0, 1),
    )
    cache_p.write_text(json.dumps(out, indent=2), encoding="utf-8")

    diag_str = f" | v2_diag={gls_v2_diag['var_sum']:.2f} (+{100*(gls_v2_diag['var_sum']/gls_v2['var_sum']-1):.0f}%)" if gls_v2_diag else ""
    print(
        f"[{name:16s} {2*M:2d}q d_m={chart.dim_meas:3d}] "
        f"v2={gls_v2['var_sum']:5.2f} (K={gls_v2['K']:3d}, {mean_cz_v2:4.0f}CZ, {synth_sec:.0f}s){diag_str} | "
        f"R16_D2={gls_r16_d2['var_sum']:5.2f} ({gls_r16_d2['var_sum']/gls_v2['var_sum']:.2f}x) | "
        f"Haar100={gls_haar100['var_sum']:6.2f} ({gls_haar100['var_sum']/gls_v2['var_sum']:.1f}x) | "
        f"v2_FS H/F={finite_shot['h_rmse']:.2f}/{finite_shot['f_rmse']:.2f} (bnd {gls_v2['bound_H_mEh']:.2f}/{gls_v2['bound_F_mEh']:.2f})",
        flush=True,
    )
    return name, out


def main():
    t0 = time.time()
    specs = [
        ("c2", 120_000, False),
        ("h2o2_c1_10e8o", 240_000, False),
        ("c2h3f_c1_8e8o", 240_000, False),
        ("o3_12e10o", 240_000, True),
        ("naph_10e10o", 240_000, False),
        ("cr2_r168_12e12o", 240_000, True),
        ("cr2_r240_12e12o", 240_000, False),
    ]
    print("=== EXTENSION 04: METHOD-V2 (POLYNOMIAL GEMINAL 4-RDM COVARIANCE) ON 16-24Q R16 SUITE ===", flush=True)
    all_res = {}
    with ProcessPoolExecutor(max_workers=7) as ex:
        for name, res in ex.map(run_one_molecule, specs):
            all_res[name] = res

    # Exact Cr2 Binding Energy Delta E = E(1.68 A) - E(2.40 A) across 16 paired streams!
    c168, c240 = all_res["cr2_r168_12e12o"], all_res["cr2_r240_12e12o"]
    de_h_exact = 1e3 * (c168["e_h_exact_ha"] - c240["e_h_exact_ha"])
    de_f_exact = 1e3 * (c168["e_f_exact_ha"] - c240["e_f_exact_ha"])
    dh_err = np.array(c168["v2_finite_shot_16st"]["h_streams"]) - np.array(c240["v2_finite_shot_16st"]["h_streams"])
    df_err = np.array(c168["v2_finite_shot_16st"]["f_streams"]) - np.array(c240["v2_finite_shot_16st"]["f_streams"])
    dh_est = de_h_exact + dh_err
    df_est = de_f_exact + df_err
    cr2_binding = dict(
        exact_DeltaE_H_mEh=float(de_h_exact),
        exact_DeltaE_F_mEh=float(de_f_exact),
        v2_DeltaE_H_mean=float(np.mean(dh_est)),
        v2_DeltaE_H_rmse=float(np.sqrt(np.mean(dh_err ** 2))),
        v2_DeltaE_H_bias=float(np.mean(dh_err)),
        v2_DeltaE_F_mean=float(np.mean(df_est)),
        v2_DeltaE_F_rmse=float(np.sqrt(np.mean(df_err ** 2))),
        v2_DeltaE_F_bias=float(np.mean(df_err)),
        v2_bound_DeltaE_H=float(math.hypot(c168["gls_exact"]["v2_BrickWall_PolyExact"]["bound_H_mEh"], c240["gls_exact"]["v2_BrickWall_PolyExact"]["bound_H_mEh"])),
        v2_bound_DeltaE_F=float(math.hypot(c168["gls_exact"]["v2_BrickWall_PolyExact"]["bound_F_mEh"], c240["gls_exact"]["v2_BrickWall_PolyExact"]["bound_F_mEh"])),
        bound_sign_correct_frac_F=float(np.mean(df_est < 0.0)),
    )

    out = dict(molecules=all_res, cr2_binding_energy=cr2_binding, total_sec=round(time.time() - t0, 1))
    (CLOSURE / "results_04_v2_10mol_24q.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    lines = ["=== EXTENSION 04 SUMMARY: METHOD-V2 (EXACT POLYNOMIAL 4-RDM COV) ON 16-24Q SUITE ==="]
    lines.append(f"{'Molecule':16s} | {'Q':>2s} {'d_m':>3s} | {'v2 var (K, CZ, t)':>22s} | {'R16_D2 var':>10s} | {'R16/v2':>6s} | {'Haar100':>8s} | {'v2 FS H/F (R16 FS H/F)':>26s}")
    lines.append("-" * 110)
    for name, _, _ in specs:
        r = all_res[name]
        v2 = r["gls_exact"]["v2_BrickWall_PolyExact"]
        r16 = r["gls_exact"]["R16_Clean_SP_D2"]
        hu = r["gls_exact"]["Uniform_Haar_100"]
        fs = r["v2_finite_shot_16st"]
        r16fs = r["r16_3_cached_finite_shot"]["Clean_SP_ContSynth_D2"] if r["r16_3_cached_finite_shot"] else None
        r16fs_s = f"({r16fs['h_rmse']:.2f}/{r16fs['f_rmse']:.2f})" if r16fs else ""
        lines.append(
            f"{name:16s} | {r['n_qubits']:2d} {r['d_meas']:3d} | "
            f"{v2['var_sum']:5.2f} ({v2['K']:3d},{v2['mean_cz_linear']:3.0f}CZ,{v2['synth_sec']:4.0f}s) | "
            f"{r16['var_sum']:10.2f} | {r16['var_sum']/v2['var_sum']:5.2f}x | {hu['var_sum']:8.2f} | "
            f"{fs['h_rmse']:4.2f}/{fs['f_rmse']:4.2f} {r16fs_s:>14s}"
        )
    lines.append("\nDiagonal Covariance Fallback Ablation (20q & 24q):")
    for name in ("o3_12e10o", "cr2_r168_12e12o"):
        v2 = all_res[name]["gls_exact"]["v2_BrickWall_PolyExact"]
        dg = all_res[name]["gls_exact"]["v2_BrickWall_DiagFallback"]
        lines.append(f"  {name:16s}: PolyExact={v2['var_sum']:.2f} ({v2['synth_sec']:.0f}s) vs DiagFallback={dg['var_sum']:.2f} ({dg['synth_sec']:.0f}s) -> Diag is +{100*(dg['var_sum']/v2['var_sum']-1):.1f}% worse")
    lines.append(
        f"\nCr2 Binding Energy Delta E = E(1.68A) - E(2.40A) (24q, 240k shots, 16 streams):\n"
        f"  CASSCF (E_H): exact = {cr2_binding['exact_DeltaE_H_mEh']:+.2f} mEh | v2 est = {cr2_binding['v2_DeltaE_H_mean']:+.2f} mEh (RMSE {cr2_binding['v2_DeltaE_H_rmse']:.2f}, bound {cr2_binding['v2_bound_DeltaE_H']:.2f})\n"
        f"  ftPBE  (E_F): exact = {cr2_binding['exact_DeltaE_F_mEh']:+.2f} mEh | v2 est = {cr2_binding['v2_DeltaE_F_mean']:+.2f} mEh (RMSE {cr2_binding['v2_DeltaE_F_rmse']:.2f}, bound {cr2_binding['v2_bound_DeltaE_F']:.2f}, bound-sign rate {100*cr2_binding['bound_sign_correct_frac_F']:.0f}%)"
    )
    txt = "\n".join(lines) + "\n"
    (CLOSURE / "results_04_v2_10mol_24q.txt").write_text(txt, encoding="utf-8")
    print("\n" + txt)


if __name__ == "__main__":
    main()
