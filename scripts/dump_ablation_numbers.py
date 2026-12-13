#!/usr/bin/env python3
"""Print complete compact summary tables for Experiments 04, 06, 07, 08, 09, 10, 11."""
import json
from pathlib import Path

EXP = Path(__file__).resolve().parent.parent / "r2_support"

print("=== EXP 06 (kappa sweep, 2% pruned) ===")
d6 = json.loads((EXP / "results_06_kappa_pruning.json").read_text())
for mol, md in d6.items():
    print(f"  {mol}:")
    for k, v in md.items():
        if "prune2%" in k or "haar16" in k:
            print(f"    {k:18s} K={v['K']:2d} varH={v['var_H']:6.3f} varF={v['var_F']:6.3f} sum={v['var_sum']:6.3f} 2RDM={v['tot_2rdm']:7.1f} cond={v.get('cond_M', 0):.1e}")

print("\n=== EXP 07 (uniform vs opt weights) ===")
d7 = json.loads((EXP / "results_07_uniform_vs_opt_weights.json").read_text())
for mol, md in d7.items():
    o, u = md["opt"], md["unif"]
    print(f"  {mol:12s} K={md['K']:2d} k_eff={md['k_eff']:4.1f} | opt H/F={o['var_H']:.3f}/{o['var_F']:.3f} (sum {o['var_sum']:.3f}) | unif H/F={u['var_H']:.3f}/{u['var_F']:.3f} (sum {u['var_sum']:.3f}) | dRMSE={(u['var_sum']/o['var_sum'])**0.5 - 1:+.1%}")

print("\n=== EXP 08 (4-way prior ablation) ===")
d8 = json.loads((EXP / "results_08_pp_vs_rhf.json").read_text())
for mol, md in d8.items():
    print(f"  {mol:10s} cos_PP={md['cos_pp']:.4f} cos_RHF={md['cos_rhf']:.4f} errPP={md['err_pp_mEh']:+.1f} errRHF={md['err_rhf_mEh']:+.1f}")
    for arm, av in md["arms"].items():
        print(f"    {arm:20s} K={av['K']:2d} varH={av['var_H']:6.3f} varF={av['var_F']:6.3f} sum={av['var_sum']:6.3f} 2RDM={av['tot_2rdm']:7.1f}")

print("\n=== EXP 09 (Joint vs Balanced vs PDFT-only vs spin-decoupled) ===")
d9 = json.loads((EXP / "results_09_mcpdft_ab_focus.json").read_text())
for mol, md in d9.items():
    print(f"  {mol}:")
    for arm, av in md.items():
        if isinstance(av, dict) and "var_F" in av:
            print(f"    {arm:26s} K={av.get('K',0):4d} varH={av['var_H']:7.3f} varF={av['var_F']:7.3f}")

print("\n=== EXP 10 (10-molecule summary) ===")
d10 = json.loads((EXP / "results_10_full_10mol_24q.json").read_text())
for spec, md in d10["molecules"].items():
    b, p, base = md["Balanced"], md["PDFT-only"], md["baseline"]
    print(f"  {spec:16s} Q={md['n_qubits']:2d} d_m={md['d_m']:3d} B={md['budget']//1000:3d}k cos={md['cos_g_sp']:.4f} refH={md['ref_err_H_mEh']:+6.1f} | "
          f"Bal K={b['K']:2d} CZ={b['cz_mean']:5.1f} vH/vF={b['var_H']:5.2f}/{b['var_F']:5.2f} fsH/F={b['fs_rmse_H']:4.2f}/{b['fs_rmse_F']:4.2f} | "
          f"PDFT K={p['K']:2d} vF={p['var_F']:5.2f} fsF={p['fs_rmse_F']:4.2f} | "
          f"R16 vF={base['r16_var_F']:5.2f} Haar vF={base['haar_var_F']:5.2f}")

print("\n=== BENCHMARK 02 (11-point N2 PES exact table) ===")
d2 = json.loads((Path(__file__).resolve().parent.parent / "data" / "results_02_n2_11pt_pes.json").read_text())
for b in d2["bonds"]:
    t = f"n2_r{int(round(b*100)):03d}"
    g = d2["geometries"][t]
    ba, pa, rh, hu = g["arms"]["Balanced_BW"], g["arms"]["PDFT_only_BW"], g["arms"]["MatchedK_RandHaar"], g["arms"]["Uniform_Haar_1000"]
    print(f"{b:4.2f} & ${g['ref_err_mEh']['H']:+.1f}$ & ${g['ref_err_mEh']['F']:+.1f}$ & {ba['K']:2d} & {ba['h_rmse']:.2f} & {ba['f_rmse']:.2f} & {pa['f_rmse']:.2f} & {rh['h_rmse']:.2f} & {rh['f_rmse']:.2f} & {hu['f_rmse']:.2f} \\\\")
print("Cov95 Bal H/F:", d2["summary"]["Balanced_BW"]["cov95_H"], d2["summary"]["Balanced_BW"]["cov95_F"])
