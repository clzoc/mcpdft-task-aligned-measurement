#!/usr/bin/env python3
"""Quick clean summary printer for all R2_manuscript benchmark JSONs."""
import json
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
EXP = Path(__file__).resolve().parent.parent / "r2_support"

p1 = DATA / "results_01_budget_and_controls.json"
if p1.exists():
    d = json.loads(p1.read_text())
    for m in ("n2", "co"):
        md = d["molecules"][m]
        print(f"\n================ BENCHMARK 01: {m.upper()} ================")
        print("Timings:", md["timings"])
        print("SP ref err (mEh):", md["sp_ref_err_mEh"], "cos_g:", round(md["cos_g_sp"], 6))
        print("Grad FD check:", md["grad_fd_check"])
        print("Bias 120k (64 streams):", md["bias_control_120k"])
        print("\nBudget scaling (H / F RMSE in mEh):")
        hdr = f"{'Arm':18s} {'K':>4s} {'CZ':>5s} | " + " | ".join(f"{b//1000:>3d}k H/F   " for b in d["budgets"])
        print(hdr)
        for arm in ("Balanced_BW", "PDFT_only_BW", "Oracle_BW", "MatchedK_RandHaar", "MatchedK_RandBW", "Uniform_Haar_1000"):
            a = md["arms"][arm]
            cells = []
            for b in d["budgets"]:
                bb = a["by_budget"][str(b)]
                cells.append(f"{bb['H']['rmse']:5.2f}/{bb['F']['rmse']:5.2f}")
            print(f"{arm:18s} {a['K']:4d} {a['cz_mean']:5.1f} | " + " | ".join(cells))
        print("\nUnscaled energy components at 60k & 120k (RMSE [mean] in mEh):")
        for B in ("60000", "120000"):
            print(f"  B={int(B)//1000}k:")
            for arm in ("Balanced_BW", "PDFT_only_BW", "MatchedK_RandHaar", "Uniform_Haar_1000"):
                bb = md["arms"][arm]["by_budget"][B]
                print(
                    f"    {arm:18s} | H={bb['H']['rmse']:5.2f}({bb['H']['mean']:+5.2f}) | "
                    f"F={bb['F']['rmse']:5.2f}({bb['F']['mean']:+5.2f}) | "
                    f"C={bb['C']['rmse']:5.2f}({bb['C']['mean']:+5.2f}) | "
                    f"ot={bb['ot']['rmse']:5.2f}({bb['ot']['mean']:+5.2f}) | "
                    f"H-C={bb['H_minus_C']['rmse']:5.2f} | "
                    f"e_D={bb['rms_dm2']:.4f} e_g={bb['rms_dm1']:.4f}"
                )
