# Task-Aligned Derandomized Shadows for Quantum–Classical MC-PDFT

Code, numerical data, derandomized circuit designs, calibration snapshots, raw superconducting hardware bit strings, and reproduction scripts accompanying **Reducing Measurement Costs in Quantum–Classical Multiconfiguration Pair-Density Functional Theory via Task-Aligned Derandomized Shadow** by Zhanou Liu, Yuhao Chen, Yingjin Ma, Xiao He, and Yuxin Deng.

## Overview (v2.0.0 — Revised Protocol)

This release (**v2.0.0**) archives the complete revised study (**R2**), while preserving the earlier v1.0.0/v1.1.0 (R1) archive (`analysis/`, `noise-study/`, `source-data/`, `provenance/`) for full historical reproducibility and comparison with Reviewer 1's decoupling audit.

In the revised protocol:
1. **Separated-Pair (SP) pre-measurement reference** (`tads/reference.py`, `tads/moments.py`, `tads/functional.py`): estimates the local MC-PDFT (ftPBE) 2-RDM gradient $\mathbf{g}_F^{\mathrm{SP}}$ and basis-dependent occupation-product covariances $S_f^{\mathrm{SP}}$ before collecting any shots, while the Hamiltonian gradient $\mathbf{g}_H$ is fixed by the molecular integrals.
2. **Continuous $\mathrm{O}(n)$ shadow derandomization** (`tads/frames.py`, `tads/design.py`): optimizes nearest-neighbor Givens rotations on an $n$-layer spin-coupled Clements mesh jointly for $E_H$ and $E_F$ (joint derandomized design) or for $E_H$ alone (H-only derandomized design), prunes redundant settings, and allocates shots uniformly across retained settings (including the unrotated basis). The SP reference plays no further role after circuit selection.
3. **Five-batch split generalized least-squares reconstruction** (`tads/estimator.py`): fits the measurable singlet 2-RDM coordinates $\mathbf{x}_{\mathrm{m}}$ from observed occupation products alone (4 batches estimate shrinkage-regularized inverse-covariance weights, 1 batch estimates means, cycled over all 5 batches), contracts the 2-RDM to the 1-RDM, and evaluates both $E_H$ and the full nonlinear ftPBE functional $E_F$ without an SP energy correction or a commercial SDP solver.
4. **Adaptive Johnson-graph error mitigation (Adaptive J-EM)** (`hardware_tianyan176/fetch_and_analyze_dense_n2_8q.py`, `scripts/run_adaptive_jem_wukong.py`): mitigates in-sector particle-conserving attenuation on noisy superconducting processors after linear readout correction and $(N_\alpha, N_\beta)$ post-selection, validated in 16-qubit calibrated Origin Wukong-180-2 simulations and on 8 physical qubits of the Tianyan-176 superconducting processor.

## Repository Layout

| Path | Contents |
| --- | --- |
| `tads/` | Core open-source Python package implementing singlet 2-RDM coordinates, SP reference & fourth-order moments, analytic PySCF ftPBE gradients, $\mathrm{O}(n)$ Givens frames, continuous derandomization, and 5-batch split GLS estimation (matches **SI Table S3**). |
| `hardware_tianyan176/` | Tianyan-176 8-qubit stretched N₂ ($R = 1.80$ Å, CAS(4e,4o)) hardware submission and analysis scripts, QCIS circuit manifests, live calibration snapshots, raw bit-string results (`raw_results_dense_n2_8q.json`), and Adaptive J-EM reports (**Fig. 6**, **SI Tables S15–S16**). |
| `data/` | Complete R2 numerical datasets (JSON/CSV), cached derandomized circuit pickles (`designs_*.pkl`), matched-setting random Haar controls, 10-case 16–24 qubit benchmarks (`results_10_dense_10mol_24q.json`, `matched_haar10_64.json`), FCS & sv2RDM literature baselines (`results_literature_fcs_sv2rdm.json`), Wukong-180-2 noisy benchmarks, and figure caches. |
| `scripts/` | R2 benchmark drivers, offline audit scripts (`check_matched_results.py`, `check_haar10.py`, `check_sv2rdm_scan.py`), figure generation scripts (`author_figures.py`, `generate_*.py`), plus preserved R1 verification scripts (`verify_data.py`, `verify_noise_data.py`). |
| `r2_support/` | Auxiliary R2 modules imported by multi-molecule, noisy-channel, and sv2RDM reproduction scripts (`geminal_covariance.py`, `shootout.py`, `04_v2_10mol_24q_benchmark.py`, `10_full_10mol_24q_new_scheme.py`, `sdp_controls.py`, `r6_4_wukong_noisy_circuit_validation.py`, `r11_2_noisy_hardware_benchmark.py`). |
| `figures/` | Publication-ready R2 vector PDFs (`author_F1.pdf`–`author_F6.pdf`, `author_toc.pdf`, source vector panels) and archived R1 figures. |
| `analysis/`, `noise-study/`, `source-data/`, `docs/`, `provenance/` | Preserved v1.0.0/v1.1.0 (R1) archive, including the Origin Wukong-180-2 calibration workbook and historical R1 audit records. |

## Code Map (SI Table S3)

| Theoretical object / equation | Open-source module |
| --- | --- |
| Singlet parameters $\mathbf{x}$, $V$, $V_\perp$ (Sec. 2.2) | `tads/chart.py` (`SingletChart`) |
| SP reference & $\mathcal{O}(n_g^2 n^4)$ moments (Eq. 9) | `tads/moments.py`, `tads/reference.py` |
| ftPBE energy & analytic $\partial E_F/\partial \mathbf{x}$ (Eq. 1) | `tads/functional.py` (`OnTopFunctional`) |
| $\mathrm{O}(n)$ Givens set $\mathcal{U}$ & reduced basis $Q_f$ | `tads/frames.py` (`LayeredFamily`) |
| Continuous task-aligned derandomization & pruning (Alg. S1) | `tads/design.py` (`synthesize_design`) |
| Five-batch split generalized least squares (Eq. 12) | `tads/estimator.py` (`cross_fitted_gls`) |
| 2-rail Adaptive J-EM & Tianyan-176 analysis (Eq. 13) | `hardware_tianyan176/fetch_and_analyze_dense_n2_8q.py` |

## Quick Start: Offline Verification (R2)

Tested on Linux / WSL2 with Python 3.10. Install dependencies from `requirements-r2.txt`:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-r2.txt
```

Run the independent offline audits and Tianyan-176 raw-bitstring reproduction (no quantum cloud credentials and no commercial SDP solver required):

```bash
# 1. Verify matched-K C2/CO budgets and 11-point N2 dissociation curve (Figs. 2–3, Table S18)
python scripts/check_matched_results.py

# 2. Verify 10-case (16–24 qubit, 64 streams/case) matched-K Haar comparison (Fig. 4, Tables S10 & S19)
python scripts/check_haar10.py

# 3. Verify 32 independent sv2RDM N2 scans (352 seeds), C2/CO budgets, and FCS covariance cache
python scripts/check_sv2rdm_scan.py

# 4. Reproduce Tianyan-176 8-qubit hardware mitigation & jackknife SEs directly from archived raw bit strings (Fig. 6, Table S16)
python hardware_tianyan176/fetch_and_analyze_dense_n2_8q.py --from-cache
```

Note on optional solvers:
- The proposed measurement design, 5-batch split reconstruction, and Adaptive J-EM use only open-source Python packages (`numpy`, `scipy`, `pyscf`, and `cqlib` for Tianyan-176 submission).
- `cvxpy` + `clarabel` are used **solely** for the optional `SV+DQG` external projection reference reported in **SI Table S16**.
- A local **MOSEK** license (not distributed) is required **only** to re-solve the external **sv2RDM** baseline (`scripts/run_literature_baselines_fcs_sv2rdm.py`, `scripts/run_sv2rdm_independent32.py`).
- Live hardware submission (`hardware_tianyan176/prepare_and_submit_dense_n2_8q.py`) requires setting the `TIANYAN_LOGIN_KEY` environment variable; no credentials are stored in this repository.

## Preserved v1.1.0 (R1) Archive Checks

All v1.0.0/v1.1.0 audit scripts remain functional against the preserved historical archives:

```bash
python scripts/verify_data.py
python scripts/verify_noise_data.py
```

See `docs/REPRODUCING.md` and `docs/DATA_DICTIONARY.md` for details of the archived v1.1.0 campaigns.

## Citation and Licenses

Use `CITATION.cff` and record the commit hash or release tag (`v2.0.0` for R2) when reusing these data or modules. Third-party notices and preserved licenses remain documented in `THIRD_PARTY_NOTICES.md` and `licenses/`.
