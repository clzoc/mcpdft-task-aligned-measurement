"""Task-aligned design of orbital-rotation measurements for quantum-classical MC-PDFT.

Modules
-------
chart       affine chart of singlet 2-RDMs, linear measurement model, measurable sector
oracle      exact frame statistics of a CI state (simulation and controls; exponential cost)
functional  MC-PDFT energy and derivatives
reference   perfect-pairing reference state (classical prior)
moments     frame statistics of the reference state at polynomial cost
frames      frame families, Givens networks, statistic reduction, gate counts
design      locally optimal design: criterion, weights, synthesis, pruning, efficiency bound
estimator   cross-fitted generalised least squares
systems     PySCF test systems
"""
import os as _os

# Small dense linear algebra dominates; threaded BLAS only adds overhead.
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_k, "1")
