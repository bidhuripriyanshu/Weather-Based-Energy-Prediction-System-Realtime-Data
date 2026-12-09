import warnings
from typing import Dict, Any

from qiskit_aer.primitives import Sampler as AerSampler
from qiskit_algorithms import QAOA, NumPyMinimumEigensolver
from qiskit_algorithms.optimizers import COBYLA
from qiskit_algorithms.utils import algorithm_globals
from qiskit_optimization.algorithms import MinimumEigenOptimizer

# aer prints a deprecation note for the V1 sampler, qiskit-algorithms still needs it
warnings.filterwarnings("ignore", category=DeprecationWarning)


def solve_quadratic_program(qp, reps: int = 2, shots: int = 2048, maxiter: int = 200,
                            seed: int = 42, restarts: int = 3) -> Dict[str, Any]:
    """
    Run QAOA on the Aer simulator. COBYLA can get stuck in a local minimum
    of the angle landscape, so it is restarted from a few random seeds and
    the best answer is kept.
    """
    best = None
    for r in range(restarts):
        run_seed = seed + 1000 * r
        algorithm_globals.random_seed = run_seed
        sampler = AerSampler(run_options={"shots": shots, "seed": run_seed})
        qaoa = QAOA(sampler=sampler, optimizer=COBYLA(maxiter=maxiter), reps=reps)
        result = MinimumEigenOptimizer(qaoa).solve(qp)
        if best is None or result.fval < best.fval - 1e-9:
            best = result
    return {
        "fval": best.fval,
        "x": best.x,
        "variables": [v.name for v in qp.variables],
    }


def solve_exact(qp) -> Dict[str, Any]:
    """Brute-force the same QUBO classically, used to check QAOA's answer."""
    result = MinimumEigenOptimizer(NumPyMinimumEigensolver()).solve(qp)
    return {"fval": result.fval, "x": result.x}
