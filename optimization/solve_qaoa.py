import warnings
from typing import Dict, Any

from qiskit_aer.primitives import Sampler as AerSampler
from qiskit_algorithms import QAOA, NumPyMinimumEigensolver
from qiskit_algorithms.optimizers import COBYLA
from qiskit_algorithms.utils import algorithm_globals
from qiskit_optimization.algorithms import MinimumEigenOptimizer

# aer prints a deprecation note for the V1 sampler, qiskit-algorithms still needs it
warnings.filterwarnings("ignore", category=DeprecationWarning)


def solve_quadratic_program(qp, reps: int = 3, shots: int = 2048, maxiter: int = 200, seed: int = 42) -> Dict[str, Any]:
    """Run QAOA on the Aer simulator."""
    algorithm_globals.random_seed = seed
    sampler = AerSampler(run_options={"shots": shots, "seed": seed})
    qaoa = QAOA(sampler=sampler, optimizer=COBYLA(maxiter=maxiter), reps=reps)
    result = MinimumEigenOptimizer(qaoa).solve(qp)
    return {
        "fval": result.fval,
        "x": result.x,
        "variables": [v.name for v in qp.variables],
    }


def solve_exact(qp) -> Dict[str, Any]:
    """Brute-force the same QUBO classically, used to check QAOA's answer."""
    result = MinimumEigenOptimizer(NumPyMinimumEigensolver()).solve(qp)
    return {"fval": result.fval, "x": result.x}
