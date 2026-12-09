"""Quick demo: MILP schedule only, no Qiskit needed."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulation.common import CONFIG, load_generation, print_schedule, print_summary

from optimization.microgrid_model import load_microgrid_defaults
from optimization.solve_microgrid import solve_microgrid


def main():
    _, loads, battery, params = load_microgrid_defaults(str(CONFIG))
    gen = load_generation()

    print("\n=== MICROGRID ENERGY DISTRIBUTION (Classical Optimization) ===")
    res = solve_microgrid(gen, loads, battery, params)
    print_schedule(res)
    print_summary(res)

    print("\nNext steps:")
    print("  python simulation/run_qpso.py                -> quantum-inspired QPSO vs MILP")
    print("  python simulation/run_quantum_comparison.py  -> QAOA on the Qiskit simulator")


if __name__ == "__main__":
    main()
