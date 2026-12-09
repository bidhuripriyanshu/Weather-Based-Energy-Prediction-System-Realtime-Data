"""
Phase 3 - QAOA (gate-based, Qiskit Aer simulator) vs QPSO vs classical MILP.

    python simulation/run_quantum_comparison.py
    python simulation/run_quantum_comparison.py --reps 2 --shots 2048 --restarts 3
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulation.common import CONFIG, OUTPUTS, LOADS, load_generation, print_summary, plot_schedules

from optimization.microgrid_model import load_microgrid_defaults
from optimization.solve_microgrid_qpso import solve_microgrid_qpso


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=2, help="QAOA layers")
    ap.add_argument("--shots", type=int, default=2048)
    ap.add_argument("--restarts", type=int, default=3, help="QAOA runs per window, best kept")
    args = ap.parse_args()

    try:
        from optimization.solve_microgrid_qaoa import compare_solvers
    except ImportError as err:
        print(f"Qiskit stack not available: {err}")
        print("Install with: pip install -r requirements.txt")
        raise SystemExit(1)

    _, loads, battery, params = load_microgrid_defaults(str(CONFIG))
    gen = load_generation()

    print("=== QUANTUM vs CLASSICAL OPTIMIZATION ===")
    results = compare_solvers(gen, loads, battery, params, reps=args.reps, shots=args.shots,
                              restarts=args.restarts)
    print("Solving with QPSO...")
    qpso = solve_microgrid_qpso(gen, loads, battery, params)

    print_summary(results["classical"], "CLASSICAL MILP")
    print_summary(qpso, "QPSO (quantum-inspired)")
    print_summary(results["qubo_exact"], "QUBO SOLVED EXACTLY (check)")
    print_summary(results["quantum"], "QAOA (quantum circuit, simulated)")

    base = results["classical"]["total_penalty"]
    rows = [("MILP", results["classical"]), ("QPSO", qpso),
            ("QUBO exact", results["qubo_exact"]), ("QAOA", results["quantum"])]

    print("\n=== COMPARISON ===")
    print(f"{'Method':<12}{'Penalty':>10}{'vs MILP':>10}{'Hospital':>10}{'School':>9}{'Homes':>8}{'Time(s)':>9}")
    for label, r in rows:
        ratio = r["total_penalty"] / max(base, 1e-9)
        unmet = [sum(r[f'{n}_unmet_kWh']) for n in LOADS]
        print(f"{label:<12}{r['total_penalty']:>10.2f}{ratio:>9.3f}x"
              f"{unmet[0]:>10.2f}{unmet[1]:>9.2f}{unmet[2]:>8.2f}{r['solve_time_s']:>9.2f}")

    q = results["quantum"]
    print(f"\nQAOA used {q['qubits_per_window']} qubits per window over {q['windows']} windows")
    print(f"QAOA found the exact QUBO optimum in {q['qaoa_hit_optimum']} windows")

    ratio = q["total_penalty"] / max(base, 1e-9)
    if ratio < 1.01:
        print("QAOA schedule matches the classical optimum.")
    elif ratio < 2.0:
        print("QAOA schedule is close but not optimal, try more --restarts or --shots.")
    else:
        print("QAOA missed the optimum in some windows, try --restarts 5.")

    print("\n=== HOURLY SOC (kWh) ===")
    print("Hour |  MILP |  QPSO |  QAOA")
    for h in range(24):
        print(f" {h:02d}  | {results['classical']['soc_kWh'][h]:5.2f} | {qpso['soc_kWh'][h]:5.2f} | {q['soc_kWh'][h]:5.2f}")

    path = plot_schedules({"MILP": results["classical"], "QPSO": qpso, "QAOA": q}, "quantum_comparison.png")
    if path:
        print(f"\nPlot saved to {path}")
    print(f"Outputs folder: {OUTPUTS}")


if __name__ == "__main__":
    main()
