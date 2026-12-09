"""
Phase 2 - quantum-inspired optimization (QPSO) checked against the MILP baseline.

    python simulation/run_qpso.py
    python simulation/run_qpso.py --particles 50 --iters 1000 --runs 3 --seed 7
    python simulation/run_qpso.py --wear 0.5     # add non-linear battery wear
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulation.common import (
    CONFIG, OUTPUTS, load_generation, print_schedule, print_summary, save_schedule_csv, plot_schedules,
)

from optimization.microgrid_model import load_microgrid_defaults
from optimization.solve_microgrid import solve_microgrid
from optimization.solve_microgrid_qpso import solve_microgrid_qpso
from optimization.rule_based import solve_rule_based


def plot_convergence(history, milp_penalty, name="qpso_convergence.png"):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    OUTPUTS.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(history, color="#c2185b", label="QPSO best penalty")
    ax.axhline(milp_penalty, color="#1565c0", ls="--", label=f"MILP optimum ({milp_penalty:.2f})")
    ax.set_yscale("log")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Total penalty (log)")
    ax.set_title("QPSO convergence")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    fig.tight_layout()
    path = OUTPUTS / name
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--particles", type=int, default=50)
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--runs", type=int, default=3, help="independent swarms, best kept")
    ap.add_argument("--wear", type=float, default=None, help="battery wear cost per (kWh/h)^2")
    args = ap.parse_args()

    _, loads, battery, params = load_microgrid_defaults(str(CONFIG))
    gen = load_generation()
    if args.wear is not None:
        params = dict(params, P_wear=args.wear)
        print(f"Battery wear cost: {args.wear} x power^2 (not in the MILP model)")

    rule = solve_rule_based(gen, loads, battery, params)

    print("\nSolving with MILP (baseline)...")
    milp = solve_microgrid(gen, loads, battery, params)

    print(f"Solving with QPSO ({args.particles} particles, up to {args.iters} iterations)...")
    qp = solve_microgrid_qpso(gen, loads, battery, params,
                              n_particles=args.particles, max_iter=args.iters, seed=args.seed,
                              runs=args.runs)

    print("\n=== QPSO SCHEDULE ===")
    print_schedule(qp)
    print_summary(rule, "Rule-based (no optimization)")
    print_summary(milp, "MILP (baseline)")
    print_summary(qp, "QPSO (quantum-inspired)")

    gap = 100.0 * (qp["total_penalty"] - milp["total_penalty"]) / max(milp["total_penalty"], 1e-9)
    saved = 100.0 * (rule["total_penalty"] - qp["total_penalty"]) / max(rule["total_penalty"], 1e-9)
    print(f"\nQPSO vs rule-based: {saved:.1f}% lower penalty")
    if gap < 0:
        print(f"QPSO vs MILP plan : {-gap:.2f}% lower penalty")
    else:
        print(f"QPSO is {gap:.2f}% above the MILP optimum")

    save_schedule_csv(qp, "qpso_schedule.csv")
    plot_schedules({"MILP": milp, "QPSO": qp}, "qpso_vs_milp.png")
    plot_convergence(qp["convergence"], milp["total_penalty"])
    print(f"Results saved in {OUTPUTS}")


if __name__ == "__main__":
    main()
