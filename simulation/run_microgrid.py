"""Phase 2 - classical MILP schedule for the microgrid (baseline)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulation.common import CONFIG, load_generation, print_schedule, print_summary, save_schedule_csv, plot_schedules

from optimization.microgrid_model import load_microgrid_defaults
from optimization.solve_microgrid import solve_microgrid


def main():
    _, loads, battery, params = load_microgrid_defaults(str(CONFIG))
    gen = load_generation()

    res = solve_microgrid(gen, loads, battery, params)

    print("\n=== MICROGRID ENERGY DISTRIBUTION (MILP) ===")
    print_schedule(res)
    print_summary(res)

    csv_path = save_schedule_csv(res, "milp_schedule.csv")
    png_path = plot_schedules({"MILP": res}, "milp_schedule.png")
    print(f"\nSaved {csv_path}")
    if png_path:
        print(f"Saved {png_path}")


if __name__ == "__main__":
    main()
