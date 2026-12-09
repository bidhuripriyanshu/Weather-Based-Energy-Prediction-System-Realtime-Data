"""Same as run_day.py but refuses to run without the phase 1 forecast files."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulation.common import CONFIG, load_series, ROOT
from simulation.run_day import show

from optimization.model import load_defaults
from optimization.solve_milp import solve_day


def main():
    _, demand, battery, grid, params = load_defaults(str(CONFIG))

    solar = load_series(ROOT / "solar_energy_forecast.json")
    wind = load_series(ROOT / "wind_energy_forecast.json")
    if not solar or not wind:
        raise RuntimeError("Missing or invalid solar/wind forecast JSON files.")
    if len(solar) != 24 or len(wind) != 24:
        raise RuntimeError("Forecast series must be 24 values each (hourly).")
    gen = [float(s) + float(w) for s, w in zip(solar, wind)]

    show(solve_day(gen, demand, battery, grid, params))


if __name__ == "__main__":
    main()
