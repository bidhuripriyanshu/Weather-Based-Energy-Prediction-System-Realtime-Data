"""Grid-connected variant: battery + buying/selling with the utility grid."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulation.common import CONFIG, load_series, ROOT

from optimization.model import load_defaults
from optimization.solve_milp import solve_day


def get_generation():
    solar = load_series(ROOT / "solar_energy_forecast.json")
    wind = load_series(ROOT / "wind_energy_forecast.json")
    if len(solar) == 24 and len(wind) == 24:
        return [float(s) + float(w) for s, w in zip(solar, wind)]

    print("Warning: solar/wind forecast files missing or invalid. Falling back to defaults.")
    with open(CONFIG, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    gen = cfg.get("forecast_series_kWh") or cfg.get("forecast_series_kwh") or cfg.get("forecast_series")
    if not gen or len(gen) != 24:
        raise RuntimeError("No valid generation series found. Run main.py to create the forecast files.")
    return gen


def show(res):
    print("Status:", res["status"])
    print("Total cost:", round(res["total_cost"], 2))
    print("Hour charge discharge import export soc unmet curtail")
    for h in range(24):
        print(
            f"{h:02d}\t{res['charge_kWh'][h]:.2f}\t{res['discharge_kWh'][h]:.2f}\t"
            f"{res['grid_import_kWh'][h]:.2f}\t{res['grid_export_kWh'][h]:.2f}\t{res['soc_kWh'][h]:.2f}\t"
            f"{res['unmet_kWh'][h]:.2f}\t{res['curtail_kWh'][h]:.2f}"
        )


def main():
    _, demand, battery, grid, params = load_defaults(str(CONFIG))
    gen = get_generation()
    show(solve_day(gen, demand, battery, grid, params))


if __name__ == "__main__":
    main()
