"""Small helpers shared by the simulation scripts."""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    # lets "python simulation/xyz.py" work, not just "python -m simulation.xyz"
    sys.path.insert(0, str(ROOT))

CONFIG = ROOT / "data" / "inputs_defaults.json"
OUTPUTS = ROOT / "outputs"

LOADS = ("hospital", "school", "homes")


def load_series(path: Path) -> list:
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    return (
        obj.get("forecast_series_kWh")
        or obj.get("forecast_series_kwh")
        or obj.get("forecast_series")
        or []
    )


def load_generation(hours: int = 24) -> list:
    """Solar + wind forecast from phase 1 (run main.py first)."""
    solar = load_series(ROOT / "solar_energy_forecast.json")
    wind = load_series(ROOT / "wind_energy_forecast.json")
    if len(solar) == hours and len(wind) == hours:
        print("Using phase 1 solar + wind forecasts")
        return [float(s) + float(w) for s, w in zip(solar, wind)]

    print("Warning: forecast files missing or not 24 values, run main.py first.")
    print("         Falling back to zero generation.")
    return [0.0] * hours


def print_schedule(res: dict) -> None:
    print("Hour |  Gen  | Charge | Discharge |  SOC  | Hospital | School | Homes | Curtail")
    print("-----|-------|--------|-----------|-------|----------|--------|-------|--------")
    for h in range(len(res["charge_kWh"])):
        flags = ["ok" if res[f"{n}_unmet_kWh"][h] < 1e-6 else "SHORT" for n in LOADS]
        print(f" {h:02d}  | {res['generation_kWh'][h]:5.2f} | {res['charge_kWh'][h]:6.2f} | "
              f"{res['discharge_kWh'][h]:9.2f} | {res['soc_kWh'][h]:5.2f} | {flags[0]:8s} | "
              f"{flags[1]:6s} | {flags[2]:5s} | {res['curtail_kWh'][h]:7.2f}")


def print_summary(res: dict, title: str = "SUMMARY") -> None:
    print(f"\n=== {title} ===")
    print(f"Method        : {res.get('method', '-')}")
    print(f"Status        : {res['status']}")
    print(f"Total penalty : {res['total_penalty']:.2f}")
    print(f"Solve time    : {res.get('solve_time_s', 0.0):.2f} s")
    for n in LOADS:
        unmet = sum(res[f"{n}_unmet_kWh"])
        note = "all served" if unmet < 1e-6 else "some unmet"
        print(f"{n.capitalize():<14}: {unmet:6.2f} kWh unmet ({note})")
    print(f"Curtailed     : {sum(res['curtail_kWh']):6.2f} kWh")


def save_schedule_csv(res: dict, name: str) -> Path:
    OUTPUTS.mkdir(exist_ok=True)
    path = OUTPUTS / name
    cols = ["generation_kWh", "charge_kWh", "discharge_kWh", "soc_kWh", "curtail_kWh"]
    cols += [f"{n}_{s}_kWh" for n in LOADS for s in ("served", "unmet")]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["hour"] + cols)
        for h in range(len(res["charge_kWh"])):
            w.writerow([h] + [round(res[c][h], 4) for c in cols])
    return path


def plot_schedules(results: dict, name: str):
    """One figure: battery SOC per method + unmet load per method."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed, skipping plot")
        return None

    OUTPUTS.mkdir(exist_ok=True)
    hours = list(range(24))
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

    first = next(iter(results.values()))
    ax1.bar(hours, first["generation_kWh"], color="#f2c94c", alpha=0.5, label="Generation (kWh)")
    for label, res in results.items():
        ax1.plot(hours, res["soc_kWh"], marker="o", ms=3, label=f"SOC - {label}")
    ax1.set_ylabel("kWh")
    ax1.set_title("Battery state of charge")
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.3)

    for label, res in results.items():
        unmet = [sum(res[f"{n}_unmet_kWh"][h] for n in LOADS) for h in hours]
        ax2.plot(hours, unmet, marker="s", ms=3, label=f"{label} (penalty {res['total_penalty']:.1f})")
    ax2.set_ylabel("Unmet load (kWh)")
    ax2.set_xlabel("Hour of day")
    ax2.set_title("Load not served")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    path = OUTPUTS / name
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path
