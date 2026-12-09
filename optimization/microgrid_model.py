import json
from typing import Dict, List, Tuple

try:
    import pulp
except ImportError:  # type: ignore
    pulp = None  # type: ignore


# default penalty weights (priority order: hospital > school > homes)
DEFAULT_PENALTIES = {
    "P_hospital_unmet": 1000.0,
    "P_school_unmet": 100.0,
    "P_homes_unmet": 10.0,
    "P_curtail": 1.0,
    "P_cycle": 0.1,
    # battery wear per (kWh per hour)^2, grows with power; non-linear so the MILP leaves it out
    "P_wear": 0.0,
}

LOAD_NAMES = ("hospital", "school", "homes")


def default_loads(hours: int = 24) -> Dict[str, List[float]]:
    return {
        "hospital_kWh": [2.0] * hours,
        "school_kWh": [1.0 if 6 <= h <= 18 else 0.0 for h in range(hours)],
        "homes_kWh": [0.8, 0.6, 0.6, 0.7, 0.9, 1.2, 1.8, 2.4, 2.6, 2.4, 2.2, 2.0,
                      1.8, 1.9, 2.1, 2.6, 3.0, 3.2, 3.0, 2.4, 1.8, 1.2, 0.9, 0.8][:hours],
    }


def battery_settings(battery: Dict, params: Dict) -> Dict[str, float]:
    rt = float(battery.get("round_trip_efficiency", 0.95))
    return {
        "capacity": float(battery.get("capacity_kWh", 20.0)),
        "soc0": float(battery.get("soc0_kWh", 10.0)),
        "max_c": float(battery.get("max_charge_rate_kW", 5.0)),
        "max_d": float(battery.get("max_discharge_rate_kW", 5.0)),
        "eta_c": float(params.get("eta_charge", rt ** 0.5)),
        "eta_d": float(params.get("eta_discharge", rt ** 0.5)),
    }


def penalties(params: Dict) -> Dict[str, float]:
    return {k: float(params.get(k, v)) for k, v in DEFAULT_PENALTIES.items()}


def build_microgrid_model(gen_kwh: List[float], loads: Dict, battery: Dict, params: Dict) -> Tuple[object, Dict[str, List[object]]]:
    """
    Islanded microgrid (no grid trading) with three prioritised loads.

    Hourly balance:  gen + discharge = charge + served loads + curtail
    Battery:         soc[h+1] = soc[h] + eta_c*charge - discharge/eta_d
    A binary is_charging[h] stops the battery charging and discharging
    in the same hour, which is what makes this a MILP and not just an LP.
    """
    if pulp is None:
        raise ImportError("pulp not installed. Install with: pip install pulp")

    H = len(gen_kwh)
    b = battery_settings(battery, params)
    P = penalties(params)

    fallback = default_loads(H)
    demand = {name: loads.get(f"{name}_kWh", fallback[f"{name}_kWh"]) for name in LOAD_NAMES}

    model = pulp.LpProblem("Microgrid_Energy_Distribution", pulp.LpMinimize)

    hours = range(H)
    charge = [pulp.LpVariable(f"charge_{h}", 0, b["max_c"]) for h in hours]
    discharge = [pulp.LpVariable(f"discharge_{h}", 0, b["max_d"]) for h in hours]
    is_charging = [pulp.LpVariable(f"is_charging_{h}", cat="Binary") for h in hours]
    # soc[h] is the level at the start of hour h, soc[H] is end of day
    soc = [pulp.LpVariable(f"soc_{h}", 0, b["capacity"]) for h in range(H + 1)]
    curtail = [pulp.LpVariable(f"curtail_{h}", 0) for h in hours]

    served, unmet = {}, {}
    for name in LOAD_NAMES:
        served[name] = [pulp.LpVariable(f"{name}_served_{h}", 0) for h in hours]
        unmet[name] = [pulp.LpVariable(f"{name}_unmet_{h}", 0) for h in hours]

    model += soc[0] == b["soc0"]

    for h in hours:
        total_served = pulp.lpSum(served[name][h] for name in LOAD_NAMES)
        model += gen_kwh[h] + discharge[h] == charge[h] + total_served + curtail[h], f"balance_{h}"

        for name in LOAD_NAMES:
            model += served[name][h] + unmet[name][h] == demand[name][h], f"{name}_demand_{h}"

        model += charge[h] <= b["max_c"] * is_charging[h]
        model += discharge[h] <= b["max_d"] * (1 - is_charging[h])

        model += soc[h + 1] == soc[h] + b["eta_c"] * charge[h] - discharge[h] * (1.0 / b["eta_d"])

    model += pulp.lpSum(
        P["P_hospital_unmet"] * unmet["hospital"][h]
        + P["P_school_unmet"] * unmet["school"][h]
        + P["P_homes_unmet"] * unmet["homes"][h]
        + P["P_curtail"] * curtail[h]
        + P["P_cycle"] * (charge[h] + discharge[h])
        for h in hours
    )

    vars_dict = {
        "charge": charge,
        "discharge": discharge,
        "is_charging": is_charging,
        "soc": soc[1:],  # end-of-hour levels, easier to read in tables
        "curtail": curtail,
    }
    for name in LOAD_NAMES:
        vars_dict[f"{name}_served"] = served[name]
        vars_dict[f"{name}_unmet"] = unmet[name]

    return model, vars_dict


def schedule_penalty(schedule: Dict, params: Dict) -> float:
    """Score any schedule (MILP, QPSO, QAOA) with the same objective."""
    P = penalties(params)
    return (
        P["P_hospital_unmet"] * sum(schedule["hospital_unmet_kWh"])
        + P["P_school_unmet"] * sum(schedule["school_unmet_kWh"])
        + P["P_homes_unmet"] * sum(schedule["homes_unmet_kWh"])
        + P["P_curtail"] * sum(schedule["curtail_kWh"])
        + P["P_cycle"] * (sum(schedule["charge_kWh"]) + sum(schedule["discharge_kWh"]))
        + P.get("P_wear", 0.0) * sum(c * c + d * d for c, d in zip(schedule["charge_kWh"], schedule["discharge_kWh"]))
    )


def load_microgrid_defaults(path: str) -> Tuple[List[float], Dict, Dict, Dict]:
    with open(path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    gen = cfg.get("forecast_series_kWh", [0.0] * 24)
    loads = cfg.get("loads") or default_loads(24)
    return gen, loads, cfg.get("battery", {}), cfg.get("params", {})
