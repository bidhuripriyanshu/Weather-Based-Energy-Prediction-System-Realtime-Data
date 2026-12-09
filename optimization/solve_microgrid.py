import time
from typing import Dict, List, Any

from optimization.microgrid_model import build_microgrid_model, schedule_penalty, LOAD_NAMES

try:
    import pulp
except ImportError:  # type: ignore
    pulp = None  # type: ignore


def solve_microgrid(gen_kwh: List[float], loads: Dict, battery: Dict, params: Dict) -> Dict[str, Any]:
    """Solve the 24h microgrid schedule with CBC and return plain lists."""
    if pulp is None:
        raise ImportError("pulp not installed. Install with: pip install pulp")

    model, vars_dict = build_microgrid_model(gen_kwh, loads, battery, params)

    start = time.perf_counter()
    status = model.solve(pulp.PULP_CBC_CMD(msg=False))
    elapsed = time.perf_counter() - start

    def values(name: str) -> List[float]:
        # tiny negative values like -1e-12 come back from the solver sometimes
        return [max(0.0, round(float(v.value() or 0.0), 6)) for v in vars_dict[name]]

    result = {
        "method": "Classical MILP (PuLP + CBC)",
        "status": pulp.LpStatus[status],
        "total_penalty": float(pulp.value(model.objective)),
        "solve_time_s": elapsed,
        "generation_kWh": [float(g) for g in gen_kwh],
        "charge_kWh": values("charge"),
        "discharge_kWh": values("discharge"),
        "soc_kWh": values("soc"),
        "curtail_kWh": values("curtail"),
    }
    for name in LOAD_NAMES:
        result[f"{name}_served_kWh"] = values(f"{name}_served")
        result[f"{name}_unmet_kWh"] = values(f"{name}_unmet")
    # true cost of the plan, includes wear if P_wear > 0
    result["total_penalty"] = schedule_penalty(result, params)
    return result
