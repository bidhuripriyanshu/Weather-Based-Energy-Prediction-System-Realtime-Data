import time
from typing import Dict, List, Any

import numpy as np

from optimization.microgrid_model import LOAD_NAMES, battery_settings, default_loads, penalties, schedule_penalty
from optimization.solve_microgrid_qpso import _simulate


def solve_rule_based(gen_kwh: List[float], loads: Dict, battery: Dict, params: Dict) -> Dict[str, Any]:
    """No planning: each hour charge the surplus or discharge the shortfall, nothing else."""
    H = len(gen_kwh)
    bat = battery_settings(battery, params)
    gen = np.asarray(gen_kwh, dtype=float)
    fallback = default_loads(H)
    demand = {n: np.asarray(loads.get(f"{n}_kWh", fallback[f"{n}_kWh"]), dtype=float) for n in LOAD_NAMES}

    start = time.perf_counter()
    total = sum(demand.values())
    moves = np.clip(gen - total, -bat["max_d"], bat["max_c"])[None, :]
    best = _simulate(moves, gen, demand, bat, penalties(params), 0.0)

    result = {f"{k}_kWh": [round(float(v), 6) for v in best[k][0]]
              for k in best if k not in ("cost", "fitness")}
    result["generation_kWh"] = gen.tolist()
    result["total_penalty"] = schedule_penalty(result, params)
    result["solve_time_s"] = time.perf_counter() - start
    result["status"] = "Done"
    result["method"] = "Rule-based (no optimization)"
    return result
