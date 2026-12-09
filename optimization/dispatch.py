"""Hour-by-hour dispatch rules shared by the QAOA and QPSO solvers."""
from typing import Dict

from optimization.microgrid_model import LOAD_NAMES


def soc_change(level: float, eta_c: float, eta_d: float) -> float:
    return level * eta_c if level >= 0 else level / eta_d


def hour_dispatch(gen: float, level: float, demand: Dict[str, float], P: Dict[str, float]) -> Dict[str, float]:
    """
    Apply one battery level for one hour and serve loads in priority order.
    Charging can only use local generation since there is no grid.
    """
    charge = min(max(level, 0.0), gen)
    discharge = max(-level, 0.0)
    available = gen - charge + discharge

    out = {"charge": charge, "discharge": discharge}
    for name in LOAD_NAMES:
        served = min(available, demand[name])
        available -= served
        out[f"{name}_served"] = served
        out[f"{name}_unmet"] = demand[name] - served
    out["curtail"] = available

    out["cost"] = (
        P["P_hospital_unmet"] * out["hospital_unmet"]
        + P["P_school_unmet"] * out["school_unmet"]
        + P["P_homes_unmet"] * out["homes_unmet"]
        + P["P_curtail"] * out["curtail"]
        + P["P_cycle"] * (charge + discharge)
    )
    return out


def apply_move(soc: float, gen: float, level: float, demand: Dict[str, float],
               bat: Dict[str, float], P: Dict[str, float]):
    """
    One hour with real battery limits: the requested move is trimmed to what
    the battery can take or give right now, then loads are served.
    Returns (dispatch result, new soc).
    """
    if level > 0:
        level = min(level, (bat["capacity"] - soc) / bat["eta_c"])
    else:
        level = max(level, -soc * bat["eta_d"])
    res = hour_dispatch(gen, level, demand, P)
    soc += soc_change(res["charge"] - res["discharge"], bat["eta_c"], bat["eta_d"])
    return res, min(max(soc, 0.0), bat["capacity"])
