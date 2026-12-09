import time
from typing import Dict, List, Any

from optimization.microgrid_model import (
    LOAD_NAMES, battery_settings, default_loads, penalties, schedule_penalty,
)
from optimization.dispatch import apply_move
from optimization.qubo import candidate_levels, build_window_qubo, decode_levels
from optimization.solve_microgrid import solve_microgrid
from optimization.solve_qaoa import solve_quadratic_program, solve_exact


def solve_microgrid_classical(gen_kwh: List[float], loads: Dict, battery: Dict, params: Dict) -> Dict[str, Any]:
    return solve_microgrid(gen_kwh, loads, battery, params)


def _hourly_demand(loads: Dict, H: int) -> List[Dict[str, float]]:
    fallback = default_loads(H)
    series = {n: loads.get(f"{n}_kWh", fallback[f"{n}_kWh"]) for n in LOAD_NAMES}
    return [{n: float(series[n][h]) for n in LOAD_NAMES} for h in range(H)]


def solve_microgrid_qaoa(gen_kwh: List[float], loads: Dict, battery: Dict, params: Dict,
                         reps: int = 2, shots: int = 2048, window: int = 2, restarts: int = 3,
                         use_exact: bool = False, seed: int = 42,
                         verbose: bool = True) -> Dict[str, Any]:
    """
    Rolling-horizon schedule: build a QUBO for each window, solve it with QAOA
    (or exactly, if use_exact=True), apply the decoded battery moves and move on.
    """
    H = len(gen_kwh)
    bat = battery_settings(battery, params)
    P = penalties(params)
    demand = _hourly_demand(loads, H)

    # value of energy left in the battery after a window:
    #  - the first `reserve` kWh will cover critical loads later -> worth a lot
    #  - anything above that can only help homes -> worth a bit less than
    #    serving homes right now, so the battery isn't hoarded for nothing
    crit_w = min(P["P_hospital_unmet"], P["P_school_unmet"]) * bat["eta_d"]
    home_w = float(params.get("store_value_factor", 0.8)) * P["P_homes_unmet"] * bat["eta_d"]

    # battery energy needed at the start of each hour to cover the critical
    # gaps still ahead, counting on the surplus that can be stored on the way
    # (worked backwards from the end of the day)
    need = [0.0] * (H + 1)
    for h in range(H - 1, -1, -1):
        crit = demand[h]["hospital"] + demand[h]["school"]
        gap = max(0.0, crit - gen_kwh[h])
        spare = min(max(0.0, gen_kwh[h] - sum(demand[h].values())), bat["max_c"])
        need[h] = min(bat["capacity"], max(0.0, need[h + 1] + gap / bat["eta_d"] - spare * bat["eta_c"]))

    schedule = {key: [] for key in ["charge", "discharge", "soc", "curtail"] +
                [f"{n}_{s}" for n in LOAD_NAMES for s in ("served", "unmet")]}

    soc = bat["soc0"]
    windows, matched, broken = 0, 0, 0
    start = time.perf_counter()

    for w0 in range(0, H, window):
        hrs = list(range(w0, min(w0 + window, H)))
        reserve = need[hrs[-1] + 1]
        later = range(hrs[-1] + 1, H)
        any_gap = sum(max(0.0, sum(demand[h].values()) - gen_kwh[h]) for h in later)
        crit_gap = sum(max(0.0, demand[h]["hospital"] + demand[h]["school"] - gen_kwh[h]) for h in later)
        extra_w = home_w if any_gap > crit_gap + 1e-6 else 0.0

        def end_value(e, reserve=reserve, extra_w=extra_w):
            return crit_w * min(e, reserve) + extra_w * max(0.0, e - reserve)

        levels = [candidate_levels(gen_kwh[h], demand[h], bat, soc) for h in hrs]
        qp, meta = build_window_qubo(
            [gen_kwh[h] for h in hrs], [demand[h] for h in hrs],
            soc, bat, P, levels, end_value,
        )

        exact = solve_exact(qp)
        if use_exact:
            sol = exact
        else:
            sol = solve_quadratic_program(qp, reps=reps, shots=shots, seed=seed + w0, restarts=restarts)
            if abs(sol["fval"] - exact["fval"]) < 1e-6:
                matched += 1

        chosen, valid = decode_levels(sol["x"], meta)
        broken += 0 if valid else 1
        windows += 1

        for h, lv in zip(hrs, chosen):
            res, soc = apply_move(soc, gen_kwh[h], lv, demand[h], bat, P)
            for key in schedule:
                schedule[key].append(round(soc, 6) if key == "soc" else round(res[key], 6))

        if verbose:
            tag = "exact" if use_exact else "qaoa"
            moves = ", ".join(f"{lv:+.2f}" for lv in chosen)
            print(f"  window {hrs[0]:02d}-{hrs[-1]:02d}h [{tag}] battery=[{moves}] soc_end={soc:.2f}")

    elapsed = time.perf_counter() - start
    result = {f"{k}_kWh": v for k, v in schedule.items()}
    result["generation_kWh"] = [float(g) for g in gen_kwh]
    result["total_penalty"] = schedule_penalty(result, params)
    result["solve_time_s"] = elapsed
    result["status"] = "Feasible" if broken == 0 else f"Repaired ({broken} window(s))"
    result["qubits_per_window"] = window * 5
    result["windows"] = windows
    if use_exact:
        result["method"] = "Rolling QUBO (exact eigensolver)"
    else:
        result["method"] = f"Rolling QUBO + QAOA (reps={reps}, shots={shots}, restarts={restarts})"
        result["qaoa_hit_optimum"] = f"{matched}/{windows}"
    return result


def compare_solvers(gen_kwh: List[float], loads: Dict, battery: Dict, params: Dict,
                    reps: int = 2, shots: int = 2048, restarts: int = 3) -> Dict[str, Any]:
    print("Solving with Classical MILP...")
    classical = solve_microgrid_classical(gen_kwh, loads, battery, params)

    print("Solving the same windows exactly (classical check of the QUBO)...")
    exact = solve_microgrid_qaoa(gen_kwh, loads, battery, params, use_exact=True, verbose=False)

    print("Solving with QAOA on the Aer simulator...")
    quantum = solve_microgrid_qaoa(gen_kwh, loads, battery, params, reps=reps, shots=shots, restarts=restarts)

    base = max(classical["total_penalty"], 1e-6)
    return {
        "classical": classical,
        "qubo_exact": exact,
        "quantum": quantum,
        "comparison": {
            "classical_penalty": classical["total_penalty"],
            "qubo_exact_penalty": exact["total_penalty"],
            "quantum_penalty": quantum["total_penalty"],
            "penalty_ratio": quantum["total_penalty"] / base,
            "classical_status": classical["status"],
            "quantum_status": quantum["status"],
            "qaoa_hit_optimum": quantum["qaoa_hit_optimum"],
        },
    }
