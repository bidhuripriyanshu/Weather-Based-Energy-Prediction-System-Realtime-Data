import time
from typing import Dict, List, Any

import numpy as np

from optimization.microgrid_model import (
    LOAD_NAMES, battery_settings, default_loads, penalties, schedule_penalty,
)
from optimization.qpso import qpso


def _simulate(B: np.ndarray, gen: np.ndarray, demand: Dict[str, np.ndarray], bat: Dict, P: Dict,
              p_violation: float) -> Dict[str, np.ndarray]:
    """
    Run every particle (row of B = battery move per hour, + charge / - discharge)
    through the day at once. Moves the battery can't actually make are clipped,
    and the clipped amount is charged a small penalty so the swarm learns to
    stay inside the limits (penalty-based constraint handling, as in the paper).
    """
    n, H = B.shape
    soc = np.full(n, bat["soc0"])
    out = {k: np.zeros((n, H)) for k in
           ["charge", "discharge", "soc", "curtail"] + [f"{l}_{s}" for l in LOAD_NAMES for s in ("served", "unmet")]}
    violation = np.zeros(n)

    for h in range(H):
        want_c = np.clip(B[:, h], 0.0, None)
        want_d = np.clip(-B[:, h], 0.0, None)

        charge = np.minimum.reduce([want_c, np.full(n, gen[h]), (bat["capacity"] - soc) / bat["eta_c"]])
        discharge = np.minimum(want_d, soc * bat["eta_d"])
        violation += (want_c - charge) + (want_d - discharge)

        soc = soc + charge * bat["eta_c"] - discharge / bat["eta_d"]
        available = gen[h] - charge + discharge

        for name in LOAD_NAMES:
            served = np.minimum(available, demand[name][h])
            available = available - served
            out[f"{name}_served"][:, h] = served
            out[f"{name}_unmet"][:, h] = demand[name][h] - served

        out["charge"][:, h] = charge
        out["discharge"][:, h] = discharge
        out["soc"][:, h] = soc
        out["curtail"][:, h] = available

    cost = (
        P["P_hospital_unmet"] * out["hospital_unmet"].sum(axis=1)
        + P["P_school_unmet"] * out["school_unmet"].sum(axis=1)
        + P["P_homes_unmet"] * out["homes_unmet"].sum(axis=1)
        + P["P_curtail"] * out["curtail"].sum(axis=1)
        + P["P_cycle"] * (out["charge"].sum(axis=1) + out["discharge"].sum(axis=1))
    )
    out["cost"] = cost
    out["fitness"] = cost + p_violation * violation
    return out


def solve_microgrid_qpso(gen_kwh: List[float], loads: Dict, battery: Dict, params: Dict,
                         n_particles: int = 50, max_iter: int = 1000, seed: int = 42,
                         runs: int = 3) -> Dict[str, Any]:
    """
    24h battery schedule with QPSO. Paper used 50 particles, 500 iterations and
    beta = 1.5; our problem has 24 dimensions so 1000 iterations settles better.
    A single swarm can get unlucky and settle early, so `runs` independent
    swarms are flown (different seeds) and the best plan is kept.
    """
    H = len(gen_kwh)
    bat = battery_settings(battery, params)
    P = penalties(params)
    gen = np.asarray(gen_kwh, dtype=float)
    fallback = default_loads(H)
    demand = {n: np.asarray(loads.get(f"{n}_kWh", fallback[f"{n}_kWh"]), dtype=float) for n in LOAD_NAMES}
    p_violation = float(params.get("P_violation", 1.0))

    lower = np.full(H, -bat["max_d"])
    upper = np.full(H, bat["max_c"])

    def fitness(X):
        return _simulate(X, gen, demand, bat, P, p_violation)["fitness"]

    # one particle starts at "battery idle all day", a reasonable do-nothing guess
    start = time.perf_counter()
    res, run_scores = None, []
    for r in range(runs):
        out = qpso(fitness, lower, upper, n_particles=n_particles, max_iter=max_iter,
                   seed=seed + r, init=np.zeros((1, H)))
        run_scores.append(out["fitness"])
        if res is None or out["fitness"] < res["fitness"]:
            res = out
    elapsed = time.perf_counter() - start

    best = _simulate(res["x"][None, :], gen, demand, bat, P, p_violation)
    result = {f"{k}_kWh": [round(float(v), 6) for v in best[k][0]]
              for k in best if k not in ("cost", "fitness")}
    result["generation_kWh"] = gen.tolist()
    result["total_penalty"] = schedule_penalty(result, params)
    result["solve_time_s"] = elapsed
    result["status"] = "Converged early" if res["iterations"] < max_iter else "Completed"
    result["method"] = f"QPSO (particles={n_particles}, iters={res['iterations']}, best of {runs} runs)"
    result["convergence"] = res["history"]
    result["run_scores"] = run_scores
    return result
