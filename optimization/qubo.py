"""
QUBO formulation of the microgrid battery schedule, small enough for QAOA.

A full 24h problem needs hundreds of qubits, so the day is split into short
windows (2 hours by default) and solved one window at a time, carrying the
battery state forward.

Inside a window every hour has a one-hot set of binaries z[h,k], one per
candidate battery move (positive = charging). The candidates come from the
forecast itself: stay idle, cover only the critical loads, cover half or all
of the shortfall, or store the surplus.

Because exactly one move is picked per hour, the real hourly cost
(unmet load penalties, curtailment, cycling) can be written as linear
terms. The one-hot rule, battery limits and the value of energy kept for
later become quadratic terms.
"""
from typing import Callable, Dict, List, Tuple

from qiskit_optimization import QuadraticProgram

from optimization.dispatch import hour_dispatch, soc_change


def battery_levels(max_rate: float, steps: int = 2) -> List[float]:
    """Plain evenly spaced levels, kept for quick experiments."""
    unit = max_rate / steps
    return [k * unit for k in range(-steps, steps + 1)]


def candidate_levels(gen: float, demand: Dict[str, float], bat: Dict[str, float], soc_hint: float) -> List[float]:
    """
    Five battery moves that actually make sense for this hour.
    soc_hint caps discharge so the first hour of a window is always doable.
    """
    total = sum(demand.values())
    critical = demand["hospital"] + demand["school"]
    gap = max(0.0, total - gen)
    crit_gap = max(0.0, critical - gen)
    surplus = max(0.0, gen - total)

    can_give = min(bat["max_d"], soc_hint * bat["eta_d"])
    can_take = min(bat["max_c"], (bat["capacity"] - soc_hint) / bat["eta_c"])

    half_gap = crit_gap + 0.5 * (gap - crit_gap)
    return [
        0.0,
        -min(can_give, crit_gap),
        -min(can_give, half_gap),
        -min(can_give, gap),
        min(can_take, surplus),
    ]


def build_window_qubo(
    gen: List[float],
    demand: List[Dict[str, float]],
    soc_start: float,
    bat: Dict[str, float],
    P: Dict[str, float],
    levels: List[List[float]],
    end_value: Callable[[float], float] = lambda soc: 0.0,
) -> Tuple[QuadraticProgram, Dict]:
    """
    gen / demand hold the hours of this window (1 or 2 hours), levels[h] the
    moves allowed in hour h (same count for every hour).

    end_value(soc) is what the energy left in the battery is worth to the rest
    of the day. With one-hot variables any function of (move in hour 0,
    move in hour 1) is just sum f(i, j) * z0_i * z1_j, so the end-of-window
    battery value and the soc limits are both exact quadratic terms.
    """
    W = len(gen)
    if W not in (1, 2):
        raise ValueError("window must be 1 or 2 hours")
    K = len(levels[0])
    cap = bat["capacity"]
    names = [[f"z_{h}_{k}" for k in range(K)] for h in range(W)]

    # hourly cost and battery change for every move
    cost = [[0.0] * K for _ in range(W)]
    delta = [[0.0] * K for _ in range(W)]
    for h in range(W):
        for k, lv in enumerate(levels[h]):
            res = hour_dispatch(gen[h], lv, demand[h], P)
            cost[h][k] = res["cost"]
            delta[h][k] = soc_change(res["charge"] - res["discharge"], bat["eta_c"], bat["eta_d"])

    def bad_soc(x):
        return x < -1e-9 or x > cap + 1e-9

    # combined end-of-window term and feasibility for each combination of moves
    combos = [(i,) for i in range(K)] if W == 1 else [(i, j) for i in range(K) for j in range(K)]
    pair_term, pair_bad = {}, {}
    for c in combos:
        soc = soc_start
        bad = False
        for h, k in enumerate(c):
            soc += delta[h][k]
            bad = bad or bad_soc(soc)
        pair_term[c] = -end_value(min(max(soc, 0.0), cap))
        pair_bad[c] = bad

    # shift so every pair term is >= 0, otherwise picking two moves in one
    # hour would "collect" the battery value twice and beat the one-hot penalty
    base = min(pair_term.values())
    pair_term = {c: v - base for c, v in pair_term.items()}

    # penalty has to beat any possible gain from breaking a rule
    spread = sum(max(row) - min(row) for row in cost)
    spread += max(pair_term.values())
    A = 2.0 * spread + 10.0

    linear: Dict[str, float] = {}
    quadratic: Dict[Tuple[str, str], float] = {}
    constant = base

    def add_lin(v, c):
        linear[v] = linear.get(v, 0.0) + c

    def add_quad(u, v, c):
        key = (u, v) if u < v else (v, u)
        quadratic[key] = quadratic.get(key, 0.0) + c

    for h in range(W):
        # A * (sum_k z - 1)^2  ->  -A*z_k  +  2A*z_i*z_j  +  A
        constant += A
        for k in range(K):
            add_lin(names[h][k], cost[h][k] - A)
            for j in range(k + 1, K):
                add_quad(names[h][k], names[h][j], 2.0 * A)

    for c in combos:
        extra = pair_term[c] + (A if pair_bad[c] else 0.0)
        if W == 1:
            add_lin(names[0][c[0]], extra)
        else:
            add_quad(names[0][c[0]], names[1][c[1]], extra)

    qp = QuadraticProgram(name="microgrid_window")
    for row in names:
        for v in row:
            qp.binary_var(name=v)

    # scale so the biggest coefficient is ~1, QAOA angles behave better
    scale = max([abs(c) for c in linear.values()] + [abs(c) for c in quadratic.values()] + [1.0])
    qp.minimize(
        linear={k: v / scale for k, v in linear.items()},
        quadratic={k: v / scale for k, v in quadratic.items()},
        constant=constant / scale,
    )

    meta = {"names": names, "levels": levels, "scale": scale, "penalty": A}
    return qp, meta


def decode_levels(x, meta) -> Tuple[List[float], bool]:
    """Turn a bitstring back into one battery level per hour."""
    names, levels = meta["names"], meta["levels"]
    flat = [v for row in names for v in row]
    bits = dict(zip(flat, x))

    chosen, valid = [], True
    for row in names:
        picked = [k for k, v in enumerate(row) if round(bits[v]) == 1]
        if len(picked) == 1:
            chosen.append(levels[len(chosen)][picked[0]])
        else:
            chosen.append(0.0)  # broken one-hot -> stay idle
            valid = False
    return chosen, valid
