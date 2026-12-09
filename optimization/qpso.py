"""
Quantum-behaved Particle Swarm Optimization (QPSO).

Follows Sun et al. (2004) as used in Paul et al., Sci. Rep. 15:5843 (2025):

    phi   = c1*r1 / (c1*r1 + c2*r2)
    p     = phi * pbest + (1 - phi) * gbest           (local attractor)
    mbest = mean of all personal bests
    x     = p +/- beta * |mbest - x| * ln(1/u)        (sign picked at random)

There is no velocity term, the only tuning knob is beta (contraction-expansion).
"""
from typing import Callable, Dict, Any

import numpy as np


def qpso(
    fitness: Callable[[np.ndarray], np.ndarray],
    lower: np.ndarray,
    upper: np.ndarray,
    n_particles: int = 50,
    max_iter: int = 500,
    beta_start: float = 1.5,
    beta_end: float = 0.5,
    tol: float = 1e-6,
    patience: int = 60,
    seed: int = 42,
    init: np.ndarray = None,
) -> Dict[str, Any]:
    """
    fitness takes a (n_particles, dim) array and returns one score per row
    (lower is better). Stops at max_iter, or once gbest improved by less than
    tol for `patience` iterations in a row (second half of the run only).
    """
    rng = np.random.default_rng(seed)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    dim = lower.size

    x = lower + rng.random((n_particles, dim)) * (upper - lower)
    if init is not None:
        # seed a few particles with known guesses, the rest stay random
        init = np.atleast_2d(init)
        x[: len(init)] = np.clip(init, lower, upper)

    pbest = x.copy()
    pbest_fit = fitness(x)
    g = int(np.argmin(pbest_fit))
    gbest, gbest_fit = pbest[g].copy(), float(pbest_fit[g])

    history = [gbest_fit]
    stale = 0

    for it in range(max_iter):
        # beta shrinks linearly: wide search early, fine tuning later
        beta = beta_start - (beta_start - beta_end) * it / max(1, max_iter - 1)
        mbest = pbest.mean(axis=0)

        r1 = rng.random((n_particles, dim))
        r2 = rng.random((n_particles, dim))
        phi = r1 / (r1 + r2 + 1e-12)  # c1 = c2 = 1
        attractor = phi * pbest + (1.0 - phi) * gbest

        u = rng.random((n_particles, dim))
        u = np.clip(u, 1e-12, 1.0)
        step = beta * np.abs(mbest - x) * np.log(1.0 / u)
        sign = np.where(rng.random((n_particles, dim)) < 0.5, 1.0, -1.0)
        x = np.clip(attractor + sign * step, lower, upper)

        fit = fitness(x)
        better = fit < pbest_fit
        pbest[better] = x[better]
        pbest_fit[better] = fit[better]

        g = int(np.argmin(pbest_fit))
        if pbest_fit[g] < gbest_fit - tol:
            stale = 0
        else:
            stale += 1
        if pbest_fit[g] < gbest_fit:
            gbest, gbest_fit = pbest[g].copy(), float(pbest_fit[g])

        history.append(gbest_fit)
        # only allow the early stop once beta has come down a fair bit,
        # early on the swarm is still exploring and can sit flat for a while
        if stale >= patience and it >= max_iter // 2:
            break

    return {"x": gbest, "fitness": gbest_fit, "history": history, "iterations": len(history) - 1}
