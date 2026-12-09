# Weather-Based Energy Prediction and Microgrid Management System

Predicts tomorrow's solar and wind generation from weather data, then decides
hour by hour how that energy (plus a battery) is shared between a hospital,
a school and 100 homes. The schedule is solved three ways: a classical MILP,
a quantum-inspired swarm optimizer (QPSO) and a gate-based quantum algorithm
(QAOA) running on the Qiskit simulator.

```
Open-Meteo API -> merged.csv -> Random Forest (solar, wind) -> 24h forecast
                                                                   |
               battery + priority loads (hospital > school > homes)
                                                                   v
                      MILP (exact)  |  QPSO (quantum-inspired)  |  QAOA (quantum)
                                                                   v
                                    24h energy plan + comparison
```

## Phases

| Phase | What | Files |
|------|------|-------|
| 1 | Weather data + Random Forest forecast of solar and wind | `weather_forecast.py`, `main.py` |
| 2 | Microgrid optimization: MILP baseline + QPSO | `optimization/microgrid_model.py`, `optimization/solve_microgrid.py`, `optimization/qpso.py`, `optimization/solve_microgrid_qpso.py`, `simulation/run_microgrid.py`, `simulation/run_qpso.py` |
| 3 | QUBO + QAOA on Qiskit Aer, benchmarked against phase 2 | `optimization/qubo.py`, `optimization/solve_qaoa.py`, `optimization/solve_microgrid_qaoa.py`, `simulation/run_quantum_comparison.py` |

## Project structure

```
data/
  merged.csv               historical + latest weather (training data)
  realtime.csv             last API pull
  inputs_defaults.json     loads, battery, penalties, grid prices
main.py                    phase 1: train models, write forecast JSON files
weather_forecast.py        phase 1: fetch tomorrow's weather (needs internet)
solar_energy_forecast.json / wind_energy_forecast.json   phase 1 output
optimization/
  microgrid_model.py       MILP model (PuLP)
  solve_microgrid.py       solves it with CBC
  dispatch.py              hourly priority dispatch shared by QPSO/QAOA
  qpso.py                  QPSO algorithm
  solve_microgrid_qpso.py  QPSO applied to the 24h battery schedule
  qubo.py                  QUBO built per 2-hour window
  solve_qaoa.py            QAOA (Aer sampler) + exact check
  solve_microgrid_qaoa.py  rolling-horizon QAOA schedule + comparison
  model.py, solve_milp.py  grid-connected variant (buy/sell allowed)
simulation/                runnable scripts, results go to outputs/
docs/                      phase 2 and phase 3 reports (.docx)
```

## Setup

Python 3.10 - 3.13 (3.13 tested on Windows 11).

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux / macOS
pip install -r requirements.txt
```

Versions are pinned on purpose: `qiskit-algorithms 0.3.1` needs Qiskit 1.x and
the V1 Aer sampler. On Windows with Smart App Control turned on, some newer
wheels (pandas 3, PuLP 4, Qiskit 2) are blocked, the pinned ones load fine.

## How to run

```bash
# phase 1 - forecast
python weather_forecast.py      # optional, pulls tomorrow's weather into data/
python main.py                  # trains the models, writes the forecast JSON files

# phase 2 - optimization
python simulation/run_microgrid.py           # MILP schedule (baseline)
python simulation/run_qpso.py                # QPSO vs MILP, convergence plot

# phase 3 - quantum
python simulation/run_quantum_comparison.py  # MILP vs QPSO vs QAOA (~1-2 min)
```

Every script also works as a module, e.g. `python -m simulation.run_qpso`.
CSV schedules and PNG charts are written to `outputs/`.

## Optimization model

Every hour `t`:

```
generation + discharge = charge + hospital + school + homes + curtailment
soc[t+1] = soc[t] + 0.975 * charge - discharge / 0.975
0 <= soc <= 20 kWh,  charge, discharge <= 5 kW,  no charge and discharge together (binary)
```

Objective (minimised):

| Term | Weight |
|------|--------|
| Hospital unmet load | 1000 |
| School unmet load | 100 |
| Homes unmet load | 10 |
| Curtailment | 1 |
| Battery cycling | 0.1 |

All weights live in `data/inputs_defaults.json`.

**QPSO** (Sun et al. 2004; Paul et al., *Sci. Rep.* 15:5843, 2025) searches the
24 battery set-points directly. Each particle moves to
`x = p ± β·|mbest − x|·ln(1/u)` with `p = φ·pbest + (1−φ)·gbest`; 50 particles,
β going from 1.5 down to 0.5, constraint violations handled with penalties.

**QAOA** works on 2-hour windows. Each hour has 5 candidate battery moves
(one-hot, 10 qubits per window). Hourly costs are linear terms; the one-hot
rule, battery limits and the value of energy kept for later are quadratic
terms. QAOA (3 layers, COBYLA, 2048 shots) runs on the Aer simulator and every
window is also solved exactly to check the answer.

## Sample result (forecast for 2025-09-21)

| Method | Penalty | Hospital unmet | School unmet | Homes unmet | Time |
|--------|--------:|------:|------:|------:|-----:|
| MILP | 146.88 | 0 | 0 | 14.33 kWh | 0.05 s |
| QPSO | 147.05 | 0 | 0 | 14.34 kWh | ~1.5 s |
| QAOA | 146.88 | 0 | 0 | 14.33 kWh | ~60 s |

## Data notes

- Real generation logs are not available, so training targets are synthetic:
  solar from cloud cover and temperature during 6 AM - 6 PM, wind from wind speed cubed.
- `data/weather_last_year_data .csv` is the older dataset used in the notebook.
