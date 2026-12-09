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
  realtime.csv             tomorrow's forecast from the last API pull
  inputs_defaults.json     loads, battery, penalties, grid prices
main.py                    phase 1: train models, write forecast JSON files
weather_forecast.py        phase 1: live Open-Meteo pull, 30 days history + tomorrow
solar_energy_forecast.json / wind_energy_forecast.json   phase 1 output
optimization/
  microgrid_model.py       MILP model (PuLP)
  solve_microgrid.py       solves it with CBC
  dispatch.py              hourly priority dispatch shared by QPSO/QAOA
  qpso.py                  QPSO algorithm
  solve_microgrid_qpso.py  QPSO applied to the 24h battery schedule
  rule_based.py            no-planning baseline (charge surplus, discharge shortfall)
  qubo.py                  QUBO built per 2-hour window
  solve_qaoa.py            QAOA (Aer sampler) + exact check
  solve_microgrid_qaoa.py  rolling-horizon QAOA schedule + comparison
  model.py, solve_milp.py  grid-connected variant (buy/sell allowed)
simulation/                runnable scripts, results go to outputs/
jupyter-notebook/
  phase2_microgrid_optimization.ipynb   all of phase 2 in one notebook
docs/                      phase 2/3 reports, phase 2 team guide (.docx), images/
```

## Setup

Python 3.10 - 3.13 (3.13 tested on Windows 11). Python 3.14 is too new for the
pinned packages; on Windows use `py -3.13` to create the venv.

```bash
py -3.13 -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux / macOS
pip install -r requirements.txt
python -m ipykernel install --user --name microgrid-venv --display-name "Python (microgrid .venv)"
```

The last line registers the venv as a Jupyter kernel. The notebooks use it, so
pick **Python (microgrid .venv)** if VS Code or Jupyter asks for a kernel.

Versions are pinned on purpose: `qiskit-algorithms 0.3.1` needs Qiskit 1.x and
the V1 Aer sampler. On Windows with Smart App Control turned on, some newer
wheels (pandas 3, PuLP 4, Qiskit 2) are blocked, the pinned ones load fine.

## How to run

```bash
# phase 1 - forecast
python weather_forecast.py      # live weather (add --past-days 60 for more history)
python main.py                  # trains the models, writes the forecast JSON files

# phase 2 - optimization
python simulation/run_microgrid.py           # MILP schedule (baseline)
python simulation/run_qpso.py                # QPSO vs MILP vs rule-based, convergence plot
python simulation/run_qpso.py --wear 0.5     # same with non-linear battery wear

# phase 3 - quantum
python simulation/run_quantum_comparison.py  # MILP vs QPSO vs QAOA (~2 min)
```

Or run all of phase 2 in the notebook (live data, diagrams and charts),
with the **Python (microgrid .venv)** kernel:

```bash
python -m notebook jupyter-notebook/phase2_microgrid_optimization.ipynb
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
Three independent swarms are run and the best plan is kept (`--runs`).

**QAOA** works on 2-hour windows. Each hour has 5 candidate battery moves
(one-hot, 10 qubits per window). All 25 move pairs are simulated with the
real battery limits and their cost, minus the value of the energy left over,
goes on the pair terms; the reserve for later hours is worked out backwards
from the end of the day. QAOA (p = 2, 3 restarts, COBYLA, 2048 shots) runs on
the Aer simulator and every window is also solved exactly to check the answer.

## Sample result (live Open-Meteo forecast for 2026-12-11)

Generation 110.4 kWh (solar 23.0 + wind 87.4), demand 103.9 kWh.

| Method | Penalty | Hospital unmet | School unmet | Homes unmet | Time |
|--------|--------:|------:|------:|------:|-----:|
| MILP | 140.96 | 0 | 0 | 11.27 kWh | 0.04 s |
| QPSO | 140.96 | 0 | 0 | 11.27 kWh | ~3 s |
| QAOA | 140.96 | 0 | 0 | 11.27 kWh | ~70-90 s |

A rule-based controller with no planning scores 1004.96 and cuts the hospital
and school, so optimization lowers the penalty by 86%.

With non-linear battery wear (`P_wear` 0.5 x power^2, which the MILP can't
model directly) the MILP plan scores 230.27 and the QPSO plan 222.35, 3.4% lower.

QAOA matched the exact window optimum in 12/12 windows. Results change with
each day's weather.

## Data notes

- Weather is real (Open-Meteo). Real generation logs are not available, so the
  training targets are computed from it: solar from irradiance x 30 m2 x 18 %
  (hot-panel derate, zero outside 6 AM - 6 PM), wind from wind speed cubed.
  That is why R2 is close to 1.
- `data/weather_last_year_data .csv` is the older dataset used in the notebook.
