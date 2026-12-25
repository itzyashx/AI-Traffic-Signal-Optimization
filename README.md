# Multi-Agent Traffic Signal Optimization (stage 1: digital twin and baselines)

## Setup (Windows, Python 3.11)
    py -3.11 -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt

## Run (from the project root)
    python -m pytest -q
    python main.py evaluate
    python main.py gui --scenario uneven --controller rule_based

Opening simulation/sumo_config.sumocfg directly shows SUMO's default signal programs,
not this project's controllers. Settings live in config.json.

## Status
| Part | State |
|---|---|
| Four-intersection SUMO network, demand, TraCI | Implemented, tested |
| Fixed-time and rule-based control, safety layer | Implemented, tested |
| Computer vision, PPO, MAPPO, dashboard | Pending |
| Road blockage and noisy-observation scenarios | Pending |

Tested on Linux with Python 3.12. Windows, Python 3.11 and the GUI are not yet tested.

## Method notes
- Network: 2x2 grid, 300 m links, 200 m approaches, 2 lanes, 13.89 m/s.
- Demand: seeded Poisson arrivals, 60% straight; controllers share identical route files.
- Signals: two green phases, permissive left turns, 3 s yellow, 2 s all-red, 10-60 s green.
- Queues are SUMO ground truth, not camera estimates.
- Trip averages include unfinished trips (truncated at 900 s); no warm-up period is removed.
- p-values are paired t-tests over 5 seeds, uncorrected for multiple comparisons.
  Treat them as indicative.
- Demand levels are assumed values, not calibrated to a real road.
