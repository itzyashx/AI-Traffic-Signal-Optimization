# Multi-Agent Traffic Signal Optimization — Project SoAI-197

Galgotias University · School of Computer Science & Engineering  
Team: **Yash Raj** & **Abhishek Pal** · Guide: **Mr. Rishabh**

This repository combines:
1. **Stage 1 — Headless SUMO/TraCI Digital Twin & Baselines** (`simulation/`, `controllers/`, `experiments/`, `results/`)
2. **Interactive Web Digital Twin Dashboard** (`dashboard/`) — zero-dependency 60 FPS frontend featuring `Traffic.csv` replay, customizable PCU vehicle weightages, **1-Arm Priority Batch Queue**, `YOLOv8s` recall simulation, emergency preemption, and XAI inspection.

---

## Repository Structure
```text
AI-Traffic-Signal-Optimization-/
├── controllers/          # SUMO fixed-time, rule-based & safety layer
├── evaluation/           # Runnable confusion matrix, accuracy & summary graph generator
│   └── confusion_matrix.py
├── experiments/          # 5-seed paired evaluation & t-test scripts
├── results/              # Verified Stage 1 CSV reports, confusion matrix SVGs & PNG plots
├── simulation/           # SUMO 2×2 grid, TraCI environment & traffic generator
├── tests/                # Core pytest unit tests
├── dashboard/            # Interactive web digital twin (zero dependencies)
│   ├── index.html        # Main dashboard layout, modals, tooltips & XAI drawer
│   ├── styles.css        # Dark / Daylight glassmorphic ITS theme
│   ├── dataset.js        # Calibrated 2,976-row Traffic.csv profile + CSV uploader
│   ├── simulation.js     # 2×2 traffic physics, PCU weightage, Priority Batch Queue & 6 controllers
│   ├── renderer.js       # 60 FPS HiDPI Canvas 2D smart-city renderer & YOLO overlays
│   ├── charts.js         # 24h demand curve, live sparkline, arm load & benchmark charts
│   ├── app.js            # UI controls, click-to-inspect XAI drawer & decision log
│   └── run_dashboard.py  # Local Python HTTP launcher
├── config.json
├── main.py
└── requirements.txt
```

---

## Quick Start — Interactive Web Dashboard (`dashboard/`)

No extra packages or build step required.

- **Option 1 (Direct):** Open `dashboard/index.html` directly in Chrome, Edge, or Firefox.
- **Option 2 (Local Server):**
  ```powershell
  python dashboard/run_dashboard.py
  ```
  Opens `http://127.0.0.1:8765/index.html` automatically.

### Dashboard Highlights
- **Dataset-Driven Traffic Flow:** Preloaded calibrated `Traffic.csv` profile (`2,976` 15-min intervals; `Date < 24` Train / `Date >= 24` EVAL) + **drag-and-drop upload** for your own `Traffic.csv`.
- **Vehicle Weightage (PCU Scores):** Editable weightage badges displayed directly on every vehicle (**Bike `0.5`**, **Car `1.0`**, **Truck `2.5`**, **Bus `3.0`**, **Emergency `5.0`**).
- **1-Arm Priority Batch Queue (Default) & 2-Phase `NS/EW` Toggle:** Scores waiting approaches (`N / E / S / W`) by weighted traffic, clears **one green arm at a time** through the batch with `3 s` yellow + `2 s` all-red clearances, then creates the next batch from live traffic.
- **`YOLOv8s` Perception Noise Overlay:** Per-class recall sliders with bounding boxes and dashed red `MISS` boxes for dropped detections.
- **XAI & Demo Tools:** Click any junction (`J1`–`J4`) for live batch score breakdown & manual arm advance; hover any vehicle for live telemetry; trigger Emergency Ambulances, Bus Convoys, or Rush Surge; run **Compare All 6** paired benchmark and export CSV telemetry.

---

## Quick Start — Confusion Matrix, Accuracy & Graphs (`evaluation/`)

Anyone can run [evaluation/confusion_matrix.py](evaluation/confusion_matrix.py) with **zero extra installs** (automatically emits high-DPI `.png` too if `matplotlib` is installed):

```powershell
# 1. Zero-setup simulated recall audit + real Stage 1 SUMO summary graph
python evaluation/confusion_matrix.py

# 2. Real Traffic.csv regime classifier (Train Date<24 / Test Date>=24)
python evaluation/confusion_matrix.py --mode traffic-csv --csv Traffic.csv

# 3. Real YOLOv8s evaluation on COCO val2017 (requires: pip install ultralytics)
python evaluation/confusion_matrix.py --mode yolo --images val2017 --labels labels/val2017
```

Prints the full **5×5 Confusion Matrix, Accuracy, Precision, Recall, and F1-Score** in the terminal and saves:
- `results/graphs/cm_counts.svg` & `results/graphs/cm_normalised.svg`
- `results/graphs/rule_vs_fixed_summary.svg` *(plotted from real Stage 1 SUMO `results/reports/rule_vs_fixed.csv`)*
- `results/csv/vision_metrics.json` & `results/csv/vision_classification_report.csv`

![Confusion Matrix Normalised](results/graphs/cm_normalised.svg)
![Stage 1 SUMO Rule-Based vs Fixed-Time Improvement](results/graphs/rule_vs_fixed_summary.svg)

---

## Quick Start — Stage 1 SUMO/TraCI Baselines

### Setup (Windows, Python 3.11)
```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### Run (from the project root)
```powershell
python -m pytest -q
python main.py evaluate
python main.py gui --scenario uneven --controller rule_based
```

Opening `simulation/sumo_config.sumocfg` directly shows SUMO's default signal programs, not this project's controllers. Settings live in `config.json`.

---

## Status

| Part | State |
|---|---|
| Four-intersection SUMO network, demand, TraCI (`simulation/`) | Implemented, tested |
| Fixed-time and rule-based control, safety layer (`controllers/`) | Implemented, tested |
| Interactive web digital twin, `Traffic.csv` replay, PCU weightage & Priority Batch (`dashboard/`) | Implemented |
| `YOLOv8s` recall dropout & noisy-observation visualization (`dashboard/`) | Implemented |
| Full PyTorch `PPO` / `MAPPO` training & live COCO `val2017` audit | Colab notebook (`Traffic_MARL_Colab_dataset.ipynb`) |

## Method Notes
- **Stage 1 SUMO (`simulation/`, `controllers/`):** 2×2 grid, 300 m links, 200 m approaches, 2 lanes, 13.89 m/s. Seeded Poisson arrivals (60% straight); 2 green phases, permissive left turns, 3 s yellow, 2 s all-red, 10–60 s green. Queues are SUMO ground truth; p-values are paired t-tests over 5 seeds (`results/reports/rule_vs_fixed.csv`). Demand levels are assumed synthetic values.
- **Web Dashboard (`dashboard/`):** Interactive browser digital twin calibrated to empirical `Traffic.csv` statistics (`2,976` rows) with heuristic adaptive policies and stochastic recall simulation for live demonstration and exploration.
