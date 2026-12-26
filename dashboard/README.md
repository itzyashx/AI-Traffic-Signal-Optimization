# TrafficMARL Digital Twin — Project SoAI-197

Interactive, zero-dependency **smart-city adaptive traffic signal simulator & digital twin** built directly from the architecture, dataset structure, and safety constraints of **Project SoAI-197** (*Multi-Agent Deep Reinforcement Learning for Adaptive Traffic Signal Optimization Using Computer Vision*).

## Key Features

- **Dataset-Driven Traffic Flow (`Traffic.csv` compatible)**
  - Comes preloaded with a **2,976-row calibrated profile** matching the exact verified empirical counts & means in `Result_Analysis_MARL_Traffic.html` (`low`: 304, `normal`: 1,669, `high`: 321, `heavy`: 682; `Date < 24` Train vs `Date >= 24` Unseen EVAL).
  - **Load your own `Traffic.csv`** via the **📂 Load Traffic.csv** button or by dragging and dropping the CSV file anywhere onto the dashboard window.
  - 24-hour stacked demand chart scrubber to jump to any day, hour, or congestion regime (`low` / `normal` / `high` / `heavy`).

- **Explicit Vehicle Weightage (PCU Scores)**
  - Every vehicle on the road displays an upright, color-coded **weightage badge** right over it:
    - **Bike / Motorcycle** — default `0.5`
    - **Car / Sedan** — default `1.0`
    - **Truck / Freight** — default `2.5`
    - **Transit Bus (Priority)** — default `3.0`
    - **Emergency / Other** — default `5.0`
  - Edit any weightage live in the left panel and watch active road PCU weight, approach pressure pills (`NS W:...` / `EW W:...`), and adaptive signal switching respond immediately.

- **6 Signal Controllers & Exact Safety Layer**
  - Enforces the exact SoAI-197 timing rules: **5 s** decision interval, **10 s** minimum green, **3 s** yellow clearance, **2 s** all-red clearance.
  - Switch live between **MAPPO (Vision — Proposed)**, **MAPPO (Oracle)**, **IPPO (Vision)**, **Max-Pressure**, **Fixed-Time (30 s)**, and **Always Switch (10 s)**.
  - Click **⚡ Compare All 6** to run a deterministic **paired benchmark** on the active `Traffic.csv` interval with your custom vehicle weightages.

- **High-Level Frontend Graphics & YOLOv8s Vision Overlay**
  - 60 FPS HiDPI Canvas 2D digital twin with textured asphalt, zebra crosswalks, lane arrows, architectural rooftops, canopy trees, dynamic Day/Night streetlamps and vehicle headlight cones.
  - **YOLOv8s Detection Boxes** showing per-class confidence and dashed red `MISS` boxes when stochastic recall dropout occurs (adjustable per-class recall sliders in the right panel).
  - **1-Hop MAPPO Coordination Fiber Links** pulsing between `J1 ↔ J2 ↔ J4 ↔ J3`.
  - **Live Scenario Triggers**: Dispatch **Emergency Ambulances**, **Priority Bus Convoys**, or a **Rush Surge**.
  - **Export Telemetry CSV** for analysis and reporting.

## Quick Start

### Option 1: Double-Click (Zero Setup)
Open `traffic_marl_app/index.html` directly in Chrome, Edge, or Firefox. It works 100% offline with no installs or build step.

### Option 2: Local Python Launcher
```powershell
python traffic_marl_app/run_dashboard.py
```
Starts a quiet local HTTP server at `http://127.0.0.1:8765/index.html` and opens your browser automatically.

## Keyboard Shortcuts
- `Space` — Play / Pause simulation
- `B` — Run Paired 6-Controller Benchmark
- `E` — Dispatch Emergency Ambulance
- `←` / `→` — Step to Previous / Next 15-min dataset interval
