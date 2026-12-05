# Agricultural Robot Simulation and Sensor Analysis

A Python simulation of a mobile robot surveying a synthetic agricultural field. It combines robot motion, simulated sensor readings, waypoint navigation, perspective rendering, and data logging for offline analysis.

## Features

- Synthetic terrain, soil moisture map and obstacles.
- Simulated noisy GPS, IMU and wheel odometry; ray-based LiDAR range readings.
- Manual movement and automated waypoint tracking.
- Pygame visualization with a projected terrain grid and LiDAR rays.
- CSV logging of pose, sensor readings and environmental measurements.
- PDF report generation and plots for terrain and moisture analysis.

## Files

| File | Purpose |
| --- | --- |
| `main.py` | Environment, robot, sensors, visualization and logging |
| `Agrobot data visualization.py` | Generate a PDF report from a CSV log |
| `moisture_height_graphs.py` | Plot terrain and moisture maps |
| `agrobot_log.csv` | Example simulation log |
| `agrobot_report.pdf` | Existing example analysis report |

## Setup

Use Python 3 and a virtual environment. Run these commands from the repository root. A graphical desktop is needed for interactive examples. Dependency versions are not pinned or runtime-validated yet:

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Run the simulation

```bash
python main.py
```

| Key | Action |
| --- | --- |
| W / S | Move forward / backward |
| Q / E | Rotate |
| T | Toggle waypoint navigation |
| L | Toggle logging |
| + / - | Adjust maximum speed |
| A / D, Z / X | Adjust camera orientation |
| Esc | Exit |

S also triggers log export in the current implementation. Arrow keys control both camera and robot when manual navigation is active. If logging is active on exit, the CSV is saved automatically. Export can overwrite the existing example log; keep a copy if needed.

## Analyze the data

From the repository directory:

```bash
python "Agrobot data visualization.py"
python moisture_height_graphs.py
```

The first command reads `agrobot_log.csv` and writes `agrobot_report.pdf`. The second displays terrain and moisture plots.

## Simulation configuration

The default field is 60 units wide with a grid resolution of 1. The LiDAR model uses a 12-unit maximum range and 5-degree angular spacing (72 samples per scan). The main loop targets 60 frames per second; this is a configured target, not a measured performance result.

The report generator reads the CSV in the working directory and overwrites `agrobot_report.pdf`. Back up both example files before generating new results. The plots compare simulated pose and IMU yaw, terrain height and moisture, and minimum LiDAR range. The existing speed/odometry plot mixes estimated speed with cumulative distance; it should not be interpreted as a comparison of equivalent quantities.

## Scope and limitations

This repository is a software simulation, not a physical robot deployment. Sensor readings and environmental values are synthetic. Waypoint tracking uses a simple steering and speed law; the code here does not implement a full EKF, PID controller, or coverage planner. The robot model abstracts locomotion rather than simulating individual legs. The existing report is an example output, not a hardware validation result.
