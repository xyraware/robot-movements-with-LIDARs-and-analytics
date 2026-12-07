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

CI uses Python 3.11 on Linux. Run these commands from the repository root. Interactive examples require a graphical desktop.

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

F5 exports the log to `outputs/agrobot_log.csv`. Arrow keys adjust the camera. Active logging also saves on exit.

## Analyze the data

From the repository directory:

```bash
python "Agrobot data visualization.py"
python moisture_height_graphs.py
```

The first command reads `agrobot_log.csv` and writes `outputs/agrobot_report.pdf`. The second displays terrain and moisture plots.

## Simulation configuration

The default field is 60 units wide with a grid resolution of 1. The LiDAR model uses a 12-unit maximum range and 5-degree angular spacing (72 samples per scan). The main loop targets 60 frames per second; this is a configured target, not a measured performance result.

To analyze a newly exported session, run `python "Agrobot data visualization.py" --input outputs/agrobot_log.csv`. The report plots estimated planar speed in m/s and cumulative odometry in m on separate pages. It also compares simulated pose and IMU yaw and shows minimum LiDAR range.

## Scope and limitations

This repository is a software simulation, not a physical robot deployment. Sensor readings and environmental values are synthetic. Waypoint tracking uses a simple steering and speed law; the code here does not implement a full EKF, PID controller, or coverage planner. The robot model abstracts locomotion rather than simulating individual legs. The existing report is an example output, not a hardware validation result.

## Verification

Run `python -m unittest discover -v` from the repository root. The GitHub Actions workflow also generates a demonstration under `outputs/` and attaches it to the run.
