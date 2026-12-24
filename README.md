# HR-C: Mapless Obstacle Avoidance for Autonomous Sailboats

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.7%2B-3776AB.svg)](environment.yml)
[![Simulator](https://img.shields.io/badge/Simulator-ROS_Noetic_%2B_Gazebo_11-orange.svg)](https://github.com/medialab-fboat/Yara_OVE)
[![RL](https://img.shields.io/badge/RL-Stable--Baselines3_PPO-brightgreen.svg)](environment.yml)
[![Manuscript](https://img.shields.io/badge/Ocean_Engineering-Submitted-purple.svg)](#citation)

Official code, pretrained policies, and benchmark telemetry for the manuscript:

> **Mapless obstacle avoidance for autonomous sailboats with a planner-guided reinforcement learning controller and potential-field features**  
> André P. D. Araújo, Vishali Mankina, Raphael Guerra, Diego N. Brandão, Cosimo Distante, Marco Leo, Philippe Preux, Luiz M. G. Gonçalves, and Esteban Walter Gonzalez Clua  
> *Ocean Engineering* (submitted, under review, 2026)

---

## Overview

Autonomous sailboats on long-endurance marine monitoring missions frequently encounter obstacles absent from nautical charts, whereas classical path planners assume a complete obstacle map. **HR-C** (Hierarchical Reinforcement Control) decouples global guidance from reactive obstacle avoidance and low-level sail/rudder/motor control through a fixed target-point interface:

1. **Global Planner (Obstacle-Free A\*):** Computes coarse intermediate waypoints on an obstacle-free grid without requiring a prior obstacle map.
2. **Local Potential-Field Guidance (LiDAR APF):** Combines attractive waypoint forces, repulsive obstacle forces computed directly from onboard 2D LiDAR scans (`/eboat/laser/scan`), and ocean-current vectors to rotate the guidance bearing in real time.
3. **Low-Level RL Controller (PPO + Pluggable Sail Module):** A Proximal Policy Optimization (PPO) policy (Actor 64×64, Critic 64×64) trained with a 4-stage wind curriculum (3–9 knots) and random ocean currents (up to 1 knot) outputs continuous rudder, boom, and motor commands. Three sail-control variants are evaluated:
   - **Implicit HR-C (`v3`):** PPO controls rudder, boom, and motor jointly.
   - **Fuzzy HR-C (`v4`):** PPO controls rudder and motor; a fuzzy logic module sets the boom angle from apparent wind.
   - **Polynomial HR-C (`v5`):** PPO controls rudder and motor; a fitted polynomial law sets the boom angle smoothly.

<p align="center">
  <img src="docs/images/guidance_forces.png" alt="APF guidance forces and sailboat trajectory" width="85%"/>
  <br/>
  <em>Resultant guidance force combining attractive waypoint force, LiDAR-driven repulsive obstacle force, and ocean current field.</em>
</p>

---

## Key Results

### Multi-Vessel Race Benchmark (9 Archived Runs)

Summary statistics computed directly from the 9 archived multi-vessel race runs in [`data/race_runs/`](data/race_runs/) (8 static obstacles, 6 moving vessels, 5-knot tailwind, 100 m course):

| Controller | Runs ($n$) | Mean Steps | Mean Final Dist. (m) | Mean Surge (m/s) | Mean Collisions |
|------------|------------|------------|----------------------|------------------|-----------------|
| **A\*+PID** | 9 | 74.7 | 36.9 | 1.07 | 8.00 |
| **ACO+PID** | 9 | 81.9 | 54.7 | 1.01 | 4.33 |
| **Implicit HR-C (`v3`)** | 9 | 57.9 | 22.1 | 1.15 | 0.22 |
| **Fuzzy HR-C (`v4`)** | 9 | **45.4** | **21.2** | **1.34** | **0.11** |
| **Polynomial HR-C (`v5`)** | 9 | 59.8 | 31.2 | 0.93 | 0.22 |
| **A\*(RP)+PID** *(20260425 runs)* | 4 | 39.8 | 42.3 | 1.68 | 2.75 |
| **A\*+PID (no-RP)** *(20260506 runs)* | 2 | 151.0 | 65.6 | 0.63 | 24.00 |

### Results Gallery

<table>
  <tr>
    <td width="50%" align="center">
      <img src="docs/images/unknown_obstacle_trajectories.png" alt="Unknown obstacle avoidance"/>
      <br/><sub><b>Unmapped obstacle avoidance:</b> A*+PID stalls at x = 48 m; ACO+PID overshoots; HR-C smoothly clears the unmapped obstacle in 56 steps.</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/images/moving_vessels_trajectories.png" alt="Moving vessels trajectories"/>
      <br/><sub><b>Dynamic obstacle field:</b> Trajectories through 8 static obstacles and 6 moving vessels.</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="docs/images/race_trajectories.png" alt="Simultaneous multi-vessel race"/>
      <br/><sub><b>Simultaneous race:</b> All controllers competing in the same Gazebo world with static and moving obstacles.</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/images/sail_ablation_traces.png" alt="Sail ablation traces"/>
      <br/><sub><b>Sail-module ablation:</b> Surge velocity, boom angle, rudder effort, and motor usage across Implicit, Fuzzy, and Polynomial HR-C.</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="docs/images/race_stats_mean_ci.png" alt="Race statistics mean and 95% CI"/>
      <br/><sub><b>Statistical summary (mean ± 95% CI):</b> Steps, final distance, mean surge, total rudder travel, reversals, and RMS rudder rate.</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/images/race_stats_boxplots.png" alt="Race statistics boxplots"/>
      <br/><sub><b>Distribution & significance:</b> Boxplots with Mann-Whitney U tests across all 9 archived race runs.</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="docs/images/method_comparison_radar.png" alt="Multi-metric radar chart"/>
      <br/><sub><b>Multi-metric profile:</b> Normalized comparison across speed, steps, path efficiency, sail usage, and obstacle clearance.</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/images/wind_direction_polar.png" alt="Wind direction polar robustness"/>
      <br/><sub><b>Wind-angle robustness:</b> Success rate across 8 wind bearings (0° headwind to 180° tailwind).</sub>
    </td>
  </tr>
</table>

Additional paper figures are stored in [`docs/images/`](docs/images/) (sail-only obstacle trajectories and metrics, open-water trajectories, wind-angle distribution, and moving-vessel metrics and clearance), and a detailed baseline comparison is available in [`docs/results_explanation.md`](docs/results_explanation.md).

---

## Repository Structure

```text
hrc-autonomous-sailboat/
├── LICENSE                        # Apache License 2.0 (with Yara OVE upstream notice)
├── CITATION.cff                   # Machine-readable citation metadata
├── README.md                      # This documentation
├── environment.yml                # Conda environment specification (fboat)
├── setup.py                       # Editable installation of the esailor_gym package
├── docs/
│   ├── results_explanation.md     # Static-obstacle and race benchmark notes
│   └── images/                    # Paper figures with descriptive names (PNG)
├── models/
│   ├── hrc_implicit_v3/best_model.zip     # Implicit HR-C (v3)
│   └── hrc_polynomial_v5/best_model.zip   # Polynomial HR-C (v5)
├── data/
│   ├── trajectories/              # Unknown-obstacle and moving-vessel telemetry
│   └── race_runs/                 # 9 archived multi-vessel race runs
├── esailor_gym/                   # Gymnasium / ROS-Gazebo environments
│   ├── envs/eboat_envs.py
│   └── envs/gazebo_ocean_eboat.py
├── controllers/
│   ├── hrc/                       # HR-C evaluation controllers
│   ├── baselines/                 # A*+PID and ACO+PID baselines
│   └── gazebo/                    # eBoat URDF, dynamic-vessel spawner, cleanup script
├── benchmarks/
│   ├── race.py                    # Simultaneous multi-controller race
│   └── race_solo.py               # Single-controller run in the race environment
└── analysis/                      # Plotting and polynomial sail fitting
```

---

## Pretrained Models

Two pretrained Stable-Baselines3 PPO checkpoints are included:

| Variant | Path | Size | Notes |
|---------|------|------|-------|
| **Implicit HR-C (`v3`)** | `models/hrc_implicit_v3/best_model.zip` | 150 KB | Actor 64×64, Critic 64×64; joint rudder/boom/motor control |
| **Polynomial HR-C (`v5`)** | `models/hrc_polynomial_v5/best_model.zip` | 148 KB | Actor 64×64, Critic 64×64; polynomial sail module |

> **Note on Fuzzy HR-C (`v4`):** The Fuzzy HR-C checkpoint is not bundled in this release. `benchmarks/race.py` runs the controllers whose checkpoints are present and skips Fuzzy HR-C when `models/hrc_fuzzy_v4/best_model.zip` is absent. To evaluate it, place that checkpoint at `models/hrc_fuzzy_v4/best_model.zip`. The scripts `controllers/hrc/hrc_fuzzy.py`, `controllers/hrc/hrc_fuzzy_eval.py`, and `controllers/hrc/hrc_fuzzy_moving_vessels.py` load the same path.

---

## Benchmark Dataset Schema

The 9 archived race runs live under `data/race_runs/`:

| Folder | Original run timestamp |
|--------|------------------------|
| `run_01_20260422_144409` | `20260422_144409` |
| `run_02_20260422_150352` | `20260422_150352` |
| `run_03_20260422_151212` | `20260422_151212` |
| `run_04_20260425_012751` | `20260425_012751` |
| `run_05_20260425_013205` | `20260425_013205` |
| `run_06_20260425_013602` | `20260425_013602` |
| `run_07_20260425_014017` | `20260425_014017` |
| `run_08_20260506_215600` | `20260506_215600` |
| `run_09_20260506_221104` | `20260506_221104` |

Each folder contains per-controller step telemetry (`race_<ALGO>.csv`) and an episode summary (`race_summary.csv`):

- **Per-step telemetry columns (`race_*.csv`):**  
  `step, time, x, y, dist_wp, surge, wind_speed, wind_angle, boom, rudder, motor, laser_min, wp_idx, collision, coll_type, algo`
- **Summary columns (`race_summary.csv`):**
  - `20260422_*` and `20260425_*`: `Algorithm, Steps, WPs cleared, Final dist (m), Surge avg (m/s), Boom avg (°), |Rudder| avg (°), Motor avg, Collisions`
  - `20260506_*`: `Algorithm, Steps, WPs, Fin dist (m), Surge (m/s), Σ|Δrudder| (°), N_rev rud, RMS rud (°), Σ|Δboom| (°), N_rev boom, Collisions`

Single-run telemetry is stored in `data/trajectories/`:

- `unknown_obstacle_hrc_implicit.csv`, `unknown_obstacle_astar_pid.csv`, `unknown_obstacle_aco_pid.csv`
- `moving_vessels_hrc_fuzzy.csv`

Controller and benchmark outputs are written at runtime under `results/<script_name>/` (race outputs under `results/race/`). That directory is not part of the release.

---

## Prerequisites & Installation

### 1. Upstream Simulator (Yara OVE)

This repository contains the **eSailor / HR-C** reinforcement learning package, evaluation benchmarks, pretrained models, and datasets. The underlying Gazebo sailboat physics and ROS packages come from the upstream **Yara OVE** simulator:

- Upstream repository: [https://github.com/medialab-fboat/Yara_OVE](https://github.com/medialab-fboat/Yara_OVE)
- Tested stack: **Ubuntu 20.04**, **ROS Noetic**, **Gazebo Classic 11**, **NVIDIA CUDA 11.7** (CPU-only execution is also supported by substituting CPU PyTorch in `environment.yml`).

```bash
# 1. Create a Catkin workspace and clone Yara OVE
mkdir -p ~/yara_ws/src
cd ~/yara_ws/src
git clone https://github.com/medialab-fboat/Yara_OVE.git

# 2. Clone this repository next to the simulator sources
git clone https://github.com/andrepaulodantas/hrc-autonomous-sailboat.git

# 3. Build the Catkin workspace
cd ~/yara_ws
catkin_make
source devel/setup.bash
```

### 2. Python / Conda Environment

```bash
cd ~/yara_ws/src/hrc-autonomous-sailboat
conda env create -f environment.yml
conda activate fboat
pip install -e .
```

---

## Usage

Always source the ROS workspace and activate the Conda environment first, then run commands from the repository root:

```bash
source ~/yara_ws/devel/setup.bash
conda activate fboat
cd ~/yara_ws/src/hrc-autonomous-sailboat
```

### 1. HR-C Evaluation

```bash
# Implicit HR-C (v3), included checkpoint
python controllers/hrc/hrc_implicit.py

# Fuzzy HR-C (v4), requires models/hrc_fuzzy_v4/best_model.zip
python controllers/hrc/hrc_fuzzy_eval.py

# Polynomial HR-C (v5), included checkpoint
python controllers/hrc/hrc_polynomial_eval.py
```

### 2. Unmapped-Obstacle Benchmarks

```bash
python controllers/hrc/hrc_unknown_obstacle.py
python controllers/baselines/astar_unknown_obstacle.py
python controllers/baselines/astar_replan_unknown_obstacle.py
python controllers/baselines/aco_unknown_obstacle.py
```

### 3. Simultaneous Multi-Vessel Race

```bash
# Launches Gazebo, spawns static obstacles + 6 dynamic vessels, and races the controllers
python benchmarks/race.py

# Single controller in the same environment
python benchmarks/race_solo.py --algo astar_rp
```

If a previous Gazebo session remains open, clean up with:

```bash
bash controllers/gazebo/kill_gazebo.sh
```

### 4. Reproducing Plots & Statistical Analysis (No Simulator Required)

These scripts read the included CSV files and write figures under `results/analysis/`:

```bash
# Race trajectories and race metrics (default run: run_09_20260506_221104)
python analysis/plot_race_results.py
python analysis/plot_race_metrics.py

# Polynomial sail-angle fit from the included trajectory CSVs
python analysis/fit_polynomial_sail.py
```

The HR-C variant comparisons (`analysis/plot_implicit_vs_fuzzy.py`, `analysis/plot_implicit_vs_polynomial.py`, `analysis/plot_hrc_variants.py`) read evaluation CSVs written by the HR-C evaluation scripts under `results/`. The moving-vessel comparison (`analysis/plot_moving_vessels.py`) and the unknown-obstacle comparison (`analysis/plot_unknown_obstacle_comparison.py`) also need baseline telemetry produced by the corresponding evaluation scripts; the included files alone are not sufficient for those two plots.

> **Reproducibility note:** The standalone manuscript ablation scripts for experiments E1 (layer-swap interface test), E2 (full 8-bearing wind polar sweep), and E3 (rudder-smoothness penalty sweep) are not included in this repository release.

---

## Upstream Acknowledgment

This project builds on the **Yara OVE** autonomous sailboat simulator developed by the UFF/UFRN MediaLab F-Boat team ([https://github.com/medialab-fboat/Yara_OVE](https://github.com/medialab-fboat/Yara_OVE)), distributed under the Apache License 2.0.

---

## Funding

This study was financed in part by the Coordenação de Aperfeiçoamento de Pessoal de Nível Superior – Brasil (CAPES) – Finance Code 001, by the Conselho Nacional de Desenvolvimento Científico e Tecnológico (CNPq), Brazil, under grant 311789/2021-8, and by the Fundação Carlos Chagas Filho de Amparo à Pesquisa do Estado do Rio de Janeiro (FAPERJ). This research was also funded in part by the Italian Ministry of University and Research (MUR) through the Future Artificial Intelligence Research (FAIR) project, CUP B53C22003630006, grant number PE0000013, and in part by the Sustainable Blue Economy Partnership under grant SBEP2024-17 ROMEO (*smaRt Online Multisensory systEm for microplastic quantificatiOn and water quality assessment*).

---

## Citation

If you use this code, pretrained models, or telemetry datasets in your research, please cite:

```bibtex
@article{araujo2026hrc,
  title   = {Mapless obstacle avoidance for autonomous sailboats with a planner-guided reinforcement learning controller and potential-field features},
  author  = {Ara{\'u}jo, Andr{\'e} P. D. and Mankina, Vishali and Guerra, Raphael and Brand{\~a}o, Diego N. and Distante, Cosimo and Leo, Marco and Preux, Philippe and Gon{\c{c}}alves, Luiz M. G. and Clua, Esteban Walter Gonzalez},
  journal = {Ocean Engineering},
  year    = {2026},
  note    = {Submitted, under review},
  url     = {https://github.com/andrepaulodantas/hrc-autonomous-sailboat}
}
```

---

## License

Released under the [Apache License 2.0](LICENSE).
