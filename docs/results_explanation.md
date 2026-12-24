# Experimental Results Summary — Autonomous Sailboat Navigation

This document summarizes the comparative evaluation of autonomous sailboat navigation controllers in the **eSailor / Yara OVE** simulation environment (ROS Noetic + Gazebo Classic 11).

## 1. Early Static-Obstacle Benchmark (3-knot Tailwind)

Initial controlled comparison between **ACO+PID** and **PPO+APF** (the precursor to the full HR-C controller) under light tailwind conditions:

- **Wind speed:** 3 knots (1.54 m/s, Beaufort 1)
- **Wind direction:** 180° (tailwind)
- **Goal distance:** 100 m (`D0 = 100 m`, `DTOL = 25 m`, `DMAX = 125 m`, success threshold `<= 5 m`)
- **Static obstacles:** 8 obstacles placed across the course

| Metric | ACO+PID | PPO+APF | Difference (PPO+APF vs. ACO+PID) |
|--------|---------|---------|----------------------------------|
| Total distance traveled | 156.88 m | 95.94 m | -38.8% |
| Mission duration | 50 steps (~31.4 s) | 41 steps (~23.7 s) | -18.0% steps (~24.5% time) |
| Mean speed | 1.59 m/s | 1.73 m/s | +8.8% |
| Max speed | 2.66 m/s | 2.47 m/s | -7.1% |
| Mean rudder angle | -6.30° | 39.25° | — |
| Mean sail (boom) angle | 38.49° | 19.58° | -49.1% |
| Mean apparent wind speed | 2.25 m/s | 3.02 m/s | +34.2% |
| Mean motor command | — | 2.90 V | — |
| Final distance to waypoint | — | 4.06 m | <= 5 m threshold |
| Min. obstacle clearance | 0.26 m | 0.00 m | — |
| Waypoint success rate | 100% (1/1) | 100% (1/1) | — |

### Key Takeaways (Static-Obstacle Baseline)

1. **Path efficiency:** PPO+APF completed the course in 38.8% less distance than ACO+PID (95.94 m vs. 156.88 m), avoiding the excessive exploratory detours observed in ACO+PID.
2. **Speed and mission time:** PPO+APF maintained higher mean surge velocity (1.73 m/s vs. 1.59 m/s) and finished in 41 steps vs. 50 steps.
3. **Sail trim:** PPO+APF used a 49.1% smaller mean boom angle (19.58° vs. 38.49°), achieving higher mean apparent wind (3.02 m/s vs. 2.25 m/s).

---

## 2. Multi-Vessel Dynamic Race Benchmark (9 Archived Runs)

The nine archived multi-vessel race runs included in `esailor/OFICIAL/TAAS/runs/` (`20260422_*`, `20260425_*`, and `20260506_*`) evaluate classical planners against the three **HR-C** variants (**Implicit HR-C / v3**, **Fuzzy HR-C / v4**, and **Polynomial HR-C / v5**) under 5-knot tailwind with 8 static obstacles and 6 dynamic vessels.

Aggregated means across the 9 included `race_summary.csv` files:

| Controller | Runs ($n$) | Mean Steps | Mean Final Dist. (m) | Mean Surge (m/s) | Mean Collisions |
|------------|------------|------------|----------------------|------------------|-----------------|
| **A\*+PID** | 9 | 74.7 | 36.9 | 1.07 | 8.00 |
| **ACO+PID** | 9 | 81.9 | 54.7 | 1.01 | 4.33 |
| **Implicit HR-C (v3)** | 9 | 57.9 | 22.1 | 1.15 | 0.22 |
| **Fuzzy HR-C (v4)** | 9 | 45.4 | 21.2 | 1.34 | 0.11 |
| **Polynomial HR-C (v5)** | 9 | 59.8 | 31.2 | 0.93 | 0.22 |
| **A\*(RP)+PID** *(20260425 runs)* | 4 | 39.8 | 42.3 | 1.68 | 2.75 |
| **A\*+PID (no-RP)** *(20260506 runs)* | 2 | 151.0 | 65.6 | 0.63 | 24.00 |

See `README.md` and `docs/images/` for full statistical plots (95% confidence intervals, Mann-Whitney U boxplots, trajectories, unknown-obstacle avoidance, and wind-angle polar robustness).
