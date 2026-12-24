#!/usr/bin/env python3
"""
generate_comparison.py
Consolidated comparison of HR-C (PPO+APF), A*+PID, and ACO+PID.
Standardized conditions: 9 knots tailwind (wind from stern), with obstacles.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch, FancyArrowPatch
from matplotlib.lines import Line2D

TAAS_DIR    = os.path.dirname(os.path.abspath(__file__))
OFICIAL_DIR = os.path.join(os.path.dirname(TAAS_DIR), "OFICIAL", "TAAS")

# ─── Load data ────────────────────────────────────────────────────────────────

def _newest(paths):
    """Return the most recently modified path among existing ones, or None."""
    existing = [p for p in paths if os.path.exists(p)]
    if not existing:
        return None
    return max(existing, key=os.path.getmtime)

def load_trajectory(pattern_list):
    candidates = [os.path.join(base, fname)
                  for fname in pattern_list
                  for base in [TAAS_DIR, OFICIAL_DIR]]
    fpath = _newest(candidates)
    if fpath is None:
        return None
    df = pd.read_csv(fpath)
    # Normalize column names so all methods use x_position / y_position
    if 'X' in df.columns and 'x_position' not in df.columns:
        df = df.rename(columns={'X': 'x_position', 'Y': 'y_position'})
    print(f"    <- {os.path.relpath(fpath, TAAS_DIR)}")
    return df

def load_summary(pattern_list):
    candidates = [os.path.join(base, fname)
                  for fname in pattern_list
                  for base in [TAAS_DIR, OFICIAL_DIR]]
    fpath = _newest(candidates)
    if fpath is None:
        return None
    return pd.read_csv(fpath).iloc[0]

hrc_traj  = load_trajectory([
    "trajectory_data_wind_9knots_ang180_PPO_APF.csv",
    "trajectory_data_wind_9knots_PPO_APF.csv",
])
astar_traj = load_trajectory([
    "trajectory_data_wind_9knots_ang180_Astar_PID.csv",
    "trajectory_data_wind_9knots_ang135_Astar_PID.csv",
    "trajectory_data_wind_4.63knots_ang180_Astar_PID.csv",
    "trajectory_data_wind_4.63knots_Astar_PID.csv",
])
aco_traj  = load_trajectory([
    "trajectory_data_wind_9knots_ang180_ACO_PID.csv",
    "trajectory_data_wind_9knots_ang135_ACO_PID.csv",
    "trajectory_data_wind_4.63knots_ang180_ACO_PID.csv",
    "trajectory_data_wind_4.63knots_ACO_PID.csv",
])

hrc_sum   = load_summary([
    "summary_wind_9knots_ang180_PPO_APF.csv",
    "summary_wind_9knots_PPO_APF.csv",
])
astar_sum = load_summary([
    "summary_wind_9knots_ang180_Astar_PID.csv",
    "summary_wind_9knots_ang135_Astar_PID.csv",
])
aco_sum   = load_summary([
    "summary_wind_9knots_ang0_ACO_PID.csv",
    "summary_wind_9knots_ang135_ACO_PID.csv",
])

print("Data loaded:")
print(f"  HR-C   : {len(hrc_traj) if hrc_traj is not None else 'MISSING'} steps")
print(f"  A*+PID : {len(astar_traj) if astar_traj is not None else 'MISSING'} steps")
print(f"  ACO+PID: {len(aco_traj) if aco_traj is not None else 'MISSING'} steps")

# ─── Fixed obstacle positions (same for all methods) ─────────────────────────

OBSTACLE_POSITIONS = [(20, 0), (25, 10), (20, 2),
                      (30, -5), (20, -2), (20, -5), (20, -7), (20, -10)]
WAYPOINT         = (100, 0)
WIND_SPEED_KNOTS = 9
WIND_LABEL       = "Easterly wind — same conditions for all methods"

def geometric_min_obstacle_dist(traj):
    """Geometric minimum distance from trajectory points to obstacle centers."""
    obs = np.array(OBSTACLE_POSITIONS)
    pts = traj[['x_position', 'y_position']].values
    min_d = float('inf')
    for pt in pts:
        d = np.min(np.sqrt(((obs - pt)**2).sum(axis=1)))
        if d < min_d:
            min_d = d
    return min_d

# ─── Method colors ────────────────────────────────────────────────────────────

COLORS = {
    'HR-C (PPO+APF)': '#e74c3c',   # red
    'A*+PID':         '#2ecc71',   # green
    'ACO+PID':        '#3498db',   # blue
}

# ─── Figure 1: Side-by-side trajectories ─────────────────────────────────────

fig, axes = plt.subplots(1, 3, figsize=(18, 7), sharey=True)
fig.suptitle(
    f"Trajectory Comparison — {WIND_SPEED_KNOTS} kn {WIND_LABEL} — With Obstacles\n"
    "HR-C (PPO+APF)  ×  A*+PID  ×  ACO+PID",
    fontsize=14, fontweight='bold'
)

datasets = [
    ("HR-C (PPO+APF)", hrc_traj,   COLORS['HR-C (PPO+APF)']),
    ("A*+PID",         astar_traj, COLORS['A*+PID']),
    ("ACO+PID",        aco_traj,   COLORS['ACO+PID']),
]

for ax, (name, traj, color) in zip(axes, datasets):
    ax.set_xlim(-5, 110)
    ax.set_ylim(-45, 45)
    ax.set_xlabel("X (m)", fontsize=11)
    ax.set_title(name, fontsize=13, fontweight='bold', color=color)
    ax.grid(True, alpha=0.3)

    # Obstacles
    for i, (ox, oy) in enumerate(OBSTACLE_POSITIONS):
        ax.add_patch(plt.Rectangle(
            (ox - 0.75, oy - 0.75), 1.5, 1.5,
            color='#7f8c8d', alpha=0.8,
            label="Obstacle" if i == 0 else ""
        ))

    # Waypoint and start
    ax.scatter(*WAYPOINT, s=250, color='gold', marker='*', zorder=6, label="Waypoint")
    ax.scatter(0, 0, s=100, color='black', marker='o', zorder=6, label="Start")

    # Wind arrow (tailwind → blowing in +X direction)
    ax.annotate("", xy=(55, 35), xytext=(40, 35),
                arrowprops=dict(arrowstyle='->', color='green', lw=2))
    ax.text(47, 38, f"Wind {WIND_SPEED_KNOTS} kn\n(tailwind)",
            fontsize=8, color='green', ha='center')

    if traj is not None:
        ax.plot(traj['x_position'], traj['y_position'],
                color=color, linewidth=2, label=name, zorder=5)
        # Final position marker
        ax.scatter(traj['x_position'].iloc[-1], traj['y_position'].iloc[-1],
                   s=80, color=color, marker='D', zorder=7)

        steps   = len(traj)
        success = traj['distance_to_waypoint'].iloc[-1] <= 5.0
        if 'obstacle_distance' in traj.columns:
            valid_obs = traj['obstacle_distance'][traj['obstacle_distance'] > 0]
            min_obs = valid_obs.min() if len(valid_obs) > 0 else geometric_min_obstacle_dist(traj)
        else:
            min_obs = geometric_min_obstacle_dist(traj)
        if ax == axes[0]:
            ax.set_ylabel("Y (m)", fontsize=11)
        info = f"Steps: {steps}\nSuccess: {'✓' if success else '✗'}\nMin. obs. dist.: {min_obs:.2f} m"
        ax.text(0.02, 0.02, info, transform=ax.transAxes,
                fontsize=9, verticalalignment='bottom',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    else:
        ax.text(0.5, 0.5, "Data missing", transform=ax.transAxes,
                ha='center', va='center', fontsize=12, color='gray')

    ax.legend(loc='upper right', fontsize=8)

plt.tight_layout()
traj_plot = os.path.join(TAAS_DIR, "comparison_3methods_trajectories.pdf")
plt.savefig(traj_plot, bbox_inches='tight', dpi=150)
plt.close()
print(f"Saved: {traj_plot}")

# ─── Figure 2: Comparative bar metrics ───────────────────────────────────────

methods       = ['HR-C\n(PPO+APF)', 'A*+PID', 'ACO+PID']
method_colors = [COLORS['HR-C (PPO+APF)'], COLORS['A*+PID'], COLORS['ACO+PID']]

def get_metric(traj, summary, metric):
    if traj is None:
        return 0
    if metric == 'steps':
        return len(traj)
    if metric == 'avg_speed':
        return traj['surge_velocity'].mean() if 'surge_velocity' in traj.columns else 0
    if metric == 'min_obs':
        if 'obstacle_distance' not in traj.columns:
            return geometric_min_obstacle_dist(traj)
        valid = traj['obstacle_distance'][traj['obstacle_distance'] > 0]
        return valid.min() if len(valid) > 0 else geometric_min_obstacle_dist(traj)
    if metric == 'avg_boom':
        return traj['boom_angle'].mean() if 'boom_angle' in traj.columns else 0
    if metric == 'success':
        return 1.0 if traj['distance_to_waypoint'].iloc[-1] <= 5.0 else 0.0
    return 0

pairs   = [(hrc_traj,hrc_sum), (astar_traj,astar_sum), (aco_traj,aco_sum)]
steps   = [get_metric(d, s, 'steps')    for d, s in pairs]
avg_spd = [get_metric(d, s, 'avg_speed')for d, s in pairs]
min_obs = [get_metric(d, s, 'min_obs')  for d, s in pairs]
avg_boom= [get_metric(d, s, 'avg_boom') for d, s in pairs]
success = [get_metric(d, s, 'success')  for d, s in pairs]

fig, axes = plt.subplots(2, 3, figsize=(16, 9))
fig.suptitle(
    f"Comparative Metrics — {WIND_SPEED_KNOTS} kn {WIND_LABEL} — With Obstacles",
    fontsize=14, fontweight='bold'
)

def bar_plot(ax, values, title, ylabel, color_list, higher_is_better=True):
    bars = ax.bar(methods, values, color=color_list, edgecolor='black', linewidth=0.8)
    ax.set_title(title, fontsize=11, fontweight='bold')
    ax.set_ylabel(ylabel, fontsize=10)
    ax.grid(axis='y', alpha=0.3)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + max(values)*0.01 if max(values) > 0 else 0.01,
                f'{val:.2f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    best_idx = np.argmax(values) if higher_is_better else np.argmin(values)
    if values[best_idx] != 0:
        bars[best_idx].set_edgecolor('gold')
        bars[best_idx].set_linewidth(3)

bar_plot(axes[0,0], steps,    "Steps to Waypoint",      "Steps",   method_colors, higher_is_better=False)
bar_plot(axes[0,1], avg_spd,  "Mean Speed (m/s)",       "m/s",     method_colors, higher_is_better=True)
bar_plot(axes[0,2], min_obs,  "Min. Obstacle Distance", "m",       method_colors, higher_is_better=True)
bar_plot(axes[1,0], avg_boom, "Mean Sail Angle (°)",    "Degrees", method_colors, higher_is_better=False)

# Success rate
success_pct = [s * 100 for s in success]
bars = axes[1,1].bar(methods, success_pct, color=method_colors, edgecolor='black', linewidth=0.8)
axes[1,1].set_title("Success Rate", fontsize=11, fontweight='bold')
axes[1,1].set_ylabel("%", fontsize=10)
axes[1,1].set_ylim(0, 120)
axes[1,1].grid(axis='y', alpha=0.3)
for bar, val in zip(bars, success_pct):
    axes[1,1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                   f'{val:.0f}%', ha='center', va='bottom', fontsize=12, fontweight='bold')
    if val == 100:
        bar.set_edgecolor('gold')
        bar.set_linewidth(3)

# Summary table
axes[1,2].axis('off')
table_data = [
    ["Metric",       "HR-C",                       "A*+PID",                     "ACO+PID"],
    ["Steps",        f"{steps[0]}",                f"{steps[1]}",                f"{steps[2]}"],
    ["Mean speed",   f"{avg_spd[0]:.2f} m/s",      f"{avg_spd[1]:.2f} m/s",      f"{avg_spd[2]:.2f} m/s"],
    ["Min. obs.",    f"{min_obs[0]:.2f} m",         f"{min_obs[1]:.2f} m",        f"{min_obs[2]:.2f} m"],
    ["Mean sail",    f"{avg_boom[0]:.1f}°",         f"{avg_boom[1]:.1f}°",        f"{avg_boom[2]:.1f}°"],
    ["Success",      "Yes" if success[0] else "No", "Yes" if success[1] else "No","Yes" if success[2] else "No"],
]
t = axes[1,2].table(cellText=table_data[1:], colLabels=table_data[0],
                    loc='center', cellLoc='center')
t.auto_set_font_size(False)
t.set_fontsize(10)
t.scale(1.2, 1.8)
for j in range(4):
    t[0, j].set_facecolor('#2c3e50')
    t[0, j].set_text_props(color='white', fontweight='bold')
for i in range(1, len(table_data)):
    t[i, 1].set_facecolor('#fdecea')
axes[1,2].set_title("Summary Table", fontsize=11, fontweight='bold')

plt.tight_layout()
metrics_plot = os.path.join(TAAS_DIR, "comparison_3methods_metrics.pdf")
plt.savefig(metrics_plot, bbox_inches='tight', dpi=150)
plt.close()
print(f"Saved: {metrics_plot}")

# ─── Figure 3: Temporal evolution ────────────────────────────────────────────

fig, axes = plt.subplots(2, 2, figsize=(16, 10))
fig.suptitle(
    f"Temporal Evolution — {WIND_SPEED_KNOTS} kn {WIND_LABEL}",
    fontsize=14, fontweight='bold'
)

for name, traj, color in datasets:
    if traj is None:
        continue
    t = np.arange(len(traj))
    if 'surge_velocity'       in traj.columns: axes[0,0].plot(t, traj['surge_velocity'],       color=color, label=name, linewidth=1.5)
    if 'distance_to_waypoint' in traj.columns: axes[0,1].plot(t, traj['distance_to_waypoint'], color=color, label=name, linewidth=1.5)
    if 'boom_angle'           in traj.columns: axes[1,0].plot(t, traj['boom_angle'],           color=color, label=name, linewidth=1.5, alpha=0.8)
    if 'rudder_angle'         in traj.columns: axes[1,1].plot(t, traj['rudder_angle'],         color=color, label=name, linewidth=1.5, alpha=0.8)

for ax, title, ylabel in [
    (axes[0,0], "Surge Velocity",        "m/s"),
    (axes[0,1], "Distance to Waypoint",  "m"),
    (axes[1,0], "Sail Angle (boom)",     "Degrees"),
    (axes[1,1], "Rudder Angle",          "Degrees"),
]:
    ax.set_title(title, fontsize=11, fontweight='bold')
    ax.set_xlabel("Time step", fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

plt.tight_layout()
temporal_plot = os.path.join(TAAS_DIR, "comparison_3methods_temporal.pdf")
plt.savefig(temporal_plot, bbox_inches='tight', dpi=150)
plt.close()
print(f"Saved: {temporal_plot}")

# ─── Terminal summary ─────────────────────────────────────────────────────────

print("\n" + "="*60)
print("FINAL SUMMARY — 3-METHOD COMPARISON")
print(f"Conditions: {WIND_SPEED_KNOTS} kn {WIND_LABEL} / With obstacles")
print("="*60)
print(f"{'Metric':<28} {'HR-C':>10} {'A*+PID':>10} {'ACO+PID':>10}")
print("-"*60)
print(f"{'Steps to waypoint':<28} {steps[0]:>10} {steps[1]:>10} {steps[2]:>10}")
print(f"{'Mean speed (m/s)':<28} {avg_spd[0]:>10.3f} {avg_spd[1]:>10.3f} {avg_spd[2]:>10.3f}")
print(f"{'Min. obstacle dist. (m)':<28} {min_obs[0]:>10.3f} {min_obs[1]:>10.3f} {min_obs[2]:>10.3f}")
print(f"{'Mean sail angle (deg)':<28} {avg_boom[0]:>10.1f} {avg_boom[1]:>10.1f} {avg_boom[2]:>10.1f}")
print(f"{'Success':<28} {'Yes' if success[0] else 'No':>10} {'Yes' if success[1] else 'No':>10} {'Yes' if success[2] else 'No':>10}")
print("="*60)
print(f"\nFiles saved to: {TAAS_DIR}")
print(f"  {os.path.basename(traj_plot)}")
print(f"  {os.path.basename(metrics_plot)}")
print(f"  {os.path.basename(temporal_plot)}")
