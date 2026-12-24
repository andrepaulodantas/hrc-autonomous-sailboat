import os
"""
Comparison: HR-C v3 (PPO+APF, no sail ctrl) vs HR-C v5 (PPO+Poly CL/CD)
Both at 5 kn tailwind, with obstacles.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
TRAJ_DIR = os.path.join(REPO_ROOT, "data", "trajectories")
# Per-variant single-boat trajectories (5 kn, obstacles) produced by the HR-C evaluation scripts.
OUT_DIR = os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")), "results", "analysis", "plot_implicit_vs_polynomial")
os.makedirs(OUT_DIR, exist_ok=True)

# ── Load data ─────────────────────────────────────────────────────────────────
df3 = pd.read_csv(os.path.join(REPO_ROOT, "results", "hrc_implicit", "trajectory_data_wind_5knots_ang180_PPO_APF_obstacles.csv"))
df5 = pd.read_csv(os.path.join(REPO_ROOT, "results", "hrc_fuzzy", "trajectory_data_wind_5knots_ang180_PPO_POLY_obstacles.csv"))

v3 = dict(
    x      = df3['x_position'].values,
    y      = df3['y_position'].values,
    dist   = df3['distance_to_waypoint'].values,
    surge  = df3['surge_velocity'].values,
    boom   = df3['boom_angle'].values,
    rudder = df3['rudder_angle'].abs().values,
    motor  = df3['propulsion_power'].values,
    n      = len(df3),
)
v5 = dict(
    x      = df5['x_position'].values,
    y      = df5['y_position'].values,
    dist   = df5['distance_to_waypoint'].values,
    surge  = df5['surge_velocity'].values,
    boom   = df5['boom_angle'].values,
    rudder = df5['rudder_angle'].abs().values,
    motor  = df5['propulsion_power'].values,
    n      = len(df5),
)

print(f"v3 — steps: {v3['n']}, final dist: {v3['dist'][-1]:.1f} m, "
      f"boom avg: {v3['boom'].mean():.1f}°, surge avg: {v3['surge'].mean():.2f} m/s")
print(f"v5 — steps: {v5['n']}, final dist: {v5['dist'][-1]:.1f} m, "
      f"boom avg: {v5['boom'].mean():.1f}°, surge avg: {v5['surge'].mean():.2f} m/s")

OBSTACLES = np.array([
    [20,  0], [25, 10], [20,  2], [30, -5],
    [20, -2], [20, -5], [20, -7], [20,-10],
])

C3 = '#1565C0'   # blue  — v3 PPO+APF
C5 = '#2E7D32'   # green — v5 PPO+Poly

steps3 = np.arange(v3['n'])
steps5 = np.arange(v5['n'])

# ── Layout ────────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(15, 10))
fig.suptitle(
    'HR-C v3 (PPO+APF, Fixed Boom)  vs  HR-C v5 (PPO + Poly CL/CD Sail)\n'
    '5 kn Tailwind  |  With Obstacles',
    fontsize=12, fontweight='bold')

gs = gridspec.GridSpec(3, 3, figure=fig,
                       hspace=0.52, wspace=0.35,
                       height_ratios=[1.8, 1, 1])

ax_xy     = fig.add_subplot(gs[0, :])
ax_boom   = fig.add_subplot(gs[1, 0])
ax_rudder = fig.add_subplot(gs[1, 1])
ax_motor  = fig.add_subplot(gs[1, 2])
ax_dist   = fig.add_subplot(gs[2, 0])
ax_surge  = fig.add_subplot(gs[2, 1])
ax_info   = fig.add_subplot(gs[2, 2])
ax_info.axis('off')

# ── XY Trajectory ─────────────────────────────────────────────────────────────
ax_xy.plot(v3['x'], v3['y'], '-',  color=C3, lw=2.5, zorder=4,
           label=f"v3  PPO+APF (fixed boom) — {v3['n']} steps, final dist {v3['dist'][-1]:.1f} m")
ax_xy.plot(v5['x'], v5['y'], '--', color=C5, lw=2.5, zorder=5,
           label=f"v5  PPO+Poly CL/CD — {v5['n']} steps, final dist {v5['dist'][-1]:.1f} m")

ax_xy.scatter(v3['x'][-1], v3['y'][-1], s=140, color=C3, marker='D', zorder=7)
ax_xy.scatter(v5['x'][-1], v5['y'][-1], s=140, color=C5, marker='D', zorder=7)

ax_xy.scatter(OBSTACLES[:,0], OBSTACLES[:,1],
              s=90, marker='s', color='#424242', zorder=6, label='Obstacles')
ax_xy.scatter(0, 0,   s=130, color='#E91E63', zorder=7, marker='o', label='Start (0,0)')
ax_xy.scatter(100, 0, s=200, color='#F57F17', zorder=7, marker='*', label='Waypoint (100,0)')

ax_xy.annotate('', xy=(10, 20), xytext=(0, 20),
               arrowprops=dict(arrowstyle='->', color='#795548', lw=2))
ax_xy.text(11, 20, '5 kn tailwind', fontsize=8, color='#795548',
           va='center', fontstyle='italic')

ax_xy.set_xlabel('X position (m)', fontsize=10)
ax_xy.set_ylabel('Y position (m)', fontsize=10)
ax_xy.set_title('XY Trajectory', fontsize=11, fontweight='bold')
ax_xy.set_xlim(-5, 110)
ax_xy.legend(fontsize=9, loc='upper left', bbox_to_anchor=(1.01, 1.0),
             borderaxespad=0, framealpha=0.92, edgecolor='#BDBDBD')
ax_xy.grid(True, ls=':', alpha=0.4)
ax_xy.set_aspect('equal', adjustable='box')

# ── Boom Angle ────────────────────────────────────────────────────────────────
ax_boom.plot(steps3, v3['boom'], '-',  color=C3, lw=1.8,
             label=f"v3  avg {v3['boom'].mean():.1f}°")
ax_boom.plot(steps5, v5['boom'], '--', color=C5, lw=1.8,
             label=f"v5  avg {v5['boom'].mean():.1f}°")
ax_boom.axhline(45, color='gray', ls=':', lw=1.0)
ax_boom.set_ylim(-2, 50)
ax_boom.set_xlabel('Step', fontsize=9)
ax_boom.set_ylabel('Boom angle (°)', fontsize=9)
ax_boom.set_title('Sail Angle (Boom)', fontsize=10, fontweight='bold')
ax_boom.legend(fontsize=8, loc='lower right')
ax_boom.grid(True, ls=':', alpha=0.4)

# ── Rudder ────────────────────────────────────────────────────────────────────
ax_rudder.plot(steps3, v3['rudder'], '-',  color=C3, lw=1.8,
               label=f"v3  avg {v3['rudder'].mean():.1f}°")
ax_rudder.plot(steps5, v5['rudder'], '--', color=C5, lw=1.8,
               label=f"v5  avg {v5['rudder'].mean():.1f}°")
ax_rudder.set_xlabel('Step', fontsize=9)
ax_rudder.set_ylabel('|Rudder| (°)', fontsize=9)
ax_rudder.set_title('Rudder Effort', fontsize=10, fontweight='bold')
ax_rudder.legend(fontsize=8, loc='upper right')
ax_rudder.grid(True, ls=':', alpha=0.4)

# ── Motor ─────────────────────────────────────────────────────────────────────
ax_motor.plot(steps3, v3['motor'], '-',  color=C3, lw=1.8,
              label=f"v3  avg {v3['motor'].mean():.2f}")
ax_motor.plot(steps5, v5['motor'], '--', color=C5, lw=1.8,
              label=f"v5  avg {v5['motor'].mean():.2f}")
ax_motor.set_xlabel('Step', fontsize=9)
ax_motor.set_ylabel('Motor power', fontsize=9)
ax_motor.set_title('Electric Motor Power', fontsize=10, fontweight='bold')
ax_motor.legend(fontsize=8, loc='upper right')
ax_motor.grid(True, ls=':', alpha=0.4)

# ── Distance ──────────────────────────────────────────────────────────────────
ax_dist.plot(steps3, v3['dist'], '-',  color=C3, lw=1.8,
             label=f"v3  final {v3['dist'][-1]:.1f} m")
ax_dist.plot(steps5, v5['dist'], '--', color=C5, lw=1.8,
             label=f"v5  final {v5['dist'][-1]:.1f} m")
ax_dist.set_xlabel('Step', fontsize=9)
ax_dist.set_ylabel('Distance (m)', fontsize=9)
ax_dist.set_title('Distance to Waypoint', fontsize=10, fontweight='bold')
ax_dist.legend(fontsize=8, loc='upper right')
ax_dist.grid(True, ls=':', alpha=0.4)

# ── Surge ─────────────────────────────────────────────────────────────────────
ax_surge.plot(steps3, v3['surge'], '-',  color=C3, lw=1.8,
              label=f"v3  avg {v3['surge'].mean():.2f} m/s")
ax_surge.plot(steps5, v5['surge'], '--', color=C5, lw=1.8,
              label=f"v5  avg {v5['surge'].mean():.2f} m/s")
ax_surge.set_xlabel('Step', fontsize=9)
ax_surge.set_ylabel('Speed (m/s)', fontsize=9)
ax_surge.set_title('Surge Velocity', fontsize=10, fontweight='bold')
ax_surge.legend(fontsize=8, loc='upper right')
ax_surge.grid(True, ls=':', alpha=0.4)

# ── Summary table ─────────────────────────────────────────────────────────────
summary = (
    f"{'Summary':^30}\n"
    f"{'─'*30}\n"
    f"{'':18s}{'v3':>5s}{'v5':>7s}\n"
    f"{'─'*30}\n"
    f"{'Steps':18s}{v3['n']:>5d}{v5['n']:>7d}\n"
    f"{'Final dist (m)':18s}{v3['dist'][-1]:>5.1f}{v5['dist'][-1]:>7.1f}\n"
    f"{'Boom avg (°)':18s}{v3['boom'].mean():>5.1f}{v5['boom'].mean():>7.1f}\n"
    f"{'Rudder avg (°)':18s}{v3['rudder'].mean():>5.1f}{v5['rudder'].mean():>7.1f}\n"
    f"{'Motor avg':18s}{v3['motor'].mean():>5.2f}{v5['motor'].mean():>7.2f}\n"
    f"{'Surge avg (m/s)':18s}{v3['surge'].mean():>5.2f}{v5['surge'].mean():>7.2f}\n"
    f"{'Y max (m)':18s}{v3['y'].max():>5.1f}{v5['y'].max():>7.1f}\n"
    f"{'─'*30}\n"
    f"{'Sail ctrl':18s}{'Fixed':>5s}{'Poly':>7s}"
)
ax_info.text(0.05, 0.95, summary, transform=ax_info.transAxes,
             fontsize=9, verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='#F4F6F7', alpha=0.9))

plt.tight_layout()
out_pdf = os.path.join(OUT_DIR, "implicit_vs_polynomial.pdf")
out_png = out_pdf.replace('.pdf', '.png')
plt.savefig(out_pdf, bbox_inches='tight')
plt.savefig(out_png, bbox_inches='tight', dpi=150)
print(f"Saved: {out_pdf}")
print(f"Saved: {out_png}")
