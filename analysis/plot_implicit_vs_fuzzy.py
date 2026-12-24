import os
"""
Comparison: HR-C v3 (PPO+APF, no Fuzzy) vs HR-C v4 (PPO+Fuzzy, fixed AWA)
Both at 5 kn tailwind, with obstacles.
  v3 source: trajectory_data_wind_5knots_ang180_PPO_APF_obstacles.csv
  v4 source: test log 5kn with remapped AWA
"""

import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.lines as mlines

# ── Parse v4 log (5 kn) ───────────────────────────────────────────────────────
LOG_FILE = "/tmp/test_v4_5kn.log"

obs_pattern    = re.compile(r'Observations:\s*\[(.+?)(?=\n\S|\nLaser|\nTemporary|\Z)', re.DOTALL)
action_pattern = re.compile(r'Action Predicted \(rudder=([-\d.]+), motor=([-\d.]+)\) \| Fuzzy boom=([\d.]+)')

with open(LOG_FILE, 'r') as f:
    content = f.read()

obs_blocks = []
for m in obs_pattern.finditer(content):
    nums = re.findall(r'[-+]?\d*\.?\d+(?:[eE][+-]?\d+)?', m.group(1))
    if len(nums) >= 11:
        obs_blocks.append([float(x) for x in nums[:11]])

actions = []
for m in action_pattern.finditer(content):
    actions.append({
        'rudder': float(m.group(1)) * 60.0,
        'motor':  float(m.group(2)) * 5.0,
        'boom':   float(m.group(3))
    })

n4 = min(len(obs_blocks), len(actions))
v4_dist   = np.array([obs_blocks[i][0] for i in range(n4)])
v4_surge  = np.array([obs_blocks[i][2] for i in range(n4)])
v4_boom   = np.array([actions[i]['boom']        for i in range(n4)])
v4_rudder = np.array([abs(actions[i]['rudder']) for i in range(n4)])
v4_motor  = np.array([actions[i]['motor']       for i in range(n4)])
v4_x      = np.array([obs_blocks[i][9]  for i in range(n4)])
v4_y      = np.array([obs_blocks[i][10] for i in range(n4)])

# ── Load v3 CSV (5 kn, ang180, obstacles) ─────────────────────────────────────
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OUT_DIR = os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")), "results", "analysis", "plot_implicit_vs_fuzzy")
os.makedirs(OUT_DIR, exist_ok=True)
CSV_V3 = os.path.join(REPO_ROOT, "results", "hrc_implicit", "trajectory_data_wind_5knots_ang180_PPO_APF_obstacles.csv")

df3 = pd.read_csv(CSV_V3)
v3_dist   = df3['distance_to_waypoint'].values
v3_surge  = df3['surge_velocity'].values
v3_boom   = df3['boom_angle'].values
v3_rudder = df3['rudder_angle'].abs().values
v3_motor  = df3['propulsion_power'].values
v3_x      = df3['x_position'].values
v3_y      = df3['y_position'].values
n3        = len(v3_dist)

steps_v3 = np.arange(n3)
steps_v4 = np.arange(n4)

print(f"v3 steps: {n3}  |  v4 steps: {n4}")
print(f"v3 boom avg: {v3_boom.mean():.1f}°  |  v4 boom avg: {v4_boom.mean():.1f}°")
print(f"v3 final dist: {v3_dist[-1]:.1f} m  |  v4 final dist: {v4_dist[-1]:.1f} m")
print(f"v3 Y max: {v3_y.max():.1f}  |  v4 Y max: {v4_y.max():.1f}")

OBSTACLES = np.array([
    [20,  0], [25, 10], [20,  2], [30, -5],
    [20, -2], [20, -5], [20, -7], [20,-10],
])

C3 = '#1565C0'   # blue  — v3 without fuzzy
C4 = '#C62828'   # vermelho — v4 Fuzzy

# ── Layout: wide XY panel on top + 5 panels below ────────────────────────────────
fig = plt.figure(figsize=(15, 10))
fig.suptitle(
    'HR-C v3 (PPO+APF, no Fuzzy)  vs  HR-C v4 (PPO+Fuzzy)\n'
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
ax_xy.plot(v3_x, v3_y, '-',  color=C3, lw=2.5, zorder=4,
           label=f'v3  PPO+APF (no Fuzzy) — {n3} steps, final dist {v3_dist[-1]:.1f} m')
ax_xy.plot(v4_x, v4_y, '--', color=C4, lw=2.5, zorder=5,
           label=f'v4  PPO+Fuzzy — {n4} steps, final dist {v4_dist[-1]:.1f} m')

# end points
ax_xy.scatter(v3_x[-1], v3_y[-1], s=140, color=C3, marker='D', zorder=7)
ax_xy.scatter(v4_x[-1], v4_y[-1], s=140, color=C4, marker='D', zorder=7)

# obstacles, start, goal
ax_xy.scatter(OBSTACLES[:,0], OBSTACLES[:,1],
              s=90, marker='s', color='#424242', zorder=6, label='Obstacles')
ax_xy.scatter(0, 0,   s=130, color='#E91E63',  zorder=7, marker='o', label='Start (0,0)')
ax_xy.scatter(100, 0, s=200, color='#F57F17',  zorder=7, marker='*', label='Waypoint (100,0)')

# wind arrow
ax_xy.annotate('', xy=(10, 33), xytext=(0, 33),
               arrowprops=dict(arrowstyle='->', color='#795548', lw=2))
ax_xy.text(11, 33, '5 kn tailwind', fontsize=8, color='#795548',
           va='center', fontstyle='italic')

ax_xy.set_xlabel('X position (m)', fontsize=10)
ax_xy.set_ylabel('Y position (m)', fontsize=10)
ax_xy.set_title('XY Trajectory', fontsize=11, fontweight='bold')
ax_xy.set_xlim(-5, 110)
ax_xy.set_ylim(-16, 38)
# legend outside the plot, below
ax_xy.legend(fontsize=9, loc='upper left', bbox_to_anchor=(1.01, 1.0),
             borderaxespad=0, framealpha=0.92, edgecolor='#BDBDBD')
ax_xy.grid(True, ls=':', alpha=0.4)
ax_xy.set_aspect('equal', adjustable='box')

# ── Boom Angle ─────────────────────────────────────────────────────────────────
ax_boom.plot(steps_v3, v3_boom, '-',  color=C3, lw=1.8, label=f'v3  avg {v3_boom.mean():.1f}°')
ax_boom.plot(steps_v4, v4_boom, '--', color=C4, lw=1.8, label=f'v4  avg {v4_boom.mean():.1f}°')
ax_boom.axhline(45, color='gray', ls=':', lw=1.0)
ax_boom.set_ylim(-2, 50)
ax_boom.set_xlabel('Step', fontsize=9); ax_boom.set_ylabel('Boom angle (°)', fontsize=9)
ax_boom.set_title('Sail Angle (Boom)', fontsize=10, fontweight='bold')
ax_boom.legend(fontsize=8, loc='lower right')
ax_boom.grid(True, ls=':', alpha=0.4)

# ── Rudder ─────────────────────────────────────────────────────────────────────
ax_rudder.plot(steps_v3, v3_rudder, '-',  color=C3, lw=1.8, label=f'v3  avg {v3_rudder.mean():.1f}°')
ax_rudder.plot(steps_v4, v4_rudder, '--', color=C4, lw=1.8, label=f'v4  avg {v4_rudder.mean():.1f}°')
ax_rudder.set_xlabel('Step', fontsize=9); ax_rudder.set_ylabel('|Rudder| (°)', fontsize=9)
ax_rudder.set_title('Rudder Effort', fontsize=10, fontweight='bold')
ax_rudder.legend(fontsize=8, loc='upper right')
ax_rudder.grid(True, ls=':', alpha=0.4)

# ── Motor ──────────────────────────────────────────────────────────────────────
ax_motor.plot(steps_v3, v3_motor, '-',  color=C3, lw=1.8, label=f'v3  avg {v3_motor.mean():.2f}')
ax_motor.plot(steps_v4, v4_motor, '--', color=C4, lw=1.8, label=f'v4  avg {v4_motor.mean():.2f}')
ax_motor.set_xlabel('Step', fontsize=9); ax_motor.set_ylabel('Motor power', fontsize=9)
ax_motor.set_title('Electric Motor Power', fontsize=10, fontweight='bold')
ax_motor.legend(fontsize=8, loc='upper right')
ax_motor.grid(True, ls=':', alpha=0.4)

# ── Distance ───────────────────────────────────────────────────────────────────
ax_dist.plot(steps_v3, v3_dist, '-',  color=C3, lw=1.8, label=f'v3  final {v3_dist[-1]:.1f} m')
ax_dist.plot(steps_v4, v4_dist, '--', color=C4, lw=1.8, label=f'v4  final {v4_dist[-1]:.1f} m')
ax_dist.set_xlabel('Step', fontsize=9); ax_dist.set_ylabel('Distance (m)', fontsize=9)
ax_dist.set_title('Distance to Waypoint', fontsize=10, fontweight='bold')
ax_dist.legend(fontsize=8, loc='upper right')
ax_dist.grid(True, ls=':', alpha=0.4)

# ── Surge ──────────────────────────────────────────────────────────────────────
ax_surge.plot(steps_v3, v3_surge, '-',  color=C3, lw=1.8, label=f'v3  avg {v3_surge.mean():.2f} m/s')
ax_surge.plot(steps_v4, v4_surge, '--', color=C4, lw=1.8, label=f'v4  avg {v4_surge.mean():.2f} m/s')
ax_surge.set_xlabel('Step', fontsize=9); ax_surge.set_ylabel('Speed (m/s)', fontsize=9)
ax_surge.set_title('Surge Velocity', fontsize=10, fontweight='bold')
ax_surge.legend(fontsize=8, loc='upper right')
ax_surge.grid(True, ls=':', alpha=0.4)

# ── Summary table ──────────────────────────────────────────────────────────────
summary = (
    f"{'Summary':^28}\n"
    f"{'─'*28}\n"
    f"{'':16s}{'v3':>5s}{'v4':>7s}\n"
    f"{'─'*28}\n"
    f"{'Steps':16s}{n3:>5d}{n4:>7d}\n"
    f"{'Final dist (m)':16s}{v3_dist[-1]:>5.1f}{v4_dist[-1]:>7.1f}\n"
    f"{'Boom avg (°)':16s}{v3_boom.mean():>5.1f}{v4_boom.mean():>7.1f}\n"
    f"{'Rudder avg (°)':16s}{v3_rudder.mean():>5.1f}{v4_rudder.mean():>7.1f}\n"
    f"{'Motor avg':16s}{v3_motor.mean():>5.2f}{v4_motor.mean():>7.2f}\n"
    f"{'Surge avg (m/s)':16s}{v3_surge.mean():>5.2f}{v4_surge.mean():>7.2f}\n"
    f"{'Y max (m)':16s}{v3_y.max():>5.1f}{v4_y.max():>7.1f}"
)
ax_info.text(0.05, 0.95, summary, transform=ax_info.transAxes,
             fontsize=9, verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='#F4F6F7', alpha=0.9))

out_pdf = os.path.join(OUT_DIR, "implicit_vs_fuzzy.pdf")
out_png = out_pdf.replace('.pdf', '.png')

plt.savefig(out_pdf, bbox_inches='tight')
plt.savefig(out_png, bbox_inches='tight', dpi=150)
print(f"Saved: {out_pdf}")
print(f"Saved: {out_png}")
