import os
"""
Comparison: HR-C v3 (PPO+APF) vs v4 (PPO+Fuzzy) vs v5 (PPO+Poly CL/CD)
5 kn tailwind, with obstacles.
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
OUT_DIR = os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")), "results", "analysis", "plot_hrc_variants")
os.makedirs(OUT_DIR, exist_ok=True)

df3 = pd.read_csv(os.path.join(REPO_ROOT, "results", "hrc_implicit", "trajectory_data_wind_5knots_ang180_PPO_APF_obstacles.csv"))
df4 = pd.read_csv(os.path.join(REPO_ROOT, "results", "hrc_fuzzy", "trajectory_data_wind_5knots_ang180_PPO_FUZZY_obstacles.csv"))
df5 = pd.read_csv(os.path.join(REPO_ROOT, "results", "hrc_fuzzy", "trajectory_data_wind_5knots_ang180_PPO_POLY_obstacles.csv"))

def extract(df):
    return dict(
        x      = df['x_position'].values,
        y      = df['y_position'].values,
        dist   = df['distance_to_waypoint'].values,
        surge  = df['surge_velocity'].values,
        boom   = df['boom_angle'].values,
        rudder = df['rudder_angle'].abs().values,
        motor  = df['propulsion_power'].values,
        n      = len(df),
    )

v3 = extract(df3)
v4 = extract(df4)
v5 = extract(df5)

for label, d in [('v3 PPO+APF  ', v3), ('v4 PPO+Fuzzy', v4), ('v5 PPO+Poly ', v5)]:
    print(f"{label} — steps: {d['n']:3d}, final dist: {d['dist'][-1]:5.1f} m, "
          f"boom avg: {d['boom'].mean():5.1f}°, surge avg: {d['surge'].mean():.2f} m/s")

OBSTACLES = np.array([
    [20,  0],[25, 10],[20,  2],[30, -5],
    [20, -2],[20, -5],[20, -7],[20,-10],
])

C3 = '#1565C0'   # blue  — v3
C4 = '#C62828'   # red   — v4
C5 = '#2E7D32'   # green — v5

s3 = np.arange(v3['n'])
s4 = np.arange(v4['n'])
s5 = np.arange(v5['n'])

fig = plt.figure(figsize=(16, 10))
fig.suptitle(
    'HR-C v3 (PPO+APF)  vs  v4 (PPO+Fuzzy)  vs  v5 (PPO+Poly CL/CD)\n'
    '5 kn Tailwind  |  With Obstacles',
    fontsize=12, fontweight='bold')

gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.52, wspace=0.35,
                       height_ratios=[1.8, 1, 1])

ax_xy     = fig.add_subplot(gs[0, :])
ax_boom   = fig.add_subplot(gs[1, 0])
ax_rudder = fig.add_subplot(gs[1, 1])
ax_motor  = fig.add_subplot(gs[1, 2])
ax_dist   = fig.add_subplot(gs[2, 0])
ax_surge  = fig.add_subplot(gs[2, 1])
ax_info   = fig.add_subplot(gs[2, 2])
ax_info.axis('off')

# XY
for d, c, ls, lbl in [
    (v3, C3, '-',  f"v3  PPO+APF   — {v3['n']} steps, {v3['dist'][-1]:.1f} m"),
    (v4, C4, '--', f"v4  PPO+Fuzzy — {v4['n']} steps, {v4['dist'][-1]:.1f} m"),
    (v5, C5, ':',  f"v5  PPO+Poly  — {v5['n']} steps, {v5['dist'][-1]:.1f} m"),
]:
    ax_xy.plot(d['x'], d['y'], ls, color=c, lw=2.5, zorder=4, label=lbl)
    ax_xy.scatter(d['x'][-1], d['y'][-1], s=140, color=c, marker='D', zorder=7)

ax_xy.scatter(OBSTACLES[:,0], OBSTACLES[:,1], s=90, marker='s',
              color='#424242', zorder=6, label='Obstacles')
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

# Boom
for s, d, c, ls in [(s3,v3,C3,'-'),(s4,v4,C4,'--'),(s5,v5,C5,':')]:
    ax_boom.plot(s, d['boom'], ls, color=c, lw=1.8, label=f"avg {d['boom'].mean():.1f}°")
ax_boom.axhline(45, color='gray', ls=':', lw=1.0)
ax_boom.set_ylim(-2, 50); ax_boom.set_xlabel('Step', fontsize=9)
ax_boom.set_ylabel('Boom angle (°)', fontsize=9)
ax_boom.set_title('Sail Angle (Boom)', fontsize=10, fontweight='bold')
ax_boom.legend(['v3','v4','v5'], fontsize=8, loc='lower right')
ax_boom.grid(True, ls=':', alpha=0.4)

# Rudder
for s, d, c, ls in [(s3,v3,C3,'-'),(s4,v4,C4,'--'),(s5,v5,C5,':')]:
    ax_rudder.plot(s, d['rudder'], ls, color=c, lw=1.8, label=f"avg {d['rudder'].mean():.1f}°")
ax_rudder.set_xlabel('Step', fontsize=9); ax_rudder.set_ylabel('|Rudder| (°)', fontsize=9)
ax_rudder.set_title('Rudder Effort', fontsize=10, fontweight='bold')
ax_rudder.legend(['v3','v4','v5'], fontsize=8)
ax_rudder.grid(True, ls=':', alpha=0.4)

# Motor
for s, d, c, ls in [(s3,v3,C3,'-'),(s4,v4,C4,'--'),(s5,v5,C5,':')]:
    ax_motor.plot(s, d['motor'], ls, color=c, lw=1.8, label=f"avg {d['motor'].mean():.2f}")
ax_motor.set_xlabel('Step', fontsize=9); ax_motor.set_ylabel('Motor power', fontsize=9)
ax_motor.set_title('Electric Motor Power', fontsize=10, fontweight='bold')
ax_motor.legend(['v3','v4','v5'], fontsize=8)
ax_motor.grid(True, ls=':', alpha=0.4)

# Distance
for s, d, c, ls in [(s3,v3,C3,'-'),(s4,v4,C4,'--'),(s5,v5,C5,':')]:
    ax_dist.plot(s, d['dist'], ls, color=c, lw=1.8, label=f"final {d['dist'][-1]:.1f} m")
ax_dist.set_xlabel('Step', fontsize=9); ax_dist.set_ylabel('Distance (m)', fontsize=9)
ax_dist.set_title('Distance to Waypoint', fontsize=10, fontweight='bold')
ax_dist.legend(['v3','v4','v5'], fontsize=8)
ax_dist.grid(True, ls=':', alpha=0.4)

# Surge
for s, d, c, ls in [(s3,v3,C3,'-'),(s4,v4,C4,'--'),(s5,v5,C5,':')]:
    ax_surge.plot(s, d['surge'], ls, color=c, lw=1.8, label=f"avg {d['surge'].mean():.2f} m/s")
ax_surge.set_xlabel('Step', fontsize=9); ax_surge.set_ylabel('Speed (m/s)', fontsize=9)
ax_surge.set_title('Surge Velocity', fontsize=10, fontweight='bold')
ax_surge.legend(['v3','v4','v5'], fontsize=8)
ax_surge.grid(True, ls=':', alpha=0.4)

# Summary
summary = (
    f"{'Summary':^32}\n"
    f"{'─'*32}\n"
    f"{'':16s}{'v3':>5s}{'v4':>6s}{'v5':>6s}\n"
    f"{'─'*32}\n"
    f"{'Steps':16s}{v3['n']:>5d}{v4['n']:>6d}{v5['n']:>6d}\n"
    f"{'Final dist (m)':16s}{v3['dist'][-1]:>5.1f}{v4['dist'][-1]:>6.1f}{v5['dist'][-1]:>6.1f}\n"
    f"{'Boom avg (°)':16s}{v3['boom'].mean():>5.1f}{v4['boom'].mean():>6.1f}{v5['boom'].mean():>6.1f}\n"
    f"{'Rudder avg (°)':16s}{v3['rudder'].mean():>5.1f}{v4['rudder'].mean():>6.1f}{v5['rudder'].mean():>6.1f}\n"
    f"{'Motor avg':16s}{v3['motor'].mean():>5.2f}{v4['motor'].mean():>6.2f}{v5['motor'].mean():>6.2f}\n"
    f"{'Surge avg (m/s)':16s}{v3['surge'].mean():>5.2f}{v4['surge'].mean():>6.2f}{v5['surge'].mean():>6.2f}\n"
    f"{'Y max (m)':16s}{v3['y'].max():>5.1f}{v4['y'].max():>6.1f}{v5['y'].max():>6.1f}\n"
    f"{'─'*32}\n"
    f"{'Sail ctrl':16s}{'Fixed':>5s}{'Fuzzy':>6s}{'Poly':>6s}"
)
ax_info.text(0.02, 0.97, summary, transform=ax_info.transAxes,
             fontsize=8.5, verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='#F4F6F7', alpha=0.9))

plt.tight_layout()
out_pdf = os.path.join(OUT_DIR, "hrc_variants.pdf")
out_png = out_pdf.replace('.pdf', '.png')
plt.savefig(out_pdf, bbox_inches='tight')
plt.savefig(out_png, bbox_inches='tight', dpi=150)
print(f"Saved: {out_pdf}")
print(f"Saved: {out_png}")
