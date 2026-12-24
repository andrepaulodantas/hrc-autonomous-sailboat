"""
Generate NEW comparison plots for Unknown Obstacle Scenario (Scenario 3):
  A*+PID  vs  ACO+PID  vs  HR-C  vs  A*(RP)+PID   4-way comparison

New files (do NOT overwrite existing):
  fig_unknown_4way.pdf / .png       - 4 trajectory panels side by side
  fig_unknown_4way_bars.pdf / .png  - bar chart: final dist + steps
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Circle

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 11,
    "legend.fontsize": 9,
    "pdf.fonttype": 42,
})

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, ".."))
TRAJ_DIR = os.path.join(REPO_ROOT, "data", "trajectories")
RESULTS_IN = os.path.join(REPO_ROOT, "results", "astar_replan_unknown_obstacle")
OUT_DIR = os.path.join(REPO_ROOT, "results", "analysis", "plot_unknown_obstacle_comparison")
os.makedirs(OUT_DIR, exist_ok=True)

def _load(path, xcol, ycol, dcol):
    df = pd.read_csv(path)
    return df[xcol].values, df[ycol].values, df[dcol].values

astar_x, astar_y, astar_d = _load(
    os.path.join(TRAJ_DIR, "unknown_obstacle_astar_pid.csv"),
    "x_position", "y_position", "distance_to_waypoint")

aco_x, aco_y, aco_d = _load(
    os.path.join(TRAJ_DIR, "unknown_obstacle_aco_pid.csv"),
    "x_position", "y_position", "distance_to_waypoint")

hrc_x, hrc_y, hrc_d = _load(
    os.path.join(TRAJ_DIR, "unknown_obstacle_hrc_implicit.csv"),
    "x_position", "y_position", "distance_to_waypoint")

rp_df = pd.read_csv(
    os.path.join(RESULTS_IN, "trajectory_data_wind_4.63knots_ang180_AstarRP_PID_unknown_obs.csv"))
rp_x      = rp_df["x"].values
rp_y      = rp_df["y"].values
rp_d      = rp_df["dist_goal"].values
rp_replans = int(rp_df["total_replans"].iloc[-1])

ALGOS = [
    dict(label="A*+PID",       x=astar_x, y=astar_y, d=astar_d, color="#1565C0", ls="-"),
    dict(label="ACO+PID",      x=aco_x,   y=aco_y,   d=aco_d,   color="#C62828", ls="--"),
    dict(label="HR-C (PPO)",   x=hrc_x,   y=hrc_y,   d=hrc_d,   color="#E65100", ls=(0,(5,1))),
    dict(label="A*(RP)+PID",   x=rp_x,    y=rp_y,    d=rp_d,    color="#00838F", ls=(0,(1,1))),
]
HIDDEN       = (50, 0)
GOAL         = (100, 0)
SUCCESS_DIST = 5.0

# ── Figure 1: 4-panel trajectory ─────────────────────────────────────────────
fig, axes = plt.subplots(1, 4, figsize=(16, 5), sharey=True)
fig.suptitle("Unknown Obstacle Robustness — Scenario 3 \n"
             "Hidden obstacle at (50,0) — NOT given to any planner",
             fontsize=11, y=1.02)

for ax, alg in zip(axes, ALGOS):
    ax.plot(alg["x"], alg["y"], color=alg["color"], ls=alg["ls"], lw=1.8)
    ax.scatter(alg["x"][0],  alg["y"][0],  marker="o", s=70,
               color=alg["color"], edgecolor="black", zorder=5)
    ax.scatter(alg["x"][-1], alg["y"][-1], marker="s", s=70,
               color=alg["color"], edgecolor="black", zorder=5)
    ax.add_patch(Circle(HIDDEN, 2.0, color="black", alpha=0.7, zorder=4))
    ax.scatter(*GOAL, marker="*", s=280, color="gold", edgecolor="black", zorder=6)
    fd = float(alg["d"][-1])
    ok = fd <= SUCCESS_DIST
    status  = f"[OK] dist={fd:.1f}m" if ok else f"[FAIL] dist={fd:.1f}m"
    extra   = f"\n({rp_replans} replan)" if alg["label"] == "A*(RP)+PID" else ""
    ax.set_title(f"{alg['label']}\n{status}{extra}", fontsize=10)
    ax.set_xlabel("X [m]")
    ax.grid(alpha=0.3)
    ax.set_aspect("equal", adjustable="datalim")

axes[0].set_ylabel("Y [m]")
legend_handles = [
    mpatches.Patch(color="black", alpha=0.7, label="Hidden obstacle"),
    plt.scatter([], [], marker="*", s=150, color="gold", edgecolor="black", label="Goal WP"),
    plt.scatter([], [], marker="o", s=60,  color="grey", edgecolor="black", label="Start"),
    plt.scatter([], [], marker="s", s=60,  color="grey", edgecolor="black", label="End"),
]
fig.legend(handles=legend_handles, loc="lower center", ncol=4, fontsize=9,
           bbox_to_anchor=(0.5, -0.04))
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "fig_unknown_4way.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(OUT_DIR, "fig_unknown_4way.png"), dpi=200, bbox_inches="tight")
plt.close(fig)
print("  wrote fig_unknown_4way.pdf")

# ── Figure 2: bar chart ───────────────────────────────────────────────────────
fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 4.2))
labels = [a["label"] for a in ALGOS]
colors = [a["color"] for a in ALGOS]
dists  = [float(a["d"][-1]) for a in ALGOS]
steps  = [len(a["x"])       for a in ALGOS]

def _bar(ax, vals, title, ylabel, lower_better=True):
    bars = ax.bar(labels, vals, color=colors, edgecolor="black", lw=0.9)
    best = int(np.argmin(vals)) if lower_better else int(np.argmax(vals))
    bars[best].set_edgecolor("gold"); bars[best].set_linewidth(2.8)
    for b, v in zip(bars, vals):
        ax.text(b.get_x()+b.get_width()/2, b.get_height()*1.02,
                f"{v:.1f}", ha="center", va="bottom", fontsize=9)
    ax.set_title(title); ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25, axis="y")
    plt.setp(ax.get_xticklabels(), rotation=18, ha="right", fontsize=8.5)

_bar(ax1, dists, "Final distance to goal (lower = better)", "Distance [m]")
ax1.axhline(SUCCESS_DIST, color="green", ls="--", lw=1.2, alpha=0.6,
            label=f"Success threshold ({SUCCESS_DIST}m)")
ax1.legend(fontsize=8)
for b, v in zip(ax1.patches, dists):
    txt = "OK" if v <= SUCCESS_DIST else "X"
    ax1.text(b.get_x()+b.get_width()/2, 1.5, txt, ha="center",
             fontsize=13, color="green" if v <= SUCCESS_DIST else "red",
             fontweight="bold")

_bar(ax2, steps, "Mission steps (lower = faster)", "Steps")

fig2.suptitle("Scenario 3 — Unknown Obstacle Robustness: Quantitative Summary", y=1.01)
fig2.tight_layout()
fig2.savefig(os.path.join(OUT_DIR, "fig_unknown_4way_bars.pdf"), bbox_inches="tight")
fig2.savefig(os.path.join(OUT_DIR, "fig_unknown_4way_bars.png"), dpi=200, bbox_inches="tight")
plt.close(fig2)
print("  wrote fig_unknown_4way_bars.pdf")

print("\n=== SCENARIO 3 — UNKNOWN OBSTACLE SUMMARY ===")
print(f"{'Algorithm':<18} {'Steps':>6} {'Final dist':>12} {'Result':>8}")
print("-"*48)
for alg, s, d in zip(ALGOS, steps, dists):
    res   = "GOAL" if d <= SUCCESS_DIST else "FAILED"
    extra = f"  ({rp_replans} replan)" if alg["label"] == "A*(RP)+PID" else ""
    print(f"{alg['label']:<18} {s:>6} {d:>12.2f}m {res:>8}{extra}")
