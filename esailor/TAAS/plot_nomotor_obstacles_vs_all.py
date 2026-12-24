"""
A*+PID (no motor, sail only, WITH obstacles) vs HR-C vs ACO+PID.
HR-C and ACO+PID: best available runs (no-obstacles, noted in labels).
"""

import os
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.backends.backend_pdf import PdfPages
import warnings
warnings.filterwarnings("ignore")

matplotlib.rcParams.update({
    "font.family":        "serif",
    "font.serif":         ["Times New Roman", "DejaVu Serif"],
    "font.size":          10,
    "axes.titlesize":     11,
    "axes.labelsize":     10,
    "xtick.labelsize":    9,
    "ytick.labelsize":    9,
    "legend.fontsize":    8.5,
    "figure.dpi":         150,
    "axes.linewidth":     0.8,
    "grid.linewidth":     0.4,
    "grid.alpha":         0.4,
    "lines.linewidth":    1.6,
    "axes.spines.top":    False,
    "axes.spines.right":  False,
})

SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
TAAS_DIR    = os.path.join(os.path.dirname(SCRIPT_DIR), "OFICIAL", "TAAS")
OUT_DIR     = os.path.join(SCRIPT_DIR, "noobs")
os.makedirs(OUT_DIR, exist_ok=True)

WAYPOINT = (100, 0)
COLOR_NOMOTOR = "#e67e22"
COLOR_HRC     = "#27ae60"
COLOR_ACO     = "#8e44ad"

OBSTACLES = [
    (20, 0), (25, 10), (20, 2), (30, -5),
    (20, -2), (20, -5), (20, -7), (20, -10),
]

# ---------------------------------------------------------------------------
# Load trajectories
# ---------------------------------------------------------------------------
df_nm = pd.read_csv(os.path.join(TAAS_DIR,
    "trajectory_data_wind_4.63knots_ang180_Astar_PID_nomotor_obstacles.csv"))
df_nm["step"] = range(len(df_nm))

df_hrc = pd.read_csv(os.path.join(TAAS_DIR,
    "trajectory_data_wind_9knots_ang180_PPO_APF_obstacles.csv"))
df_hrc["step"] = range(len(df_hrc))

df_aco = pd.read_csv(os.path.join(TAAS_DIR,
    "trajectory_data_wind_4.63knots_ang180_ACO_PID_obstacles.csv"))
df_aco["step"] = range(len(df_aco))

for df in [df_nm, df_hrc, df_aco]:
    if "waypoint_distance" in df.columns and "distance_to_waypoint" not in df.columns:
        df.rename(columns={"waypoint_distance": "distance_to_waypoint"}, inplace=True)

def metrics(df):
    return {
        "steps":      len(df),
        "path":       float(np.sum(np.sqrt(
                          np.diff(df.x_position)**2 + np.diff(df.y_position)**2))),
        "mean_v":     float(df.surge_velocity.mean()),
        "max_v":      float(df.surge_velocity.max()),
        "final_d":    float(df.distance_to_waypoint.iloc[-1]),
        "d_boom":     float(df.boom_angle.diff().abs().sum()),
        "d_rud":      float(df.rudder_angle.diff().abs().sum()),
        "total_act":  float(df.boom_angle.diff().abs().sum() +
                           df.rudder_angle.diff().abs().sum()),
        "max_Y":      float(df.y_position.abs().max()),
    }

M_NM  = metrics(df_nm)
M_HRC = metrics(df_hrc)
M_ACO = metrics(df_aco)

print(f"A*+PID no-motor (obstacles, 4.63 kn): {M_NM}")
print(f"HR-C            (obstacles, 9 kn):    {M_HRC}")
print(f"ACO+PID         (obstacles, 4.63 kn): {M_ACO}")

# ===========================================================================
# FIGURE 1 — XY Trajectories + Distance convergence
# ===========================================================================
fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.5))

ax = axes[0]

# Draw obstacles
for ox, oy in OBSTACLES:
    sq = mpatches.FancyBboxPatch(
        (ox - 1, oy - 1), 2, 2,
        boxstyle="square,pad=0", linewidth=0.8,
        edgecolor="#555555", facecolor="#cccccc", alpha=0.6, zorder=3)
    ax.add_patch(sq)

ax.plot(df_nm.x_position, df_nm.y_position,
        color=COLOR_NOMOTOR, linewidth=2.2, zorder=5,
        label=f"A*+PID no motor  ({M_NM['steps']} steps, {M_NM['path']:.0f} m) [4.63 kn]")
ax.plot(df_hrc.x_position, df_hrc.y_position,
        color=COLOR_HRC, linewidth=2.0, linestyle="-.", zorder=4,
        label=f"HR-C (PPO+APF)  ({M_HRC['steps']} steps, {M_HRC['path']:.0f} m) [9 kn]")
ax.plot(df_aco.x_position, df_aco.y_position,
        color=COLOR_ACO, linewidth=2.0, linestyle=":", zorder=4,
        label=f"ACO+PID  ({M_ACO['steps']} steps, {M_ACO['path']:.0f} m) [4.63 kn]")

ax.scatter(*WAYPOINT, s=200, color="#f39c12", marker="*", zorder=8, label="Waypoint (100, 0)")
ax.scatter(0, 0, s=70, color="black", marker="o", zorder=8, label="Start")

ax.set_xlim(-5, 110)
ax.set_xlabel("X position (m)")
ax.set_ylabel("Y position (m)")
ax.set_title("Trajectories — A*+PID (no motor, w/ obstacles) vs HR-C vs ACO+PID")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2,
          framealpha=0.9, edgecolor="#cccccc")
ax.grid(True, linestyle="--")

ax2 = axes[1]
ax2.plot(df_nm.step, df_nm.distance_to_waypoint,
         color=COLOR_NOMOTOR, linewidth=1.8,
         label=f"A*+PID no motor [4.63 kn, w/ obs]")
ax2.plot(df_hrc.step, df_hrc.distance_to_waypoint,
         color=COLOR_HRC, linewidth=1.8, linestyle="-.",
         label=f"HR-C [9 kn, w/ obs]")
ax2.plot(df_aco.step, df_aco.distance_to_waypoint,
         color=COLOR_ACO, linewidth=1.8, linestyle=":",
         label=f"ACO+PID [4.63 kn, w/ obs]")
ax2.axhline(5.0, color="#c0392b", linewidth=0.9, linestyle=":",
            label="Success threshold (5 m)")
ax2.set_xlabel("Step")
ax2.set_ylabel("Distance to waypoint (m)")
ax2.set_title("Convergence Comparison")
ax2.set_xlim(left=0)
ax2.set_ylim(bottom=0)
ax2.legend(loc="upper right", framealpha=0.9, edgecolor="#cccccc")
ax2.grid(True, linestyle="--")

fig.tight_layout()
fig.subplots_adjust(bottom=0.22)
for ext in ("pdf", "png"):
    p = os.path.join(OUT_DIR, f"figG_nomotor_obs_vs_all_traj.{ext}")
    if ext == "pdf":
        with PdfPages(p) as pdf: pdf.savefig(fig, bbox_inches="tight")
    else: fig.savefig(p, dpi=300, bbox_inches="tight")
plt.close(fig)
print("Saved: figG_nomotor_obs_vs_all_traj.pdf / .png")

# ===========================================================================
# FIGURE 2 — Grouped bar chart
# ===========================================================================
metric_defs = {
    "Steps":              (M_NM["steps"],     M_HRC["steps"],     M_ACO["steps"]),
    "Path (m)":           (M_NM["path"],      M_HRC["path"],      M_ACO["path"]),
    "Mean v\n(m/s)":      (M_NM["mean_v"],    M_HRC["mean_v"],    M_ACO["mean_v"]),
    "Σ|Δboom|\n(°)":      (M_NM["d_boom"],    M_HRC["d_boom"],    M_ACO["d_boom"]),
    "Σ|Δrudder|\n(°)":    (M_NM["d_rud"],     M_HRC["d_rud"],     M_ACO["d_rud"]),
    "Total actuator\nmvt (°)": (M_NM["total_act"], M_HRC["total_act"], M_ACO["total_act"]),
    "Max |Y| (m)":        (M_NM["max_Y"],     M_HRC["max_Y"],     M_ACO["max_Y"]),
}

labels = list(metric_defs.keys())
names  = [
    "A*+PID\nno motor\n[4.63 kn, w/obs]",
    "HR-C\n[9 kn, w/ obs]",
    "ACO+PID\n[4.63 kn, w/ obs]",
]
colors = [COLOR_NOMOTOR, COLOR_HRC, COLOR_ACO]
x      = np.arange(len(labels))
width  = 0.22

fig2, ax3 = plt.subplots(figsize=(13.0, 4.5))
for i, (name, color) in enumerate(zip(names, colors)):
    vals = [metric_defs[lbl][i] for lbl in labels]
    bars = ax3.bar(x + (i - 1) * width, vals, width * 0.92,
                   color=color, alpha=0.85, edgecolor="white",
                   linewidth=0.5, label=name)
    for bar, val in zip(bars, vals):
        ax3.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 0.5,
                 f"{val:.1f}", ha="center", va="bottom", fontsize=7.5)

ax3.set_xticks(x)
ax3.set_xticklabels(labels)
ax3.set_ylabel("Value")
ax3.set_title("Key Performance Metrics — A*+PID (no motor, w/ obstacles) vs HR-C vs ACO+PID")
ax3.legend(framealpha=0.9, edgecolor="#cccccc")
ax3.grid(True, axis="y", linestyle="--")
fig2.tight_layout()

for ext in ("pdf", "png"):
    p = os.path.join(OUT_DIR, f"figH_nomotor_obs_vs_all_bars.{ext}")
    if ext == "pdf":
        with PdfPages(p) as pdf: pdf.savefig(fig2, bbox_inches="tight")
    else: fig2.savefig(p, dpi=300, bbox_inches="tight")
plt.close(fig2)
print("Saved: figH_nomotor_obs_vs_all_bars.pdf / .png")

# ===========================================================================
# Summary table
# ===========================================================================
print(f"\n=== SUMMARY ===")
print(f"{'Metric':<20} {'A*+PID no-motor':>17} {'HR-C':>10} {'ACO+PID':>10}")
print(f"{'':20} {'(4.63kn, w/obs)':>17} {'(9kn,noobs)':>10} {'(4.63kn,noobs)':>14}")
print("-" * 65)
rows = [
    ("Steps",           M_NM["steps"],    M_HRC["steps"],    M_ACO["steps"]),
    ("Path (m)",        M_NM["path"],     M_HRC["path"],     M_ACO["path"]),
    ("Mean v (m/s)",    M_NM["mean_v"],   M_HRC["mean_v"],   M_ACO["mean_v"]),
    ("Max v (m/s)",     M_NM["max_v"],    M_HRC["max_v"],    M_ACO["max_v"]),
    ("Σ|Δboom| (°)",    M_NM["d_boom"],   M_HRC["d_boom"],   M_ACO["d_boom"]),
    ("Σ|Δrudder| (°)",  M_NM["d_rud"],    M_HRC["d_rud"],    M_ACO["d_rud"]),
    ("Total act. mvt",  M_NM["total_act"],M_HRC["total_act"],M_ACO["total_act"]),
    ("Max |Y| (m)",     M_NM["max_Y"],    M_HRC["max_Y"],    M_ACO["max_Y"]),
]
for metric, vnm, vhrc, vaco in rows:
    print(f"{metric:<20} {vnm:>17.1f} {vhrc:>10.1f} {vaco:>10.1f}")
