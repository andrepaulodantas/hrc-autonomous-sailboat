"""
A*+PID (no motor, sail only) vs HR-C vs ACO+PID — no-obstacles scenario.
Note: HR-C data at 9 knots; A*+PID no-motor and ACO+PID at 4.63 knots.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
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
    "legend.fontsize":    9,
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
COLOR_NOMOTOR = "#e67e22"   # orange
COLOR_HRC     = "#27ae60"   # green
COLOR_ACO     = "#8e44ad"   # purple

# ---------------------------------------------------------------------------
# Load trajectories
# ---------------------------------------------------------------------------
df_nomotor = pd.read_csv(os.path.join(TAAS_DIR,
    "trajectory_data_wind_4.63knots_ang180_Astar_PID_nomotor.csv"))
df_nomotor["step"] = range(len(df_nomotor))

df_hrc = pd.read_csv(os.path.join(TAAS_DIR,
    "trajectory_data_wind_9knots_ang180_PPO_APF.csv"))
df_hrc["step"] = range(len(df_hrc))

df_aco = pd.read_csv(os.path.join(TAAS_DIR,
    "trajectory_data_wind_4.63knots_ang180_ACO_PID.csv"))
df_aco["step"] = range(len(df_aco))

# Normalize column names
for df in [df_nomotor, df_hrc, df_aco]:
    if "waypoint_distance" in df.columns and "distance_to_waypoint" not in df.columns:
        df.rename(columns={"waypoint_distance": "distance_to_waypoint"}, inplace=True)

def metrics(df):
    return {
        "steps":     len(df),
        "path":      float(np.sum(np.sqrt(
                         np.diff(df.x_position)**2 + np.diff(df.y_position)**2))),
        "mean_v":    float(df.surge_velocity.mean()),
        "max_v":     float(df.surge_velocity.max()),
        "final_d":   float(df.distance_to_waypoint.iloc[-1]),
        "mean_boom": float(df.boom_angle.mean()),
        "mean_rud":  float(df.rudder_angle.abs().mean()),
    }

M_NM  = metrics(df_nomotor)
M_HRC = metrics(df_hrc)
M_ACO = metrics(df_aco)

print(f"A*+PID no-motor (4.63 kn): {M_NM}")
print(f"HR-C           (9 kn):     {M_HRC}")
print(f"ACO+PID        (4.63 kn):  {M_ACO}")

# ===========================================================================
# FIGURE 1 — XY Trajectories + Distance convergence
# ===========================================================================
fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.2))

ax = axes[0]
ax.plot(df_nomotor.x_position, df_nomotor.y_position,
        color=COLOR_NOMOTOR, linewidth=2.0,
        label=f"A*+PID no motor  ({M_NM['steps']} steps, {M_NM['path']:.0f} m) [4.63 kn]")
ax.plot(df_hrc.x_position, df_hrc.y_position,
        color=COLOR_HRC, linewidth=2.0, linestyle="-.",
        label=f"HR-C (PPO+APF)  ({M_HRC['steps']} steps, {M_HRC['path']:.0f} m) [9 kn]")
ax.plot(df_aco.x_position, df_aco.y_position,
        color=COLOR_ACO, linewidth=2.0, linestyle=":",
        label=f"ACO+PID  ({M_ACO['steps']} steps, {M_ACO['path']:.0f} m) [4.63 kn]")

ax.scatter(*WAYPOINT, s=180, color="#f39c12", marker="*", zorder=7, label="Waypoint (100,0)")
ax.scatter(0, 0, s=60, color="black", marker="o", zorder=7, label="Start")

ax.set_xlabel("X position (m)")
ax.set_ylabel("Y position (m)")
ax.set_title("Trajectories — A*+PID (no motor) vs HR-C vs ACO+PID\n(no obstacles)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2,
          framealpha=0.9, edgecolor="#cccccc", fontsize=8)
ax.grid(True, linestyle="--")

ax2 = axes[1]
ax2.plot(df_nomotor.step, df_nomotor.distance_to_waypoint,
         color=COLOR_NOMOTOR, linewidth=1.8, label="A*+PID no motor [4.63 kn]")
ax2.plot(df_hrc.step, df_hrc.distance_to_waypoint,
         color=COLOR_HRC, linewidth=1.8, linestyle="-.", label="HR-C [9 kn]")
ax2.plot(df_aco.step, df_aco.distance_to_waypoint,
         color=COLOR_ACO, linewidth=1.8, linestyle=":", label="ACO+PID [4.63 kn]")
ax2.axhline(5.0, color="#c0392b", linewidth=0.9, linestyle=":", label="Success threshold (5 m)")
ax2.set_xlabel("Step")
ax2.set_ylabel("Distance to waypoint (m)")
ax2.set_title("Convergence — A*+PID (no motor) vs HR-C vs ACO+PID")
ax2.set_xlim(left=0)
ax2.set_ylim(bottom=0)
ax2.legend(framealpha=0.9, edgecolor="#cccccc")
ax2.grid(True, linestyle="--")

fig.tight_layout()
fig.subplots_adjust(bottom=0.22)
for ext in ("pdf", "png"):
    path = os.path.join(OUT_DIR, f"figD_nomotor_vs_all_traj.{ext}")
    if ext == "pdf":
        with PdfPages(path) as pdf:
            pdf.savefig(fig, bbox_inches="tight")
    else:
        fig.savefig(path, dpi=300, bbox_inches="tight")
plt.close(fig)
print("Saved: figD_nomotor_vs_all_traj.pdf / .png")

# ===========================================================================
# FIGURE 2 — Grouped bar chart: key metrics
# ===========================================================================
metric_defs = {
    "Steps":          (M_NM["steps"],    M_HRC["steps"],    M_ACO["steps"]),
    "Path (m)":       (M_NM["path"],     M_HRC["path"],     M_ACO["path"]),
    "Mean v (m/s)":   (M_NM["mean_v"],   M_HRC["mean_v"],   M_ACO["mean_v"]),
    "Max v (m/s)":    (M_NM["max_v"],    M_HRC["max_v"],    M_ACO["max_v"]),
    "Mean boom (°)":  (M_NM["mean_boom"],M_HRC["mean_boom"],M_ACO["mean_boom"]),
    "Mean |rud| (°)": (M_NM["mean_rud"], M_HRC["mean_rud"], M_ACO["mean_rud"]),
}

labels  = list(metric_defs.keys())
names   = ["A*+PID\nno motor\n[4.63 kn]", "HR-C\n[9 kn]", "ACO+PID\n[4.63 kn]"]
colors  = [COLOR_NOMOTOR, COLOR_HRC, COLOR_ACO]
x       = np.arange(len(labels))
width   = 0.22

fig2, ax3 = plt.subplots(figsize=(12.0, 4.5))
for i, (name, color) in enumerate(zip(names, colors)):
    vals = [metric_defs[lbl][i] for lbl in labels]
    bars = ax3.bar(x + (i - 1) * width, vals, width * 0.92,
                   color=color, alpha=0.85, edgecolor="white",
                   linewidth=0.5, label=name)
    for bar, val in zip(bars, vals):
        ax3.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 0.3,
                 f"{val:.1f}", ha="center", va="bottom", fontsize=7.5)

ax3.set_xticks(x)
ax3.set_xticklabels(labels)
ax3.set_ylabel("Value")
ax3.set_title("A*+PID (no motor) vs HR-C vs ACO+PID — Key Performance Metrics\n(no obstacles scenario)")
ax3.legend(framealpha=0.9, edgecolor="#cccccc")
ax3.grid(True, axis="y", linestyle="--")
fig2.tight_layout()

for ext in ("pdf", "png"):
    path = os.path.join(OUT_DIR, f"figE_nomotor_vs_all_bars.{ext}")
    if ext == "pdf":
        with PdfPages(path) as pdf:
            pdf.savefig(fig2, bbox_inches="tight")
    else:
        fig2.savefig(path, dpi=300, bbox_inches="tight")
plt.close(fig2)
print("Saved: figE_nomotor_vs_all_bars.pdf / .png")

# ===========================================================================
# FIGURE 3 — Speed profiles
# ===========================================================================
fig3, ax4 = plt.subplots(figsize=(7.0, 3.6))
ax4.plot(df_nomotor.step, df_nomotor.surge_velocity,
         color=COLOR_NOMOTOR, linewidth=1.6,
         label=f"A*+PID no motor — mean {M_NM['mean_v']:.2f} m/s [4.63 kn]")
ax4.plot(df_hrc.step, df_hrc.surge_velocity,
         color=COLOR_HRC, linewidth=1.6, linestyle="-.",
         label=f"HR-C — mean {M_HRC['mean_v']:.2f} m/s [9 kn]")
ax4.plot(df_aco.step, df_aco.surge_velocity,
         color=COLOR_ACO, linewidth=1.6, linestyle=":",
         label=f"ACO+PID — mean {M_ACO['mean_v']:.2f} m/s [4.63 kn]")
ax4.set_xlabel("Step")
ax4.set_ylabel("Surge velocity (m/s)")
ax4.set_title("Speed Profiles — A*+PID (no motor) vs HR-C vs ACO+PID")
ax4.set_xlim(left=0)
ax4.set_ylim(bottom=0)
ax4.legend(framealpha=0.9, edgecolor="#cccccc")
ax4.grid(True, linestyle="--")
fig3.tight_layout()

for ext in ("pdf", "png"):
    path = os.path.join(OUT_DIR, f"figF_nomotor_vs_all_speed.{ext}")
    if ext == "pdf":
        with PdfPages(path) as pdf:
            pdf.savefig(fig3, bbox_inches="tight")
    else:
        fig3.savefig(path, dpi=300, bbox_inches="tight")
plt.close(fig3)
print("Saved: figF_nomotor_vs_all_speed.pdf / .png")

# ===========================================================================
# Summary table
# ===========================================================================
print(f"\n=== SUMMARY ===")
print(f"{'Metric':<20} {'A*+PID no-motor':>16} {'HR-C':>10} {'ACO+PID':>10}")
print("-" * 60)
rows = [
    ("Steps",           M_NM["steps"],    M_HRC["steps"],    M_ACO["steps"]),
    ("Path (m)",        M_NM["path"],     M_HRC["path"],     M_ACO["path"]),
    ("Mean v (m/s)",    M_NM["mean_v"],   M_HRC["mean_v"],   M_ACO["mean_v"]),
    ("Max v (m/s)",     M_NM["max_v"],    M_HRC["max_v"],    M_ACO["max_v"]),
    ("Mean boom (°)",   M_NM["mean_boom"],M_HRC["mean_boom"],M_ACO["mean_boom"]),
    ("Mean |rud| (°)",  M_NM["mean_rud"], M_HRC["mean_rud"], M_ACO["mean_rud"]),
]
for metric, vnm, vhrc, vaco in rows:
    print(f"{metric:<20} {vnm:>16.1f} {vhrc:>10.1f} {vaco:>10.1f}")
