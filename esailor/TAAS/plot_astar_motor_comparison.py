"""
A*+PID: Motor vs No Motor — comparison figure.
Both runs: wind Point(+ws,0,0), boom=90° (fully open sail).
Only difference: motor on (propulsion=3) vs motor off (propulsion=0).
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
COLOR_MOTOR   = "#2980b9"
COLOR_NOMOTOR = "#e67e22"

# ---------------------------------------------------------------------------
# Load both trajectories from CSV (real data, same conditions)
# ---------------------------------------------------------------------------
df_motor = pd.read_csv(os.path.join(TAAS_DIR,
    "trajectory_data_wind_4.63knots_ang180_Astar_PID.csv"))
df_motor["step"] = range(len(df_motor))

df_nomotor = pd.read_csv(os.path.join(TAAS_DIR,
    "trajectory_data_wind_4.63knots_ang180_Astar_PID_nomotor.csv"))
df_nomotor["step"] = range(len(df_nomotor))

def compute_metrics(df):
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

MOTOR_METRICS   = compute_metrics(df_motor)
NOMOTOR_METRICS = compute_metrics(df_nomotor)

print("With-motor metrics:", MOTOR_METRICS)
print("No-motor metrics:  ", NOMOTOR_METRICS)

# ===========================================================================
# FIGURE A — Trajectories + distance convergence
# ===========================================================================
fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.0))

# --- Left: XY trajectory ---
ax = axes[0]

ax.plot(df_motor.x_position, df_motor.y_position,
        color=COLOR_MOTOR, linewidth=2.0, linestyle="--",
        label=f"A*+PID  with motor  ({MOTOR_METRICS['steps']} steps, {MOTOR_METRICS['path']:.0f} m)")

ax.plot(df_nomotor.x_position, df_nomotor.y_position,
        color=COLOR_NOMOTOR, linewidth=2.0,
        label=f"A*+PID  no motor  ({NOMOTOR_METRICS['steps']} steps, {NOMOTOR_METRICS['path']:.0f} m)")

ax.scatter(*WAYPOINT, s=180, color="#f39c12", marker="*", zorder=7, label="Waypoint (100, 0)")
ax.scatter(0, 0, s=60, color="black", marker="o", zorder=7, label="Start")

ax.set_xlim(-5, 108)
ax.set_ylim(-10, 10)
ax.set_xlabel("X position (m)")
ax.set_ylabel("Y position (m)")
ax.set_title("Trajectory — A*+PID With vs Without Motor\n(same conditions: wind from stern, boom=90°)")
ax.legend(loc="upper left", framealpha=0.9, edgecolor="#cccccc", fontsize=8.5)
ax.grid(True, linestyle="--")

# --- Right: distance convergence ---
ax2 = axes[1]
ax2.plot(df_motor.step, df_motor.distance_to_waypoint,
         color=COLOR_MOTOR, linestyle="--", linewidth=1.8,
         label=f"With motor ({MOTOR_METRICS['steps']} steps)")
ax2.plot(df_nomotor.step, df_nomotor.distance_to_waypoint,
         color=COLOR_NOMOTOR, linewidth=1.8,
         label=f"No motor ({NOMOTOR_METRICS['steps']} steps)")

ax2.axhline(5.0, color="#c0392b", linewidth=0.9, linestyle=":", label="Success threshold (5 m)")
ax2.set_xlabel("Step")
ax2.set_ylabel("Distance to waypoint (m)")
ax2.set_title("Convergence — A*+PID Motor vs No Motor")
ax2.set_xlim(left=0)
ax2.set_ylim(bottom=0)
ax2.legend(framealpha=0.9, edgecolor="#cccccc")
ax2.grid(True, linestyle="--")

fig.tight_layout()
path_pdf = os.path.join(OUT_DIR, "figA_astar_motor_comparison.pdf")
path_png = os.path.join(OUT_DIR, "figA_astar_motor_comparison.png")
with PdfPages(path_pdf) as pdf:
    pdf.savefig(fig, bbox_inches="tight")
fig.savefig(path_png, dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"Saved: figA_astar_motor_comparison.pdf / .png")

# ===========================================================================
# FIGURE B — Bar chart: key metrics
# ===========================================================================
metrics = {
    "Steps to\nwaypoint":    {"With motor": MOTOR_METRICS["steps"],    "No motor (sail)": NOMOTOR_METRICS["steps"]},
    "Path length\n(m)":      {"With motor": MOTOR_METRICS["path"],     "No motor (sail)": NOMOTOR_METRICS["path"]},
    "Mean speed\n(m/s)":     {"With motor": MOTOR_METRICS["mean_v"],   "No motor (sail)": NOMOTOR_METRICS["mean_v"]},
    "Max speed\n(m/s)":      {"With motor": MOTOR_METRICS["max_v"],    "No motor (sail)": NOMOTOR_METRICS["max_v"]},
    "Mean boom\nangle (°)":  {"With motor": MOTOR_METRICS["mean_boom"],"No motor (sail)": NOMOTOR_METRICS["mean_boom"]},
    "Mean |rudder|\n(°)":    {"With motor": MOTOR_METRICS["mean_rud"], "No motor (sail)": NOMOTOR_METRICS["mean_rud"]},
}

fig2, ax3 = plt.subplots(figsize=(10.0, 4.2))
names = ["With motor", "No motor (sail)"]
colors = [COLOR_MOTOR, COLOR_NOMOTOR]
x = np.arange(len(metrics))
width = 0.35

for i, (name, color) in enumerate(zip(names, colors)):
    vals = [metrics[mk][name] for mk in metrics]
    bars = ax3.bar(x + (i - 0.5) * width, vals, width * 0.9,
                   color=color, alpha=0.85, edgecolor="white",
                   linewidth=0.5, label=name)
    for bar, val in zip(bars, vals):
        ax3.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 0.3,
                 f"{val:.1f}", ha="center", va="bottom", fontsize=8)

ax3.set_xticks(x)
ax3.set_xticklabels(list(metrics.keys()))
ax3.set_ylabel("Value")
ax3.set_title("A*+PID — Motor vs No Motor: Key Performance Metrics\n(boom=90°, wind from stern, identical conditions)")
ax3.legend(framealpha=0.9, edgecolor="#cccccc")
ax3.grid(True, axis="y", linestyle="--")
fig2.tight_layout()

path_pdf2 = os.path.join(OUT_DIR, "figB_astar_metrics_comparison.pdf")
path_png2 = os.path.join(OUT_DIR, "figB_astar_metrics_comparison.png")
with PdfPages(path_pdf2) as pdf:
    pdf.savefig(fig2, bbox_inches="tight")
fig2.savefig(path_png2, dpi=300, bbox_inches="tight")
plt.close(fig2)
print(f"Saved: figB_astar_metrics_comparison.pdf / .png")

# ===========================================================================
# FIGURE C — Speed profile
# ===========================================================================
fig3, ax4 = plt.subplots(figsize=(6.0, 3.4))
ax4.plot(df_motor.step, df_motor.surge_velocity,
         color=COLOR_MOTOR, linestyle="--", linewidth=1.6,
         label=f"With motor — mean {MOTOR_METRICS['mean_v']:.2f} m/s")
ax4.plot(df_nomotor.step, df_nomotor.surge_velocity,
         color=COLOR_NOMOTOR, linewidth=1.6,
         label=f"No motor — mean {NOMOTOR_METRICS['mean_v']:.2f} m/s")
ax4.set_xlabel("Step")
ax4.set_ylabel("Surge velocity (m/s)")
ax4.set_title("A*+PID Speed Profile — Motor vs No Motor\n(boom=90°, wind from stern)")
ax4.set_xlim(left=0)
ax4.set_ylim(bottom=0)
ax4.legend(framealpha=0.9, edgecolor="#cccccc")
ax4.grid(True, linestyle="--")
fig3.tight_layout()

path_pdf3 = os.path.join(OUT_DIR, "figC_astar_speed_comparison.pdf")
path_png3 = os.path.join(OUT_DIR, "figC_astar_speed_comparison.png")
with PdfPages(path_pdf3) as pdf:
    pdf.savefig(fig3, bbox_inches="tight")
fig3.savefig(path_png3, dpi=300, bbox_inches="tight")
plt.close(fig3)
print(f"Saved: figC_astar_speed_comparison.pdf / .png")

print(f"\nAll figures saved to: {OUT_DIR}")
print("\n=== SUMMARY (same conditions: boom=90°, wind from stern) ===")
print(f"{'Metric':<25} {'With motor':>14} {'No motor':>14} {'Change':>10}")
print("-" * 65)
rows = [
    ("Steps",            MOTOR_METRICS["steps"],    NOMOTOR_METRICS["steps"]),
    ("Path length (m)",  MOTOR_METRICS["path"],     NOMOTOR_METRICS["path"]),
    ("Mean speed (m/s)", MOTOR_METRICS["mean_v"],   NOMOTOR_METRICS["mean_v"]),
    ("Max speed (m/s)",  MOTOR_METRICS["max_v"],    NOMOTOR_METRICS["max_v"]),
    ("Mean boom (°)",    MOTOR_METRICS["mean_boom"],NOMOTOR_METRICS["mean_boom"]),
    ("Mean |rudder| (°)",MOTOR_METRICS["mean_rud"], NOMOTOR_METRICS["mean_rud"]),
]
for metric, v_motor, v_nomc in rows:
    change = ((v_nomc - v_motor) / v_motor) * 100
    print(f"{metric:<25} {v_motor:>14.1f} {v_nomc:>14.1f} {change:>+9.0f}%")
