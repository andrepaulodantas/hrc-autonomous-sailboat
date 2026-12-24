"""
Publication-quality figure generator — NO OBSTACLES scenario.
Generates 8 figures for the sailboat navigation comparison paper.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyArrowPatch
from matplotlib.lines import Line2D
import matplotlib.ticker as ticker
import warnings
warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Style — publication-ready
# ---------------------------------------------------------------------------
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

# ---------------------------------------------------------------------------
# Paths & constants
# ---------------------------------------------------------------------------
SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
OFICIAL_DIR = os.path.join(os.path.dirname(SCRIPT_DIR), "OFICIAL", "TAAS")
OUT_DIR     = os.path.join(SCRIPT_DIR, "noobs")
os.makedirs(OUT_DIR, exist_ok=True)

WAYPOINT = (100, 0)

COLORS  = {"HR-C": "#e74c3c", "A*+PID": "#2980b9", "ACO+PID": "#27ae60"}
STYLES  = {"HR-C": "-",       "A*+PID": "--",       "ACO+PID": "-."}
MARKERS = {"HR-C": "o",       "A*+PID": "s",        "ACO+PID": "^"}

# ---------------------------------------------------------------------------
# Measured metrics (computed from CSV data)
# ---------------------------------------------------------------------------
METRICS = {
    "HR-C":    {"steps": 50,   "path": 120.3, "mean_v": 1.22, "max_v": 2.17,
                "min_obs": 0.28, "mean_boom": 23.7, "mean_rud": 44.5,
                "final_d": 3.63, "max_y": 22.0,  "min_y": 0.0},
    "A*+PID":  {"steps": 23,   "path":  96.4, "mean_v": 2.15, "max_v": 2.44,
                "min_obs": 0.50, "mean_boom":  2.0, "mean_rud":  7.2,
                "final_d": 4.28, "max_y":  0.8,  "min_y": -0.7},
    "ACO+PID": {"steps": 96,   "path": 263.0, "mean_v": 1.38, "max_v": 3.37,
                "min_obs": 0.26, "mean_boom": 20.8, "mean_rud": 46.0,
                "final_d": 4.74, "max_y": 14.0,  "min_y": -45.6},
}

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_csv(fname):
    path = os.path.join(OFICIAL_DIR, fname)
    df = pd.read_csv(path)
    df["step"] = range(len(df))
    return df

hrc   = load_csv("trajectory_data_wind_9knots_ang180_PPO_APF.csv")
astar = load_csv("trajectory_data_wind_4.63knots_ang180_Astar_PID.csv")
aco   = load_csv("trajectory_data_wind_4.63knots_ang180_ACO_PID.csv")

for df in [hrc, astar, aco]:
    if "distance_to_waypoint" not in df.columns and "waypoint_distance" in df.columns:
        df.rename(columns={"waypoint_distance": "distance_to_waypoint"}, inplace=True)

datasets = {"HR-C": hrc, "A*+PID": astar, "ACO+PID": aco}

# ---------------------------------------------------------------------------
# Helper: wind arrow (no obstacles to draw)
# ---------------------------------------------------------------------------
def wind_arrow(ax, x=2, y=38, length=12):
    ax.annotate("", xy=(x + length, y), xytext=(x, y),
                arrowprops=dict(arrowstyle="-|>", color="#555555",
                                lw=1.0, mutation_scale=10))
    ax.text(x + length/2, y + 2.5, "Wind", ha="center", va="bottom",
            fontsize=8, color="#555555", style="italic")

# ===========================================================================
# FIGURE 1 — Trajectory comparison (no obstacles)
# ===========================================================================
def fig_trajectories():
    fig, ax = plt.subplots(figsize=(7.0, 3.8))

    wind_arrow(ax, x=2, y=44)

    for name, df in datasets.items():
        ax.plot(df["x_position"], df["y_position"],
                color=COLORS[name], linestyle=STYLES[name],
                linewidth=1.8, label=name, zorder=5)
        ax.scatter(df["x_position"].iloc[0], df["y_position"].iloc[0],
                   color=COLORS[name], s=40, marker="o", zorder=6)

    ax.scatter(*WAYPOINT, s=180, color="#f39c12", marker="*",
               zorder=7, label="Waypoint")
    ax.scatter(0, 0, s=60, color="black", marker="o", zorder=7, label="Start")
    ax.plot([0, WAYPOINT[0]], [0, WAYPOINT[1]], color="grey",
            linewidth=0.7, linestyle=":", alpha=0.6, label="Straight-line ref.")

    ax.set_xlim(-5, 110)
    ax.set_ylim(-55, 52)
    ax.set_xlabel("X position (m)")
    ax.set_ylabel("Y position (m)")
    ax.set_title("Trajectory Comparison — All Methods (No Obstacles)")
    ax.legend(loc="upper left", framealpha=0.9, edgecolor="#cccccc", ncol=2)
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, linestyle="--")
    fig.tight_layout()
    return fig

# ===========================================================================
# FIGURE 2 — Distance to waypoint over steps
# ===========================================================================
def fig_distance_convergence():
    fig, ax = plt.subplots(figsize=(5.5, 3.4))

    for name, df in datasets.items():
        ax.plot(df["step"], df["distance_to_waypoint"],
                color=COLORS[name], linestyle=STYLES[name],
                linewidth=1.4, label=name)

    ax.axhline(5.0, color="#c0392b", linewidth=0.9, linestyle=":",
               label="Success threshold (5 m)")
    ax.set_xlabel("Step")
    ax.set_ylabel("Distance to waypoint (m)")
    ax.set_title("Convergence to Waypoint — No Obstacles")
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.legend(framealpha=0.9, edgecolor="#cccccc")
    ax.grid(True, linestyle="--")
    fig.tight_layout()
    return fig

# ===========================================================================
# FIGURE 3 — Speed profiles + cumulative distance
# ===========================================================================
def fig_speed_profiles():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.4))

    for name, df in datasets.items():
        ax1.plot(df["step"], df["surge_velocity"],
                 color=COLORS[name], linestyle=STYLES[name],
                 linewidth=1.3, label=name, alpha=0.9)

    ax1.set_xlabel("Step")
    ax1.set_ylabel("Surge velocity (m/s)")
    ax1.set_title("Speed Profiles — No Obstacles")
    ax1.set_xlim(left=0)
    ax1.legend(framealpha=0.9, edgecolor="#cccccc")
    ax1.grid(True, linestyle="--")

    for name, df in datasets.items():
        dx = np.diff(df["x_position"].values)
        dy = np.diff(df["y_position"].values)
        dists = np.sqrt(dx**2 + dy**2)
        cum = np.concatenate([[0], np.cumsum(dists)])
        ax2.plot(df["step"], cum,
                 color=COLORS[name], linestyle=STYLES[name],
                 linewidth=1.3, label=f"{name} ({cum[-1]:.0f} m)")

    ax2.set_xlabel("Step")
    ax2.set_ylabel("Cumulative path length (m)")
    ax2.set_title("Path Length Accumulation — No Obstacles")
    ax2.set_xlim(left=0)
    ax2.legend(framealpha=0.9, edgecolor="#cccccc")
    ax2.grid(True, linestyle="--")

    fig.tight_layout()
    return fig

# ===========================================================================
# FIGURE 4 — Control effort distributions (violin)
# ===========================================================================
def fig_control_distributions():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.0, 3.8))
    names = list(datasets.keys())

    boom_data   = [datasets[n]["boom_angle"].abs().values for n in names]
    rudder_data = [datasets[n]["rudder_angle"].abs().values for n in names]

    parts1 = ax1.violinplot(boom_data, positions=range(len(names)),
                             showmedians=True, showextrema=False)
    parts2 = ax2.violinplot(rudder_data, positions=range(len(names)),
                             showmedians=True, showextrema=False)

    for i, (parts, ax) in enumerate([(parts1, ax1), (parts2, ax2)]):
        for j, body in enumerate(parts["bodies"]):
            body.set_facecolor(list(COLORS.values())[j])
            body.set_alpha(0.72)
        parts["cmedians"].set_color("black")
        parts["cmedians"].set_linewidth(1.2)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names)
        ax.grid(True, axis="y", linestyle="--")

    ax1.set_ylabel("|Boom angle| (°)")
    ax1.set_title("Sail Control Distribution")
    ax1.set_ylim(bottom=0)

    ax2.set_ylabel("|Rudder angle| (°)")
    ax2.set_title("Rudder Control Distribution")
    ax2.set_ylim(bottom=0)

    # Annotate medians
    for ax, data in [(ax1, boom_data), (ax2, rudder_data)]:
        for i, d in enumerate(data):
            med = np.median(d)
            ax.text(i, med + 1, f"{np.mean(d):.1f}°", ha="center",
                    va="bottom", fontsize=8, fontweight="bold")

    fig.suptitle("Control Effort Distributions — No Obstacles", fontsize=11)
    fig.tight_layout()
    return fig

# ===========================================================================
# FIGURE 5 — Free-space distance (laser scan, no actual obstacles)
# ===========================================================================
def fig_free_space():
    fig, ax = plt.subplots(figsize=(5.5, 3.4))

    for name, df in datasets.items():
        ax.plot(df["step"], df["obstacle_distance"],
                color=COLORS[name], linestyle=STYLES[name],
                linewidth=1.4, label=name, alpha=0.9)

    ax.set_xlabel("Step")
    ax.set_ylabel("Laser scan min. range (m)")
    ax.set_title("Free-Space Sensor Reading — No Obstacles")
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.legend(framealpha=0.9, edgecolor="#cccccc")
    ax.grid(True, linestyle="--")
    fig.tight_layout()
    return fig

# ===========================================================================
# FIGURE 6 — Radar / spider chart (updated no-obstacles metrics)
# ===========================================================================
def fig_radar():
    criteria = [
        "Steps\n(fewer = better)",
        "Mean speed\n(m/s)",
        "Path\nefficiency",
        "Sail use\n(boom °)",
        "Lateral\ndeviation",
    ]
    N = len(criteria)

    # straight-line distance = 100 m → efficiency = 100 / path_length
    raw = {
        "HR-C":    [50,   1.22, 100.0/120.3, 23.7, 22.0],
        "A*+PID":  [23,   2.15, 100.0/ 96.4,  2.0,  0.8],
        "ACO+PID": [96,   1.38, 100.0/263.0, 20.8, 45.6],
    }
    keys = list(raw.keys())
    arr  = np.array([raw[k] for k in keys], dtype=float)

    # Steps: fewer = better → invert
    arr[:, 0] = arr[:, 0].max() - arr[:, 0]
    # Lateral deviation: less = better → invert
    arr[:, 4] = arr[:, 4].max() - arr[:, 4]

    col_min = arr.min(axis=0)
    col_max = arr.max(axis=0)
    col_rng = col_max - col_min
    col_rng[col_rng == 0] = 1
    norm = (arr - col_min) / col_rng

    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(5.0, 4.8), subplot_kw={"polar": True})

    for i, name in enumerate(keys):
        vals = norm[i].tolist() + norm[i][:1].tolist()
        ax.plot(angles, vals, color=COLORS[name], linestyle=STYLES[name],
                linewidth=1.6, label=name)
        ax.fill(angles, vals, color=COLORS[name], alpha=0.10)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(criteria, size=8.5)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0.25", "0.50", "0.75", "1.00"], size=7)
    ax.set_ylim(0, 1)
    ax.set_title("Multi-Criteria Radar — No Obstacles\n(normalised, higher = better)",
                 pad=18, fontsize=10)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.15),
              framealpha=0.9, edgecolor="#cccccc")
    ax.grid(True, linewidth=0.5)
    fig.tight_layout()
    return fig

# ===========================================================================
# FIGURE 7 — Apparent wind angle histograms
# ===========================================================================
def fig_wind_angle_hist():
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 3.2), sharey=True)

    bins = np.linspace(0, 360, 37)
    for ax, (name, df) in zip(axes, datasets.items()):
        angles = df["apparent_wind_angle"].values % 360
        ax.hist(angles, bins=bins, color=COLORS[name], alpha=0.80,
                edgecolor="white", linewidth=0.4)
        ax.axvline(90,  color="#e67e22", linewidth=0.9, linestyle="--", label="90°")
        ax.axvline(180, color="#c0392b", linewidth=0.9, linestyle=":",  label="180°")
        mean_a = np.mean(angles)
        ax.set_title(f"{name}\n(mean={mean_a:.0f}°)")
        ax.set_xlabel("Apparent wind angle (°)")
        ax.set_xlim(0, 360)
        ax.set_xticks([0, 90, 180, 270, 360])
        ax.grid(True, axis="y", linestyle="--")
        if ax == axes[0]:
            ax.set_ylabel("Frequency (steps)")

    axes[-1].legend(framealpha=0.9, edgecolor="#cccccc", loc="upper right")
    fig.suptitle("Apparent Wind Angle Distribution — No Obstacles", fontsize=11, y=1.01)
    fig.tight_layout()
    return fig

# ===========================================================================
# FIGURE 8 — Summary bar chart (no-obstacles metrics)
# ===========================================================================
def fig_summary_bars():
    m = METRICS
    metrics = {
        "Steps to\nwaypoint":    {"HR-C": m["HR-C"]["steps"],    "A*+PID": m["A*+PID"]["steps"],    "ACO+PID": m["ACO+PID"]["steps"]},
        "Mean speed\n(m/s)":     {"HR-C": m["HR-C"]["mean_v"],   "A*+PID": m["A*+PID"]["mean_v"],   "ACO+PID": m["ACO+PID"]["mean_v"]},
        "Path length\n(m)":      {"HR-C": m["HR-C"]["path"],     "A*+PID": m["A*+PID"]["path"],     "ACO+PID": m["ACO+PID"]["path"]},
        "Max |Y|\ndeviation (m)":{"HR-C": max(abs(m["HR-C"]["max_y"]),abs(m["HR-C"]["min_y"])),
                                  "A*+PID": max(abs(m["A*+PID"]["max_y"]),abs(m["A*+PID"]["min_y"])),
                                  "ACO+PID": max(abs(m["ACO+PID"]["max_y"]),abs(m["ACO+PID"]["min_y"]))},
        "Mean boom\nangle (°)":  {"HR-C": m["HR-C"]["mean_boom"],"A*+PID": m["A*+PID"]["mean_boom"],"ACO+PID": m["ACO+PID"]["mean_boom"]},
        "Mean |rudder|\nangle (°)":{"HR-C":m["HR-C"]["mean_rud"],"A*+PID": m["A*+PID"]["mean_rud"], "ACO+PID": m["ACO+PID"]["mean_rud"]},
    }

    n_metrics = len(metrics)
    x = np.arange(n_metrics)
    width = 0.26
    names = ["HR-C", "A*+PID", "ACO+PID"]
    offsets = [-width, 0, width]

    fig, ax = plt.subplots(figsize=(10.0, 4.2))

    for name, offset in zip(names, offsets):
        vals = [metrics[mk][name] for mk in metrics]
        bars = ax.bar(x + offset, vals, width * 0.92,
                      color=COLORS[name], alpha=0.85,
                      edgecolor="white", linewidth=0.5, label=name)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.5,
                    f"{val:.1f}", ha="center", va="bottom", fontsize=7.5)

    ax.set_xticks(x)
    ax.set_xticklabels(list(metrics.keys()))
    ax.set_ylabel("Value")
    ax.set_title("Quantitative Comparison — No Obstacles Scenario")
    ax.legend(framealpha=0.9, edgecolor="#cccccc")
    ax.grid(True, axis="y", linestyle="--")
    fig.tight_layout()
    return fig

# ===========================================================================
# Save all figures
# ===========================================================================
figures = {
    "fig1_trajectories_noobs":    fig_trajectories,
    "fig2_convergence_noobs":     fig_distance_convergence,
    "fig3_speed_profiles_noobs":  fig_speed_profiles,
    "fig4_control_effort_noobs":  fig_control_distributions,
    "fig5_free_space_noobs":      fig_free_space,
    "fig6_radar_noobs":           fig_radar,
    "fig7_wind_angle_noobs":      fig_wind_angle_hist,
    "fig8_summary_bars_noobs":    fig_summary_bars,
}

print("Generating publication-quality figures (no obstacles)...\n")
for name, fn in figures.items():
    fig = fn()
    pdf_path = os.path.join(OUT_DIR, f"{name}.pdf")
    png_path = os.path.join(OUT_DIR, f"{name}.png")
    with PdfPages(pdf_path) as pdf:
        pdf.savefig(fig, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {name}.pdf / .png")

print(f"\nAll figures saved to: {OUT_DIR}")
